"""Export frozen LLM formula ASTs to scalar C++; no fitting or threshold changes."""
import ast,json,subprocess
from pathlib import Path

def number(x):
 s=format(float(x),'.17g');return s if any(c in s for c in '.eE') else s+'.0'
class Export:
 def __init__(self,policy,names):
  self.policy=policy;self.names=names;self.built={};self.custom={};self.features=[]
 def expr(self,s,lookup):
  def ev(n):
   if isinstance(n,ast.Expression):return ev(n.body)
   if isinstance(n,ast.Constant):return number(n.value)
   if isinstance(n,ast.Name):return 'PI' if n.id=='pi' else lookup(n.id)
   if isinstance(n,ast.UnaryOp):return '('+('-' if isinstance(n.op,ast.USub) else '+')+ev(n.operand)+')'
   if isinstance(n,ast.BinOp):
    a,b=ev(n.left),ev(n.right)
    if isinstance(n.op,ast.Pow):return f'std::pow({a},{b})'
    op={ast.Add:'+',ast.Sub:'-',ast.Mult:'*',ast.Div:'/'}[type(n.op)]
    return f'({a}{op}{b})'
   if isinstance(n,ast.Compare):return '('+ev(n.left)+{ast.Lt:'<',ast.LtE:'<=',ast.Gt:'>',ast.GtE:'>='}[type(n.ops[0])]+ev(n.comparators[0])+')'
   if isinstance(n,ast.Call):
    a=[ev(z) for z in n.args];f=n.func.id
    if f=='sqrt':return f'std::sqrt(mx({a[0]},0.0))'
    if f=='clip':return f'mn(mx({a[0]},{a[1]}),{a[2]})'
    if f=='where':return f'(({a[0]})?({a[1]}):({a[2]}))'
    if f=='exp':return f'std::exp(mn(mx({a[0]},-50.0),50.0))'
    if f=='log1p':return f'std::log1p(mx({a[0]},-0.999999))'
    if f=='arcsin':return f'std::asin(mn(mx({a[0]},-1.0),1.0))'
    if f=='arccos':return f'std::acos(mn(mx({a[0]},-1.0),1.0))'
    if f=='sign':return f'sgn({a[0]})'
    ff={'minimum':'mn','maximum':'mx','abs':'std::fabs','arctan2':'std::atan2'}.get(f,'std::'+f)
    return ff+'('+','.join(a)+')'
   raise ValueError(ast.dump(n))
  return ev(ast.parse(s,mode='eval'))
 def builtin(self,n):
  if n in self.names:return 'double(x['+str(self.names.index(n))+'])'
  if n in self.built:return self.built[n]
  g=self.builtin
  if n=='min_pursuer_distance':s=f'mn({g("p1_distance_scaled")},{g("p2_distance_scaled")})'
  elif n=='max_pursuer_closing':s=f'mx(-{g("p1_radial_velocity_scaled")},-{g("p2_radial_velocity_scaled")})'
  elif n.endswith('_time_to_go'):
   prefix=n.removesuffix('_time_to_go');s=f'({g(prefix+"_distance_scaled")}/mx(-{g(prefix+"_radial_velocity_scaled")},1e-3))'
  elif n in ['delta_norm','pure_norm','pn_residual_norm']:
   prefix=n.removesuffix('_norm');s=f'std::hypot({g(prefix+"_u0")},{g(prefix+"_u1")})'
  elif n.endswith('_los_rate_norm'):
   prefix=n.removesuffix('_norm');s='std::sqrt('+ '+'.join(f'({g(prefix+"_"+c+"_scaled")}*{g(prefix+"_"+c+"_scaled")})' for c in 'xyz')+')'
  elif n=='goal_minus_min_pursuer_distance':s=f'({g("goal_distance_scaled")}-{g("min_pursuer_distance")})'
  else:raise KeyError(n)
  self.built[n]=s;return s
 def feature(self,n):
  if n in self.features:return self.features.index(n)
  self.features.append(n);return len(self.features)-1
 def feature_code(self,n,i):
  defs=self.policy.get('features',{})
  if n not in defs:return f'double f{i}(){{return {self.builtin(n)};}}'
  fm=defs[n];steps=fm if isinstance(fm,list) else [('_out',fm)];lines=[];env={}
  for j,(var,s) in enumerate(steps):
   expr=self.expr(s,lambda name:env[name] if name in env else self.builtin(name))
   v=f'v{j}';lines.append(f'double {v}=finite_value({expr});');env[var]=v
  return f'double f{i}(){{'+''.join(lines)+'return '+v+';}'
 def route(self,p):
  if p['kind']=='tree':
   def node(n):
    if 'leaf'in n:return 'return '+str(int(n['leaf']))+';'
    i=self.feature(n['feature']);return f'if(get({i}){n["op"]}{number(n["threshold"])}){{{node(n["then"])}}}else{{{node(n["else"])}}}'
   return node(p['root'])
  if p['kind']=='table':
   lines=[]
   for row in p['rules']:
    cs=[f'(get({self.feature(f)}){op}{number(t)})' for f,op,t in row['conditions']]
    lines.append('if('+('&&'.join(cs) or 'true')+'){return '+str(row['expert'])+';}')
   return ''.join(lines)+'return '+str(p['default'])+';'
  raise ValueError(p['kind'])
 def code(self,i):
  route=self.route(self.policy);nf=len(self.features)
  featurecode='\n'.join(self.feature_code(n,j) for j,n in enumerate(self.features))
  switches=''.join(f'case {j}:c[j]=f{j}();break;' for j in range(nf))
  return f'''struct P{i}{{const float*x;const double*pre;double c[{max(1,nf)}];bool seen[{max(1,nf)}]={{}};
  {featurecode}
  double get(int j){{if(pre)return pre[j];if(!seen[j]){{switch(j){{{switches}}}seen[j]=true;}}return c[j];}}
  int run(){{{route}}}}};
  extern "C" int rule_{i}(const float*x){{P{i} p{{x,nullptr}};return p.run();}}
  extern "C" void features_{i}(const float*x,double*out){{P{i} p{{x,nullptr}};for(int j=0;j<{nf};j++)out[j]=p.get(j);}}
  extern "C" int route_{i}(const double*x){{P{i} p{{nullptr,x}};return p.run();}}
  extern "C" void samples_{i}(const float*x,int n,int calls,double*out,unsigned long long*sum){{
    unsigned long long s=0;for(int k=0;k<calls;k++){{int j=k%n;auto start=std::chrono::steady_clock::now();
    P{i} p{{x+j*{len(self.names)},nullptr}};int a=p.run();auto end=std::chrono::steady_clock::now();s+=a;
    out[k]=std::chrono::duration<double,std::micro>(end-start).count();}}*sum=s;
  }}
  extern "C" double batch_{i}(const float*x,int n,int calls,int scope,const double*pre,unsigned long long*sum){{
    unsigned long long s=0;auto start=std::chrono::steady_clock::now();
    for(int k=0;k<calls;k++){{int j=k%n;P{i} p{{x+j*{len(self.names)},scope?pre+j*{nf}:nullptr}};s+=p.run();}}
    auto end=std::chrono::steady_clock::now();*sum=s;return std::chrono::duration<double,std::micro>(end-start).count()/calls;
  }}'''

def build(root):
 root=Path(root);rules=json.loads((root/'rules.json').read_text());names=json.loads((root/'runtime/rule_features.json').read_text())
 pre='''#include <cmath>
#include <chrono>
#include <algorithm>
constexpr double PI=3.141592653589793238462643383279502884;
inline double mn(double a,double b){return(std::isnan(a)||std::isnan(b))?NAN:std::min(a,b);}
inline double mx(double a,double b){return(std::isnan(a)||std::isnan(b))?NAN:std::max(a,b);}
inline double sgn(double x){return std::isnan(x)?NAN:((x>0)-(x<0));}
inline double finite_value(double x){return std::isnan(x)?0.0:(std::isinf(x)?(x>0?1e6:-1e6):x);}
'''
 code=[pre];meta=[]
 for i,r in enumerate(rules):
  ex=Export(r['policy'],names[r['domain']]);code.append(ex.code(i));meta.append({'id':r['id'],'features':ex.features})
 out=root/'timing';out.mkdir(exist_ok=True);(out/'rules_native.cpp').write_text('\n'.join(code));(out/'native_metadata.json').write_text(json.dumps(meta,indent=2))
 command=['g++','-O3','-std=c++17','-shared','-fPIC','-ffp-contract=off',str(out/'rules_native.cpp'),'-o',str(out/'rules_native.so')]
 proc=subprocess.run(command,capture_output=True,text=True);(out/'compile.json').write_text(json.dumps({'command':command,'stdout':proc.stdout,'stderr':proc.stderr,'exit':proc.returncode},indent=2));assert proc.returncode==0,proc.stderr
 return rules,meta
if __name__=='__main__':
 import sys;build(sys.argv[1])
