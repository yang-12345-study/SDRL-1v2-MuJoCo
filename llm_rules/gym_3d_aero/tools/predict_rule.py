"""Run an unchanged archived rule on precomputed gate feature vectors."""
from pathlib import Path
import argparse,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'runtime'))
import rule_runtime

def predict_rows(rule,values):
    values=np.asarray(values,dtype=np.float32)
    if values.ndim==1:values=values[None,:]
    return np.asarray([int(rule_runtime.predict(rule['policy'],x,rule['domain'])[0]) for x in values],dtype=np.int64)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rule',required=True,help='e.g. M5_claude__3d')
    parser.add_argument('--input',type=Path,required=True,help='NumPy .npy with 34 or 44 columns')
    parser.add_argument('--limit',type=int,default=None)
    args=parser.parse_args()
    rule=next(r for r in json.loads((ROOT/'rules.json').read_text(encoding='utf-8')) if r['id']==args.rule)
    x=np.load(args.input,allow_pickle=False)
    if x.ndim==1:x=x[None,:]
    if args.limit is not None:x=x[:args.limit]
    choices=predict_rows(rule,x)
    print(json.dumps({'rule_id':rule['id'],'action_mapping':{'0':'Pure','1':'Residual'},'choices':choices.tolist()}))

if __name__=='__main__':main()
