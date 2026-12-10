"""Check release checksums, original frozen identities, and native/Python fixture parity."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
from predict_rule import predict_rows
ROOT=Path(__file__).resolve().parents[1]

def main():
    checked=0
    for line in (ROOT/'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        expected,name=line.split('  ',1)
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected,name
        checked+=1
    rules=json.loads((ROOT/'rules.json').read_text(encoding='utf-8'))
    assert len(rules)==12 and sum(r['current_sdrl_rule'] for r in rules)==2
    golden=json.loads((ROOT/'examples/native_predictions.json').read_text(encoding='utf-8'))
    for r in rules:
        p=r['policy']
        assert hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':')).encode()).hexdigest()==r['policy_sha256'],r['id']
        frozen=ROOT/'frozen'/r['run_id']/'frozen.json'
        assert hashlib.sha256(frozen.read_bytes()).hexdigest()==r['source_frozen_sha256']
        assert json.loads(frozen.read_text(encoding='utf-8'))['final'][r['domain']]['policy']==p
        fixture=ROOT/'examples'/(r['domain']+'_inputs.npy')
        expected=golden['rules'][r['id']]
        assert hashlib.sha256(fixture.read_bytes()).hexdigest()==expected['input_sha256']
        predicted=predict_rows(r,np.load(fixture,allow_pickle=False)).tolist()
        assert predicted==expected['choices'],r['id']
        print(r['id'],len(predicted),'native/Python decisions matched',flush=True)
    print(json.dumps({'status':'PASS','published_files_checked':checked,'frozen_rules':len(rules),'native_python_decisions':sum(len(v['choices']) for v in golden['rules'].values()),'scope':'Archived Medium-state fixtures only; no closed-loop evaluation or timing rerun'}))

if __name__=='__main__':main()
