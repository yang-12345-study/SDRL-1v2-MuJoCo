"""Copy a verified shared-reward checkpoint into a new frozen expert directory."""
from pathlib import Path
import argparse,hashlib,json,shutil

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--domain',choices=['3d','aero'],required=True)
    p.add_argument('--method',choices=['pure','residual'],required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();m=json.loads((a.checkpoint/'manifest.json').read_text())
    if (m.get('domain'),m.get('method'),m.get('reward_profile'),m.get('reward_revision'))!=(a.domain,a.method,'pure','v14_shared_pure_reward_v1'):
        raise ValueError('Expected a matching shared-Pure-reward expert checkpoint')
    if m.get('smoke',False):raise ValueError('Smoke checkpoints are not formal frozen experts')
    for name,h in m['files'].items():
        if Path(name).name!=name:raise ValueError('Checkpoint filenames must be local basenames')
        if hashlib.sha256((a.checkpoint/name).read_bytes()).hexdigest()!=h:raise ValueError('Checkpoint hash mismatch: '+name)
    if a.output.exists():raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    shutil.copytree(a.checkpoint,a.output)
    print(json.dumps({'status':'REGISTERED_SHARED_REWARD_EXPERT','output':str(a.output),'domain':a.domain,'method':a.method}))

if __name__=='__main__':main()
