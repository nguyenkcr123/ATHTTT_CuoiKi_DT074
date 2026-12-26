import os,sys,json,time
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('MKL_NUM_THREADS','4')
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));HERE=Path(__file__).resolve().parent
import joblib
from experiments.v3_ast.semflow import features
from experiments.v3_ast.features import Representations

if __name__=='__main__':
    data={k:[json.loads(l) for l in (HERE/f'data/{k}.jsonl').read_text(encoding='utf8').splitlines()] for k in ['train','validation']}
    flows={}
    for k,rows in data.items():
        start=time.perf_counter();out=[]
        for i,r in enumerate(rows):
            out.append(features(r['java']))
            if (i+1)%2000==0:print('FLOW',k,i+1,flush=True)
        flows[k]=out;print('FLOW_READY',k,round(time.perf_counter()-start,1),flush=True)
    rep=Representations();mat=rep.fit_transform(data['train'],flows['train']);val=rep.transform(data['validation'],flows['validation'])
    joblib.dump(rep,HERE/'models/representations.joblib',compress=3);joblib.dump({'train':mat,'validation':val},HERE/'data/development_features.joblib',compress=3)
    for k,v in flows.items():(HERE/f'data/{k}_flow.json').write_text(json.dumps(v),encoding='utf8')
    print('FEATURES_READY',len(data['train']),len(data['validation']),flush=True)
