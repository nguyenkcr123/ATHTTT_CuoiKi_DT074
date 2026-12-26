"""Confirm the primary latency result after a noisy batch-64 observation.

No routing/model changes. Preserve the first benchmark and report both.
"""
import os,sys,json,time,gc,hashlib
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));HERE=Path(__file__).resolve().parent
import torch,numpy as np,pandas as pd
from experiments.v3_ast.serving import Serving
from datetime import datetime,timezone

if __name__=='__main__':
    protocol={'registered_utc':datetime.now(timezone.utc).isoformat(),'reason':'Initial batch-64 run contained a large timing outlier. Confirm primary batch-1 result without changing model, gates, sample or dropping original observations.','sample_count':512,'repeats':3,'batch_size':1,'modes':['single','ensemble'],'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (HERE/'results/latency_confirmation_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf8')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);data=[json.loads(l) for l in (HERE/'data/test.jsonl').read_text(encoding='utf8').splitlines()];sample=sorted(data,key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())[:512];svc=Serving();rows=[];rng=np.random.default_rng(778)
    for mode in ['single','ensemble']:
        for r in sample[:16]:svc.predict([r['java']],'baseline',mode);svc.predict([r['java']],'cascade',mode)
        for rep in range(3):
            order=rng.permutation(len(sample))
            for method in (['cascade','baseline'] if rep%2==0 else ['baseline','cascade']):
                gc.collect()
                for ix in order:
                    t=time.perf_counter_ns();svc.predict([sample[ix]['java']],method,mode);ms=(time.perf_counter_ns()-t)/1e6;rows.append(dict(mode=mode,repeat=rep,method=method,id=sample[ix]['id'],milliseconds=ms))
                print('CONFIRM',mode,rep,method,flush=True)
    df=pd.DataFrame(rows);df.to_csv(HERE/'results/latency_confirmation.csv.gz',index=False,compression='gzip');out={}
    for mode in ['single','ensemble']:
        a=df[df['mode']==mode].groupby(['id','method']).milliseconds.mean().unstack();b=a.baseline.to_numpy();c=a.cascade.to_numpy();boot=[]
        for _ in range(2000):
            ix=rng.integers(len(a),size=len(a));boot.append(float(c[ix].sum()/b[ix].sum()))
        out[mode]={'baseline_mean_ms':float(b.mean()),'cascade_mean_ms':float(c.mean()),'ratio':float(c.sum()/b.sum()),'speedup':float(b.sum()/c.sum()),'ci95_low':float(np.quantile(boot,.025)),'ci95_high':float(np.quantile(boot,.975))}
    (HERE/'results/latency_confirmation.json').write_text(json.dumps(out,indent=2),encoding='utf8');print(json.dumps(out,indent=2),flush=True)
