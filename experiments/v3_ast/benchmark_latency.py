"""Paired CPU latency with identical preprocessing, CNNs and input order."""
import os,sys,json,time,hashlib,gc
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));HERE=Path(__file__).resolve().parent
import torch,numpy as np,pandas as pd
from experiments.v3_ast.serving import Serving

if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if not (HERE/'results/cascade_metrics.csv').exists():raise RuntimeError('Score the already frozen model first.')
    data=[json.loads(l) for l in (HERE/'data/test.jsonl').read_text(encoding='utf8').splitlines()];sample=sorted(data,key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())[:512];service=Serving();records=[];summary=[];rng=np.random.default_rng(777)
    for mode in ['single','ensemble']:
        for r in sample[:16]:service.predict([r['java']],'baseline',mode);service.predict([r['java']],'cascade',mode)
        for batch in [1,64]:
            for repeat in range(5):
                order=rng.permutation(len(sample));methods=['baseline','cascade'] if repeat%2==0 else ['cascade','baseline']
                for method in methods:
                    gc.collect();start=time.perf_counter();elapsed=[];hard_count=0
                    for i in range(0,len(order),batch):
                        ix=order[i:i+batch];raw=[sample[j]['java'] for j in ix];t=time.perf_counter_ns();p,hard=service.predict(raw,method,mode);duration=(time.perf_counter_ns()-t)/1e6;elapsed.append(duration/len(ix));hard_count+=int(sum(hard))
                        records.append(dict(mode=mode,batch_size=batch,repeat=repeat,method=method,ids=';'.join(sample[j]['id'] for j in ix),n=len(ix),milliseconds=duration,per_case_ms=duration/len(ix)))
                    seconds=time.perf_counter()-start;summary.append(dict(mode=mode,batch_size=batch,repeat=repeat,method=method,total_seconds=seconds,mean_case_ms=seconds/len(sample)*1000,median_case_ms=float(np.median(elapsed)),p95_case_ms=float(np.quantile(elapsed,.95)),cnn_fraction=hard_count/len(sample)))
                    print('LATENCY',mode,batch,repeat,method,round(seconds,3),flush=True)
    detail=pd.DataFrame(records);detail.to_csv(HERE/'results/latency_samples.csv.gz',index=False,compression='gzip');s=pd.DataFrame(summary);s.to_csv(HERE/'results/latency_runs.csv',index=False)
    estimates={}
    for mode in ['single','ensemble']:
        sub=detail[(detail['mode']==mode)&(detail.batch_size==1)];a=sub.groupby(['ids','method']).per_case_ms.mean().unstack();base=a.baseline.to_numpy();ours=a.cascade.to_numpy();ratios=[]
        for _ in range(2000):
            ix=rng.integers(len(a),size=len(a));ratios.append(float(ours[ix].sum()/base[ix].sum()))
        estimates[mode]={'ratio_cascade_over_baseline':float(ours.sum()/base.sum()),'ci95_low':float(np.quantile(ratios,.025)),'ci95_high':float(np.quantile(ratios,.975)),'speedup':float(base.sum()/ours.sum()),'bootstrap_unit':'case, after averaging five repeats; hardware variability is not fully captured'}
    result={'torch_threads':1,'sample_count':512,'selection':'smallest SHA256(ID), independent of labels/confidence','repeats':5,'includes':'source normalization, TF-IDF for cascade, CNN only when routed; model load excluded for both','estimates':estimates}
    (HERE/'results/latency_summary.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result,indent=2),flush=True)
