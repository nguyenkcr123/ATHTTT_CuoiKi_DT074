"""Recompute metrics and verify source freezes plus the optimized serving path."""
import os,sys,json,hashlib
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));HERE=Path(__file__).resolve().parent
import pandas as pd,numpy as np,torch
from src.evaluation import metrics
from experiments.v3_ast.serving import Serving

if __name__=='__main__':
    torch.set_num_threads(1);pred=pd.read_csv(HERE/'results/heldout_predictions.csv.gz',float_precision='round_trip');m=pd.read_csv(HERE/'results/heldout_metrics.csv',float_precision='round_trip');frozen={str(s):json.loads((HERE/f'results/seed{s}/frozen.json').read_text())['selected'] for s in [42,123,2026]}
    for s in [42,123,2026]:frozen[str(s)]['ast_text_ablation']=json.loads((HERE/f'results/seed{s}/ablation_frozen.json').read_text())['selected']
    frozen['ensemble']=json.loads((HERE/'results/ensemble_frozen.json').read_text())['selected'];assert len(m)==72
    for _,r in m.iterrows():
        p=pred[(pred.seed.astype(str)==str(r.seed))&(pred.model==r.model)];th=frozen[str(r.seed)][r.model][r.operating];assert abs(r.threshold-th)<1e-12;actual=metrics(p.label,p.score,th)
        for k in ['n','tp','fp','tn','fn','f1','precision','recall','false_positive_rate']:assert abs(actual[k]-r[k])<1e-9
    gate=json.loads((HERE/'results/cascade_frozen.json').read_text());assert gate['source_sha256']==hashlib.sha256((HERE/'cascade_train.py').read_bytes()).hexdigest();assert gate['protocol_sha256']==hashlib.sha256((HERE/'CASCADE_PROTOCOL.md').read_bytes()).hexdigest();assert gate['frozen_utc']<json.loads((HERE/'results/ensemble_frozen.json').read_text())['locked_utc']
    for seed in [42,123,2026]:
        f=json.loads((HERE/f'results/seed{seed}/frozen.json').read_text())
        for name,h in f['source_sha256'].items():assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==h
        for name,h in f['base_source_sha256'].items():assert hashlib.sha256((ROOT/name.replace('\\','/')).read_bytes()).hexdigest()==h
    sets={p:[json.loads(l) for l in (HERE/f'data/{p}.jsonl').read_text(encoding='utf8').splitlines()] for p in ['train','validation','test']}
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        for key in ['id','group','code_sha256']:assert not {r[key] for r in sets[a]}&{r[key] for r in sets[b]}
    serving=Serving();sample=sorted(sets['test'],key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())[:64];cp=pd.read_csv(HERE/'results/cascade_predictions.csv.gz',float_precision='round_trip');serving_checks=[]
    for mode,seed in [('single','42'),('ensemble','ensemble')]:
        baseline,_=serving.predict([r['java'] for r in sample],'baseline',mode);cascade,hard=serving.predict([r['java'] for r in sample],'cascade',mode);ids=[r['id'] for r in sample]
        ref=pred[(pred.seed.astype(str)==seed)&(pred.model=='textcnn_paper_adaptation')].set_index('id').loc[ids];cref=cp[cp.seed.astype(str)==seed].set_index('id').loc[ids]
        assert np.max(np.abs(baseline-ref.score.to_numpy()))<1e-5;assert np.max(np.abs(cascade-cref.score.to_numpy()))<1e-5;assert hard.any() and (~hard).any();serving_checks.append({'mode':mode,'samples':64,'max_score_error':float(np.max(np.abs(cascade-cref.score.to_numpy())))})
    result={'status':'passed','heldout_metric_rows_recomputed':len(m),'train_validation_test_disjoint':True,'source_and_protocol_freezes':'passed','test_samples':len(sets['test']),'serving_checks':serving_checks,'claim_boundary':'Numerical/package checks, not a proof of sound Java analysis, production generalization or a faithful reproduction of the original papers.'}
    (HERE/'results/verification.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result,indent=2))
