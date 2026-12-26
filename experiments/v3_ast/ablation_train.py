"""Matched LR ablation: same token/character/AST inputs, no semantic-flow features."""
import os,sys,json,time,hashlib
os.environ.setdefault('OMP_NUM_THREADS','3');os.environ.setdefault('MKL_NUM_THREADS','3')
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));HERE=Path(__file__).resolve().parent
import joblib,numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from src.models import scores
from experiments.v3_ast.train import choose
from datetime import datetime,timezone

if __name__=='__main__':
    mat=joblib.load(HERE/'data/development_features.joblib');x={k:sparse.hstack([mat[k]['word'],mat[k]['char'],mat[k]['ast']],format='csr') for k in ['train','validation']};y={k:np.array([json.loads(l)['label'] for l in (HERE/f'data/{k}.jsonl').read_text(encoding='utf8').splitlines()]) for k in x}
    for seed in [42,123,2026]:
        folder=HERE/f'results/seed{seed}';out=folder/'ablation_frozen.json'
        if out.exists():raise RuntimeError('Ablation is already frozen')
        best=None;history=[]
        for c in [.25,1.,4.]:
            m=LogisticRegression(C=c,solver='liblinear',max_iter=500,class_weight='balanced',random_state=seed);t=time.perf_counter();m.fit(x['train'],y['train']);p=scores(m,x['validation']);s=dict(model='ast_text_ablation',C=c,**choose(y['validation'],p),fit_seconds=time.perf_counter()-t);history.append(s)
            if best is None or (s['validation_f1'],s['validation_pr_auc'])>(best['selection']['validation_f1'],best['selection']['validation_pr_auc']):best={'selection':s,'model':m,'scores':p}
        joblib.dump(best['model'],HERE/f'models/seed{seed}/ast_text_ablation.joblib',compress=3);np.savez_compressed(folder/'ablation_validation_scores.npz',scores=best['scores'],y=y['validation'])
        out.write_text(json.dumps({'frozen_utc':datetime.now(timezone.utc).isoformat(),'selected':best['selection'],'history':history,'used_test_labels':False,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2),encoding='utf8');print('ABLATION_FROZEN',seed,best['selection']['validation_f1'],flush=True)
