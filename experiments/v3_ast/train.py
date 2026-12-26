"""Fit only train/validation partitions. This file never opens test.jsonl."""
import os,sys,json,time,hashlib,argparse
os.environ.setdefault('OMP_NUM_THREADS','3');os.environ.setdefault('MKL_NUM_THREADS','3');os.environ.setdefault('OPENBLAS_NUM_THREADS','3')
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));HERE=Path(__file__).resolve().parent
import numpy as np,joblib,torch
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.metrics import roc_curve
from src.models import scores,select_threshold,TextCNN
from datetime import datetime,timezone

def choose(y,p):
    threshold,f1=select_threshold(y,p);fp,tp,th=roc_curve(y,p,drop_intermediate=False);allowed=np.flatnonzero(tp>=.9);idx=min(allowed,key=lambda i:(fp[i],-tp[i],-th[i]));recall_threshold=float(th[idx]);return dict(threshold=threshold,validation_f1=f1,validation_pr_auc=float(average_precision_score(y,p)),recall90_threshold=recall_threshold,recall90_validation_fpr=float(fp[idx]))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);args=ap.parse_args();seed=args.seed;torch.set_num_threads(3)
    folder=HERE/f'results/seed{seed}';folder.mkdir(exist_ok=True);modeldir=HERE/f'models/seed{seed}';modeldir.mkdir(exist_ok=True)
    if (folder/'frozen.json').exists():raise RuntimeError('This seed is already frozen; do not overwrite selected models.')
    data={k:[json.loads(l) for l in (HERE/f'data/{k}.jsonl').read_text(encoding='utf8').splitlines()] for k in ['train','validation']};x={k:[r['code'] for r in rows] for k,rows in data.items()};y={k:np.array([r['label'] for r in rows]) for k,rows in data.items()};mat=joblib.load(HERE/'data/development_features.joblib');history=[];selected={};models={};vpred={};start=time.perf_counter()
    plans=[('token_lr','word','lr'),('character_svm','char','svm'),('v2_retrained','fused','lr'),('v3_linear','semflow_linear','lr'),('ast_ablation','ast_latent','hgb'),('v3_semantic_tree','semantic_ast','hgb')]
    for name,view,kind in plans:
        best=None
        for param in ([.25,1.,4.] if kind in ('lr','svm') else [15,31,63]):
            if kind=='lr':model=LogisticRegression(C=param,solver='liblinear',max_iter=500,class_weight='balanced',random_state=seed)
            elif kind=='svm':model=LinearSVC(C=param,dual='auto',max_iter=6000,class_weight='balanced',random_state=seed)
            else:model=HistGradientBoostingClassifier(max_iter=250,max_leaf_nodes=param,learning_rate=.07,l2_regularization=1.,class_weight='balanced',early_stopping=False,random_state=seed)
            t=time.perf_counter();model.fit(mat['train'][view],y['train']);p=scores(model,mat['validation'][view]);s=choose(y['validation'],p);r=dict(model=name,view=view,parameter=param,**s,fit_seconds=time.perf_counter()-t);history.append(r)
            if best is None or (r['validation_f1'],r['validation_pr_auc'])>(best['record']['validation_f1'],best['record']['validation_pr_auc']):best={'record':r,'model':model,'scores':p}
        selected[name]=best['record'];models[name]=best['model'];vpred[name]=best['scores'];print('SELECTED',seed,name,round(best['record']['validation_f1'],5),flush=True)
        (folder/'validation_search.json').write_text(json.dumps(history,indent=2),encoding='utf8')
    cnn=TextCNN(seed,epochs=8,length=512);info=cnn.fit(x['train'],y['train'],x['validation'],y['validation']);cnn.save(modeldir/'textcnn.pt');p=cnn.predict_scores(x['validation']);selected['textcnn_paper_adaptation']=dict(model='textcnn_paper_adaptation',view='code',best_epoch=cnn.best_epoch,**choose(y['validation'],p));vpred['textcnn_paper_adaptation']=p;history+=cnn.history
    # Nonnegative fusion of two V3 branches. At least one semantic branch is always used.
    fusion_history=[];best=None
    for weight in [0.,.25,.5,.75,1.]:
        p=weight*vpred['v3_linear']+(1-weight)*vpred['v3_semantic_tree'];s=choose(y['validation'],p);r=dict(model='v3_semflow',linear_weight=weight,**s);fusion_history.append(r)
        if best is None or (r['validation_f1'],r['validation_pr_auc'])>(best['record']['validation_f1'],best['record']['validation_pr_auc']):best={'record':r,'scores':p}
    selected['v3_semflow']=best['record'];vpred['v3_semflow']=best['scores']
    joblib.dump(models,modeldir/'classifiers.joblib',compress=3)
    np.savez_compressed(folder/'validation_scores.npz',**vpred,y=y['validation'])
    frozen={'seed':seed,'frozen_utc':datetime.now(timezone.utc).isoformat(),'selected':selected,'training_wall_seconds':time.perf_counter()-start,'used_test_labels':False,'data_sha256':hashlib.sha256((HERE/'data/samples.jsonl').read_bytes()).hexdigest(),'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')},'base_source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'src/models.py',ROOT/'src/preprocessing.py']},'protocol_sha256':hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest()}
    (folder/'validation_search.json').write_text(json.dumps(history,indent=2),encoding='utf8');(folder/'fusion_search.json').write_text(json.dumps(fusion_history,indent=2),encoding='utf8');(folder/'frozen.json').write_text(json.dumps(frozen,indent=2),encoding='utf8');print('FROZEN',seed,selected['v3_semflow'],flush=True)
