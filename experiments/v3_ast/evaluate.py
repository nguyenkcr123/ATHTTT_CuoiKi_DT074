"""One locked evaluation after all train/validation choices have been saved."""
import os,sys,json,time,hashlib
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('MKL_NUM_THREADS','4')
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));HERE=Path(__file__).resolve().parent
import numpy as np,pandas as pd,joblib,torch
from scipy import sparse
from src.models import scores,TextCNN,_network
from src.evaluation import metrics
from experiments.v3_ast.train import choose
from experiments.v3_ast.semflow import features
from datetime import datetime,timezone

SEEDS=[42,123,2026]
def bootstrap(y,ours,other,groups,seed=777,repetitions=2000):
    y=np.asarray(y);ours=np.asarray(ours);other=np.asarray(other);ugs,inv=np.unique(groups,return_inverse=True);g=len(ugs)
    def confusion_by_group(p):return np.array([np.bincount(inv,weights=((y==yy)&(p==pp)),minlength=g) for yy,pp in [(0,0),(0,1),(1,0),(1,1)]]).T
    a=confusion_by_group(ours);b=confusion_by_group(other);rng=np.random.default_rng(seed);d=[]
    def measure(c):
        tn,fp,fn,tp=c;return np.array([2*tp/max(1,2*tp+fp+fn),fp/max(1,fp+tn),tp/max(1,tp+fn)])
    for _ in range(repetitions):
        ix=rng.integers(g,size=g);aa=measure(a[ix].sum(axis=0));bb=measure(b[ix].sum(axis=0));d.append([aa[0]-bb[0],bb[1]-aa[1],aa[2]-bb[2]])
    d=np.array(d);point=measure(a.sum(axis=0))-measure(b.sum(axis=0));point[1]=-point[1]
    return {name:{'difference':float(point[i]),'ci95_low':float(np.quantile(d[:,i],.025)),'ci95_high':float(np.quantile(d[:,i],.975))} for i,name in enumerate(['f1_gain','fpr_reduction','recall_difference'])}

if __name__=='__main__':
    torch.set_num_threads(4)
    if (HERE/'results/heldout_metrics.csv').exists():raise RuntimeError('Heldout test has already been scored; reuse saved predictions for verification, not retuning.')
    frozen={seed:json.loads((HERE/f'results/seed{seed}/frozen.json').read_text()) for seed in SEEDS}
    current_data=hashlib.sha256((HERE/'data/samples.jsonl').read_bytes()).hexdigest()
    for f in frozen.values():
        assert f['used_test_labels'] is False and f['data_sha256']==current_data
        for name,h in f['source_sha256'].items():assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==h,('source changed after freeze',name)
    names=list(frozen[42]['selected'])+['ast_text_ablation'];val={seed:dict(np.load(HERE/f'results/seed{seed}/validation_scores.npz')) for seed in SEEDS}
    for seed in SEEDS:
        abl=json.loads((HERE/f'results/seed{seed}/ablation_frozen.json').read_text());assert abl['used_test_labels'] is False
        assert abl['source_sha256']==hashlib.sha256((HERE/'ablation_train.py').read_bytes()).hexdigest()
        frozen[seed]['selected']['ast_text_ablation']=abl['selected'];val[seed]['ast_text_ablation']=np.load(HERE/f'results/seed{seed}/ablation_validation_scores.npz')['scores']
    yv=val[42]['y'];ensemble={n:choose(yv,np.mean([val[s][n] for s in SEEDS],axis=0)) for n in names}
    locked={'locked_utc':datetime.now(timezone.utc).isoformat(),'selection_data':'validation only','ensemble_rule':'arithmetic mean of the three declared training seeds for each model','selected':ensemble,'primary_comparison':'v3_semflow vs textcnn_paper_adaptation','secondary_comparisons':'V2, token LR, character SVM and AST ablation; report all, no test-based model selection'}
    (HERE/'results/ensemble_frozen.json').write_text(json.dumps(locked,indent=2),encoding='utf8')
    # Test is opened only after the individual and ensemble selections above are locked.
    test=[json.loads(l) for l in (HERE/'data/test.jsonl').read_text(encoding='utf8').splitlines()];y=np.array([r['label'] for r in test]);codes=[r['code'] for r in test];groups=np.array([r['group'] for r in test]);rep=joblib.load(HERE/'models/representations.joblib')
    start=time.perf_counter();flow=[features(r['java']) for r in test];mat=rep.transform(test,flow);feature_seconds=time.perf_counter()-start;preds={};rows=[];records=[]
    for seed in SEEDS:
        modeldir=HERE/f'models/seed{seed}';models=joblib.load(modeldir/'classifiers.joblib');ps={}
        for name,model in models.items():
            view=frozen[seed]['selected'][name]['view'];ps[name]=scores(model,mat[view])
        ablation=joblib.load(modeldir/'ast_text_ablation.joblib');ps['ast_text_ablation']=scores(ablation,sparse.hstack([mat['word'],mat['char'],mat['ast']],format='csr'))
        ck=torch.load(modeldir/'textcnn.pt',map_location='cpu',weights_only=False);cnn=TextCNN(seed,length=ck['length']);cnn.vocab=ck['vocab'];cnn.net=_network(len(cnn.vocab)+2);cnn.net.load_state_dict(ck['state_dict']);ps['textcnn_paper_adaptation']=cnn.predict_scores(codes)
        w=frozen[seed]['selected']['v3_semflow']['linear_weight'];ps['v3_semflow']=w*ps['v3_linear']+(1-w)*ps['v3_semantic_tree'];preds[seed]=ps
        for name,p in ps.items():
            for operating in ['threshold','recall90_threshold']:
                th=frozen[seed]['selected'][name][operating];m=metrics(y,p,th);m.update(model=name,seed=str(seed),operating=operating);rows.append(m)
            for i,r in enumerate(test):records.append({'id':r['id'],'group':r['group'],'cwe':r['cwe'],'label':r['label'],'seed':str(seed),'model':name,'score':float(p[i])})
        print('SCORED',seed,flush=True)
    averaged={n:np.mean([preds[s][n] for s in SEEDS],axis=0) for n in names}
    for name,p in averaged.items():
        for operating in ['threshold','recall90_threshold']:
            m=metrics(y,p,ensemble[name][operating]);m.update(model=name,seed='ensemble',operating=operating);rows.append(m)
        for i,r in enumerate(test):records.append({'id':r['id'],'group':r['group'],'cwe':r['cwe'],'label':r['label'],'seed':'ensemble','model':name,'score':float(p[i])})
    pd.DataFrame(rows).to_csv(HERE/'results/heldout_metrics.csv',index=False);pd.DataFrame(records).to_csv(HERE/'results/heldout_predictions.csv.gz',index=False,compression='gzip')
    comparisons={}
    for operating in ['threshold','recall90_threshold']:
        ours=averaged['v3_semflow']>=ensemble['v3_semflow'][operating]
        for name in ['textcnn_paper_adaptation','v2_retrained','character_svm','token_lr','ast_ablation','ast_text_ablation']:
            comparisons[operating+':'+name]=bootstrap(y,ours,averaged[name]>=ensemble[name][operating],groups)
    comparisons['linear_semantic_ablation']=bootstrap(y,averaged['v3_linear']>=ensemble['v3_linear']['threshold'],averaged['ast_text_ablation']>=ensemble['ast_text_ablation']['threshold'],groups)
    (HERE/'results/paired_bootstrap.json').write_text(json.dumps(comparisons,indent=2),encoding='utf8')
    per=[]
    for cwe in sorted({r['cwe'] for r in test}):
        ix=np.array([r['cwe']==cwe for r in test])
        for name,p in averaged.items():per.append(dict(cwe=cwe,model=name,**metrics(y[ix],p[ix],ensemble[name]['threshold'])))
    pd.DataFrame(per).to_csv(HERE/'results/per_cwe.csv',index=False)
    (HERE/'results/test_seal_opened.json').write_text(json.dumps({'opened_after_frozen_utc':locked['locked_utc'],'test_samples':len(test),'groups':len(set(groups)),'source_feature_seconds':feature_seconds,'note':'No further model or threshold changes are permitted from these heldout results.'},indent=2),encoding='utf8')
    print(pd.DataFrame(rows).query("seed=='ensemble' and operating=='threshold'")[["model","f1","precision","recall","false_positive_rate"]].to_string(index=False),flush=True)
