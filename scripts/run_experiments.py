"""Validation-only tuning, followed by locked within/cross-dataset evaluation."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('MKL_NUM_THREADS','4');os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import argparse,json,time,platform,hashlib,random,re
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import joblib
from sklearn.dummy import DummyClassifier
from src.models import FeatureViews,fit_search,scores,TextCNN,fit_fusion,VIEW
from src.evaluation import metrics,paired_bootstrap
from src.preprocessing import normalize,digest,template_key,LEX

DATASETS=['juliet','owasp','devign'];SEEDS=[42,123,2026]
BASELINES=['dummy_majority','word_lr','char_svm','complement_nb','structural_trees','textcnn']
RESULTS=ROOT/'results';MODELS=ROOT/'models';PROCESSED=ROOT/'data/processed'

def load(name):return [json.loads(l) for l in (PROCESSED/f'{name}.jsonl').read_text(encoding='utf8').splitlines()]
def dump(obj,path):path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=lambda x:x.item() if hasattr(x,'item') else str(x)),encoding='utf8')
def safe_info(d):return {k:v for k,v in d.items() if k not in ['estimator','validation_scores']}

def predict(bundle,codes,which='multiview_v2'):
    v=bundle['features'].transform(codes)
    if which=='multiview_v1':return scores(bundle['models']['multiview_v1']['estimator'],v['v1'])
    weights=bundle['fusion']['weights'];out=np.zeros(len(codes))
    for model,w in weights.items():
        if not w:continue
        if model=='textcnn':p=bundle['cnn'].predict_scores(codes)
        else:p=scores(bundle['models'][model]['estimator'],v[VIEW[model]])
        out+=w*p
    return out

def rename_locals(code):
    names=list(dict.fromkeys(re.findall(r'\b(?:String|int|long|char|float|double|boolean|size_t|unsigned)\s+(?:\*\s*)?(\w+)\b',code)))
    mapping={n:'localvar_'+str(i) for i,n in enumerate(names) if n not in ['ENTRY','FLOW_IDENT']}
    # Preserve quoted values while renaming declarations and references.
    parts=[];last=0
    for m in LEX.finditer(code):
        before=code[last:m.start()];parts.append(re.sub(r'\b\w+\b',lambda x:mapping.get(x.group(),x.group()),before));parts.append(m.group());last=m.end()
    parts.append(re.sub(r'\b\w+\b',lambda x:mapping.get(x.group(),x.group()),code[last:]));return ''.join(parts)

def train_one(name,seed,epochs):
    folder=RESULTS/name/f'seed{seed}';folder.mkdir(parents=True,exist_ok=True)
    modeldir=MODELS/name/f'seed{seed}';modeldir.mkdir(parents=True,exist_ok=True)
    checkpoint=modeldir/'bundle.joblib'
    if (folder/'metrics.csv').exists() and checkpoint.exists():print('RESUME_COMPLETED',name,seed,flush=True);return
    data=load(name);split=json.loads((PROCESSED/f'{name}_seed{seed}_split.json').read_text())
    train=[data[i] for i in split['train']];val=[data[i] for i in split['validation']]
    xtr=[r['code'] for r in train];xv=[r['code'] for r in val];ytr=np.array([r['label'] for r in train]);yv=np.array([r['label'] for r in val])
    print('TRAIN_START',name,seed,'train',len(train),'val',len(val),flush=True)
    total=time.perf_counter();fe=FeatureViews(seed);tr=fe.fit_transform(xtr);v=fe.transform(xv)
    selected={};history=[]
    for model in ['word_lr','char_svm','complement_nb','structural_trees','multiview_v1','fused_lr']:
        start=time.perf_counter();best,hist=fit_search(model,seed,tr,ytr,v,yv);selected[model]=best;history.extend(hist)
        print('SELECTED',name,seed,model,best['setting'],'val_f1',round(best['validation_f1'],4),'sec',round(time.perf_counter()-start,1),flush=True)
        dump(history,folder/'validation_search.json')
    cnn=TextCNN(seed,epochs=epochs);cnn_info=cnn.fit(xtr,ytr,xv,yv);history+=cnn.history
    cnn.save(modeldir/'textcnn.pt')
    vs={m:d['validation_scores'] for m,d in selected.items()};vs['textcnn']=cnn.predict_scores(xv)
    fusion,grid=fit_fusion(yv,vs);dump(grid,folder/'fusion_validation_search.json')
    # Freeze every decision before computing any test metrics. All model selection above
    # receives only train and validation labels. Do not retrain based on test outcomes.
    frozen={'dataset':name,'seed':seed,'selection_time_utc':datetime.now(timezone.utc).isoformat(),'selection_metric':'validation F1, ties PR-AUC','selected':{m:safe_info(d) for m,d in selected.items()},'cnn':cnn_info,'fusion':safe_info(fusion),'feature_fit_split':'train only','test_feedback_used':False}
    dump(frozen,folder/'frozen_selection.json');dump(history,folder/'validation_search.json')
    bundle={'features':fe,'models':{m:{k:v for k,v in d.items() if k!='validation_scores'} for m,d in selected.items()},'cnn':cnn,'fusion':safe_info(fusion),'dataset':name,'seed':seed}
    # Local Net class is deliberately saved separately as a state_dict.
    cnn_for_disk=TextCNN(seed,epochs=epochs);cnn_for_disk.vocab=cnn.vocab;cnn_for_disk.threshold=cnn.threshold;cnn_for_disk.best_epoch=cnn.best_epoch
    saved=dict(bundle,cnn=cnn_for_disk);joblib.dump(saved,checkpoint,compress=3)
    test=[data[i] for i in split['test']];xt=[r['code'] for r in test];yt=np.array([r['label'] for r in test]);t=fe.transform(xt)
    predictions={};thresholds={};times={}
    for model,d in selected.items():
        start=time.perf_counter();predictions[model]=scores(d['estimator'],t[VIEW[model]]);times[model]=time.perf_counter()-start;thresholds[model]=d['threshold']
    start=time.perf_counter();predictions['textcnn']=cnn.predict_scores(xt);times['textcnn']=time.perf_counter()-start;thresholds['textcnn']=cnn.threshold
    majority=float(np.mean(ytr)>=.5);predictions['dummy_majority']=np.full(len(test),majority);thresholds['dummy_majority']=.5;times['dummy_majority']=0.
    predictions['multiview_v2']=sum(w*predictions[m] for m,w in fusion['weights'].items());thresholds['multiview_v2']=fusion['threshold'];times['multiview_v2']=sum(times[m] for m,w in fusion['weights'].items() if w)
    rows=[];predrows=[]
    for model,prob in predictions.items():
        m=metrics(yt,prob,thresholds[model]);m.update(dataset=name,seed=seed,model=model,validation_f1=selected[model]['validation_f1'] if model in selected else cnn_info['validation_f1'] if model=='textcnn' else fusion['validation_f1'] if model=='multiview_v2' else metrics(yv,np.full(len(yv),majority),.5)['f1'],inference_seconds=times[model],inference_timing_scope='prediction only; vectorization excluded',train_search_seconds=selected[model]['search_seconds'] if model in selected else cnn.search_seconds if model=='textcnn' else None)
        rows.append(m)
        for i,r in enumerate(test):predrows.append({'dataset':name,'seed':seed,'model':model,'id':r['id'],'group':r['group'],'cwe':r['cwe'],'label':r['label'],'score':float(prob[i]),'prediction':int(prob[i]>=thresholds[model])})
    pd.DataFrame(rows).to_csv(folder/'metrics.csv',index=False)
    pd.DataFrame(predrows).to_csv(folder/'predictions.csv.gz',index=False,compression='gzip')
    strongest=max(BASELINES,key=lambda m:next(x['validation_f1'] or 0 for x in rows if x['model']==m))
    # Comparison baseline chosen on validation, not by whichever loses most on test.
    sig=paired_bootstrap(yt,predictions['multiview_v2']>=thresholds['multiview_v2'],predictions[strongest]>=thresholds[strongest],[r['group'] for r in test],seed)
    sig.update(baseline=strongest,baseline_selection='highest validation F1 among executed baselines');dump(sig,folder/'paired_comparison.json')
    per=[]
    for cwe in sorted({r['cwe'] for r in test}):
        ix=np.array([i for i,r in enumerate(test) if r['cwe']==cwe])
        for model in ['multiview_v1','multiview_v2',strongest]:per.append(dict(dataset=name,seed=seed,cwe=cwe,model=model,**metrics(yt[ix],predictions[model][ix],thresholds[model])))
    pd.DataFrame(per).to_csv(folder/'per_cwe.csv',index=False)
    # Robustness has no retraining, threshold tuning or label-based transformations.
    robust=[]
    for perturb,changed in [('whitespace',[normalize('  '+c.replace(' ',' \n ')+' ') for c in xt]),('local_identifier_rename',[rename_locals(c) for c in xt])]:
        pr=predict(bundle,changed);row=metrics(yt,pr,thresholds['multiview_v2']);row.update(dataset=name,seed=seed,perturbation=perturb,prediction_agreement=float(np.mean((pr>=thresholds['multiview_v2'])==(predictions['multiview_v2']>=thresholds['multiview_v2']))));robust.append(row)
    pd.DataFrame(robust).to_csv(folder/'robustness.csv',index=False)
    dump({'wall_seconds':time.perf_counter()-total,'samples':len(data)},folder/'timing.json')
    print('TRAIN_COMPLETE',name,seed,'test_f1',{r['model']:round(r['f1'],4) for r in rows},flush=True)

def load_bundle(name,seed):
    import torch
    from src.models import _network
    modeldir=MODELS/name/f'seed{seed}';b=joblib.load(modeldir/'bundle.joblib');cnn=b['cnn']
    ck=torch.load(modeldir/'textcnn.pt',map_location='cpu',weights_only=False);cnn.net=_network(len(ck['vocab'])+2);cnn.net.load_state_dict(ck['state_dict']);cnn.vocab=ck['vocab'];return b

def cross_dataset(seeds):
    allrows=[]
    for seed in seeds:
        for source in DATASETS:
            b=load_bundle(source,seed);src=load(source);spl=json.loads((PROCESSED/f'{source}_seed{seed}_split.json').read_text())
            # Purge any target test duplicate/template that occurs in source fitting or selection.
            fitted=[src[i] for k in ['train','validation'] for i in spl[k]];hashes={r['code_sha256'] for r in fitted};templates={r['template_sha256'] for r in fitted}
            for target in DATASETS:
                if target==source:continue
                out=RESULTS/'cross_dataset'/f'seed{seed}_{source}_to_{target}.json';out.parent.mkdir(parents=True,exist_ok=True)
                if out.exists():allrows.append(json.loads(out.read_text()));continue
                tar=load(target);ix=json.loads((PROCESSED/f'{target}_seed{seed}_split.json').read_text())['test'];test=[tar[i] for i in ix];before=len(test)
                test=[r for r in test if r['code_sha256'] not in hashes and r['template_sha256'] not in templates]
                if not test:raise ValueError('No independent cross-domain test samples')
                codes=[r['code'] for r in test];y=[r['label'] for r in test];start=time.perf_counter();prob=predict(b,codes);m=metrics(y,prob,b['fusion']['threshold'])
                m.update(source=source,target=target,seed=seed,model='multiview_v2',duplicate_templates_purged=before-len(test),target_labels_used_for_tuning=False,inference_seconds=time.perf_counter()-start,domain_shift='language and dataset' if (source=='devign')!=(target=='devign') else 'dataset and sample granularity')
                dump(m,out);allrows.append(m)
                pd.DataFrame({'id':[r['id'] for r in test],'label':y,'score':prob}).to_csv(out.with_suffix('.predictions.csv.gz'),index=False,compression='gzip')
                print('CROSS',source,'to',target,seed,'F1',round(m['f1'],4),flush=True)
    pd.DataFrame(allrows).to_csv(RESULTS/'cross_dataset_metrics.csv',index=False)

def summarize():
    files=list(RESULTS.glob('*/seed*/metrics.csv'));df=pd.concat([pd.read_csv(f) for f in files],ignore_index=True);df.to_csv(RESULTS/'all_metrics.csv',index=False)
    numeric=['f1','precision','recall','accuracy','balanced_accuracy','mcc','pr_auc','roc_auc','false_positive_rate']
    summary=df.groupby(['dataset','model'])[numeric].agg(['mean','std']);summary.columns=['_'.join(c) for c in summary.columns];summary.reset_index().to_csv(RESULTS/'summary.csv',index=False)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--datasets',nargs='+',default=DATASETS);parser.add_argument('--seeds',nargs='+',type=int,default=SEEDS);parser.add_argument('--epochs',type=int,default=5);parser.add_argument('--skip-cross',action='store_true');args=parser.parse_args()
    import sklearn,torch
    torch.set_num_threads(4)
    dump({'python':sys.version,'platform':platform.platform(),'sklearn':sklearn.__version__,'torch':torch.__version__,'cpu_count':os.cpu_count(),'cuda':torch.cuda.is_available(),'seeds':args.seeds,'datasets':args.datasets,'epochs':args.epochs,'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in list((ROOT/'src').glob('*.py'))+list((ROOT/'scripts').glob('*.py'))}},RESULTS/'environment.json')
    for name in args.datasets:
        for seed in args.seeds:train_one(name,seed,args.epochs);summarize()
    if not args.skip_cross:cross_dataset(args.seeds)
    print('EXPERIMENTS_COMPLETE',flush=True)
