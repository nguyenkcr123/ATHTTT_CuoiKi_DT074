"""Freeze validation-selected LR-to-CNN routing before any new heldout score."""
import sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));HERE=Path(__file__).resolve().parent
import numpy as np
from src.models import select_threshold
from src.evaluation import metrics
from datetime import datetime,timezone

def routed(lr,cnn,low,high):return np.where(lr<=low,0.,np.where(lr>=high,1.,cnn))

def search(y,lr,cnn):
    threshold,_=select_threshold(y,cnn);base=metrics(y,cnn,threshold);history=[]
    lows=[-1.,0.,.001,.002,.005,.01,.02,.03,.05,.075,.1,.15,.2,.25,.3,.4]
    highs=[.6,.7,.75,.8,.85,.9,.925,.95,.97,.98,.99,.995,.998,.999,1.,2.]
    for low in lows:
        for high in highs:
            p=routed(lr,cnn,low,high);m=metrics(y,p,threshold);fraction=float(np.mean((lr>low)&(lr<high)))
            valid=m['f1']>=base['f1']-.001 and m['recall']>=base['recall']-.001
            history.append(dict(low=low,high=high,cnn_fraction=fraction,threshold=threshold,validation_f1=m['f1'],validation_recall=m['recall'],validation_fpr=m['false_positive_rate'],eligible=bool(valid)))
    best=min([r for r in history if r['eligible']],key=lambda r:(r['cnn_fraction'],-r['validation_f1'],r['validation_fpr']))
    return best,history,base

if __name__=='__main__':
    if (HERE/'results/heldout_metrics.csv').exists():raise RuntimeError('The new test is already open; no post-test routing selection allowed.')
    if (HERE/'results/cascade_frozen.json').exists():raise RuntimeError('Routing already frozen')
    val={s:dict(np.load(HERE/f'results/seed{s}/validation_scores.npz')) for s in [42,123,2026]};y=val[42]['y'];selected={};hist={}
    for seed,d in val.items():
        best,history,base=search(y,d['token_lr'],d['textcnn_paper_adaptation']);selected[str(seed)]=dict(best,baseline_validation=base);hist[str(seed)]=history
    lr=np.mean([v['token_lr'] for v in val.values()],axis=0);cnn=np.mean([v['textcnn_paper_adaptation'] for v in val.values()],axis=0);best,history,base=search(y,lr,cnn);selected['ensemble']=dict(best,baseline_validation=base);hist['ensemble']=history
    out={'frozen_utc':datetime.now(timezone.utc).isoformat(),'selection_split':'validation only','used_heldout_labels':False,'selected':selected,'test_f1_noninferiority_margin':.005,'validation_f1_tolerance':.001,'validation_recall_tolerance':.001,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'protocol_sha256':hashlib.sha256((HERE/'CASCADE_PROTOCOL.md').read_bytes()).hexdigest()}
    (HERE/'results/cascade_frozen.json').write_text(json.dumps(out,indent=2),encoding='utf8');(HERE/'results/cascade_validation_search.json').write_text(json.dumps(hist,indent=2),encoding='utf8');print('CASCADE_FROZEN',json.dumps(selected['ensemble']),flush=True)
