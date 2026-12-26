"""Exploratory deployment thresholds, selected only on source validation.

Added after observing high false-positive rates in the primary F1 experiment.
This is a disclosed post-hoc diagnostic, not independent confirmatory evidence.
It does not change the primary selected models, metrics or thresholds.
"""
import os,sys,json
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('MKL_NUM_THREADS','4');os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_curve
from run_experiments import load_bundle,predict,load
from src.evaluation import metrics

def main():
    torch.set_num_threads(3);rows=[];outdir=ROOT/'results/operating_points';outdir.mkdir(exist_ok=True)
    for dataset in ['juliet','owasp','devign']:
        for seed in [42,123,2026]:
            out=outdir/f'{dataset}_seed{seed}.csv'
            if out.exists():rows.extend(pd.read_csv(out).to_dict('records'));continue
            folder=ROOT/f'results/{dataset}/seed{seed}'
            if not (folder/'metrics.csv').exists():continue
            b=load_bundle(dataset,seed);data=load(dataset);split=json.loads((ROOT/f'data/processed/{dataset}_seed{seed}_split.json').read_text());val=[data[i] for i in split['validation']]
            prob=predict(b,[r['code'] for r in val]);yv=np.array([r['label'] for r in val]);fp,tp,thresholds=roc_curve(yv,prob,drop_intermediate=False)
            pred=pd.read_csv(folder/'predictions.csv.gz');pred=pred[pred.model=='multiview_v2'];test_y=pred.label.to_numpy();test_p=pred.score.to_numpy();items=[]
            for cap in [.05,.1,.2]:
                allowed=np.flatnonzero(fp<=cap)
                i=max(allowed,key=lambda k:(tp[k],-fp[k],thresholds[k]));thr=float(thresholds[i])
                if not np.isfinite(thr):thr=1.000000001
                m=metrics(test_y,test_p,thr);vm=metrics(yv,prob,thr)
                m.update(dataset=dataset,seed=seed,model='multiview_v2',target_validation_fpr=cap,observed_validation_fpr=vm['false_positive_rate'],validation_recall=vm['recall'],validation_f1=vm['f1'],threshold_selected_on='source validation only',analysis_status='post-hoc exploratory; primary model unchanged')
                items.append(m)
            pd.DataFrame(items).to_csv(out,index=False);rows.extend(items)
            pd.DataFrame({'id':[r['id'] for r in val],'label':yv,'score':prob}).to_csv(out.with_suffix('.validation_scores.csv.gz'),index=False,compression='gzip')
            print('OPERATING_POINTS',dataset,seed,flush=True)
    pd.DataFrame(rows).to_csv(ROOT/'results/operating_points.csv',index=False);print('OPERATING_POINT_ROWS',len(rows),flush=True)

if __name__=='__main__':main()
