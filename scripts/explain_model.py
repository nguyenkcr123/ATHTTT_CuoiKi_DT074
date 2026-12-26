"""Describe learned coefficients; these are not causal feature attributions."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import joblib,numpy as np,pandas as pd
from src.preprocessing import FEATURE_NAMES

if __name__=='__main__':
    rows=[]
    for dataset in ['juliet','owasp','devign']:
        b=joblib.load(ROOT/f'models/{dataset}/seed42/bundle.joblib');fe=b['features']
        names=['token:'+x for x in fe.word.get_feature_names_out()]+['char:'+x for x in fe.char.get_feature_names_out()]+['security:'+x for x in FEATURE_NAMES]+['rbf:'+str(i) for i in range(192)]
        c=b['models']['fused_lr']['estimator'].coef_[0];assert len(names)==len(c);order=np.argsort(c)
        print(dataset,[(names[i],round(float(c[i]),3)) for i in order[-8:][::-1]],flush=True)
        rows.extend({'dataset':dataset,'feature':names[i],'coefficient':float(c[i]),'direction':'vulnerable' if c[i]>0 else 'benign','scope':'feature-fusion LR only; coefficients depend on scaling, not causal explanations of full V2'} for i in list(order[:20])+list(order[-20:]))
    pd.DataFrame(rows).to_csv(ROOT/'results/feature_weights_seed42.csv',index=False)
