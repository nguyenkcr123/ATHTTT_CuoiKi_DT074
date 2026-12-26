"""Threshold metrics, paired uncertainty and robustness checks."""
import numpy as np
from sklearn.metrics import accuracy_score,balanced_accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,average_precision_score,matthews_corrcoef,confusion_matrix
from scipy.stats import binomtest

def metrics(y,p,threshold):
    y=np.asarray(y);pred=np.asarray(p)>=threshold;tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'n':int(len(y)),'positives':int(sum(y)),'tp':int(tp),'fp':int(fp),'tn':int(tn),'fn':int(fn),'accuracy':float(accuracy_score(y,pred)),'balanced_accuracy':float(balanced_accuracy_score(y,pred)), 'precision':float(precision_score(y,pred,zero_division=0)),'recall':float(recall_score(y,pred,zero_division=0)), 'f1':float(f1_score(y,pred,zero_division=0)),'mcc':float(matthews_corrcoef(y,pred)),'roc_auc':float(roc_auc_score(y,p)) if len(set(y))==2 else None,'pr_auc':float(average_precision_score(y,p)) if sum(y)>0 else None,'false_positive_rate':float(fp/max(1,fp+tn)),'threshold':float(threshold)}

def paired_bootstrap(y,ours,other,groups,seed=42,n_boot=400):
    y=np.asarray(y);ours=np.asarray(ours);other=np.asarray(other);groups=np.asarray(groups);unique=np.unique(groups);rng=np.random.default_rng(seed)
    lookup={g:np.flatnonzero(groups==g) for g in unique};diff=[]
    for _ in range(n_boot):
        ix=np.concatenate([lookup[g] for g in rng.choice(unique,len(unique),replace=True)])
        diff.append(f1_score(y[ix],ours[ix],zero_division=0)-f1_score(y[ix],other[ix],zero_division=0))
    a=int(sum((ours==y)&(other!=y)));b=int(sum((ours!=y)&(other==y)))
    return {'f1_difference':float(f1_score(y,ours,zero_division=0)-f1_score(y,other,zero_division=0)),'group_bootstrap_ci95_low':float(np.quantile(diff,.025)),'group_bootstrap_ci95_high':float(np.quantile(diff,.975)),'bootstrap_replicates':n_boot,'mcnemar_exact_p':float(binomtest(a,a+b,.5).pvalue) if a+b else 1.,'mcnemar_caveat':'Sample-level McNemar assumes independent examples; grouped bootstrap is the primary uncertainty estimate.'}
