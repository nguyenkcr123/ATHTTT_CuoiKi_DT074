"""Apply previously frozen routing to the same heldout predictions; no tuning."""
import sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));HERE=Path(__file__).resolve().parent
import pandas as pd,numpy as np
from experiments.v3_ast.cascade_train import routed
from experiments.v3_ast.evaluate import bootstrap
from src.evaluation import metrics

if __name__=='__main__':
    gate=json.loads((HERE/'results/cascade_frozen.json').read_text());sealed=json.loads((HERE/'results/ensemble_frozen.json').read_text())
    assert not gate['used_heldout_labels'];assert gate['frozen_utc']<sealed['locked_utc'];assert gate['source_sha256']==hashlib.sha256((HERE/'cascade_train.py').read_bytes()).hexdigest()
    pred=pd.read_csv(HERE/'results/heldout_predictions.csv.gz',float_precision='round_trip');rows=[];comparisons={};records=[]
    for seed in ['42','123','2026','ensemble']:
        d=pred[pred.seed.astype(str)==seed];lr=d[d.model=='token_lr'].set_index('id');cnn=d[d.model=='textcnn_paper_adaptation'].set_index('id').loc[lr.index];g=gate['selected'][seed];y=lr.label.to_numpy();p=routed(lr.score.to_numpy(),cnn.score.to_numpy(),g['low'],g['high']);m=metrics(y,p,g['threshold']);fraction=float(np.mean((lr.score.to_numpy()>g['low'])&(lr.score.to_numpy()<g['high'])));m.update(seed=seed,model='DT074-SelectiveCNN',cnn_fraction=fraction,neural_forward_reduction=1-fraction);rows.append(m)
        comparisons[seed]=bootstrap(y,p>=g['threshold'],cnn.score.to_numpy()>=g['threshold'],lr.group.to_numpy())
        for i,uid in enumerate(lr.index):records.append(dict(id=uid,seed=seed,label=int(y[i]),score=float(p[i]),used_cnn=bool(g['low']<lr.score.iloc[i]<g['high'])))
    pd.DataFrame(rows).to_csv(HERE/'results/cascade_metrics.csv',index=False);pd.DataFrame(records).to_csv(HERE/'results/cascade_predictions.csv.gz',index=False,compression='gzip');(HERE/'results/cascade_bootstrap.json').write_text(json.dumps(comparisons,indent=2),encoding='utf8');print(pd.DataFrame(rows)[['seed','f1','precision','recall','false_positive_rate','cnn_fraction']].to_string(index=False),flush=True)
