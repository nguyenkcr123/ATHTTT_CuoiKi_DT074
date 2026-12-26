"""Check restored V2 and CNN scores against in-memory training-run predictions."""
import os,sys,json
os.environ.setdefault('OMP_NUM_THREADS','3');os.environ.setdefault('MKL_NUM_THREADS','3')
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np,pandas as pd,torch
from run_experiments import load,load_bundle,predict

if __name__=='__main__':
    torch.set_num_threads(3);checks=[]
    for dataset in ['juliet','owasp','devign']:
        data=load(dataset)
        for seed in [42,123,2026]:
            split=json.loads((ROOT/f'data/processed/{dataset}_seed{seed}_split.json').read_text());ix=split['test'];chosen=[ix[0],ix[len(ix)//2],ix[-1]];samples=[data[i] for i in chosen]
            bundle=load_bundle(dataset,seed);pr=predict(bundle,[r['code'] for r in samples]);pc=bundle['cnn'].predict_scores([r['code'] for r in samples])
            original=pd.read_csv(ROOT/f'results/{dataset}/seed{seed}/predictions.csv.gz',float_precision='round_trip')
            expected=original[original.model=='multiview_v2'].set_index('id').loc[[r['id'] for r in samples]].score.to_numpy();cnn_expected=original[original.model=='textcnn'].set_index('id').loc[[r['id'] for r in samples]].score.to_numpy()
            error=float(np.max(np.abs(pr-expected)));cnn_error=float(np.max(np.abs(pc-cnn_expected)))
            assert error<1e-5 and cnn_error<1e-5,(dataset,seed,error,cnn_error)
            checks.append({'dataset':dataset,'seed':seed,'samples':3,'v2_max_absolute_score_difference':error,'cnn_max_absolute_score_difference':cnn_error})
    result={'status':'passed','tolerance':1e-5,'scope':'Three deterministic test samples per checkpoint; does not re-run full inference.','checks':checks}
    (ROOT/'results/checkpoint_verification.json').write_text(json.dumps(result,indent=2),encoding='utf8');print('CHECKPOINTS_VERIFIED',len(checks))
