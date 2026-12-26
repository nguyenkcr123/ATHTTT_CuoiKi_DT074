"""Check completeness and recompute reported metrics from saved predictions."""
import sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import pandas as pd
from src.evaluation import metrics

def main():
    res=ROOT/'results';checks=[];count=0
    names={'dummy_majority','word_lr','char_svm','complement_nb','structural_trees','textcnn','multiview_v1','fused_lr','multiview_v2'}
    for dataset in ['juliet','owasp','devign']:
        for seed in [42,123,2026]:
            folder=res/dataset/f'seed{seed}';df=pd.read_csv(folder/'metrics.csv',float_precision='round_trip');pred=pd.read_csv(folder/'predictions.csv.gz',float_precision='round_trip');frozen=json.loads((folder/'frozen_selection.json').read_text())
            assert set(df.model)==names,(dataset,seed,'missing model')
            assert (ROOT/f'models/{dataset}/seed{seed}/bundle.joblib').exists()
            assert (ROOT/f'models/{dataset}/seed{seed}/textcnn.pt').exists()
            assert frozen['test_feedback_used'] is False
            assert (folder/'frozen_selection.json').stat().st_mtime <= (folder/'metrics.csv').stat().st_mtime
            ids=None
            for _,r in df.iterrows():
                p=pred[pred.model==r.model];recomputed=metrics(p.label,p.score,r.threshold)
                if ids is None:ids=set(p.id)
                else:assert set(p.id)==ids,(dataset,seed,'different test IDs')
                assert len(p)==len(set(p.id)),(dataset,seed,'duplicate IDs')
                for metric in ['tp','fp','tn','fn','f1','accuracy','precision','recall','pr_auc']:
                    assert abs(recomputed[metric]-r[metric])<1e-9,(dataset,seed,r.model,metric)
                assert (p.prediction==(p.score>=r.threshold).astype(int)).all()
                if r.model=='multiview_v2':assert abs(r.threshold-frozen['fusion']['threshold'])<1e-10
                count+=1
            checks.append({'dataset':dataset,'seed':seed,'models':len(df),'test_samples':len(ids),'metric_recomputation':'passed'})
    cross=pd.read_csv(res/'cross_dataset_metrics.csv',float_precision='round_trip');assert len(cross)==18
    for _,r in cross.iterrows():
        p=pd.read_csv(res/'cross_dataset'/f'seed{r.seed}_{r.source}_to_{r.target}.predictions.csv.gz',float_precision='round_trip')
        m=metrics(p.label,p.score,r.threshold)
        for k in ['n','tp','fp','tn','fn','f1','pr_auc']:assert abs(m[k]-r[k])<1e-9
        frozen=json.loads((res/r.source/f'seed{r.seed}/frozen_selection.json').read_text());assert abs(r.threshold-frozen['fusion']['threshold'])<1e-10
    env=json.loads((res/'environment.json').read_text());code_checks={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h for n,h in env['source_sha256'].items()};assert all(code_checks.values())
    sanity=pd.read_csv(res/'sanity_baselines.csv');assert len(sanity)==9
    for _,r in sanity.iterrows():
        p=pd.read_csv(res/r.dataset/f'seed{r.seed}/predictions.csv.gz');p=p[p.model=='multiview_v2'];m=metrics(p.label,[1.]*len(p),.5)
        for k in ['n','tp','fp','tn','fn','f1','pr_auc']:assert abs(m[k]-r[k])<1e-9
    assert len(pd.read_csv(res/'all_metrics_with_sanity.csv'))==90
    robust=json.loads((res/'robustness_validation.json').read_text());assert robust['status']=='passed';assert len(robust['checks'])==9
    ops=pd.read_csv(res/'operating_points.csv',float_precision='round_trip');assert len(ops)==27
    for _,r in ops.iterrows():
        p=pd.read_csv(res/r.dataset/f'seed{r.seed}/predictions.csv.gz',float_precision='round_trip');p=p[p.model=='multiview_v2'];m=metrics(p.label,p.score,r.threshold)
        for k in ['tp','fp','tn','fn','f1','recall','precision','false_positive_rate']:assert abs(m[k]-r[k])<1e-9
        v=pd.read_csv(res/'operating_points'/f'{r.dataset}_seed{r.seed}.validation_scores.csv.gz',float_precision='round_trip');vm=metrics(v.label,v.score,r.threshold)
        assert vm['false_positive_rate']<=r.target_validation_fpr+1e-12
        assert abs(vm['false_positive_rate']-r.observed_validation_fpr)<1e-9
    report={'status':'passed','within_dataset_metric_rows':count,'constant_positive_sanity_rows':len(sanity),'total_with_sanity':count+len(sanity),'cross_dataset_runs':len(cross),'operating_point_rows':len(ops),'checks':checks,'training_source_hashes_unchanged':code_checks,'scope':'Recomputed saved predictions, output completeness, frozen thresholds and source hashes. Does not independently certify dataset labels or absence of every near-duplicate.'}
    (res/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
