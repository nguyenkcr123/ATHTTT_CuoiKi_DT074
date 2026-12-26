"""Local CLI for the proposed precision-focused and efficient models."""
import os,sys,json,argparse
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));HERE=Path(__file__).resolve().parent
import joblib,numpy as np,torch
from experiments.v3_ast.serving import Serving
from experiments.v3_ast.ast_utils import sanitize,tokens
from experiments.v3_ast.semflow import features,Analyzer
from src.models import scores
from src.preprocessing import normalize

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('file',type=Path);ap.add_argument('--model',choices=['selective','semflow'],default='selective');ap.add_argument('--explain',action='store_true');args=ap.parse_args();raw=args.file.read_text(encoding='utf8',errors='replace');torch.set_num_threads(1)
    if args.model=='selective':
        svc=Serving();p,used=svc.predict([raw]);threshold=svc.gates['ensemble']['threshold'];result={'model':'DT074-SelectiveCNN','score':float(p[0]),'threshold':threshold,'used_cnn':bool(used[0])}
    else:
        java=sanitize(raw);row={'java':java,'code':normalize(java),'ast_tokens':' '.join(tokens(java))};rep=joblib.load(HERE/'models/representations.joblib');mat=rep.transform([row],[features(java)]);values=[]
        for seed in [42,123,2026]:
            models=joblib.load(HERE/f'models/seed{seed}/classifiers.joblib');f=json.loads((HERE/f'results/seed{seed}/frozen.json').read_text());w=f['selected']['v3_semflow']['linear_weight'];values.append(w*scores(models['v3_linear'],mat['semflow_linear'])+(1-w)*scores(models['v3_semantic_tree'],mat['semantic_ast']))
        p=np.mean(values,axis=0);e=json.loads((HERE/'results/ensemble_frozen.json').read_text());threshold=e['selected']['v3_semflow']['threshold'];result={'model':'DT074-SemFlow','score':float(p[0]),'threshold':threshold}
    result.update(file=str(args.file.resolve()),predicted_vulnerable=bool(p[0]>=threshold),score_interpretation='Uncalibrated model score, not an exploitation probability.')
    if args.explain:
        a=Analyzer(raw);a.features();ev=[];lines=raw.splitlines()
        for kind,pos in sorted(a.events,key=lambda x:x[1]):
            if kind.startswith(('tainted_','sanitizer_')) or kind in ('source','weak_crypto','insecure_cookie'):
                line=a.b[:pos].count(b'\n')+1;ev.append({'kind':kind,'line':line,'code':lines[line-1].strip() if line<=len(lines) else ''})
        result['review_evidence']=ev[:16];result['evidence_scope']='Bounded heuristic flow analysis for review; locations are not a proof of exploitability.'
    print(json.dumps(result,ensure_ascii=False,indent=2))
