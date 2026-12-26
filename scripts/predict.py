"""Score a local source file using a trusted, locally trained checkpoint."""
import os,sys,argparse,json
os.environ.setdefault('OMP_NUM_THREADS','4')
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from src.preprocessing import normalize,methods
from run_experiments import load_bundle,predict

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('file',type=Path);ap.add_argument('--dataset',default='juliet',choices=['juliet','owasp','devign']);ap.add_argument('--seed',default=42,type=int);ap.add_argument('--method',help='Java method to score when using a method-level model');args=ap.parse_args()
    raw=args.file.read_text(encoding='utf8',errors='replace');unit='file' if args.dataset=='owasp' else 'function'
    if args.dataset=='juliet':
        found=methods(raw)
        if args.method:
            selected=[m for m in found if m[0]==args.method]
            if len(selected)!=1:ap.error('--method must identify exactly one method in this Java file')
            raw=selected[0][1];unit='method:'+args.method
        elif len(found)>1:ap.error('Juliet is method-level. This file has multiple methods; specify --method, e.g. --method bad. Do not score a mixed good/bad file as one sample.')
        elif len(found)==1:raw=found[0][1];unit='method:'+found[0][0]
    bundle=load_bundle(args.dataset,args.seed);code=normalize(raw);score=float(predict(bundle,[code])[0]);thr=bundle['fusion']['threshold']
    print(json.dumps({'file':str(args.file.resolve()),'input_unit':unit,'model':'DT074-MultiView-V2','trained_on':args.dataset,'seed':args.seed,'score':score,'threshold':thr,'predicted_vulnerable':score>=thr,'interpretation':'Score is not a calibrated exploit probability. This classifier does not replace scanners or policy P2.'},ensure_ascii=False,indent=2))
