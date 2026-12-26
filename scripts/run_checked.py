"""Resume only when training code and experiment settings match saved provenance."""
import sys,json,hashlib,argparse,runpy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CORE={'src/models.py','src/preprocessing.py','src/evaluation.py','src/__init__.py','scripts/prepare_data.py','scripts/run_experiments.py'}

def validate_existing(environment,args):
    import sklearn,torch
    if sklearn.__version__!=environment['sklearn'] or torch.__version__!=environment['torch']:
        raise RuntimeError('Runtime library version differs from the saved experiment; do not mix old checkpoints and new environment metadata.')
    for name,expected in environment['source_sha256'].items():
        rel=name.replace('\\','/')
        if rel in CORE:
            actual=hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()
            if actual!=expected:raise RuntimeError(f'Training source changed: {rel}. Preserve this experiment and use a separate experiment folder for the new version; do not mix checkpoints.')
    for key in ['datasets','seeds','epochs']:
        if getattr(args,key)!=environment[key]:raise RuntimeError(f'Experiment setting changed: {key}. Existing checkpoints must not be relabeled as a new training run. Use a separate experiment folder.')
    fingerprints=ROOT/'results/input_fingerprints.json'
    if fingerprints.exists():
        for name,expected in json.loads(fingerprints.read_text()).items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:raise RuntimeError(f'Dataset or split changed: {name}. Do not reuse these checkpoints.')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--datasets',nargs='+',default=['juliet','owasp','devign']);ap.add_argument('--seeds',nargs='+',type=int,default=[42,123,2026]);ap.add_argument('--epochs',type=int,default=5);ap.add_argument('--skip-cross',action='store_true');args=ap.parse_args()
    env=ROOT/'results/environment.json'
    if env.exists():validate_existing(json.loads(env.read_text()),args)
    runpy.run_path(str(ROOT/'scripts/run_experiments.py'),run_name='__main__')
