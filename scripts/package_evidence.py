"""Fingerprint final code, checkpoints, reports and input manifests without copying data."""
import json,hashlib,platform,sys
from pathlib import Path
from datetime import datetime,timezone
from importlib.metadata import version
ROOT=Path(__file__).resolve().parents[1]

if __name__=='__main__':
    paths=set()
    for pattern in ['DEMO_JAVA/**/*.java','DEMO_JAVA/*.txt','DEMO_JAVA/*.json','DEMO_JAVA/KET_QUA/*.json','DEMO_JAVA/KET_QUA/*.html','localization/*.py','localization/*.cjs','localization/*.json','localization/*.txt','localization/samples/*.java','localization/fixtures/*.java','review_locations.py','src/*.py','scripts/*.py','tests/*.py','docs/*.md','models/*/seed*/*.joblib','models/*/seed*/*.pt','results/*.csv','results/plots/*.png']:
        paths.update(ROOT.glob(pattern))
    for name in ['README.md','RUN_ALL.ps1','requirements.txt','demo.py','demo.cmd','compare_demo.py','web_demo.py','web/index.html','results/report.html','results/verification.json','results/checkpoint_verification.json','results/robustness_validation.json','results/environment.json','results/input_fingerprints.json','data/processed/manifest.json']:paths.add(ROOT/name)
    files={p.relative_to(ROOT).as_posix():{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(paths) if p.is_file()}
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'python':sys.version,'platform':platform.platform(),'package_versions':{n:version(n) for n in ['numpy','scipy','pandas','scikit-learn','torch','matplotlib','joblib','requests','pyarrow']},'files':files,'scope':'Final artifact fingerprints; raw archives and split fingerprints are in the input manifests. No claim of semantic label correctness.'}
    (ROOT/'results/artifact_manifest.json').write_text(json.dumps(result,indent=2),encoding='utf8');print('ARTIFACTS_FINGERPRINTED',len(files))
