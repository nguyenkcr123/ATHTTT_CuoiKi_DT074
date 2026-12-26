"""External labeled-file check; OWASP labels do not annotate vulnerable lines."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import zipfile
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from localization.engine import scan_paths
HERE = Path(__file__).resolve().parent
V3 = ROOT / 'experiments/v3_ast'


if __name__ == '__main__':
    out = HERE / 'owasp_results.json'
    if out.exists():
        raise SystemExit('Evaluation already recorded; retain results instead of retuning to them.')
    supported = ['22', '78', '79', '89', '90', '327', '328', '643']
    test = [json.loads(s) for s in (V3 / 'data/test.jsonl').read_text(encoding='utf8').splitlines()]
    selected = []
    for cwe in supported:
        for label in [0, 1]:
            pool = [r for r in test if str(r['cwe']) == cwe and r['label'] == label]
            selected.extend(sorted(pool, key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())[:10])
    selection = dict(rule_sha256=hashlib.sha256((HERE / 'rules.json').read_bytes()).hexdigest(),
                     method='First 10 SHA256(ID) per target CWE and label, from existing fixed OWASP test only.',
                     samples=[{k: r[k] for k in ['id', 'label', 'cwe']} for r in selected])
    (HERE / 'owasp_selection.json').write_text(json.dumps(selection, indent=2), encoding='utf8')
    with zipfile.ZipFile(V3 / 'data/owasp_1_1final.zip') as z, tempfile.TemporaryDirectory(prefix='dt074-benchmark-') as folder:
        files = {Path(n).stem: n for n in z.namelist() if n.endswith('.java') and '/testcode/' in n}
        for row in selected:
            name = row['id'].split(':')[-1]
            (Path(folder) / (name + '.java')).write_bytes(z.read(files[name]))
        data = scan_paths([Path(folder)])
    found = defaultdict(set)
    for r in data['results']:
        found[Path(r['path']).stem].add(r['extra']['metadata']['cwe'].removeprefix('CWE-'))
    records = []
    for row in selected:
        name = row['id'].split(':')[-1]
        records.append(dict(id=row['id'], cwe=str(row['cwe']), label=row['label'],
                            detected_target_cwe=str(row['cwe']) in found[name], all_detected_cwes=sorted(found[name])))
    def counts(rows):
        return {name: sum(int(r['label'] == label and r['detected_target_cwe'] == prediction) for r in rows)
                for name, label, prediction in [('tp', 1, True), ('fp', 0, True), ('tn', 0, False), ('fn', 1, False)]}
    output = dict(scope='File-level target-CWE check on 160 stratified OWASP cases, not localization ground truth; not a new SelectiveCNN evaluation.',
                  engine_version=data['version'], rules_sha256=selection['rule_sha256'],
                  samples=len(records), counts=counts(records),
                  per_cwe={cwe: counts([r for r in records if r['cwe'] == cwe]) for cwe in supported},
                  scan_errors=data['errors'], records=records)
    out.write_text(json.dumps(output, indent=2), encoding='utf8')
    (HERE / 'owasp_scan.json').write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps({k: v for k, v in output.items() if k != 'records'}, indent=2))
