"""Evaluate upgraded v2 Semgrep rules on the exact same 160 OWASP cases from owasp_selection.json.

Preserves localization/owasp_results.json (v1 baseline) untouched and writes v2 results to
localization/owasp_results_v2.json for transparent before/after comparison.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from localization.engine import scan_paths

HERE = Path(__file__).resolve().parent
V3 = ROOT / 'experiments/v3_ast'


def main():
    selection = json.loads((HERE / 'owasp_selection.json').read_text(encoding='utf-8'))
    samples = selection['samples']
    supported = ['22', '78', '79', '89', '90', '327', '328', '643']

    with zipfile.ZipFile(V3 / 'data/owasp_1_1final.zip') as z, tempfile.TemporaryDirectory(prefix='dt074-owasp-v2-') as folder:
        files = {Path(n).stem: n for n in z.namelist() if n.endswith('.java') and '/testcode/' in n}
        for row in samples:
            name = row['id'].split(':')[-1]
            (Path(folder) / (name + '.java')).write_bytes(z.read(files[name]))
        data = scan_paths([Path(folder)])

    found = defaultdict(set)
    for r in data['results']:
        found[Path(r['path']).stem].add(r['extra']['metadata']['cwe'].removeprefix('CWE-'))

    records = []
    for row in samples:
        name = row['id'].split(':')[-1]
        records.append(dict(
            id=row['id'], cwe=str(row['cwe']), label=row['label'],
            detected_target_cwe=str(row['cwe']) in found[name],
            all_detected_cwes=sorted(found[name]),
        ))

    def counts(rows):
        return {
            name: sum(int(r['label'] == label and r['detected_target_cwe'] == prediction) for r in rows)
            for name, label, prediction in [('tp', 1, True), ('fp', 0, True), ('tn', 0, False), ('fn', 1, False)]
        }

    c = counts(records)
    output = dict(
        scope='Before/after v2 Semgrep rule check on the exact same 160 OWASP cases from owasp_selection.json.',
        engine_version=data['version'],
        rules_sha256=hashlib.sha256((HERE / 'rules.json').read_bytes()).hexdigest(),
        samples=len(records),
        counts=c,
        recall=c['tp'] / max(1, c['tp'] + c['fn']),
        fpr=c['fp'] / max(1, c['fp'] + c['tn']),
        precision=c['tp'] / max(1, c['tp'] + c['fp']),
        per_cwe={cwe: counts([r for r in records if r['cwe'] == cwe]) for cwe in supported},
        scan_errors=data['errors'],
        records=records,
    )
    (HERE / 'owasp_results_v2.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in output.items() if k != 'records'}, indent=2))


if __name__ == '__main__':
    main()
