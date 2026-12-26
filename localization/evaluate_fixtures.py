import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from localization.engine import scan_paths, locate

HERE = Path(__file__).resolve().parent


if __name__ == '__main__':
    labels = json.loads((HERE / 'fixture_labels.json').read_text())
    data = scan_paths([HERE / 'fixtures'])
    expected = {(r['name'], f['rule'], f['line']) for r in labels for f in r['expected']}
    actual = {(Path(r['path']).name, r['check_id'].split('dt074.java.')[-1], r['start']['line']) for r in data['results']}
    tp, fp, fn = len(actual & expected), len(actual - expected), len(expected - actual)
    trace_checks = []
    # Verify actual source-to-sink traces, including an unrelated source and multiline input.
    for name in ['unrelated_source.java', 'multiline_sql.java', 'unicode_sql.java']:
        item = next(r for r in labels if r['name'] == name)
        result = locate((HERE / 'fixtures' / name).read_text(encoding='utf8'))
        finding = result['findings'][0]
        sources = [e['line'] for e in finding['evidence'] if e['role'] == 'source']
        passed = item['expected'][0]['source_line'] in sources and finding['has_flow_trace']
        trace_checks.append(dict(file=name, passed=passed, source_lines=sources))
    output = dict(scope='Authored regression fixtures only; not independent dataset generalization.',
                  engine_version=data['version'], files=len(labels), true_positive_locations=tp,
                  false_positive_locations=fp, missed_locations=fn,
                  precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn),
                  unexpected=sorted(actual - expected), missing=sorted(expected - actual),
                  trace_checks=trace_checks, scan_errors=data['errors'],
                  rules_sha256=hashlib.sha256((HERE / 'rules.json').read_bytes()).hexdigest())
    output['passed'] = not fp and not fn and not data['errors'] and all(c['passed'] for c in trace_checks)
    (HERE / 'fixture_results.json').write_text(json.dumps(output, indent=2), encoding='utf8')
    print(json.dumps(output, indent=2))
    raise SystemExit(0 if output['passed'] else 1)
