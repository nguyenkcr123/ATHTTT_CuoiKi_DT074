"""Apply the web's unchanged classification/localization pipeline to a folder."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from compare_demo import compare_text
from localization.engine import locate, ScanError
from web_demo import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/folder_scan')
    args = parser.parse_args()
    folder = args.folder.resolve()
    if not folder.is_dir():
        parser.error(f'Folder not found: {folder}')
    paths = sorted(folder.rglob('*.java'))
    if not paths:
        parser.error('No Java files found')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    records = []
    for index, path in enumerate(paths, 1):
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        code = raw.decode('utf8', errors='replace')
        result = compare_text(code, str(path))
        try:
            result['localization'] = locate(code)
        except ScanError as error:
            result['localization'] = {'status': 'unavailable', 'findings': [], 'message': str(error)}
        result['analysis'] = summarize(result)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, 'Input changed during scan'
        result.update(relative_path=str(path.relative_to(folder)), input_sha256=digest)
        records.append(result)
        # Retain completed results if a later file causes an unexpected failure.
        (output / 'progress.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf8')
        print(f"[{index}/{len(paths)}] {path.name}: {result['analysis']['state']}; lines={result['analysis']['lines']}", flush=True)
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(), source_folder=str(folder),
                  total_files=len(records), counts=dict(Counter(r['analysis']['state'] for r in records)),
                  scope='Same frozen models, rules and aggregation as the web. No ground-truth labels; no accuracy claim. Java source is not executed or modified.',
                  files=records)
    (output / 'results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    e = html.escape
    rows, details = [], []
    for result in records:
        analysis = result['analysis']
        rows.append('<tr>' + ''.join(f'<td>{e(str(v))}</td>' for v in [result['relative_path'], analysis['title'], ', '.join(map(str, analysis['lines'])) or '—']) + '</tr>')
        blocks = []
        for finding in result['localization']['findings']:
            evidence = '\n'.join(f"{s['role']} · dòng {s['line']}: {s['code']}" for s in finding['evidence'])
            blocks.append(f"<h3>Dòng {finding['line']} · {e(finding['cwe'])} · {e(finding['title'])}</h3><pre>{e(evidence)}</pre><p>{e(finding['advice'])}</p>")
        model_rows = ''.join(f"<tr><td>{e(m['model'])}</td><td>{m['score']:.6f}</td><td>{'Có cảnh báo' if m['predicted_vulnerable'] else 'Không cảnh báo'}</td></tr>" for m in result['results'])
        details.append(f"<details><summary>{e(result['relative_path'])} — {e(analysis['title'])}</summary><p>{e(analysis['detail'])}</p>{''.join(blocks)}<table><tr><th>Mô hình</th><th>Điểm</th><th>Dự đoán</th></tr>{model_rows}</table></details>")
    page = '<!doctype html><html lang="vi"><meta charset="utf-8"><title>Kết quả kiểm tra Java</title><style>body{font:15px/1.6 system-ui;max-width:1100px;margin:35px auto;padding:20px;color:#243746}table{width:100%;border-collapse:collapse}td,th{text-align:left;border-bottom:1px solid #ddd;padding:10px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f1f5f7;padding:12px}details{border:1px solid #ddd;padding:14px;margin:15px 0;border-radius:8px}summary{cursor:pointer;font-weight:650}</style>'
    page += f"<h1>Kết quả kiểm tra {len(records)} file Java</h1><p>{e(str(folder))}</p><p>Kết quả từ cùng quy trình của web: SelectiveCNN + Semgrep. ‘Chưa phát hiện’ không chứng minh file an toàn; chưa có nhãn chuẩn để đánh giá đúng/sai trên thư mục này.</p><table><tr><th>File</th><th>Kết quả tổng hợp</th><th>Dòng phát hiện</th></tr>{''.join(rows)}</table><h2>Chi tiết từng file</h2>{''.join(details)}</html>"
    (output / 'report.html').write_text(page, encoding='utf8')
    print('COUNTS', json.dumps(report['counts']), flush=True)
    print('REPORT', output / 'report.html', flush=True)


if __name__ == '__main__':
    main()
