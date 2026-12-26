"""Primary CLI predictor for DT074-V4 LineAttnNet (with fast Cascade variant info)."""
import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.v4_multidomain.serving import ServingV4


def main():
    parser = argparse.ArgumentParser(description='Predict Java vulnerability with DT074-V4 LineAttnNet (Primary)')
    parser.add_argument('file', nargs='?', type=Path, default=ROOT / 'localization/samples/SqlInjection.java')
    parser.add_argument('--json', action='store_true', help='Print full JSON result')
    parser.add_argument('--top-lines', type=int, default=5, help='Number of suspicious lines to show')
    args = parser.parse_args()

    source = args.file.resolve()
    if not source.is_file():
        parser.error(f'File not found: {source}')

    torch.set_num_threads(1)
    svc = ServingV4()
    raw = source.read_text(encoding='utf-8', errors='replace')
    res = svc.explain_single(raw, top_k_lines=args.top_lines)
    res['file'] = str(source)

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    verdict = 'VULNERABLE' if res['predicted_vulnerable'] else 'NO VULNERABILITY PREDICTED'
    print(f"Model     : {res['model']}")
    print(f"File      : {source}")
    print(f"Prediction: {verdict}")
    print(f"Calibrated: {res['score'] * 100:.2f}% (threshold {res['threshold'] * 100:.2f}%)")
    print(f"Route     : {res['route_reason']}")
    if res['top_cwes']:
        cwe_str = ', '.join(f"{c['cwe']} ({c['prob'] * 100:.1f}%)" for c in res['top_cwes'])
        print(f"Top CWEs  : {cwe_str}")
    if res['suspicious_lines']:
        print('\nTop suspicious lines (LineAttnNet MIL Attribution):')
        for item in res['suspicious_lines']:
            toks = f" | tokens: {', '.join(item['trigger_tokens'])}" if item.get('trigger_tokens') else ''
            print(f"  Line {item['line']:>4d} [{item['suspicion'] * 100:5.1f}%]: {item['code'].strip()}{toks}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
