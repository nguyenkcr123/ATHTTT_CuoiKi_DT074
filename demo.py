"""Short entry point for DT074-V4 LineAttnNet (primary model) and Web/Localization demos."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import webbrowser

ROOT = Path(__file__).resolve().parent
V4 = ROOT / 'experiments' / 'v4_multidomain'
V3 = ROOT / 'experiments' / 'v3_ast'


def _open_report(path):
    if os.name == 'nt':
        os.startfile(str(path))
    else:
        webbrowser.open(path.as_uri())
    return 0


def main():
    parser = argparse.ArgumentParser(description='Demo DT074-V4 LineAttnNet (Primary) & Security Gate')
    parser.add_argument('source', nargs='?', help='Java file, or command: web | locate | compare | report | report-v3 | v3')
    parser.add_argument('target', nargs='?', help='Optional Java/Python file after locate/compare/v3')
    args = parser.parse_args()

    if args.source == 'locate':
        command = [sys.executable, '-B', str(ROOT / 'localization/engine.py')]
        command.append(str(Path(args.target).resolve()) if args.target else str(ROOT / 'localization/samples/SqlInjection.java'))
        return subprocess.run(command, cwd=ROOT).returncode

    if args.source == 'web':
        if args.target:
            parser.error('Use: demo web')
        return subprocess.run([sys.executable, '-B', str(ROOT / 'web_demo.py')], cwd=ROOT).returncode

    if args.source == 'compare':
        command = [sys.executable, '-B', str(ROOT / 'compare_demo.py')]
        if args.target:
            command.append(str(Path(args.target).resolve()))
        return subprocess.run(command, cwd=ROOT).returncode

    if args.source == 'v3':
        source = Path(args.target).resolve() if args.target else V3 / 'results/demo_input.java'
        if not source.is_file():
            parser.error(f'File not found: {source}')
        return subprocess.run([sys.executable, '-B', str(V3 / 'predict.py'), str(source), '--model', 'selective'], cwd=ROOT).returncode

    if args.target:
        parser.error('Use: demo [web|locate|compare|v3|report|report-v3] [path/to/file]')

    if args.source == 'report':
        return _open_report(V4 / 'results/report_v4.html')

    if args.source == 'report-v3':
        return _open_report(V3 / 'results/report.html')

    # Primary model: DT074-V4 Selective LineAttn Cascade
    source = Path(args.source).resolve() if args.source else ROOT / 'localization/samples/SqlInjection.java'
    if not source.is_file():
        parser.error(f'File not found: {source}')
    return subprocess.run([sys.executable, '-B', str(V4 / 'predict.py'), str(source)], cwd=ROOT).returncode


if __name__ == '__main__':
    raise SystemExit(main())
