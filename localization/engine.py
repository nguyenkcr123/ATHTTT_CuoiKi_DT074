"""Pinned Semgrep CE integration: Java & Python locations, dataflow traces, and fix diffs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RULES = HERE / 'rules.json'
PYTHON_RULES = ROOT / 'security_gate' / 'python_rules.json'


class ScanError(RuntimeError):
    pass


def _short_rule_id(check_id):
    for prefix in ('dt074.java.', 'dt074.python.'):
        if prefix in check_id:
            return check_id.split(prefix)[-1]
    return check_id.split('.')[-1]


def parse_traces(output):
    traces, rule, stage, current = [], None, None, None
    for line in output.splitlines():
        heading = re.match(r'^\s*[❯❱]+\s+(\S+)', line)
        if heading:
            rule = _short_rule_id(heading[1])
        if line.strip() == 'Taint comes from:':
            current = {'rule': rule, 'source': [], 'flow': [], 'sink': []}
            stage = 'source'
        elif line.strip() == 'Taint flows through these intermediate variables:':
            stage = 'flow'
        elif line.strip() == 'This is how taint reaches the sink:':
            stage = 'sink'
        else:
            match = re.match(r'^\s*(\d+)┆', line)
            if match and current is not None and stage:
                number = int(match[1])
                if number not in current[stage]:
                    current[stage].append(number)
                if stage == 'sink':
                    traces.append(current)
                    current = None
                    stage = None
    return traces


def scan_paths(paths, rules_file=None):
    executable = shutil.which('semgrep')
    if not executable:
        candidate = Path(sys.executable).parent / 'Scripts' / 'semgrep.exe'
        executable = str(candidate) if candidate.is_file() else None
    if not executable:
        raise ScanError('Chưa có Semgrep. Chạy: python -m pip install -r localization/requirements.txt')
    cfg = Path(rules_file) if rules_file else RULES
    with tempfile.TemporaryDirectory(prefix='dt074-output-') as folder:
        output = Path(folder) / 'scan.json'
        command = [executable, 'scan', '--config', str(cfg), '--json-output', str(output),
                   '--text', '--dataflow-traces', '--metrics', 'off', '--disable-version-check',
                   '--oss-only', '--no-git-ignore', '--quiet', '--jobs', '1',
                   '--timeout', '8', '--max-memory', '512', *map(str, paths)]
        try:
            run = subprocess.run(command, capture_output=True, encoding='utf8', errors='replace',
                                 env=dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8',
                                          SEMGREP_SEND_METRICS='off', SEMGREP_ENABLE_VERSION_CHECK='0'),
                                 timeout=60)
        except subprocess.TimeoutExpired as error:
            raise ScanError('Phân tích vượt quá thời gian cho phép. Hãy thử file nhỏ hơn.') from error
        if not output.is_file():
            raise ScanError('Semgrep chưa chạy được. ' + run.stderr[-600:])
        data = json.loads(output.read_text(encoding='utf8'))
        if run.returncode not in (0, 1):
            raise ScanError('Semgrep trả về lỗi: ' + str(data.get('errors', []))[:600])
        data['text_traces'] = run.stdout
        return data


def detect_language(code, filename=''):
    low = (filename or '').lower()
    if low.endswith('.py'):
        return 'python'
    if low.endswith('.java'):
        return 'java'
    # Heuristic fallback when code is pasted without filename
    py_hints = len(re.findall(r'^\s*(?:def |import |from .+ import |if __name__\s*==)', code, re.M))
    java_hints = len(re.findall(r'\b(?:public\s+class|HttpServlet|System\.out|PreparedStatement|void\s+\w+\s*\(|import\s+java\.)', code))
    return 'python' if py_hints > java_hints else 'java'


def locate(code, language='java'):
    lang = 'python' if str(language).lower() == 'python' else 'java'
    rules_file = PYTHON_RULES if lang == 'python' else RULES
    suffix = '.py' if lang == 'python' else '.java'
    with tempfile.TemporaryDirectory(prefix=f'dt074-{lang}-') as folder:
        path = Path(folder) / ('Input' + suffix)
        path.write_bytes(code.encode('utf8'))
        data = scan_paths([path], rules_file=rules_file)
    lines = code.splitlines()
    traces = parse_traces(data['text_traces'])
    findings = []
    for result in data.get('results', []):
        start, end = result['start'], result['end']
        line, end_line = start['line'], end['line']
        if not 1 <= line <= len(lines):
            continue
        extra = result['extra']
        metadata = extra.get('metadata', {})
        rule = _short_rule_id(result['check_id'])
        trace = next((t for t in traces if t['rule'] == rule and line in t['sink']), None)
        evidence = []
        if trace:
            for role in ['source', 'flow', 'sink']:
                for number in trace[role]:
                    if role == 'flow' and number in trace['source'] + trace['sink']:
                        continue
                    if 1 <= number <= len(lines):
                        evidence.append(dict(role=role, line=number, code=lines[number - 1]))
        if not evidence:
            evidence = [dict(role='sink' if 'injection' in rule or rule in ('xss', 'path-traversal') else 'pattern',
                             line=line, code=lines[line - 1])]
        findings.append(dict(
            rule=rule,
            severity=extra.get('severity', 'WARNING'),
            line=line,
            end_line=end_line,
            column=start['col'],
            end_column=end['col'],
            title=metadata.get('title_vi', extra['message']),
            cwe=metadata.get('cwe', ''),
            advice=metadata.get('advice_vi', ''),
            fix_before=metadata.get('fix_before', ''),
            fix_after=metadata.get('fix_after', ''),
            evidence=evidence,
            has_flow_trace=bool(trace),
            context=[
                dict(line=i + 1, code=lines[i], marked=line <= i + 1 <= end_line)
                for i in range(max(0, line - 2), min(len(lines), end_line + 1))
            ],
        ))
    findings.sort(key=lambda f: (f['line'], f['rule']))
    errors = data.get('errors', [])
    scanned = data.get('paths', {}).get('scanned', [])
    return dict(
        engine='Semgrep Community Edition',
        language=lang,
        version=data.get('version'),
        rules_sha256=hashlib.sha256(rules_file.read_bytes()).hexdigest(),
        status='partial' if errors or not scanned else 'complete',
        findings=findings[:50],
        total_findings=len(findings),
        errors=[dict(type=e.get('type', 'scan_error'), message=e.get('message', '')[:400]) for e in errors],
        scope=f'Định vị bằng Semgrep ({lang.upper()}) và quy tắc DT074 v2; độc lập với dự đoán học máy. Phát hiện tĩnh cần được xác minh theo ngữ cảnh.',
    )


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Locate Java or Python security findings')
    ap.add_argument('file', type=Path)
    ap.add_argument('--lang', choices=['auto', 'java', 'python'], default='auto')
    args = ap.parse_args()
    text = args.file.read_text(encoding='utf8')
    lang = detect_language(text, args.file.name) if args.lang == 'auto' else args.lang
    print(json.dumps(locate(text, language=lang), ensure_ascii=True, indent=2))
