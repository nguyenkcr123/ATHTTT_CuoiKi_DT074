"""Run the DT074 Security Gate against a Java/Python project directory."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'security_gate'
SEVERITIES = ('UNKNOWN', 'LOW', 'MEDIUM', 'HIGH', 'CRITICAL')
SEMGREP_SEVERITIES = {'INFO': 'LOW', 'WARNING': 'MEDIUM', 'ERROR': 'HIGH'}
CATEGORIES = ('sast', 'dependencies', 'secrets')
WORKSPACE_DATA = (
    'data', 'models', 'results', 'DEMO_JAVA', 'BAO_CAO_CUOI_KY',
    'localization/fixtures', 'localization/samples', 'experiments/v3_ast/data',
    'experiments/v3_ast/models', 'experiments/v3_ast/results',
    'experiments/v4_multidomain/data', 'experiments/v4_multidomain/models',
    'experiments/v4_multidomain/results',
)
CACHE_DIRS = ('.git', '.venv', '__pycache__', 'node_modules')


class GateError(RuntimeError):
    pass


def read_policy(path):
    policy = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(policy, dict) or set(policy) != set(CATEGORIES):
        raise ValueError(f'Policy must define {", ".join(CATEGORIES)}')
    for category, limit in policy.items():
        if (not isinstance(limit, dict)
                or set(limit) != {'minimum_severity', 'max_allowed'}
                or limit['minimum_severity'] not in SEVERITIES
                or type(limit['max_allowed']) is not int
                or limit['max_allowed'] < 0):
            raise ValueError(f'Invalid threshold for {category}')
    return policy


def scanner_json(command, target, timeout):
    executable = shutil.which(command[0])
    if not executable and command[0] == 'semgrep' and sys.platform == 'win32':
        candidate = Path(sys.executable).parent / 'Scripts/semgrep.exe'
        executable = str(candidate) if candidate.is_file() else None
    if not executable:
        raise GateError(f'{command[0]} was not found on PATH')
    try:
        result = subprocess.run([executable, *command[1:]], cwd=target, capture_output=True,
                                env={**os.environ, 'PYTHONUTF8': '1'},
                                encoding='utf-8', errors='replace', timeout=timeout, check=False)
    except subprocess.TimeoutExpired as error:
        raise GateError(f'{command[0]} timed out after {timeout} seconds') from error
    if result.returncode:
        raise GateError(f'{command[0]} exited with code {result.returncode}')
    try:
        payload = json.loads(result.stdout)
    except ValueError as error:
        raise GateError(f'{command[0]} returned invalid JSON') from error
    if not isinstance(payload, dict):
        raise GateError(f'{command[0]} returned an unexpected report')
    return payload


def finding(rule_id, severity, path, **details):
    return dict(id=rule_id, severity=severity if severity in SEVERITIES else 'UNKNOWN',
                path=path, **details)


def parse_sast(report):
    if report['errors']:
        raise GateError(f"Semgrep reported {len(report['errors'])} scan errors")
    findings = []
    for row in report['results']:
        extra = row['extra']
        findings.append(finding(row['check_id'], SEMGREP_SEVERITIES.get(extra['severity'], extra['severity']),
                                row['path'], line=row['start']['line'], cwe=extra['metadata'].get('cwe'),
                                message=extra['message']))
    return findings, {'version': report['version'], 'scanned_paths': report['paths']['scanned']}


def parse_trivy(report, category):
    if not isinstance(report['SchemaVersion'], int):
        raise GateError('Trivy returned an unexpected JSON schema')
    findings = []
    for result in report.get('Results', []):
        path = result['Target']
        if category == 'dependencies':
            for row in result.get('Vulnerabilities', []):
                findings.append(finding(row['VulnerabilityID'], row['Severity'], path,
                                        package=row['PkgName'], installed_version=row['InstalledVersion'],
                                        fixed_version=row.get('FixedVersion', '')))
        else:
            for row in result.get('Secrets', []):
                findings.append(finding(row['RuleID'], row['Severity'], path, line=row['StartLine']))
    return findings, {'version': report['Trivy']['Version']} if 'Trivy' in report else {}


def run_stage(name, operation):
    start = perf_counter()
    try:
        findings, details = operation()
        stage = {'status': 'ok', 'findings': findings, **details}
    except GateError as error:
        stage = {'status': 'error', 'error': str(error)}
    except OSError as error:
        stage = {'status': 'error', 'error': f'Could not run or write scanner output (errno {error.errno})'}
    except (AttributeError, KeyError, TypeError, ValueError):
        stage = {'status': 'error', 'error': 'Invalid scanner report structure'}
    stage['duration_seconds'] = round(perf_counter() - start, 3)
    info = f"{len(stage['findings'])} findings" if stage['status'] == 'ok' else stage['error']
    print(f"{name}: {stage['status']} ({stage['duration_seconds']:.3f}s) - {info}", flush=True)
    return stage


def write_json(path, data):
    # Write on the same volume and replace only after serializing the full result.
    stream = tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def scan_java_model(target, scanned_paths):
    java = [path for path in scanned_paths if Path(path).suffix == '.java']
    if not java:
        return {'status': 'skipped', 'files': []}
    started = perf_counter()
    try:
        sys.path.insert(0, str(ROOT))
        import torch
        from experiments.v4_multidomain.serving import ServingV4, is_available as v4_ready

        torch.set_num_threads(1)
        if v4_ready():
            model = ServingV4()
            threshold = float(model.frozen['ensemble']['v4_selective_cascade']['threshold'])
            files = []
            for path in java:
                source = (target / path).read_text(encoding='utf-8', errors='replace')
                info = model.explain_single(source, top_k_lines=3)
                files.append(dict(
                    path=path,
                    score=info['score'],
                    used_neural=info['used_neural'],
                    predicted_vulnerable=info['predicted_vulnerable'],
                    top_cwe=info['top_cwes'][0]['cwe'] if info['top_cwes'] else '',
                    suspicious_lines=[r['line'] for r in info['suspicious_lines']],
                ))
            result = {'status': 'ok', 'model': 'DT074-V4 Selective LineAttn Cascade', 'threshold': threshold, 'files': files}
        else:
            from experiments.v3_ast.serving import Serving
            model = Serving()
            threshold = model.gates['ensemble']['threshold']
            files = []
            for path in java:
                source = (target / path).read_text(encoding='utf-8', errors='replace')
                scores, used_cnn = model.predict([source])
                files.append(dict(path=path, score=float(scores[0]), used_cnn=bool(used_cnn[0]),
                                  predicted_vulnerable=bool(scores[0] >= threshold)))
            result = {'status': 'ok', 'model': 'DT074-V3 SelectiveCNN', 'threshold': threshold, 'files': files}
    except Exception as error:
        result = {'status': 'unavailable', 'error_type': type(error).__name__}
    return {**result, 'duration_seconds': round(perf_counter() - started, 3)}


def run_gate(target, output, policy, timeout, *, java_model=False, skip_db_update=False, dt074_layout=False):
    start = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    # A failed repeat must not leave a previous scan's SBOM next to its new decision.
    sbom_path = output / 'sbom.cdx.json'
    sbom_path.unlink(missing_ok=True)
    excluded = list(WORKSPACE_DATA) if target == ROOT or dt074_layout else []
    if output.is_relative_to(target):
        excluded.append(output.relative_to(target).as_posix())
    semgrep = ['semgrep', 'scan', '--config', str(ROOT / 'localization/rules.json'),
               '--config', str(CONFIG / 'python_rules.json'), '--json', '--quiet', '--strict',
               '--metrics=off', '--disable-version-check', '--no-rewrite-rule-ids',
               '--disable-nosem', '--no-git-ignore', '--x-ignore-semgrepignore-files',
               '--include=*.java', '--include=*.py',
               '--jobs=1', *[f'--exclude={path}/' for path in CACHE_DIRS],
               *[f'--exclude=/{path}/' for path in excluded], '.']
    trivy = ['trivy', 'fs', '--exit-code', '0', '--offline-scan', '--no-progress',
             '--skip-version-check', '--quiet', '--ignorefile=', '--secret-config=',
             *[f'--skip-dirs=**/{path}' for path in CACHE_DIRS],
             *[f'--skip-dirs={path}' for path in excluded]]

    with tempfile.TemporaryDirectory(prefix='dt074-gate-') as work:
        empty_config = Path(work) / 'trivy.yaml'
        empty_config.write_text('{}\n', encoding='utf-8')
        trivy.extend(['--config', str(empty_config)])

        def scan_trivy(*args):
            return scanner_json([*trivy, *args, '.'], target, timeout)

        def generate_sbom():
            raw = scan_trivy('--format', 'cyclonedx')
            if raw['bomFormat'] != 'CycloneDX' or not raw['specVersion']:
                raise GateError('Trivy did not return a CycloneDX SBOM')
            components = raw.get('components', [])
            if not isinstance(components, list):
                raise GateError('CycloneDX components must be an array')
            write_json(sbom_path, raw)
            return [], {'artifact': sbom_path.name, 'component_count': len(components),
                        'spec_version': raw['specVersion']}

        db_options = ['--skip-db-update'] if skip_db_update else []
        stages = {
            'sast': run_stage('sast', lambda: parse_sast(scanner_json(semgrep, target, timeout))),
            'dependencies': run_stage('dependencies', lambda: parse_trivy(
                scan_trivy('--scanners', 'vuln', '--format', 'json', *db_options), 'dependencies')),
            'secrets': run_stage('secrets', lambda: parse_trivy(
                scan_trivy('--scanners', 'secret', '--format', 'json'), 'secrets')),
            'sbom': run_stage('sbom', generate_sbom),
        }

    blockers = []
    for category, limit in policy.items():
        stage = stages[category]
        if stage['status'] != 'ok':
            continue
        counts = Counter(item['severity'] for item in stage['findings'])
        count = sum(counts[severity] for severity in SEVERITIES[SEVERITIES.index(limit['minimum_severity']):])
        stage.update(severity_counts=dict(counts), threshold_count=count)
        if count > limit['max_allowed']:
            blockers.append(category)

    advisory = scan_java_model(target, stages['sast'].get('scanned_paths', [])) if java_model else None
    errors = [name for name, stage in stages.items() if stage['status'] == 'error']
    exit_code = 2 if errors else int(bool(blockers))
    decision = {0: 'PASS', 1: 'FAIL', 2: 'ERROR'}[exit_code]
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'decision': decision,
              'exit_code': exit_code, 'duration_seconds': round(perf_counter() - start, 3),
              'policy': policy, 'blockers': blockers, 'errors': errors, 'stages': stages}
    if advisory is not None:
        report['java_model_advisory'] = advisory
    write_json(output / 'gate.json', report)
    print(f"{decision} ({report['duration_seconds']:.3f}s) - {output / 'gate.json'}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', nargs='?', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/security_gate')
    parser.add_argument('--policy', type=Path, default=CONFIG / 'policy.json')
    parser.add_argument('--timeout', type=int, default=300, help='seconds per scanner')
    parser.add_argument('--skip-db-update', action='store_true', help='use an existing Trivy vulnerability DB')
    parser.add_argument('--java-model', action='store_true', help='run the trusted local SelectiveCNN checkpoint')
    parser.add_argument('--dt074-layout', action='store_true', help='exclude research artifacts from a DT074 checkout')
    args = parser.parse_args()
    target, output = args.target.resolve(), args.output.resolve()
    if not target.is_dir() or target == output or args.timeout <= 0:
        parser.error('Use an existing target directory, a separate output directory and a positive timeout')
    try:
        policy = read_policy(args.policy)
        return run_gate(target, output, policy, args.timeout, java_model=args.java_model,
                        skip_db_update=args.skip_db_update, dt074_layout=args.dt074_layout)['exit_code']
    except (OSError, ValueError) as error:
        parser.exit(2, f'ERROR: {error}\n')


if __name__ == '__main__':
    sys.exit(main())
