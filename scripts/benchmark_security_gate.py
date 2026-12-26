"""Measure the real Security Gate on labelled Java and Python fixtures."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
import tempfile

from security_gate import CONFIG, ROOT, read_policy, run_gate, scanner_json, write_json


FIXTURES = ROOT / 'localization/fixtures'
MOCK_TOKEN = 'ghp_' + hashlib.sha256(b'DT074 synthetic fixture; never issued by GitHub').hexdigest()[:36]


def pom(group, package, version):
    return f'''<project xmlns="http://maven.apache.org/POM/4.0.0">
  <modelVersion>4.0.0</modelVersion>
  <groupId>edu.dt074</groupId><artifactId>gate-fixture</artifactId><version>1.0.0</version>
  <dependencies><dependency>
    <groupId>{group}</groupId><artifactId>{package}</artifactId><version>{version}</version>
  </dependency></dependencies>
</project>\n'''


def fixtures():
    clean_java = (FIXTURES / 'hash_fixed.java').read_text(encoding='utf-8')
    unsafe_java = (FIXTURES / 'hash_unsafe.java').read_text(encoding='utf-8')
    clean_python = 'import hashlib\n\nhashlib.sha256(b"sample").hexdigest()\n'
    unsafe_python = clean_python.replace('sha256', 'md5')
    java_pom = pom('org.apache.commons', 'commons-lang3', '3.20.0')
    python_manifest = 'idna==3.11\n'
    return {
        'java-clean': ({'Demo.java': clean_java, 'pom.xml': java_pom},
                       None, 'pkg:maven/org.apache.commons/commons-lang3@3.20.0'),
        'python-clean': ({'app.py': clean_python, 'requirements.txt': python_manifest},
                         None, 'pkg:pypi/idna@3.11'),
        'java-sast': ({'Demo.java': unsafe_java},
                      ('sast', 'dt074.java.weak-hash', 'Demo.java'), None),
        'python-sast': ({'app.py': unsafe_python},
                        ('sast', 'dt074.python.weak-hash', 'app.py'), None),
        'java-dependency': ({'Demo.java': clean_java, 'pom.xml': pom(
            'org.apache.logging.log4j', 'log4j-core', '2.14.1')},
            ('dependencies', 'CVE-2021-44228', 'pom.xml'),
            'pkg:maven/org.apache.logging.log4j/log4j-core@2.14.1'),
        'python-dependency': ({'app.py': clean_python, 'requirements.txt': 'Django==2.2.0\n'},
                              ('dependencies', 'CVE-2019-14234', 'requirements.txt'),
                              'pkg:pypi/django@2.2.0'),
        'synthetic-secret': ({'settings.env': f'GITHUB_TOKEN={MOCK_TOKEN}\n'},
                             ('secrets', 'github-pat', 'settings.env'), None),
    }


def evaluate_case(name, files, expected, component, target, output, policy, skip_db_update):
    target.mkdir()
    for filename, contents in files.items():
        (target / filename).write_text(contents, encoding='utf-8')
    report = run_gate(target, output, policy, 300, skip_db_update=skip_db_update)
    raw_report = (output / 'gate.json').read_text(encoding='utf-8')
    sbom_path = output / 'sbom.cdx.json'
    raw_sbom = sbom_path.read_text(encoding='utf-8') if sbom_path.is_file() else '{}'
    purls = [row.get('purl', '').split('?', 1)[0] for row in json.loads(raw_sbom).get('components', [])]
    component_found = component is None or component in purls
    secret_redacted = MOCK_TOKEN not in raw_report and MOCK_TOKEN not in raw_sbom
    detected = None
    if expected:
        category, rule_id, path = expected
        detected = any(row['id'] == rule_id and Path(row['path']).name == path
                       for row in report['stages'][category].get('findings', []))
    expected_decision = 'FAIL' if expected else 'PASS'
    expected_blockers = [expected[0]] if expected else []
    return dict(name=name, expected_decision=expected_decision, expected_finding=expected,
                expected_sbom_component=component, decision=report['decision'],
                blockers=report['blockers'], finding_detected=detected,
                sbom_component_found=component_found, secret_redacted=secret_redacted,
                sbom_status=report['stages']['sbom']['status'],
                duration_seconds=report['duration_seconds'],
                stage_seconds={key: value['duration_seconds'] for key, value in report['stages'].items()},
                scanner_versions={key: value['version'] for key, value in report['stages'].items()
                                  if 'version' in value},
                passed=report['decision'] == expected_decision and report['blockers'] == expected_blockers
                and detected is not False and component_found and secret_redacted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/security_gate_benchmark.json')
    parser.add_argument('--skip-db-update', action='store_true', help='use an existing Trivy vulnerability DB')
    args = parser.parse_args()
    policy = read_policy(CONFIG / 'policy.json')
    with tempfile.TemporaryDirectory(prefix='dt074-benchmark-') as scratch:
        work = Path(scratch)
        cases = [evaluate_case(name, *definition, work / name, work / f'{name}-out', policy,
                               args.skip_db_update) for name, definition in fixtures().items()]
        trivy = scanner_json(['trivy', 'version', '--format', 'json'], work, 30)
    positive = [case for case in cases if case['expected_finding']]
    clean = [case for case in cases if case['expected_decision'] == 'PASS']
    detected = sum(case['finding_detected'] for case in positive)
    false_blocks = sum(case['decision'] == 'FAIL' for case in clean)
    times = [case['duration_seconds'] for case in cases]
    result = dict(created_utc=datetime.now(timezone.utc).isoformat(), platform=platform.system(),
                  python=platform.python_version(), trivy=trivy, skip_db_update=args.skip_db_update,
                  expected_findings=len(positive), detected_findings=detected, detection_coverage=detected / len(positive),
                  expected_pass_cases=len(clean), false_blocks=false_blocks, false_block_rate=false_blocks / len(clean),
                  errors=sum(case['decision'] == 'ERROR' for case in cases),
                  median_gate_seconds=median(times), min_gate_seconds=min(times), max_gate_seconds=max(times),
                  passed=all(case['passed'] for case in cases), cases=cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(f'Benchmark: {args.output}', flush=True)
    return int(not result['passed'])


if __name__ == '__main__':
    raise SystemExit(main())
