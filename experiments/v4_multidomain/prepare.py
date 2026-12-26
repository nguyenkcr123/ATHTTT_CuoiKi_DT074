"""Build audited, line-preserving, group-disjoint multi-domain Java datasets for DT074 V4.

Sources (read-only from existing pinned archives):
- NIST SARD Juliet Java v1.3 (flows 01-03): intraprocedural Java methods with exact (bad, good) pairs.
- OWASP Benchmark Java 1.1: servlet Java files with helper context.
- OWASP Benchmark Java 1.2: external holdout deduplicated against all V4 train/val hashes & templates.

Splits use a fresh seed (202612) and union-find over (source family, template_sha256) so no
group, normalized code hash, or literal-abstracted template crosses train/validation/test.
"""
import csv
import hashlib
import io
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.preprocessing import methods
from experiments.v4_multidomain.preprocess import digest, normalize_multiline, template_key

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
SPLIT_SEED = 202612

JULIET_ZIP = ROOT / 'data/raw/juliet_java_1_3.zip'
OWASP11_ZIP = ROOT / 'experiments/v3_ast/data/owasp_1_1final.zip'
OWASP12_ZIP = ROOT / 'data/raw/owasp_java.zip'

# Top CWE classes tracked by auxiliary multi-task head; remaining CWEs map to 'other'.
TARGET_CWES = [
    '22', '78', '79', '89', '90', '129', '190', '191',
    '327', '328', '330', '369', '400', '501', '614', '643',
]


def cwe_bucket(cwe_str):
    c = str(cwe_str).strip()
    return c if c in TARGET_CWES else 'other'


def make_record(domain, uid, raw_code, label, group, cwe, pair_id=''):
    flat, lines = normalize_multiline(raw_code)
    if not flat or not lines:
        return None
    return {
        'id': uid,
        'domain': domain,
        'label': int(label),
        'cwe': str(cwe),
        'cwe_class': cwe_bucket(cwe),
        'group': f'{domain}:{group}',
        'pair_id': pair_id,
        'code': flat,
        'lines': [[ln, toks] for ln, toks in lines],
        'code_sha256': digest(flat),
        'template_sha256': template_key(flat),
    }


def extract_juliet():
    rows = []
    with zipfile.ZipFile(JULIET_ZIP) as z:
        for member in sorted(z.namelist()):
            if not re.search(r'_0[123]\.java$', member) or '/testcases/' not in member:
                continue
            raw = z.read(member).decode('utf-8', errors='replace')
            ms = methods(raw)
            bad = [m for m in ms if m[0] == 'bad']
            good = [m for m in ms if m[0].startswith('good') and not re.search(r'\bgood\w*\s*\(', m[2])]
            if not bad or not good:
                continue
            family = re.sub(r'_0[123]\.java$', '', Path(member).name)
            cwe_match = re.search(r'CWE(\d+)', member)
            cwe = cwe_match.group(1) if cwe_match else 'unknown'
            file_pair_id = Path(member).stem
            for m in bad + good:
                if len(m[2].strip()) < 12:
                    continue
                rec = make_record(
                    'juliet',
                    f'juliet:{Path(member).stem}::{m[0]}',
                    m[1],
                    m[0] == 'bad',
                    family,
                    cwe,
                    pair_id=f'juliet:{file_pair_id}',
                )
                if rec:
                    rows.append(rec)
    print(f'Extracted juliet raw methods: {len(rows)}', flush=True)
    return rows


def extract_owasp(zip_path, csv_suffix, domain):
    rows = []
    with zipfile.ZipFile(zip_path) as z:
        csv_name = next(n for n in z.namelist() if n.endswith(csv_suffix))
        truths = {}
        for row in csv.reader(io.StringIO(z.read(csv_name).decode('utf-8-sig'), newline='')):
            if len(row) >= 4 and row[0].startswith('BenchmarkTest'):
                truths[row[0]] = (row[2].strip().lower() == 'true', row[3].strip())
        for member in sorted(z.namelist()):
            if not member.endswith('.java') or '/testcode/' not in member:
                continue
            stem = Path(member).stem
            if stem not in truths:
                continue
            raw = z.read(member).decode('utf-8', errors='replace')
            label, cwe = truths[stem]
            rec = make_record(domain, f'{domain}:{stem}', raw, label, stem, cwe, pair_id='')
            if rec:
                rows.append(rec)
    print(f'Extracted {domain} raw files: {len(rows)}', flush=True)
    return rows


def dedup_and_union_groups(rows):
    by_hash = defaultdict(list)
    for r in rows:
        by_hash[r['code_sha256']].append(r)
    conflicts = {h for h, items in by_hash.items() if len({x['label'] for x in items}) > 1}
    kept = [items[0] for h, items in sorted(by_hash.items()) if h not in conflicts]

    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for h, items in by_hash.items():
        if h in conflicts:
            continue
        for r in items:
            union('g:' + r['group'], 't:' + r['template_sha256'])
            if r['pair_id']:
                union('g:' + r['group'], 'p:' + r['pair_id'])

    for r in kept:
        r['merged_group'] = find('g:' + r['group'])
    return kept, {
        'raw_count': len(rows),
        'kept_count': len(kept),
        'conflicts_removed': len(conflicts),
        'duplicates_removed': len(rows) - len(kept),
        'merged_groups': len({r['merged_group'] for r in kept}),
    }


def split_domain(rows, seed):
    idx = np.arange(len(rows))
    y = np.array([r['label'] for r in rows])
    g = np.array([r['merged_group'] for r in rows])
    tv_idx, te_idx = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(idx, y, g))
    tr_rel, va_rel = next(
        StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed + 1).split(tv_idx, y[tv_idx], g[tv_idx])
    )
    tr_idx, va_idx = tv_idx[tr_rel], tv_idx[va_rel]
    return [rows[i] for i in tr_idx], [rows[i] for i in va_idx], [rows[i] for i in te_idx]


def write_jsonl(path, rows):
    with path.open('w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_disjoint(train, val, test):
    for key in ('id', 'code_sha256', 'template_sha256', 'merged_group'):
        s_tr = {r[key] for r in train}
        s_va = {r[key] for r in val}
        s_te = {r[key] for r in test}
        assert not (s_tr & s_va), f'Leakage train-val on {key}'
        assert not (s_tr & s_te), f'Leakage train-test on {key}'
        assert not (s_va & s_te), f'Leakage val-test on {key}'


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    manifest_path = DATA / 'manifest.json'
    if manifest_path.exists():
        print('V4 data already prepared; refusing to overwrite frozen split:', manifest_path)
        return

    jul_raw = extract_juliet()
    o11_raw = extract_owasp(OWASP11_ZIP, 'expectedresults-1.1.csv', 'owasp11')
    o12_raw = extract_owasp(OWASP12_ZIP, 'expectedresults-1.2.csv', 'owasp12')

    # Dedup & union groups jointly across Juliet + OWASP 1.1 so cross-domain duplicates cannot leak.
    combined, stats = dedup_and_union_groups(jul_raw + o11_raw)
    jul_kept = [r for r in combined if r['domain'] == 'juliet']
    o11_kept = [r for r in combined if r['domain'] == 'owasp11']

    # Split each domain separately, then check cross-domain disjointness of merged_group.
    j_tr, j_va, j_te = split_domain(jul_kept, SPLIT_SEED)
    o_tr, o_va, o_te = split_domain(o11_kept, SPLIT_SEED + 10)

    train = j_tr + o_tr
    val = j_va + o_va
    test = j_te + o_te

    # Ensure zero cross-domain group/template collision if any group spanned both domains.
    tr_keys = {r['merged_group'] for r in train} | {r['template_sha256'] for r in train}
    va_keys = {r['merged_group'] for r in val} | {r['template_sha256'] for r in val}
    val = [r for r in val if r['merged_group'] not in tr_keys and r['template_sha256'] not in tr_keys]
    used_tv = tr_keys | {r['merged_group'] for r in val} | {r['template_sha256'] for r in val}
    test = [r for r in test if r['merged_group'] not in used_tv and r['template_sha256'] not in used_tv]
    verify_disjoint(train, val, test)

    # External holdout OWASP 1.2: drop anything matching train/val hashes or templates.
    o12_kept, o12_stats = dedup_and_union_groups(o12_raw)
    tv_hashes = {r['code_sha256'] for r in train + val}
    tv_templates = {r['template_sha256'] for r in train + val}
    o12_holdout = [
        r for r in o12_kept
        if r['code_sha256'] not in tv_hashes and r['template_sha256'] not in tv_templates
    ]

    hashes = {
        'train.jsonl': write_jsonl(DATA / 'train.jsonl', train),
        'validation.jsonl': write_jsonl(DATA / 'validation.jsonl', val),
        'test.jsonl': write_jsonl(DATA / 'test.jsonl', test),
        'owasp12_holdout.jsonl': write_jsonl(DATA / 'owasp12_holdout.jsonl', o12_holdout),
    }

    def summarize(rows):
        by_pair = defaultdict(set)
        for r in rows:
            if r['pair_id']:
                by_pair[r['pair_id']].add(r['label'])
        return {
            'total': len(rows),
            'by_domain': dict(Counter(r['domain'] for r in rows)),
            'by_label': dict(Counter(str(r['label']) for r in rows)),
            'juliet_pairs': sum(1 for labels in by_pair.values() if labels == {0, 1}),
        }

    manifest = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'split_seed': SPLIT_SEED,
        'target_cwes': TARGET_CWES,
        'sources': {
            'juliet_zip': {'path': str(JULIET_ZIP.relative_to(ROOT)), 'sha256': hashlib.sha256(JULIET_ZIP.read_bytes()).hexdigest()},
            'owasp11_zip': {'path': str(OWASP11_ZIP.relative_to(ROOT)), 'sha256': hashlib.sha256(OWASP11_ZIP.read_bytes()).hexdigest()},
            'owasp12_zip': {'path': str(OWASP12_ZIP.relative_to(ROOT)), 'sha256': hashlib.sha256(OWASP12_ZIP.read_bytes()).hexdigest()},
        },
        'dedup_stats': stats,
        'owasp12_dedup_stats': o12_stats,
        'partitions': {
            'train': summarize(train),
            'validation': summarize(val),
            'test': summarize(test),
            'owasp12_holdout': summarize(o12_holdout),
        },
        'disjoint_verified': True,
        'files_sha256': hashes,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(manifest['partitions'], indent=2))
    print('Wrote V4 manifest:', manifest_path)


if __name__ == '__main__':
    main()
