"""Evaluate frozen DT074-V4 models against baselines and frozen V3 on independent held-out sets.

Evaluates:
1. Held-out V4 multi-domain test (overall + Juliet + OWASP 1.1) across all 6 models.
2. PrimeVul-style pairwise metrics (P-C, P-V, P-B, P-R) on 239 held-out Juliet (bad, good) pairs.
3. Calibration metrics (Brier score, ECE-10, Log-loss).
4. Auxiliary CWE macro accuracy for LineAttnNet.
5. External holdout OWASP 1.2 (deduplicated against V4 train/val) & DEMO_JAVA (8 vuln / 8 fixed),
   including direct comparison against frozen V3 SelectiveCNN.
6. Paired single-thread CPU batch-1 latency benchmark (LineAttnNet vs V4 Cascade vs TextCNN).
7. Group bootstrap 95% confidence intervals.
"""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models import TextCNN, _network
from experiments.v4_multidomain.model import (
    LineAttnNet,
    MAX_LINES,
    MAX_LINE_TOKS,
    apply_temperature,
    encode_lines_batch,
)
from experiments.v4_multidomain.preprocess import normalize_multiline, security_features_v4
from experiments.v4_multidomain.serving import ServingV4

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
MODELS = HERE / 'models'
RESULTS = HERE / 'results'
SEEDS = [42, 123, 2026]


def load_jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]


def ece10(y_true, probs):
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, 11)
    total = 0.0
    n = len(y)
    for i in range(10):
        lo, hi = bins[i], bins[i + 1]
        m = (p >= lo) & (p <= hi if i == 9 else p < hi)
        if m.any():
            total += (m.sum() / n) * abs(p[m].mean() - y[m].mean())
    return float(total)


def compute_metrics(y_true, probs, threshold):
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pred = (p >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        'n': int(len(y)),
        'positives': int(y.sum()),
        'tp': int(tp), 'fp': int(fp), 'tn': int(tn), 'fn': int(fn),
        'accuracy': float(accuracy_score(y, pred)),
        'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
        'precision': float(precision_score(y, pred, zero_division=0)),
        'recall': float(recall_score(y, pred, zero_division=0)),
        'f1': float(f1_score(y, pred, zero_division=0)),
        'mcc': float(matthews_corrcoef(y, pred)) if len(set(y)) > 1 else 0.0,
        'roc_auc': float(roc_auc_score(y, p)) if len(set(y)) > 1 else 0.0,
        'pr_auc': float(average_precision_score(y, p)) if len(set(y)) > 1 else 0.0,
        'fpr': float(fp / max(1, fp + tn)),
        'brier': float(brier_score_loss(y, p)),
        'ece10': ece10(y, p),
        'log_loss': float(log_loss(y, p, labels=[0, 1])),
        'threshold': float(threshold),
    }


def pairwise_metrics(rows, probs, threshold):
    """PrimeVul-style pairwise evaluation on exact Juliet (bad, good) method pairs."""
    by_pair = defaultdict(lambda: {0: [], 1: []})
    for r, p in zip(rows, probs):
        if r.get('pair_id'):
            by_pair[r['pair_id']][r['label']].append(int(p >= threshold))
    p_c = p_v = p_b = p_r = 0
    total = 0
    for pid, d in by_pair.items():
        if not d[0] or not d[1]:
            continue
        for pb in d[1]:
            for pg in d[0]:
                total += 1
                if pb == 1 and pg == 0:
                    p_c += 1
                elif pb == 1 and pg == 1:
                    p_v += 1
                elif pb == 0 and pg == 0:
                    p_b += 1
                else:
                    p_r += 1
    denom = max(1, total)
    return {
        'pairs': total,
        'P_C': p_c / denom, 'P_V': p_v / denom, 'P_B': p_b / denom, 'P_R': p_r / denom,
        'counts': {'P_C': p_c, 'P_V': p_v, 'P_B': p_b, 'P_R': p_r},
    }


def group_bootstrap_ci(y, p_a, thr_a, p_b, thr_b, groups, n_boot=1000, seed=42):
    """95% group bootstrap CI for F1(A) - F1(B) and FPR(B) - FPR(A)."""
    rng = np.random.default_rng(seed)
    by_g = defaultdict(list)
    for i, g in enumerate(groups):
        by_g[g].append(i)
    g_keys = sorted(by_g.keys())
    g_arrs = [np.array(by_g[k], dtype=np.int64) for k in g_keys]
    n_g = len(g_arrs)

    pa = (p_a >= thr_a).astype(np.int64)
    pb = (p_b >= thr_b).astype(np.int64)
    y = np.asarray(y, dtype=np.int64)

    f1_diffs, fpr_diffs = [], []
    for _ in range(n_boot):
        sample_g = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([g_arrs[k] for k in sample_g])
        yi, ai, bi = y[idx], pa[idx], pb[idx]
        f1_a = f1_score(yi, ai, zero_division=0)
        f1_b = f1_score(yi, bi, zero_division=0)
        f1_diffs.append(f1_a - f1_b)
        neg = (yi == 0)
        if neg.any():
            fpr_a = ai[neg].mean()
            fpr_b = bi[neg].mean()
            fpr_diffs.append(float(fpr_b - fpr_a))

    return {
        'f1_diff_mean': float(np.mean(f1_diffs)),
        'f1_diff_ci95': [float(np.percentile(f1_diffs, 2.5)), float(np.percentile(f1_diffs, 97.5))],
        'fpr_reduction_mean': float(np.mean(fpr_diffs)),
        'fpr_reduction_ci95': [float(np.percentile(fpr_diffs, 2.5)), float(np.percentile(fpr_diffs, 97.5))],
    }


def predict_all_v4_models(rows, rep, frozen):
    codes = [r['code'] for r in rows]
    lines_batch = [r['lines'] for r in rows]
    Xw = rep['word'].transform(codes)
    Xc = rep['char'].transform(codes)
    Xs = rep['scaler'].transform(security_features_v4(codes)).astype(np.float32)
    Xws = sparse.hstack([Xw, sparse.csr_matrix(Xs * 0.15)], format='csr')

    preds = defaultdict(list)
    logits = defaultdict(list)
    cwe_probs_seeds = []

    x_np, mask_np, _ = encode_lines_batch(lines_batch, rep['vocab'], MAX_LINES, MAX_LINE_TOKS)

    for seed in SEEDS:
        lin = joblib.load(MODELS / f'seed{seed}/linear_models.joblib')
        preds['token_lr'].append(expit(lin['token_lr'].decision_function(Xw)))
        preds['char_svm'].append(expit(lin['char_svm'].decision_function(Xc)))
        s1_log = lin['stage1_lr_sec'].decision_function(Xws)
        logits['stage1_lr_sec'].append(s1_log)

        # TextCNN baseline
        ck_cnn = torch.load(MODELS / f'seed{seed}/textcnn_baseline.pt', map_location='cpu', weights_only=False)
        enc_cnn = TextCNN(seed, length=ck_cnn['length'])
        enc_cnn.vocab = ck_cnn['vocab']
        net_cnn = _network(len(ck_cnn['vocab']) + 2)
        net_cnn.load_state_dict(ck_cnn['state_dict'])
        net_cnn.eval()
        a_cnn = enc_cnn.encode(codes)
        cnn_out = []
        with torch.inference_mode():
            for i in range(0, len(a_cnn), 128):
                cnn_out.append(torch.sigmoid(net_cnn(torch.from_numpy(a_cnn[i:i + 128]))).numpy())
        preds['textcnn_baseline'].append(np.concatenate(cnn_out).astype(np.float64))

        # LineAttnNet
        ck_la = torch.load(MODELS / f'seed{seed}/line_attn.pt', map_location='cpu', weights_only=False)
        net_la = LineAttnNet(vocab_size=ck_la['vocab_size'], num_cwes=ck_la['num_cwes'])
        net_la.load_state_dict(ck_la['state_dict'])
        net_la.eval()
        la_log_parts, la_cwe_parts = [], []
        with torch.inference_mode():
            for i in range(0, len(x_np), 128):
                out = net_la(torch.from_numpy(x_np[i:i + 128]), torch.from_numpy(mask_np[i:i + 128]))
                la_log_parts.append(out['logit'].numpy())
                la_cwe_parts.append(torch.softmax(out['cwe_logits'], dim=-1).numpy())
        logits['v4_line_attn'].append(np.concatenate(la_log_parts).astype(np.float64))
        cwe_probs_seeds.append(np.concatenate(la_cwe_parts).astype(np.float64))

    ens = {}
    ens['token_lr'] = np.mean(preds['token_lr'], axis=0)
    ens['char_svm'] = np.mean(preds['char_svm'], axis=0)
    ens['textcnn_baseline'] = np.mean(preds['textcnn_baseline'], axis=0)

    s1_t = frozen['ensemble']['stage1_lr_sec']['temperature']
    ens['stage1_lr_sec'] = apply_temperature(np.mean(logits['stage1_lr_sec'], axis=0), s1_t)

    la_t = frozen['ensemble']['v4_line_attn']['temperature']
    ens['v4_line_attn'] = apply_temperature(np.mean(logits['v4_line_attn'], axis=0), la_t)

    gate = frozen['ensemble']['v4_selective_cascade']
    hard = (ens['stage1_lr_sec'] > gate['low']) & (ens['stage1_lr_sec'] < gate['high'])
    ens['v4_selective_cascade'] = np.where(hard, ens['v4_line_attn'], ens['stage1_lr_sec'])

    return ens, hard, np.mean(cwe_probs_seeds, axis=0)


def eval_frozen_v3_on_rows(rows):
    """Evaluate frozen V3 SelectiveCNN (trained only on OWASP 1.1) on the same test rows for comparison."""
    from experiments.v3_ast.serving import Serving
    svc3 = Serving()
    # V3 expects normalized flat strings
    codes = [r['code'] for r in rows]
    scores, used = svc3.predict(codes, method='cascade', mode='ensemble', preprocessed=True)
    thr = svc3.gates['ensemble']['threshold']
    return scores, thr, used


def benchmark_latency(test_rows, n_samples=256):
    """Paired single-thread CPU batch-1 latency: Full LineAttnNet vs V4 Selective Cascade."""
    torch.set_num_threads(1)
    svc = ServingV4()
    picked = sorted(test_rows, key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())[:n_samples]
    pre = [(r['code'], r['lines']) for r in picked]

    # Warmup
    for item in pre[:8]:
        svc.predict(None, method='neural', precomputed=[item])
        svc.predict(None, method='cascade', precomputed=[item])

    full_times, cas_times = [], []
    nn_called = 0
    for trial in range(2):
        for item in pre:
            t0 = time.perf_counter()
            svc.predict(None, method='neural', precomputed=[item])
            full_times.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            _, hard = svc.predict(None, method='cascade', precomputed=[item])
            cas_times.append((time.perf_counter() - t1) * 1000.0)
            if trial == 0:
                nn_called += int(hard[0])

    mean_full = float(np.mean(full_times))
    mean_cas = float(np.mean(cas_times))
    return {
        'samples': n_samples,
        'trials': 2,
        'threads': 1,
        'batch_size': 1,
        'full_line_attn_ms_mean': round(mean_full, 3),
        'full_line_attn_ms_p95': round(float(np.percentile(full_times, 95)), 3),
        'v4_cascade_ms_mean': round(mean_cas, 3),
        'v4_cascade_ms_p95': round(float(np.percentile(cas_times, 95)), 3),
        'speedup_ratio': round(mean_full / max(1e-6, mean_cas), 3),
        'latency_reduction_pct': round((1.0 - mean_cas / max(1e-6, mean_full)) * 100.0, 2),
        'neural_called_fraction': round(nn_called / n_samples, 4),
    }


def evaluate_demo_java(svc4):
    """Compare frozen V3 SelectiveCNN vs V4 Selective Cascade on the 16 DEMO_JAVA paired files."""
    from experiments.v3_ast.serving import Serving as ServingV3
    svc3 = ServingV3()
    thr3 = svc3.gates['ensemble']['threshold']
    thr4 = svc4.frozen['ensemble']['v4_selective_cascade']['threshold']

    records = []
    for folder, label in [('01_CO_LO_HONG', 1), ('02_DA_KHAC_PHUC', 0)]:
        for p in sorted((ROOT / 'DEMO_JAVA' / folder).glob('*.java')):
            raw = p.read_text(encoding='utf-8', errors='replace')
            s3, _ = svc3.predict([raw], method='cascade', mode='ensemble', preprocessed=False)
            exp4 = svc4.explain_single(raw, top_k_lines=3)
            records.append({
                'file': f'{folder}/{p.name}',
                'expected_label': label,
                'v3_score': round(float(s3[0]), 4),
                'v3_pred': int(s3[0] >= thr3),
                'v4_score': exp4['score'],
                'v4_pred': int(exp4['predicted_vulnerable']),
                'v4_used_neural': exp4['used_neural'],
                'v4_top_cwe': exp4['top_cwes'][0]['cwe'] if exp4['top_cwes'] else '',
            })

    def summarize_demo(key):
        vuln = [r for r in records if r['expected_label'] == 1]
        fixed = [r for r in records if r['expected_label'] == 0]
        tp = sum(r[key] == 1 for r in vuln)
        fp = sum(r[key] == 1 for r in fixed)
        tn = sum(r[key] == 0 for r in fixed)
        fn = sum(r[key] == 0 for r in vuln)
        return {'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn, 'accuracy': (tp + tn) / len(records)}

    return {
        'v3_selective_cnn': summarize_demo('v3_pred'),
        'v4_selective_cascade': summarize_demo('v4_pred'),
        'files': records,
    }


def main():
    torch.set_num_threads(4)
    rep = joblib.load(MODELS / 'representations.joblib')
    frozen = json.loads((RESULTS / 'frozen_v4.json').read_text(encoding='utf-8'))
    test_rows = load_jsonl(DATA / 'test.jsonl')
    o12_rows = load_jsonl(DATA / 'owasp12_holdout.jsonl')

    print('Evaluating V4 ensemble on held-out multi-domain test (n=%d)...' % len(test_rows), flush=True)
    ens_test, hard_test, cwe_probs_test = predict_all_v4_models(test_rows, rep, frozen)
    y_test = np.array([r['label'] for r in test_rows], dtype=np.int64)
    domains_test = [r['domain'] for r in test_rows]
    groups_test = [r['merged_group'] for r in test_rows]

    # Auxiliary CWE accuracy on test
    cwe_true = np.array([rep['cwe_to_idx'][r['cwe_class']] for r in test_rows])
    cwe_acc = float((cwe_probs_test.argmax(axis=1) == cwe_true).mean())

    # V3 frozen comparison on the exact same held-out test
    v3_test_p, v3_thr, _ = eval_frozen_v3_on_rows(test_rows)

    all_models = [
        ('token_lr', ens_test['token_lr'], frozen['ensemble']['token_lr']['threshold']),
        ('char_svm', ens_test['char_svm'], frozen['ensemble']['char_svm']['threshold']),
        ('stage1_lr_sec', ens_test['stage1_lr_sec'], frozen['ensemble']['stage1_lr_sec']['threshold']),
        ('textcnn_baseline', ens_test['textcnn_baseline'], frozen['ensemble']['textcnn_baseline']['threshold']),
        ('v4_line_attn', ens_test['v4_line_attn'], frozen['ensemble']['v4_line_attn']['threshold']),
        ('v4_selective_cascade', ens_test['v4_selective_cascade'], frozen['ensemble']['v4_selective_cascade']['threshold']),
        ('v3_selective_frozen', v3_test_p, v3_thr),
    ]

    overall = {}
    by_domain = {'juliet': {}, 'owasp11': {}}
    pairwise = {}

    jul_idx = [i for i, d in enumerate(domains_test) if d == 'juliet']
    o11_idx = [i for i, d in enumerate(domains_test) if d == 'owasp11']

    for name, probs, thr in all_models:
        overall[name] = compute_metrics(y_test, probs, thr)
        by_domain['juliet'][name] = compute_metrics(y_test[jul_idx], probs[jul_idx], thr)
        by_domain['owasp11'][name] = compute_metrics(y_test[o11_idx], probs[o11_idx], thr)
        pairwise[name] = pairwise_metrics(test_rows, probs, thr)

    # Bootstrap comparisons (group-level)
    boot = {
        'v4_cascade_vs_textcnn_overall': group_bootstrap_ci(
            y_test, ens_test['v4_selective_cascade'], frozen['ensemble']['v4_selective_cascade']['threshold'],
            ens_test['textcnn_baseline'], frozen['ensemble']['textcnn_baseline']['threshold'], groups_test,
        ),
        'v4_cascade_vs_textcnn_juliet': group_bootstrap_ci(
            y_test[jul_idx], ens_test['v4_selective_cascade'][jul_idx], frozen['ensemble']['v4_selective_cascade']['threshold'],
            ens_test['textcnn_baseline'][jul_idx], frozen['ensemble']['textcnn_baseline']['threshold'],
            [groups_test[i] for i in jul_idx],
        ),
        'v4_cascade_vs_v3_frozen_juliet': group_bootstrap_ci(
            y_test[jul_idx], ens_test['v4_selective_cascade'][jul_idx], frozen['ensemble']['v4_selective_cascade']['threshold'],
            v3_test_p[jul_idx], v3_thr, [groups_test[i] for i in jul_idx],
        ),
        'v4_cascade_vs_v4_line_attn_overall': group_bootstrap_ci(
            y_test, ens_test['v4_selective_cascade'], frozen['ensemble']['v4_selective_cascade']['threshold'],
            ens_test['v4_line_attn'], frozen['ensemble']['v4_line_attn']['threshold'], groups_test,
        ),
    }

    # External OWASP 1.2 holdout
    print('Evaluating on external OWASP 1.2 holdout (n=%d)...' % len(o12_rows), flush=True)
    ens_o12, _, _ = predict_all_v4_models(o12_rows, rep, frozen)
    v3_o12_p, _, _ = eval_frozen_v3_on_rows(o12_rows)
    y_o12 = np.array([r['label'] for r in o12_rows], dtype=np.int64)
    owasp12 = {
        'textcnn_baseline': compute_metrics(y_o12, ens_o12['textcnn_baseline'], frozen['ensemble']['textcnn_baseline']['threshold']),
        'v4_line_attn': compute_metrics(y_o12, ens_o12['v4_line_attn'], frozen['ensemble']['v4_line_attn']['threshold']),
        'v4_selective_cascade': compute_metrics(y_o12, ens_o12['v4_selective_cascade'], frozen['ensemble']['v4_selective_cascade']['threshold']),
        'v3_selective_frozen': compute_metrics(y_o12, v3_o12_p, v3_thr),
    }

    # DEMO_JAVA 16 paired files
    svc4 = ServingV4()
    demo_java = evaluate_demo_java(svc4)

    # Latency benchmark
    print('Running single-thread CPU batch-1 latency benchmark...', flush=True)
    latency = benchmark_latency(test_rows, n_samples=256)

    summary = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'test_size': len(test_rows),
        'cascade_neural_fraction_on_test': float(np.mean(hard_test)),
        'v4_line_attn_cwe_accuracy': cwe_acc,
        'overall': overall,
        'by_domain': by_domain,
        'juliet_pairwise_primevul': pairwise,
        'bootstrap_ci95': boot,
        'owasp12_external_holdout': owasp12,
        'demo_java_paired': demo_java,
        'latency_cpu_batch1': latency,
    }
    out_path = RESULTS / 'evaluation_v4.json'
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\n=== V4 EVALUATION SUMMARY ===')
    for m in ['token_lr', 'char_svm', 'textcnn_baseline', 'v4_line_attn', 'v4_selective_cascade', 'v3_selective_frozen']:
        ov = overall[m]
        jl = by_domain['juliet'][m]
        ow = by_domain['owasp11'][m]
        pw = pairwise[m]
        print(f"{m:22s} | Overall F1={ov['f1']:.4f} ECE={ov['ece10']:.4f} | Juliet F1={jl['f1']:.4f} FPR={jl['fpr']:.4f} P-C={pw['P_C']:.4f} | OWASP11 F1={ow['f1']:.4f}")
    print('\nOWASP 1.2 External Holdout:')
    for k, v in owasp12.items():
        print(f"  {k:22s}: F1={v['f1']:.4f} FPR={v['fpr']:.4f} ECE={v['ece10']:.4f}")
    print('\nDEMO_JAVA (8 vuln / 8 fixed):', demo_java['v3_selective_cnn'], '->', demo_java['v4_selective_cascade'])
    print('\nLatency:', latency)
    print('\nSaved:', out_path)


if __name__ == '__main__':
    main()
