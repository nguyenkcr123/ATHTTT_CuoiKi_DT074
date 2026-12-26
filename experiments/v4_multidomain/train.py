"""Train DT074 V4 models and baselines on the frozen V4 multi-domain split (3 seeds).

Models trained on the exact same train/validation split:
1. token_lr: Token TF-IDF + LogisticRegression
2. char_svm: Char TF-IDF + LinearSVC
3. stage1_lr_sec: Calibrated Token TF-IDF + V4 Lexical Security Features LR (Cascade Stage 1)
4. textcnn_baseline: Kim (2014) / V3 TextCNN architecture (512 tokens head+tail)
5. v4_line_attn: Proposed Hierarchical LineAttnNet (Line-MIL + Aux CWE + Pairwise Margin Loss + Temp Scaling)
6. v4_selective_cascade: Calibrated Stage-1 LR -> LineAttnNet uncertainty-aware cascade

All hyperparameters, thresholds, temperatures, and cascade gates are selected strictly on validation
and saved to results/frozen_v4.json before any test evaluation occurs.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models import TextCNN
from experiments.v4_multidomain.model import (
    LineAttnNet,
    MAX_LINES,
    MAX_LINE_TOKS,
    apply_temperature,
    build_vocab,
    encode_lines_batch,
    fit_temperature,
)
from experiments.v4_multidomain.preprocess import security_features_v4, space_tokens

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
MODELS = HERE / 'models'
RESULTS = HERE / 'results'
SEEDS = [42, 123, 2026]
THRESHOLDS = np.linspace(0.05, 0.95, 61)


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def select_threshold(y, p):
    best = max((f1_score(y, p >= t, zero_division=0), -abs(t - 0.5), float(t)) for t in THRESHOLDS)
    return best[2], best[0]


def domain_macro_f1(y, p, domains, threshold):
    scores = []
    for d in sorted(set(domains)):
        idx = [i for i, dom in enumerate(domains) if dom == d]
        scores.append(f1_score(y[idx], p[idx] >= threshold, zero_division=0))
    return float(np.mean(scores))


def build_representations(train_rows, val_rows):
    train_codes = [r['code'] for r in train_rows]
    val_codes = [r['code'] for r in val_rows]

    word_vec = TfidfVectorizer(
        tokenizer=space_tokens, token_pattern=None, lowercase=False,
        ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True, dtype=np.float32,
    )
    char_vec = TfidfVectorizer(
        analyzer='char', ngram_range=(3, 5), min_df=3, max_features=45000, sublinear_tf=True, dtype=np.float32,
    )
    scaler = StandardScaler()

    tr_w = word_vec.fit_transform(train_codes)
    va_w = word_vec.transform(val_codes)
    tr_c = char_vec.fit_transform(train_codes)
    va_c = char_vec.transform(val_codes)
    tr_s = scaler.fit_transform(security_features_v4(train_codes)).astype(np.float32)
    va_s = scaler.transform(security_features_v4(val_codes)).astype(np.float32)

    tr_ws = sparse.hstack([tr_w, sparse.csr_matrix(tr_s * 0.15)], format='csr')
    va_ws = sparse.hstack([va_w, sparse.csr_matrix(va_s * 0.15)], format='csr')

    vocab = build_vocab(train_rows, max_vocab=20000)
    cwe_labels = sorted({r['cwe_class'] for r in train_rows})
    cwe_to_idx = {c: i for i, c in enumerate(cwe_labels)}

    rep = {
        'word': word_vec,
        'char': char_vec,
        'scaler': scaler,
        'vocab': vocab,
        'cwe_labels': cwe_labels,
        'cwe_to_idx': cwe_to_idx,
    }
    joblib.dump(rep, MODELS / 'representations.joblib')
    return rep, (tr_w, va_w, tr_c, va_c, tr_ws, va_ws)


def fit_linear_models(seed, matrices, y_tr, y_va, domains_tr):
    tr_w, va_w, tr_c, va_c, tr_ws, va_ws = matrices
    # Upweight minority domain (Juliet) slightly so linear boundaries respect both domains.
    dom_counts = {d: sum(1 for x in domains_tr if x == d) for d in set(domains_tr)}
    max_dom = max(dom_counts.values())
    dom_weights = np.array([min(2.0, np.sqrt(max_dom / dom_counts[d])) for d in domains_tr], dtype=np.float64)

    out_models = {}
    val_preds = {}
    meta = {}

    for name, Xtr, Xva, use_weights in [
        ('token_lr', tr_w, va_w, False),
        ('char_svm', tr_c, va_c, False),
        ('stage1_lr_sec', tr_ws, va_ws, True),
    ]:
        best = None
        for c in (0.5, 1.0, 4.0):
            if name == 'char_svm':
                est = LinearSVC(C=c, class_weight='balanced', dual='auto', max_iter=5000, random_state=seed)
            else:
                est = LogisticRegression(C=c, class_weight='balanced', solver='liblinear', max_iter=500, random_state=seed)
            if use_weights:
                est.fit(Xtr, y_tr, sample_weight=dom_weights)
            else:
                est.fit(Xtr, y_tr)
            raw_logits = est.decision_function(Xva)
            p_raw = expit(raw_logits)
            thr, f1 = select_threshold(y_va, p_raw)
            ap = float(average_precision_score(y_va, p_raw))
            cand = (f1, ap, c, thr, est, raw_logits)
            if best is None or (f1, ap) > (best[0], best[1]):
                best = cand
        f1, ap, best_c, thr, est, raw_logits = best
        temp = fit_temperature(raw_logits, y_va) if name == 'stage1_lr_sec' else 1.0
        p_cal = apply_temperature(raw_logits, temp)
        thr_cal, f1_cal = select_threshold(y_va, p_cal)
        out_models[name] = est
        val_preds[name] = {'logits': raw_logits.astype(np.float64), 'probs': p_cal.astype(np.float64)}
        meta[name] = {
            'C': best_c, 'temperature': temp, 'threshold': thr_cal,
            'val_f1': float(f1_cal), 'val_ap': float(ap),
        }
        print(f'  [seed {seed}] {name}: C={best_c}, T={temp:.3f}, val_f1={f1_cal:.4f}, thr={thr_cal:.3f}', flush=True)
    return out_models, val_preds, meta


def preencode_dataset(rows, vocab):
    """Pre-encode all records once per split to make CPU epochs fast."""
    encoded = []
    for r in rows:
        x, mask, _ = encode_lines_batch([r['lines']], vocab, max_lines=MAX_LINES, max_toks=MAX_LINE_TOKS)
        encoded.append((x[0], mask[0]))
    return encoded


def collate_subset(encoded, indices, y_arr, cwe_arr, dom_w_arr):
    max_l = max(encoded[i][0].shape[0] for i in indices)
    b = len(indices)
    x = np.zeros((b, max_l, MAX_LINE_TOKS), dtype=np.int64)
    mask = np.zeros((b, max_l), dtype=np.bool_)
    for pos, idx in enumerate(indices):
        xi, mi = encoded[idx]
        l = xi.shape[0]
        x[pos, :l] = xi
        mask[pos, :l] = mi
    return (
        torch.from_numpy(x),
        torch.from_numpy(mask),
        torch.tensor(y_arr[indices], dtype=torch.float32),
        torch.tensor(cwe_arr[indices], dtype=torch.long),
        torch.tensor(dom_w_arr[indices], dtype=torch.float32),
    )


def infer_line_attn(net, encoded, batch_size=128):
    net.eval()
    logits_all, cwe_all = [], []
    n = len(encoded)
    dummy_y = np.zeros(n, dtype=np.float32)
    dummy_c = np.zeros(n, dtype=np.int64)
    dummy_w = np.ones(n, dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            idxs = list(range(start, min(n, start + batch_size)))
            x, m, _, _, _ = collate_subset(encoded, idxs, dummy_y, dummy_c, dummy_w)
            out = net(x, m)
            logits_all.append(out['logit'].numpy())
            cwe_all.append(out['cwe_logits'].argmax(dim=-1).numpy())
    return np.concatenate(logits_all).astype(np.float64), np.concatenate(cwe_all).astype(np.int64)


def train_line_attn(seed, train_rows, val_rows, tr_enc, va_enc, rep, epochs=8, batch_size=64):
    torch.set_num_threads(8)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    y_tr = np.array([r['label'] for r in train_rows], dtype=np.float32)
    y_va = np.array([r['label'] for r in val_rows], dtype=np.int64)
    cwe_tr = np.array([rep['cwe_to_idx'][r['cwe_class']] for r in train_rows], dtype=np.int64)
    domains_tr = [r['domain'] for r in train_rows]
    domains_va = [r['domain'] for r in val_rows]

    dom_counts = {d: sum(1 for x in domains_tr if x == d) for d in set(domains_tr)}
    max_dom = max(dom_counts.values())
    dom_w_tr = np.array([min(2.2, np.sqrt(max_dom / dom_counts[d])) for d in domains_tr], dtype=np.float32)

    # Index exact Juliet (bad, good) pairs for pairwise margin loss
    pair_bad = defaultdict(list)
    pair_good = defaultdict(list)
    for i, r in enumerate(train_rows):
        if r['pair_id']:
            if r['label'] == 1:
                pair_bad[r['pair_id']].append(i)
            else:
                pair_good[r['pair_id']].append(i)
    valid_pairs = [(b, g) for pid in pair_bad if pid in pair_good for b in pair_bad[pid] for g in pair_good[pid]]
    print(f'  [seed {seed}] LineAttnNet train pairs: {len(valid_pairs)}', flush=True)

    net = LineAttnNet(vocab_size=len(rep['vocab']) + 2, num_cwes=len(rep['cwe_labels']))
    opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)

    pos_weight = torch.tensor([(len(y_tr) - y_tr.sum()) / max(1.0, y_tr.sum())], dtype=torch.float32)
    best_score = (-1.0, -1.0)
    best_state = None
    best_epoch = 1
    history = []

    n = len(train_rows)
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        net.train()
        order = rng.permutation(n)
        losses = []
        pair_cursor = 0
        pair_order = rng.permutation(len(valid_pairs)) if valid_pairs else np.array([], dtype=np.int64)

        for start in range(0, n, batch_size):
            idxs = order[start:start + batch_size].tolist()
            # Append 4 paired (bad, good) examples per batch so pairwise margin loss acts every step
            pair_offsets = []
            if len(valid_pairs):
                for _ in range(4):
                    b_idx, g_idx = valid_pairs[pair_order[pair_cursor % len(valid_pairs)]]
                    pair_cursor += 1
                    pair_offsets.append((len(idxs), len(idxs) + 1))
                    idxs.extend([b_idx, g_idx])

            x, m, yb, cb, wb = collate_subset(tr_enc, idxs, y_tr, cwe_tr, dom_w_tr)
            opt.zero_grad()
            out = net(x, m)

            loss_file = (F.binary_cross_entropy_with_logits(out['file_logit'], yb, pos_weight=pos_weight, reduction='none') * wb).mean()
            loss_mil = (F.binary_cross_entropy_with_logits(out['mil_logit'], yb, pos_weight=pos_weight, reduction='none') * wb).mean()
            loss_cwe = F.cross_entropy(out['cwe_logits'], cb)

            loss_pair = torch.tensor(0.0)
            if pair_offsets:
                b_pos = [p[0] for p in pair_offsets]
                g_pos = [p[1] for p in pair_offsets]
                diff = out['logit'][b_pos] - out['logit'][g_pos]
                loss_pair = F.softplus(2.2 - diff).mean()

            loss = loss_file + 0.35 * loss_mil + 0.25 * loss_cwe + 0.45 * loss_pair
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            opt.step()
            losses.append(float(loss.detach()))

        sched.step()
        val_logits, val_cwe_pred = infer_line_attn(net, va_enc)
        val_probs = expit(val_logits)
        thr, ov_f1 = select_threshold(y_va, val_probs)
        dm_f1 = domain_macro_f1(y_va, val_probs, domains_va, thr)
        ap = float(average_precision_score(y_va, val_probs))
        history.append({
            'epoch': epoch, 'train_loss': float(np.mean(losses)),
            'val_f1': float(ov_f1), 'val_domain_macro_f1': float(dm_f1), 'val_ap': ap,
        })
        print(f'  [seed {seed}] LineAttn epoch {epoch}/{epochs}: loss={np.mean(losses):.4f} val_f1={ov_f1:.4f} dom_macro_f1={dm_f1:.4f}', flush=True)
        if (dm_f1, ov_f1) > best_score:
            best_score = (dm_f1, ov_f1)
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            best_epoch = epoch

    net.load_state_dict(best_state)
    val_logits, _ = infer_line_attn(net, va_enc)
    temp = fit_temperature(val_logits, y_va)
    val_probs = apply_temperature(val_logits, temp)
    thr, val_f1 = select_threshold(y_va, val_probs)
    dm_f1 = domain_macro_f1(y_va, val_probs, domains_va, thr)
    elapsed = time.perf_counter() - t0
    print(f'  [seed {seed}] LineAttn best epoch={best_epoch}, T={temp:.3f}, val_f1={val_f1:.4f}, dom_macro_f1={dm_f1:.4f} ({elapsed:.1f}s)', flush=True)

    return net, {
        'best_epoch': best_epoch, 'temperature': temp, 'threshold': thr,
        'val_f1': float(val_f1), 'val_domain_macro_f1': float(dm_f1),
        'train_seconds': round(elapsed, 2), 'history': history,
    }, val_logits, val_probs


def select_cascade_gate(p_stage1, p_nn, y_va, domains_va, nn_threshold):
    """Select uncertainty-aware cascade [low, high] on validation preserving both domains."""
    base_overall = f1_score(y_va, p_nn >= nn_threshold, zero_division=0)
    dom_idx = {d: [i for i, dom in enumerate(domains_va) if dom == d] for d in sorted(set(domains_va))}
    base_dom = {d: f1_score(y_va[idx], p_nn[idx] >= nn_threshold, zero_division=0) for d, idx in dom_idx.items()}

    lows = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22, 0.26, 0.30]
    highs = [0.70, 0.74, 0.78, 0.82, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98]

    candidates = []
    for lo in lows:
        for hi in highs:
            if lo >= hi:
                continue
            hard = (p_stage1 > lo) & (p_stage1 < hi)
            # Calibrated probability output: keep calibrated p_stage1 for early exits!
            p_cas = np.where(hard, p_nn, p_stage1)
            thr, ov_f1 = select_threshold(y_va, p_cas)
            dom_f1s = {d: f1_score(y_va[idx], p_cas[idx] >= thr, zero_division=0) for d, idx in dom_idx.items()}
            nn_frac = float(np.mean(hard))
            ok = (
                ov_f1 >= base_overall - 0.0025
                and dom_f1s.get('owasp11', 1.0) >= base_dom.get('owasp11', 0.0) - 0.0025
                and dom_f1s.get('juliet', 1.0) >= base_dom.get('juliet', 0.0) - 0.0060
            )
            candidates.append({
                'low': lo, 'high': hi, 'threshold': thr, 'nn_fraction': nn_frac,
                'val_f1': float(ov_f1), 'val_domain_f1': {k: float(v) for k, v in dom_f1s.items()},
                'meets_constraints': bool(ok),
            })

    valid = [c for c in candidates if c['meets_constraints']]
    if valid:
        chosen = min(valid, key=lambda c: (c['nn_fraction'], -c['val_f1']))
    else:
        chosen = max(candidates, key=lambda c: (c['val_f1'], -c['nn_fraction']))
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=8)
    args = parser.parse_args()

    MODELS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    frozen_path = RESULTS / 'frozen_v4.json'
    if frozen_path.exists():
        print('V4 already trained and frozen; refusing to overwrite:', frozen_path)
        return

    train_rows = load_jsonl(DATA / 'train.jsonl')
    val_rows = load_jsonl(DATA / 'validation.jsonl')
    y_tr = np.array([r['label'] for r in train_rows], dtype=np.int64)
    y_va = np.array([r['label'] for r in val_rows], dtype=np.int64)
    domains_tr = [r['domain'] for r in train_rows]
    domains_va = [r['domain'] for r in val_rows]

    print(f'Loaded V4 train={len(train_rows)}, val={len(val_rows)}', flush=True)
    rep, matrices = build_representations(train_rows, val_rows)
    tr_enc = preencode_dataset(train_rows, rep['vocab'])
    va_enc = preencode_dataset(val_rows, rep['vocab'])

    train_codes = [r['code'] for r in train_rows]
    val_codes = [r['code'] for r in val_rows]

    per_seed = {}
    ens_val_probs = defaultdict(list)
    ens_val_logits = defaultdict(list)

    for seed in SEEDS:
        print(f'\n=== Training V4 seed {seed} ===', flush=True)
        seed_dir = MODELS / f'seed{seed}'
        seed_dir.mkdir(parents=True, exist_ok=True)

        lin_models, lin_val, lin_meta = fit_linear_models(seed, matrices, y_tr, y_va, domains_tr)
        joblib.dump(lin_models, seed_dir / 'linear_models.joblib')

        # Baseline TextCNN (Kim 2014 / V3 architecture) on the exact same V4 multi-domain split
        cnn = TextCNN(seed=seed, epochs=args.epochs, length=512, vocab_size=16000)
        cnn_info = cnn.fit(train_codes, y_tr.tolist(), val_codes, y_va.tolist())
        cnn.save(seed_dir / 'textcnn_baseline.pt')
        cnn_val_p = cnn.predict_scores(val_codes)
        print(f'  [seed {seed}] textcnn_baseline: val_f1={cnn_info["validation_f1"]:.4f} ({cnn_info["search_seconds"]:.1f}s)', flush=True)

        # Proposed LineAttnNet
        net, la_meta, la_logits, la_probs = train_line_attn(
            seed, train_rows, val_rows, tr_enc, va_enc, rep, epochs=args.epochs,
        )
        torch.save({
            'state_dict': net.state_dict(),
            'vocab_size': len(rep['vocab']) + 2,
            'num_cwes': len(rep['cwe_labels']),
            'temperature': la_meta['temperature'],
            'threshold': la_meta['threshold'],
            'seed': seed,
        }, seed_dir / 'line_attn.pt')

        gate = select_cascade_gate(lin_val['stage1_lr_sec']['probs'], la_probs, y_va, domains_va, la_meta['threshold'])
        print(f'  [seed {seed}] cascade gate: [{gate["low"]:.2f}, {gate["high"]:.2f}] nn_frac={gate["nn_fraction"]:.3f} val_f1={gate["val_f1"]:.4f}', flush=True)

        per_seed[str(seed)] = {
            'token_lr': lin_meta['token_lr'],
            'char_svm': lin_meta['char_svm'],
            'stage1_lr_sec': lin_meta['stage1_lr_sec'],
            'textcnn_baseline': {
                'threshold': float(cnn.threshold),
                'val_f1': float(cnn_info['validation_f1']),
                'val_ap': float(cnn_info['validation_pr_auc']),
                'train_seconds': round(float(cnn_info['search_seconds']), 2),
            },
            'v4_line_attn': la_meta,
            'v4_selective_cascade': gate,
        }

        ens_val_probs['token_lr'].append(lin_val['token_lr']['probs'])
        ens_val_probs['char_svm'].append(lin_val['char_svm']['probs'])
        ens_val_probs['stage1_lr_sec'].append(lin_val['stage1_lr_sec']['probs'])
        ens_val_logits['stage1_lr_sec'].append(lin_val['stage1_lr_sec']['logits'])
        ens_val_probs['textcnn_baseline'].append(cnn_val_p)
        ens_val_probs['v4_line_attn'].append(la_probs)
        ens_val_logits['v4_line_attn'].append(la_logits)

    # Fit ensemble temperatures and thresholds strictly on validation
    ensemble = {}
    for name in ('token_lr', 'char_svm', 'textcnn_baseline'):
        p_mean = np.mean(ens_val_probs[name], axis=0)
        thr, f1 = select_threshold(y_va, p_mean)
        ensemble[name] = {'threshold': thr, 'val_f1': float(f1)}

    s1_logits_mean = np.mean(ens_val_logits['stage1_lr_sec'], axis=0)
    s1_temp = fit_temperature(s1_logits_mean, y_va)
    s1_p_ens = apply_temperature(s1_logits_mean, s1_temp)
    s1_thr, s1_f1 = select_threshold(y_va, s1_p_ens)
    ensemble['stage1_lr_sec'] = {'temperature': s1_temp, 'threshold': s1_thr, 'val_f1': float(s1_f1)}

    la_logits_mean = np.mean(ens_val_logits['v4_line_attn'], axis=0)
    la_temp = fit_temperature(la_logits_mean, y_va)
    la_p_ens = apply_temperature(la_logits_mean, la_temp)
    la_thr, la_f1 = select_threshold(y_va, la_p_ens)
    ensemble['v4_line_attn'] = {'temperature': la_temp, 'threshold': la_thr, 'val_f1': float(la_f1)}

    ens_gate = select_cascade_gate(s1_p_ens, la_p_ens, y_va, domains_va, la_thr)
    ensemble['v4_selective_cascade'] = ens_gate

    frozen = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'seeds': SEEDS,
        'epochs': args.epochs,
        'max_lines': MAX_LINES,
        'max_line_toks': MAX_LINE_TOKS,
        'cwe_labels': rep['cwe_labels'],
        'per_seed': per_seed,
        'ensemble': ensemble,
    }
    frozen_path.write_text(json.dumps(frozen, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\n=== Frozen V4 Ensemble Validation Summary ===')
    print(json.dumps(ensemble, indent=2))


if __name__ == '__main__':
    main()
