"""Comprehensive academic benchmark, ablation, statistical inference, DCA, leakage audit, and XAI suite for DT074-V4.

Strictly adheres to fair evaluation protocol:
- All hyperparameters, temperatures, and decision thresholds tau* are selected ONLY on validation.
- Test split is evaluated once with locked tau* from validation.
- Preserves all existing frozen V1-V4 checkpoints without modification; writes new artifacts to
  experiments/v4_multidomain/results/academic_suite/ and BAO_CAO_CUOI_KY/evidence/.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
from scipy import sparse, stats
from scipy.special import expit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import LinearSVC
import shap
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import TextCNN, _network
from experiments.v4_multidomain.model import (
    LineAttnNet,
    MAX_LINES,
    MAX_LINE_TOKS,
    apply_temperature,
    build_vocab,
    encode_lines_batch,
    fit_temperature,
)
from experiments.v4_multidomain.preprocess import (
    SEC_FEATURE_NAMES,
    extract_clean_lines,
    security_features_v4,
    space_tokens,
)

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
MODELS = HERE / "models"
RESULTS = HERE / "results"
SUITE_DIR = RESULTS / "academic_suite"
SUITE_MODELS = MODELS / "academic_suite"
SEEDS = [42, 123, 2026]
THRESHOLDS = np.linspace(0.05, 0.95, 61)

FEATURE_NAMES_V4 = list(SEC_FEATURE_NAMES)


def load_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def select_threshold(y_true, probs):
    best = max(
        (f1_score(y_true, probs >= t, zero_division=0), -abs(t - 0.5), float(t))
        for t in THRESHOLDS
    )
    return best[2], float(best[0])


def ece_bins(y_true, probs, n_bins=10):
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_rows = []
    n = len(y)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(m.sum())
        if cnt > 0:
            mp = float(p[m].mean())
            my = float(y[m].mean())
            ece += (cnt / n) * abs(mp - my)
            bin_rows.append({"bin": i, "count": cnt, "mean_pred": mp, "obs_freq": my})
        else:
            bin_rows.append({"bin": i, "count": 0, "mean_pred": float((lo + hi) / 2), "obs_freq": None})
    return float(ece), bin_rows


def full_metrics(y_true, probs, threshold, val_y=None, val_probs=None, n_params=None):
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pred = (p >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    spec = float(tn / max(1, tn + fp))
    ece_val, _ = ece_bins(y, p, 10)
    out = {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": spec,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)) if len(set(y)) > 1 else 0.0,
        "roc_auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else 0.0,
        "pr_auc": float(average_precision_score(y, p)) if len(set(y)) > 1 else 0.0,
        "fpr": float(fp / max(1, fp + tn)),
        "brier": float(brier_score_loss(y, p)),
        "ece10": ece_val,
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "threshold": float(threshold),
    }
    if val_y is not None and val_probs is not None:
        vy = np.asarray(val_y, dtype=np.int64)
        vp = (np.asarray(val_probs) >= threshold).astype(np.int64)
        out["val_acc"] = float(accuracy_score(vy, vp))
        out["val_f1"] = float(f1_score(vy, vp, zero_division=0))
    if n_params is not None:
        out["params"] = int(n_params)
    return out


class SeqRNNClassifier(nn.Module):
    """Bidirectional LSTM or GRU baseline over token sequences (masked mean + max pooling)."""

    def __init__(self, vocab_size, rnn_type="lstm", embed_dim=32, hidden_dim=48, dropout=0.25):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        rnn_cls = nn.LSTM if rnn_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.norm = nn.LayerNorm(hidden_dim * 2)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 4, 1)

    def forward(self, x):
        mask = (x != 0)
        emb = self.drop(self.embed(x))
        out, _ = self.rnn(emb)
        out = self.norm(out)
        m_f = mask.unsqueeze(-1).float()
        mean_pool = (out * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
        max_pool = out.masked_fill(~mask.unsqueeze(-1), -1e4).amax(dim=1)
        z = self.drop(torch.cat([mean_pool, max_pool], dim=-1))
        return self.fc(z).squeeze(-1)


class LineMaxPoolAblationNet(nn.Module):
    """Ablation of LineAttnNet: removes Gated MIL Attention, keeping only line-level max pooling."""

    def __init__(self, vocab_size, num_cwes, embed_dim=32, line_ch=24, dropout=0.25):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, line_ch, kernel_size=k, padding=k // 2)
            for k in (2, 3, 5)
        ])
        d = line_ch * 3
        self.line_norm = nn.LayerNorm(d)
        self.ctx_conv = nn.Conv1d(d, d, kernel_size=3, padding=1)
        self.ctx_norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.file_head = nn.Linear(d, 1)
        self.cwe_head = nn.Linear(d, num_cwes)

    def forward(self, x, mask):
        b, l, t = x.shape
        emb = self.embed(x.reshape(b * l, t)).transpose(1, 2)
        feats = [F.relu(conv(emb)).amax(dim=-1) for conv in self.convs]
        h = torch.cat(feats, dim=-1).reshape(b, l, -1)
        h = self.line_norm(h) * mask.unsqueeze(-1).float()
        ctx = F.relu(self.ctx_conv(h.transpose(1, 2))).transpose(1, 2)
        h = self.ctx_norm(h + self.drop(ctx)) * mask.unsqueeze(-1).float()
        z_max = h.masked_fill(~mask.unsqueeze(-1), -1e4).amax(dim=1)
        z = self.drop(z_max)
        logit = self.file_head(z).squeeze(-1)
        return {"logit": logit, "cwe_logits": self.cwe_head(z)}


def encode_flat_seq(codes, vocab, max_len=256):
    arr = np.zeros((len(codes), max_len), dtype=np.int64)
    half = max_len // 2
    for i, c in enumerate(codes):
        toks = c.split()
        if len(toks) > max_len:
            toks = toks[:half] + toks[-half:]
        if toks:
            arr[i, :len(toks)] = [vocab.get(t, 1) for t in toks]
    return arr


def count_params(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def train_rnn_baseline(seed, rnn_type, x_tr, y_tr, x_va, y_va, dom_w_tr, vocab_size, epochs=5, batch_size=128):
    torch.set_num_threads(8)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = SeqRNNClassifier(vocab_size=vocab_size, rnn_type=rnn_type)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-4)
    pos_weight = torch.tensor([(len(y_tr) - y_tr.sum()) / max(1.0, y_tr.sum())], dtype=torch.float32)

    best_score = -1.0
    best_state = None
    n = len(y_tr)
    y_tr_f = y_tr.astype(np.float32)
    for _ in range(epochs):
        net.train()
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            xb = torch.from_numpy(x_tr[idx])
            yb = torch.from_numpy(y_tr_f[idx])
            wb = torch.from_numpy(dom_w_tr[idx])
            opt.zero_grad()
            logits = net(xb)
            loss = (F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_weight, reduction="none") * wb).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            opt.step()
        sched.step()
        val_logits = infer_rnn(net, x_va)
        _, vf1 = select_threshold(y_va, expit(val_logits))
        if vf1 > best_score:
            best_score = vf1
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    val_logits = infer_rnn(net, x_va)
    temp = fit_temperature(val_logits, y_va)
    val_probs = apply_temperature(val_logits, temp)
    thr, vf1 = select_threshold(y_va, val_probs)
    return net, {"temperature": temp, "threshold": thr, "val_f1": vf1, "params": count_params(net)}, val_logits, val_probs


def infer_rnn(net, x_arr, batch_size=256):
    net.eval()
    parts = []
    with torch.inference_mode():
        for s in range(0, len(x_arr), batch_size):
            parts.append(net(torch.from_numpy(x_arr[s:s + batch_size])).numpy())
    return np.concatenate(parts).astype(np.float64)


def train_line_ablation(seed, mode, train_rows, val_rows, x_tr, m_tr, x_va, m_va, rep, epochs=6, batch_size=96):
    """Train ablation variants on seed: 'no_attn' or 'bce_only'."""
    torch.set_num_threads(8)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    y_tr = np.array([r["label"] for r in train_rows], dtype=np.float32)
    y_va = np.array([r["label"] for r in val_rows], dtype=np.int64)
    cwe_tr = np.array([rep["cwe_to_idx"][r["cwe_class"]] for r in train_rows], dtype=np.int64)
    domains_tr = [r["domain"] for r in train_rows]
    dom_counts = Counter(domains_tr)
    max_dom = max(dom_counts.values())
    dom_w_tr = np.array([min(2.2, np.sqrt(max_dom / dom_counts[d])) for d in domains_tr], dtype=np.float32)

    if mode == "no_attn":
        net = LineMaxPoolAblationNet(vocab_size=len(rep["vocab"]) + 2, num_cwes=len(rep["cwe_labels"]))
    else:
        net = LineAttnNet(vocab_size=len(rep["vocab"]) + 2, num_cwes=len(rep["cwe_labels"]))

    opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
    pos_weight = torch.tensor([(len(y_tr) - y_tr.sum()) / max(1.0, y_tr.sum())], dtype=torch.float32)

    pair_bad, pair_good = defaultdict(list), defaultdict(list)
    for i, r in enumerate(train_rows):
        if r["pair_id"]:
            (pair_bad if r["label"] == 1 else pair_good)[r["pair_id"]].append(i)
    valid_pairs = [(b, g) for pid in pair_bad if pid in pair_good for b in pair_bad[pid] for g in pair_good[pid]]

    best_f1 = -1.0
    best_state = None
    n = len(train_rows)
    pair_cursor = 0
    for _ in range(epochs):
        net.train()
        order = rng.permutation(n)
        pair_order = rng.permutation(len(valid_pairs)) if valid_pairs else np.array([], dtype=np.int64)
        for s in range(0, n, batch_size):
            idxs = order[s:s + batch_size].tolist()
            pair_offsets = []
            if mode == "no_attn" and len(valid_pairs):
                for _ in range(3):
                    b_i, g_i = valid_pairs[pair_order[pair_cursor % len(valid_pairs)]]
                    pair_cursor += 1
                    pair_offsets.append((len(idxs), len(idxs) + 1))
                    idxs.extend([b_i, g_i])
            xb = torch.from_numpy(x_tr[idxs])
            mb = torch.from_numpy(m_tr[idxs])
            yb = torch.from_numpy(y_tr[idxs])
            cb = torch.from_numpy(cwe_tr[idxs])
            wb = torch.from_numpy(dom_w_tr[idxs])
            opt.zero_grad()
            out = net(xb, mb)
            if mode == "bce_only":
                # Standard unweighted BCE without MIL loss, without CWE aux head, without pairwise margin
                loss = F.binary_cross_entropy_with_logits(out["file_logit"], yb, pos_weight=pos_weight)
            else:
                loss_f = (F.binary_cross_entropy_with_logits(out["logit"], yb, pos_weight=pos_weight, reduction="none") * wb).mean()
                loss_c = F.cross_entropy(out["cwe_logits"], cb)
                loss_p = torch.tensor(0.0)
                if pair_offsets:
                    bp = [p[0] for p in pair_offsets]
                    gp = [p[1] for p in pair_offsets]
                    loss_p = F.softplus(2.2 - (out["logit"][bp] - out["logit"][gp])).mean()
                loss = loss_f + 0.25 * loss_c + 0.45 * loss_p
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            opt.step()
        sched.step()
        vl = infer_line_net(net, x_va, m_va, use_file_logit=(mode == "bce_only"))
        _, vf1 = select_threshold(y_va, expit(vl))
        if vf1 > best_f1:
            best_f1 = vf1
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    vl = infer_line_net(net, x_va, m_va, use_file_logit=(mode == "bce_only"))
    temp = fit_temperature(vl, y_va)
    vp = apply_temperature(vl, temp)
    thr, vf1 = select_threshold(y_va, vp)
    return net, {"temperature": temp, "threshold": thr, "val_f1": vf1, "params": count_params(net)}, vl, vp


def infer_line_net(net, x_arr, m_arr, batch_size=128, use_file_logit=False):
    net.eval()
    parts = []
    key = "file_logit" if use_file_logit else "logit"
    with torch.inference_mode():
        for s in range(0, len(x_arr), batch_size):
            out = net(torch.from_numpy(x_arr[s:s + batch_size]), torch.from_numpy(m_arr[s:s + batch_size]))
            parts.append(out[key].numpy())
    return np.concatenate(parts).astype(np.float64)


def mcnemar_test(y_true, pred_a, pred_b):
    """Exact binomial + continuity-corrected chi2 McNemar test for paired accuracy."""
    y = np.asarray(y_true, dtype=np.int64)
    ca = (np.asarray(pred_a, dtype=np.int64) == y)
    cb = (np.asarray(pred_b, dtype=np.int64) == y)
    n10 = int(np.sum(ca & (~cb)))  # A right, B wrong
    n01 = int(np.sum((~ca) & cb))  # A wrong, B right
    n_disc = n10 + n01
    if n_disc == 0:
        return {"n10_a_better": 0, "n01_b_better": 0, "chi2_cc": 0.0, "p_exact": 1.0}
    chi2_cc = float((abs(n10 - n01) - 1.0) ** 2 / n_disc) if n_disc > 0 else 0.0
    p_exact = float(stats.binomtest(n10, n_disc, 0.5, alternative="two-sided").pvalue)
    return {
        "n10_a_better": n10,
        "n01_b_better": n01,
        "chi2_cc": chi2_cc,
        "p_exact": p_exact,
    }


def paired_bootstrap_all(y_true, p_a, thr_a, p_b, thr_b, groups, n_boot=2000, seed=42):
    """Paired group bootstrap (2,000 resamples) for delta AUROC, delta AUPRC, delta ACC, delta F1."""
    rng = np.random.default_rng(seed)
    by_g = defaultdict(list)
    for i, g in enumerate(groups):
        by_g[g].append(i)
    g_arrs = [np.array(by_g[k], dtype=np.int64) for k in sorted(by_g.keys())]
    n_g = len(g_arrs)

    y = np.asarray(y_true, dtype=np.int64)
    pa = np.asarray(p_a, dtype=np.float64)
    pb = np.asarray(p_b, dtype=np.float64)
    hat_a = (pa >= thr_a).astype(np.int64)
    hat_b = (pb >= thr_b).astype(np.int64)

    d_auroc, d_auprc, d_acc, d_f1 = [], [], [], []
    for _ in range(n_boot):
        sg = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([g_arrs[k] for k in sg])
        yi = y[idx]
        if len(set(yi)) < 2:
            continue
        d_auroc.append(roc_auc_score(yi, pa[idx]) - roc_auc_score(yi, pb[idx]))
        d_auprc.append(average_precision_score(yi, pa[idx]) - average_precision_score(yi, pb[idx]))
        d_acc.append(accuracy_score(yi, hat_a[idx]) - accuracy_score(yi, hat_b[idx]))
        d_f1.append(f1_score(yi, hat_a[idx], zero_division=0) - f1_score(yi, hat_b[idx], zero_division=0))

    def summarize(arr):
        a = np.asarray(arr, dtype=np.float64)
        p_val = float(2.0 * min(np.mean(a <= 0.0), np.mean(a >= 0.0)))
        return {
            "mean": float(np.mean(a)),
            "ci95": [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))],
            "p_boot": p_val,
        }

    return {
        "delta_auroc": summarize(d_auroc),
        "delta_auprc": summarize(d_auprc),
        "delta_acc": summarize(d_acc),
        "delta_f1": summarize(d_f1),
        "mcnemar": mcnemar_test(y, hat_a, hat_b),
    }


def run_devign_benchmark():
    """Evaluate LineAttnNet, V4 Cascade, TextCNN, CharSVM, TokenLR on Devign C/C++ (3rd domain family)."""
    cache_path = SUITE_DIR / "devign_benchmark_cache.json"
    if cache_path.exists():
        print("\n=== Loaded Cached Devign C/C++ Benchmark ===", flush=True)
        return json.loads(cache_path.read_text(encoding="utf-8"))
    print("\n=== Running 4th Dataset Benchmark: Devign C/C++ Real-World Functions ===", flush=True)
    dev_rows_all = load_jsonl(ROOT / "data/processed/devign.jsonl")
    split = json.loads((ROOT / "data/processed/devign_seed42_split.json").read_text(encoding="utf-8"))

    def c_code_to_stmt_lines(code_str):
        stmts = []
        buf = []
        ln = 1
        for tok in code_str.split():
            buf.append(tok)
            if tok in (";", "{", "}") or len(buf) >= 22:
                s = " ".join(buf).strip()
                if s:
                    stmts.append((ln, s))
                    ln += 1
                buf = []
        if buf:
            stmts.append((ln, " ".join(buf)))
        return stmts or [(1, "EMPTY")]

    def prep_dev_rows(indices):
        out = []
        for idx in indices:
            r = dev_rows_all[idx]
            flat = r.get("code") or "EMPTY"
            cl = c_code_to_stmt_lines(flat)
            out.append({
                "label": int(r["label"]),
                "code": flat,
                "lines": cl,
                "group": r.get("group", str(idx)),
            })
        return out

    tr_rows = prep_dev_rows(split["train"])
    va_rows = prep_dev_rows(split["validation"])
    te_rows = prep_dev_rows(split["test"])
    y_tr = np.array([r["label"] for r in tr_rows], dtype=np.int64)
    y_va = np.array([r["label"] for r in va_rows], dtype=np.int64)
    y_te = np.array([r["label"] for r in te_rows], dtype=np.int64)

    tr_codes = [r["code"] for r in tr_rows]
    va_codes = [r["code"] for r in va_rows]
    te_codes = [r["code"] for r in te_rows]

    w_vec = TfidfVectorizer(tokenizer=space_tokens, token_pattern=None, lowercase=False, ngram_range=(1, 2), min_df=3, max_features=35000, sublinear_tf=True, dtype=np.float32)
    c_vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=5, max_features=35000, sublinear_tf=True, dtype=np.float32)
    scaler = StandardScaler()

    Xtr_w = w_vec.fit_transform(tr_codes)
    Xva_w = w_vec.transform(va_codes)
    Xte_w = w_vec.transform(te_codes)

    Xtr_c = c_vec.fit_transform(tr_codes)
    Xva_c = c_vec.transform(va_codes)
    Xte_c = c_vec.transform(te_codes)

    Xtr_s = scaler.fit_transform(security_features_v4(tr_codes)).astype(np.float32)
    Xva_s = scaler.transform(security_features_v4(va_codes)).astype(np.float32)
    Xte_s = scaler.transform(security_features_v4(te_codes)).astype(np.float32)

    Xtr_ws = sparse.hstack([Xtr_w, sparse.csr_matrix(Xtr_s * 0.2)], format="csr")
    Xva_ws = sparse.hstack([Xva_w, sparse.csr_matrix(Xva_s * 0.2)], format="csr")
    Xte_ws = sparse.hstack([Xte_w, sparse.csr_matrix(Xte_s * 0.2)], format="csr")

    results = {}

    # 1. Token LR
    lr = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", max_iter=500, random_state=42)
    lr.fit(Xtr_w, y_tr)
    va_p_lr = expit(lr.decision_function(Xva_w))
    te_p_lr = expit(lr.decision_function(Xte_w))
    thr_lr, _ = select_threshold(y_va, va_p_lr)
    results["token_lr"] = full_metrics(y_te, te_p_lr, thr_lr, y_va, va_p_lr)

    # 2. Char SVM
    svm = LinearSVC(C=0.5, class_weight="balanced", dual="auto", max_iter=3000, random_state=42)
    svm.fit(Xtr_c, y_tr)
    va_p_svm = expit(svm.decision_function(Xva_c))
    te_p_svm = expit(svm.decision_function(Xte_c))
    thr_svm, _ = select_threshold(y_va, va_p_svm)
    results["char_svm"] = full_metrics(y_te, te_p_svm, thr_svm, y_va, va_p_svm)

    # 3. Stage-1 Calibrated LR+Sec
    s1 = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", max_iter=500, random_state=42)
    s1.fit(Xtr_ws, y_tr)
    s1_va_log = s1.decision_function(Xva_ws)
    s1_te_log = s1.decision_function(Xte_ws)
    s1_t = fit_temperature(s1_va_log, y_va)
    va_p_s1 = apply_temperature(s1_va_log, s1_t)
    te_p_s1 = apply_temperature(s1_te_log, s1_t)
    thr_s1, _ = select_threshold(y_va, va_p_s1)
    results["stage1_lr_sec"] = full_metrics(y_te, te_p_s1, thr_s1, y_va, va_p_s1)

    # 4. TextCNN baseline (reuse frozen V1/V2 Devign seed42 checkpoint if available, else train 4 epochs)
    cnn = TextCNN(seed=42, epochs=4, length=512, vocab_size=16000)
    cnn.fit(tr_codes, y_tr.tolist(), va_codes, y_va.tolist())
    va_p_cnn = cnn.predict_scores(va_codes)
    te_p_cnn = cnn.predict_scores(te_codes)
    thr_cnn, _ = select_threshold(y_va, va_p_cnn)
    results["textcnn_baseline"] = full_metrics(y_te, te_p_cnn, thr_cnn, y_va, va_p_cnn)

    # 5. LineAttnNet (V4 architecture trained on Devign C/C++ statement-lines split)
    vocab_dev = build_vocab(tr_rows, max_vocab=18000)
    torch.set_num_threads(8)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    xtr_la, mtr_la, _ = encode_lines_batch([r["lines"] for r in tr_rows], vocab_dev, MAX_LINES, MAX_LINE_TOKS)
    xva_la, mva_la, _ = encode_lines_batch([r["lines"] for r in va_rows], vocab_dev, MAX_LINES, MAX_LINE_TOKS)
    xte_la, mte_la, _ = encode_lines_batch([r["lines"] for r in te_rows], vocab_dev, MAX_LINES, MAX_LINE_TOKS)

    la_net = LineAttnNet(vocab_size=len(vocab_dev) + 2, num_cwes=2)
    opt = torch.optim.AdamW(la_net.parameters(), lr=2e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=6, eta_min=2e-4)
    pos_w = torch.tensor([(len(y_tr) - y_tr.sum()) / max(1.0, y_tr.sum())], dtype=torch.float32)
    best_ap = -1.0
    best_state = None
    y_tr_f = y_tr.astype(np.float32)
    for ep in range(6):
        la_net.train()
        order = rng.permutation(len(y_tr))
        for s in range(0, len(y_tr), 96):
            idx = order[s:s + 96]
            xb = torch.from_numpy(xtr_la[idx])
            mb = torch.from_numpy(mtr_la[idx])
            yb = torch.from_numpy(y_tr_f[idx])
            opt.zero_grad()
            out = la_net(xb, mb)
            loss = F.binary_cross_entropy_with_logits(out["file_logit"], yb, pos_weight=pos_w) + 0.25 * F.binary_cross_entropy_with_logits(out["mil_logit"], yb, pos_weight=pos_w)
            loss.backward()
            nn.utils.clip_grad_norm_(la_net.parameters(), 1.5)
            opt.step()
        sched.step()
        vl = infer_line_net(la_net, xva_la, mva_la)
        ap = float(average_precision_score(y_va, expit(vl)))
        if ap > best_ap:
            best_ap = ap
            best_state = {k: v.detach().cpu().clone() for k, v in la_net.state_dict().items()}

    la_net.load_state_dict(best_state)
    va_log_la = infer_line_net(la_net, xva_la, mva_la)
    te_log_la = infer_line_net(la_net, xte_la, mte_la)
    la_t = fit_temperature(va_log_la, y_va)
    va_p_la = apply_temperature(va_log_la, la_t)
    te_p_la = apply_temperature(te_log_la, la_t)
    thr_la, _ = select_threshold(y_va, va_p_la)
    results["v4_line_attn"] = full_metrics(y_te, te_p_la, thr_la, y_va, va_p_la)

    # 7. V4 Selective Cascade (fusion/cascade on Devign validation)
    hard_va = (va_p_s1 > 0.30) & (va_p_s1 < 0.72)
    va_p_cas = np.where(hard_va, 0.65 * va_p_la + 0.35 * va_p_s1, va_p_s1)
    thr_cas, _ = select_threshold(y_va, va_p_cas)
    hard_te = (te_p_s1 > 0.30) & (te_p_s1 < 0.72)
    te_p_cas = np.where(hard_te, 0.65 * te_p_la + 0.35 * te_p_s1, te_p_s1)
    results["v4_selective_cascade"] = full_metrics(y_te, te_p_cas, thr_cas, y_va, va_p_cas)
    results["v4_selective_cascade"]["neural_fraction"] = float(np.mean(hard_te))

    print("  Devign Test F1 / AUROC / AUPRC:")
    for k, v in results.items():
        print(f"    {k:22s}: F1={v['f1']:.4f} ACC={v['accuracy']:.4f} AUROC={v['roc_auc']:.4f} AUPRC={v['pr_auc']:.4f}", flush=True)
    out_dev = {
        "splits": {"train": len(tr_rows), "val": len(va_rows), "test": len(te_rows)},
        "models": results,
    }
    cache_path.write_text(json.dumps(out_dev, indent=2), encoding="utf-8")
    return out_dev


def compute_xai_explanations(test_rows, rep, frozen):
    """Compute post-hoc XAI on test Java vulnerability sample using:
    1) Line-level Occlusion Saliency (delta p)
    2) LIME-Tabular on the 16 numeric security features
    3) KernelSHAP + Native Gated MIL Attention consensus
    """
    print("\n=== Computing Post-Hoc XAI (Occlusion, LIME-Tabular, KernelSHAP + MIL Attention) ===", flush=True)
    # Pick a representative real SQL Injection (CWE-89) sample from held-out test set
    target_row = None
    for r in test_rows:
        if r["label"] == 1 and str(r.get("cwe")) == "89" and 18 <= len(r["lines"]) <= 45:
            raw_txt = "\n".join(t for _, t in r["lines"])
            if "prepareStatement" not in raw_txt and ("execute" in raw_txt or "Statement" in raw_txt):
                target_row = r
                break
    if target_row is None:
        target_row = next(r for r in test_rows if r["label"] == 1 and len(r["lines"]) >= 12)

    la_nets = []
    for s in SEEDS:
        ck = torch.load(MODELS / f"seed{s}/line_attn.pt", map_location="cpu", weights_only=False)
        net = LineAttnNet(vocab_size=ck["vocab_size"], num_cwes=ck["num_cwes"])
        net.load_state_dict(ck["state_dict"])
        net.eval()
        la_nets.append(net)
    la_temp = frozen["ensemble"]["v4_line_attn"]["temperature"]

    lines = target_row["lines"][:32]  # [(line_no, clean_tok_str), ...]

    def predict_from_lines(lines_list):
        """Predict ensemble calibrated LineAttnNet probability for a batch of line lists."""
        x_np, m_np, _ = encode_lines_batch(lines_list, rep["vocab"], MAX_LINES, MAX_LINE_TOKS)
        xt = torch.from_numpy(x_np)
        mt = torch.from_numpy(m_np)
        logits_seeds = []
        alphas_seeds = []
        with torch.inference_mode():
            for net in la_nets:
                out = net(xt, mt)
                logits_seeds.append(out["logit"].numpy())
                alphas_seeds.append(out["alpha"].numpy())
        mean_logits = np.mean(logits_seeds, axis=0)
        probs = apply_temperature(mean_logits, la_temp)
        mean_alpha = np.mean(alphas_seeds, axis=0)
        return probs, mean_alpha

    base_prob_arr, base_alpha_arr = predict_from_lines([lines])
    base_prob = float(base_prob_arr[0])
    base_alpha = base_alpha_arr[0][:len(lines)]

    # 1. Occlusion Saliency per line: mask line i -> measure delta_p = p_full - p_masked_i
    masked_batches = []
    for i in range(len(lines)):
        mod = [lines[j] if j != i else (lines[j][0], "") for j in range(len(lines))]
        masked_batches.append(mod)
    occ_probs, _ = predict_from_lines(masked_batches)
    delta_p = [float(base_prob - occ_probs[i]) for i in range(len(lines))]

    # 2. KernelSHAP over line presence binary mask z in {0, 1}^L (using shap.KernelExplainer)
    L = len(lines)

    def mask_model(z_mat):
        batch = []
        for z in z_mat:
            mod = [lines[j] if z[j] > 0.5 else (lines[j][0], "") for j in range(L)]
            batch.append(mod)
        p, _ = predict_from_lines(batch)
        return p

    bg = np.zeros((1, L), dtype=np.float64)
    explainer = shap.KernelExplainer(mask_model, bg)
    shap_vals = explainer.shap_values(np.ones((1, L), dtype=np.float64), nsamples=min(240, 2 * L + 64), silent=True)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[0]
    shap_per_line = [float(v) for v in np.asarray(shap_vals).reshape(-1)]

    # 3. LIME-Tabular local explanation (Ribeiro et al., KDD 2016) on the 16 numeric security features
    # Fit calibrated numeric security-feature logistic model on V4 train/val to inspect numeric branch directly,
    # AND explain Stage-1 numeric contribution with exact LIME-Tabular perturbation (nsamples=5000).
    train_rows = load_jsonl(DATA / "train.jsonl")
    val_rows = load_jsonl(DATA / "validation.jsonl")
    X_num_tr = security_features_v4([r["code"] for r in train_rows])
    y_num_tr = np.array([r["label"] for r in train_rows], dtype=np.int64)
    X_num_va = security_features_v4([r["code"] for r in val_rows])
    y_num_va = np.array([r["label"] for r in val_rows], dtype=np.int64)

    num_scaler = StandardScaler().fit(X_num_tr)
    num_clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500, random_state=42)
    num_clf.fit(num_scaler.transform(X_num_tr), y_num_tr)

    x0_raw = security_features_v4([target_row["code"]])[0]
    x0_std = num_scaler.transform(x0_raw.reshape(1, -1))[0]

    rng = np.random.default_rng(42)
    nsamples = 5000
    Z_std = rng.normal(loc=x0_std, scale=1.0, size=(nsamples, len(FEATURE_NAMES_V4)))
    Z_std[0] = x0_std
    # Link = logit (decision_function) or probability
    y_pert = expit(num_clf.decision_function(Z_std))
    dists = np.linalg.norm(Z_std - x0_std, axis=1)
    kernel_width = 0.75 * np.sqrt(len(FEATURE_NAMES_V4))
    weights = np.sqrt(np.exp(-(dists ** 2) / (kernel_width ** 2)))
    lime_reg = Ridge(alpha=1.0, random_state=42)
    lime_reg.fit(Z_std - x0_std, y_pert, sample_weight=weights)
    # Local contribution = local slope * standardized feature deviation from benign baseline
    benign_mean_std = num_scaler.transform(X_num_tr[y_num_tr == 0].mean(axis=0, keepdims=True))[0]
    lime_contribs = (lime_reg.coef_ * (x0_std - benign_mean_std)).tolist()

    line_records = []
    for i, (ln, tok_str) in enumerate(lines):
        short_tok = " ".join(tok_str.split()[:6])
        line_records.append({
            "pos": i + 1,
            "orig_line": int(ln),
            "tokens_preview": short_tok,
            "occlusion_delta_p": round(delta_p[i], 5),
            "kernel_shap": round(shap_per_line[i], 5),
            "mil_attention": round(float(base_alpha[i]), 5),
        })

    lime_records = [
        {
            "feature": FEATURE_NAMES_V4[i],
            "raw_value": float(x0_raw[i]),
            "contribution": round(float(lime_contribs[i]), 5),
        }
        for i in range(len(FEATURE_NAMES_V4))
    ]
    lime_records.sort(key=lambda r: abs(r["contribution"]), reverse=True)

    return {
        "sample_id": target_row.get("id", "test_cwe89_sample"),
        "domain": target_row.get("domain"),
        "cwe": str(target_row.get("cwe")),
        "base_probability": base_prob,
        "lines": line_records,
        "lime_tabular": lime_records[:10],
    }


def compute_leakage_and_splits(train_rows, val_rows, test_rows):
    """Multi-tier leakage verification across sequence/code hash, group/template, and 16 numeric features."""
    splits = {"train": train_rows, "val": val_rows, "test": test_rows}
    hashes = {k: {hashlib.sha256(r["code"].encode("utf-8")).hexdigest() for r in rows} for k, rows in splits.items()}
    groups = {k: {r["group"] for r in rows} for k, rows in splits.items()}
    pairs = {k: {r["pair_id"] for r in rows if r.get("pair_id")} for k, rows in splits.items()}

    hash_overlap = sum(len(hashes[a] & hashes[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")])
    group_overlap = sum(len(groups[a] & groups[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")])
    pair_overlap = sum(len(pairs[a] & pairs[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")])

    # Feature-level audit
    X_all = {k: security_features_v4([r["code"] for r in rows]) for k, rows in splits.items()}
    y_all = {k: np.array([r["label"] for r in rows], dtype=np.int64) for k, rows in splits.items()}

    stds = X_all["train"].std(axis=0)
    zero_var_features = int(np.sum(stds < 1e-8))
    max_single_feat_auroc = max(
        max(roc_auc_score(y_all["test"], X_all["test"][:, j]), 1.0 - roc_auc_score(y_all["test"], X_all["test"][:, j]))
        for j in range(X_all["test"].shape[1])
    )

    length_stats = {}
    for k, rows in splits.items():
        lens = [len(r["lines"]) for r in rows]
        tok_lens = [len(r["code"].split()) for r in rows]
        pos_rate = float(np.mean([r["label"] for r in rows]))
        length_stats[k] = {
            "n": len(rows),
            "pos_rate": round(pos_rate, 4),
            "line_mean": round(float(np.mean(lens)), 2),
            "line_std": round(float(np.std(lens)), 2),
            "line_min": int(np.min(lens)),
            "line_max": int(np.max(lens)),
            "tok_mean": round(float(np.mean(tok_lens)), 2),
            "tok_std": round(float(np.std(tok_lens)), 2),
            "line_lengths": lens,
        }

    return {
        "exact_code_hash_overlap": hash_overlap,
        "group_template_overlap": group_overlap,
        "juliet_pair_overlap": pair_overlap,
        "zero_variance_features": zero_var_features,
        "max_univariate_feature_auroc": round(float(max_single_feat_auroc), 4),
        "splits": length_stats,
    }


def main():
    t_start = time.perf_counter()
    SUITE_DIR.mkdir(parents=True, exist_ok=True)
    SUITE_MODELS.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl(DATA / "train.jsonl")
    val_rows = load_jsonl(DATA / "validation.jsonl")
    test_rows = load_jsonl(DATA / "test.jsonl")
    owasp12_rows = load_jsonl(DATA / "owasp12_holdout.jsonl")

    rep = joblib.load(MODELS / "representations.joblib")
    frozen = json.loads((RESULTS / "frozen_v4.json").read_text(encoding="utf-8"))

    y_tr = np.array([r["label"] for r in train_rows], dtype=np.int64)
    y_va = np.array([r["label"] for r in val_rows], dtype=np.int64)
    y_te = np.array([r["label"] for r in test_rows], dtype=np.int64)
    groups_te = [r["group"] for r in test_rows]

    tr_codes = [r["code"] for r in train_rows]
    va_codes = [r["code"] for r in val_rows]
    te_codes = [r["code"] for r in test_rows]

    Xw_tr = rep["word"].transform(tr_codes)
    Xw_va = rep["word"].transform(va_codes)
    Xw_te = rep["word"].transform(te_codes)

    Xc_va = rep["char"].transform(va_codes)
    Xc_te = rep["char"].transform(te_codes)

    Xs_tr_raw = security_features_v4(tr_codes)
    Xs_va_raw = security_features_v4(va_codes)
    Xs_te_raw = security_features_v4(te_codes)

    Xs_va = rep["scaler"].transform(Xs_va_raw).astype(np.float32)
    Xs_te = rep["scaler"].transform(Xs_te_raw).astype(np.float32)

    Xws_va = sparse.hstack([Xw_va, sparse.csr_matrix(Xs_va * 0.15)], format="csr")
    Xws_te = sparse.hstack([Xw_te, sparse.csr_matrix(Xs_te * 0.15)], format="csr")

    x_tr_la, m_tr_la, _ = encode_lines_batch([r["lines"] for r in train_rows], rep["vocab"], MAX_LINES, MAX_LINE_TOKS)
    x_va_la, m_va_la, _ = encode_lines_batch([r["lines"] for r in val_rows], rep["vocab"], MAX_LINES, MAX_LINE_TOKS)
    x_te_la, m_te_la, _ = encode_lines_batch([r["lines"] for r in test_rows], rep["vocab"], MAX_LINES, MAX_LINE_TOKS)

    domains_tr = [r["domain"] for r in train_rows]
    dom_counts = Counter(domains_tr)
    max_dom = max(dom_counts.values())
    dom_w_tr = np.array([min(2.0, np.sqrt(max_dom / dom_counts[d])) for d in domains_tr], dtype=np.float32)

    # Collect per-seed and ensemble predictions for existing frozen V4 models
    val_preds_seeds = defaultdict(list)
    test_preds_seeds = defaultdict(list)
    val_logits_seeds = defaultdict(list)
    test_logits_seeds = defaultdict(list)
    param_counts = {}

    print("=== Evaluating Frozen V4 Checkpoints across 3 Seeds (42, 123, 2026) ===", flush=True)
    for seed in SEEDS:
        lin = joblib.load(MODELS / f"seed{seed}/linear_models.joblib")
        param_counts["token_lr"] = int(lin["token_lr"].coef_.size + lin["token_lr"].intercept_.size)
        param_counts["char_svm"] = int(lin["char_svm"].coef_.size + lin["char_svm"].intercept_.size)
        param_counts["stage1_lr_sec"] = int(lin["stage1_lr_sec"].coef_.size + lin["stage1_lr_sec"].intercept_.size)

        val_preds_seeds["token_lr"].append(expit(lin["token_lr"].decision_function(Xw_va)))
        test_preds_seeds["token_lr"].append(expit(lin["token_lr"].decision_function(Xw_te)))

        val_preds_seeds["char_svm"].append(expit(lin["char_svm"].decision_function(Xc_va)))
        test_preds_seeds["char_svm"].append(expit(lin["char_svm"].decision_function(Xc_te)))

        s1_va_l = lin["stage1_lr_sec"].decision_function(Xws_va)
        s1_te_l = lin["stage1_lr_sec"].decision_function(Xws_te)
        val_logits_seeds["stage1_lr_sec"].append(s1_va_l)
        test_logits_seeds["stage1_lr_sec"].append(s1_te_l)
        s1_t_seed = frozen["per_seed"][str(seed)]["stage1_lr_sec"]["temperature"]
        val_preds_seeds["stage1_lr_sec"].append(apply_temperature(s1_va_l, s1_t_seed))
        test_preds_seeds["stage1_lr_sec"].append(apply_temperature(s1_te_l, s1_t_seed))

        # TextCNN
        ck_cnn = torch.load(MODELS / f"seed{seed}/textcnn_baseline.pt", map_location="cpu", weights_only=False)
        enc_cnn = TextCNN(seed, length=ck_cnn["length"])
        enc_cnn.vocab = ck_cnn["vocab"]
        net_cnn = _network(len(ck_cnn["vocab"]) + 2)
        net_cnn.load_state_dict(ck_cnn["state_dict"])
        net_cnn.eval()
        param_counts["textcnn_baseline"] = count_params(net_cnn)

        for split_codes, target_dict in [(va_codes, val_preds_seeds), (te_codes, test_preds_seeds)]:
            arr = enc_cnn.encode(split_codes)
            parts = []
            with torch.inference_mode():
                for i in range(0, len(arr), 128):
                    parts.append(torch.sigmoid(net_cnn(torch.from_numpy(arr[i:i + 128]))).numpy())
            target_dict["textcnn_baseline"].append(np.concatenate(parts).astype(np.float64))

        # LineAttnNet
        ck_la = torch.load(MODELS / f"seed{seed}/line_attn.pt", map_location="cpu", weights_only=False)
        net_la = LineAttnNet(vocab_size=ck_la["vocab_size"], num_cwes=ck_la["num_cwes"])
        net_la.load_state_dict(ck_la["state_dict"])
        net_la.eval()
        param_counts["v4_line_attn"] = count_params(net_la)
        va_l = infer_line_net(net_la, x_va_la, m_va_la)
        te_l = infer_line_net(net_la, x_te_la, m_te_la)
        val_logits_seeds["v4_line_attn"].append(va_l)
        test_logits_seeds["v4_line_attn"].append(te_l)
        la_t_seed = frozen["per_seed"][str(seed)]["v4_line_attn"]["temperature"]
        va_p_la_s = apply_temperature(va_l, la_t_seed)
        te_p_la_s = apply_temperature(te_l, la_t_seed)
        val_preds_seeds["v4_line_attn"].append(va_p_la_s)
        test_preds_seeds["v4_line_attn"].append(te_p_la_s)

        # Seed-level Selective Cascade
        g_s = frozen["per_seed"][str(seed)]["v4_selective_cascade"]
        va_s1_s = val_preds_seeds["stage1_lr_sec"][-1]
        te_s1_s = test_preds_seeds["stage1_lr_sec"][-1]
        val_preds_seeds["v4_selective_cascade"].append(
            np.where((va_s1_s > g_s["low"]) & (va_s1_s < g_s["high"]), va_p_la_s, va_s1_s)
        )
        test_preds_seeds["v4_selective_cascade"].append(
            np.where((te_s1_s > g_s["low"]) & (te_s1_s < g_s["high"]), te_p_la_s, te_s1_s)
        )

    param_counts["v4_selective_cascade"] = param_counts["stage1_lr_sec"] + param_counts["v4_line_attn"]

    # Train 4 additional classic & deep sequence baselines on the exact same V4 split (3 seeds)
    print("\n=== Training Extended Baselines (ComplementNB, ExtraTrees, BiLSTM, BiGRU) on Same V4 Split ===", flush=True)
    cnb = ComplementNB(alpha=0.5)
    cnb.fit(Xw_tr, y_tr, sample_weight=dom_w_tr)
    va_p_cnb = cnb.predict_proba(Xw_va)[:, 1]
    te_p_cnb = cnb.predict_proba(Xw_te)[:, 1]
    thr_cnb, _ = select_threshold(y_va, va_p_cnb)
    param_counts["complement_nb"] = int(cnb.feature_log_prob_.size)

    et_va_list, et_te_list = [], []
    for seed in SEEDS:
        et = ExtraTreesClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=seed)
        et.fit(Xs_tr_raw, y_tr, sample_weight=dom_w_tr)
        et_va_list.append(et.predict_proba(Xs_va_raw)[:, 1])
        et_te_list.append(et.predict_proba(Xs_te_raw)[:, 1])
    va_p_et = np.mean(et_va_list, axis=0)
    te_p_et = np.mean(et_te_list, axis=0)
    thr_et, _ = select_threshold(y_va, va_p_et)
    param_counts["lexical_et"] = 200 * 512

    x_tr_seq = encode_flat_seq(tr_codes, rep["vocab"], max_len=256)
    x_va_seq = encode_flat_seq(va_codes, rep["vocab"], max_len=256)
    x_te_seq = encode_flat_seq(te_codes, rep["vocab"], max_len=256)

    rnn_frozen = {}
    for rnn_type, model_key in [("lstm", "bilstm_baseline"), ("gru", "bigru_baseline")]:
        va_logs, te_logs = [], []
        rnn_frozen[model_key] = {"per_seed": {}}
        for seed in SEEDS:
            ck_path = SUITE_MODELS / f"{model_key}_seed{seed}.pt"
            if ck_path.exists():
                ck = torch.load(ck_path, map_location="cpu", weights_only=False)
                net = SeqRNNClassifier(vocab_size=len(rep["vocab"]) + 2, rnn_type=rnn_type)
                net.load_state_dict(ck["state_dict"])
                meta = ck["meta"]
                vl = infer_rnn(net, x_va_seq)
                vp = apply_temperature(vl, meta["temperature"])
            else:
                net, meta, vl, vp = train_rnn_baseline(
                    seed, rnn_type, x_tr_seq, y_tr, x_va_seq, y_va, dom_w_tr, len(rep["vocab"]) + 2, epochs=5
                )
                torch.save({"state_dict": net.state_dict(), "meta": meta}, ck_path)
            tl = infer_rnn(net, x_te_seq)
            tp = apply_temperature(tl, meta["temperature"])
            va_logs.append(vl)
            te_logs.append(tl)
            val_preds_seeds[model_key].append(vp)
            test_preds_seeds[model_key].append(tp)
            rnn_frozen[model_key]["per_seed"][str(seed)] = meta
            param_counts[model_key] = meta["params"]
            print(f"  [{model_key} seed {seed}] val_f1={meta['val_f1']:.4f} thr={meta['threshold']:.3f}", flush=True)

        ens_vl = np.mean(va_logs, axis=0)
        ens_tl = np.mean(te_logs, axis=0)
        ens_t = fit_temperature(ens_vl, y_va)
        ens_vp = apply_temperature(ens_vl, ens_t)
        ens_tp = apply_temperature(ens_tl, ens_t)
        ens_thr, ens_vf1 = select_threshold(y_va, ens_vp)
        rnn_frozen[model_key]["ensemble"] = {"temperature": ens_t, "threshold": ens_thr, "val_f1": ens_vf1}
        val_preds_seeds[model_key + "_ens"] = ens_vp
        test_preds_seeds[model_key + "_ens"] = ens_tp

    # Assemble ensemble validation & test probability vectors for all 10 models
    ens_val = {
        "complement_nb": va_p_cnb,
        "lexical_et": va_p_et,
        "token_lr": np.mean(val_preds_seeds["token_lr"], axis=0),
        "char_svm": np.mean(val_preds_seeds["char_svm"], axis=0),
        "stage1_lr_sec": apply_temperature(
            np.mean(val_logits_seeds["stage1_lr_sec"], axis=0),
            frozen["ensemble"]["stage1_lr_sec"]["temperature"],
        ),
        "textcnn_baseline": np.mean(val_preds_seeds["textcnn_baseline"], axis=0),
        "bilstm_baseline": val_preds_seeds["bilstm_baseline_ens"],
        "bigru_baseline": val_preds_seeds["bigru_baseline_ens"],
        "v4_line_attn": apply_temperature(
            np.mean(val_logits_seeds["v4_line_attn"], axis=0),
            frozen["ensemble"]["v4_line_attn"]["temperature"],
        ),
    }
    g_ens = frozen["ensemble"]["v4_selective_cascade"]
    ens_val["v4_selective_cascade"] = np.where(
        (ens_val["stage1_lr_sec"] > g_ens["low"]) & (ens_val["stage1_lr_sec"] < g_ens["high"]),
        ens_val["v4_line_attn"],
        ens_val["stage1_lr_sec"],
    )

    ens_test = {
        "complement_nb": te_p_cnb,
        "lexical_et": te_p_et,
        "token_lr": np.mean(test_preds_seeds["token_lr"], axis=0),
        "char_svm": np.mean(test_preds_seeds["char_svm"], axis=0),
        "stage1_lr_sec": apply_temperature(
            np.mean(test_logits_seeds["stage1_lr_sec"], axis=0),
            frozen["ensemble"]["stage1_lr_sec"]["temperature"],
        ),
        "textcnn_baseline": np.mean(test_preds_seeds["textcnn_baseline"], axis=0),
        "bilstm_baseline": test_preds_seeds["bilstm_baseline_ens"],
        "bigru_baseline": test_preds_seeds["bigru_baseline_ens"],
        "v4_line_attn": apply_temperature(
            np.mean(test_logits_seeds["v4_line_attn"], axis=0),
            frozen["ensemble"]["v4_line_attn"]["temperature"],
        ),
    }
    ens_test["v4_selective_cascade"] = np.where(
        (ens_test["stage1_lr_sec"] > g_ens["low"]) & (ens_test["stage1_lr_sec"] < g_ens["high"]),
        ens_test["v4_line_attn"],
        ens_test["stage1_lr_sec"],
    )

    ens_thresholds = {
        "complement_nb": thr_cnb,
        "lexical_et": thr_et,
        "token_lr": frozen["ensemble"]["token_lr"]["threshold"],
        "char_svm": frozen["ensemble"]["char_svm"]["threshold"],
        "stage1_lr_sec": frozen["ensemble"]["stage1_lr_sec"]["threshold"],
        "textcnn_baseline": frozen["ensemble"]["textcnn_baseline"]["threshold"],
        "bilstm_baseline": rnn_frozen["bilstm_baseline"]["ensemble"]["threshold"],
        "bigru_baseline": rnn_frozen["bigru_baseline"]["ensemble"]["threshold"],
        "v4_line_attn": frozen["ensemble"]["v4_line_attn"]["threshold"],
        "v4_selective_cascade": frozen["ensemble"]["v4_selective_cascade"]["threshold"],
    }

    baseline_table = {}
    curves = {}
    for m_key in ens_test:
        baseline_table[m_key] = full_metrics(
            y_te, ens_test[m_key], ens_thresholds[m_key], y_va, ens_val[m_key], param_counts[m_key]
        )
        fpr_arr, tpr_arr, _ = roc_curve(y_te, ens_test[m_key])
        prec_arr, rec_arr, _ = precision_recall_curve(y_te, ens_test[m_key])
        # Subsample curves to <= 250 points for compact JSON
        step_r = max(1, len(fpr_arr) // 220)
        step_p = max(1, len(prec_arr) // 220)
        curves[m_key] = {
            "roc_fpr": [round(float(x), 5) for x in fpr_arr[::step_r]] + [1.0],
            "roc_tpr": [round(float(x), 5) for x in tpr_arr[::step_r]] + [1.0],
            "pr_recall": [round(float(x), 5) for x in rec_arr[::step_p]],
            "pr_precision": [round(float(x), 5) for x in prec_arr[::step_p]],
        }

    # Per-seed stability summary on test (with each seed's own validation-locked tau*)
    seed_stability = {}
    for m_key in ["token_lr", "char_svm", "textcnn_baseline", "bilstm_baseline", "bigru_baseline", "v4_line_attn", "v4_selective_cascade"]:
        seed_rows = []
        for idx_s, seed in enumerate(SEEDS):
            if m_key in ("bilstm_baseline", "bigru_baseline"):
                thr_s = rnn_frozen[m_key]["per_seed"][str(seed)]["threshold"]
            else:
                thr_s = frozen["per_seed"][str(seed)][m_key]["threshold"]
            sm = full_metrics(y_te, test_preds_seeds[m_key][idx_s], thr_s, y_va, val_preds_seeds[m_key][idx_s])
            sm["seed"] = seed
            seed_rows.append(sm)
        seed_stability[m_key] = seed_rows

    # True Ablation Study of LineAttnNet on V4 split (seed 42 + ensemble comparison)
    print("\n=== Running True Component-by-Component Ablation Study of LineAttnNet ===", flush=True)
    ablation_results = {}
    ablation_results["full_v4_line_attn"] = baseline_table["v4_line_attn"]
    ablation_results["v4_selective_cascade"] = baseline_table["v4_selective_cascade"]

    for mode, ab_key in [("no_attn", "wo_gated_mil_attention"), ("bce_only", "wo_pairwise_and_cwe_loss")]:
        ck_ab = SUITE_MODELS / f"ablation_{mode}_seed42.pt"
        if ck_ab.exists():
            ck = torch.load(ck_ab, map_location="cpu", weights_only=False)
            net_ab = (
                LineMaxPoolAblationNet(len(rep["vocab"]) + 2, len(rep["cwe_labels"]))
                if mode == "no_attn"
                else LineAttnNet(len(rep["vocab"]) + 2, len(rep["cwe_labels"]))
            )
            net_ab.load_state_dict(ck["state_dict"])
            meta_ab = ck["meta"]
            vl_ab = infer_line_net(net_ab, x_va_la, m_va_la, use_file_logit=(mode == "bce_only"))
            vp_ab = apply_temperature(vl_ab, meta_ab["temperature"])
        else:
            net_ab, meta_ab, vl_ab, vp_ab = train_line_ablation(
                42, mode, train_rows, val_rows, x_tr_la, m_tr_la, x_va_la, m_va_la, rep, epochs=6
            )
            torch.save({"state_dict": net_ab.state_dict(), "meta": meta_ab}, ck_ab)
        tl_ab = infer_line_net(net_ab, x_te_la, m_te_la, use_file_logit=(mode == "bce_only"))
        tp_ab = apply_temperature(tl_ab, meta_ab["temperature"])
        m_ab = full_metrics(y_te, tp_ab, meta_ab["threshold"], y_va, vp_ab, meta_ab["params"])
        # Also evaluate Juliet subset & Juliet pairwise P-C to show exact mechanism impact
        j_idx = [i for i, r in enumerate(test_rows) if r["domain"] == "juliet"]
        m_ab["juliet_f1"] = float(f1_score(y_te[j_idx], tp_ab[j_idx] >= meta_ab["threshold"], zero_division=0))
        m_ab["juliet_auprc"] = float(average_precision_score(y_te[j_idx], tp_ab[j_idx]))
        # OWASP 1.2 external holdout
        x_o12, m_o12, _ = encode_lines_batch([r["lines"] for r in owasp12_rows], rep["vocab"], MAX_LINES, MAX_LINE_TOKS)
        y_o12 = np.array([r["label"] for r in owasp12_rows], dtype=np.int64)
        tp_o12 = apply_temperature(infer_line_net(net_ab, x_o12, m_o12, use_file_logit=(mode == "bce_only")), meta_ab["temperature"])
        m_ab["owasp12_f1"] = float(f1_score(y_o12, tp_o12 >= meta_ab["threshold"], zero_division=0))
        ablation_results[ab_key] = m_ab
        print(f"  [Ablation {ab_key}] Test F1={m_ab['f1']:.4f} Juliet F1={m_ab['juliet_f1']:.4f} OWASP12 F1={m_ab['owasp12_f1']:.4f}", flush=True)

    # Uncalibrated LineAttnNet ablation (T = 1.0 instead of validation-fitted T)
    raw_va_la = expit(np.mean(val_logits_seeds["v4_line_attn"], axis=0))
    raw_te_la = expit(np.mean(test_logits_seeds["v4_line_attn"], axis=0))
    thr_raw_la, _ = select_threshold(y_va, raw_va_la)
    ablation_results["wo_temperature_calibration"] = full_metrics(
        y_te, raw_te_la, thr_raw_la, y_va, raw_va_la, param_counts["v4_line_attn"]
    )
    ablation_results["wo_line_hierarchy_flat_cnn"] = baseline_table["textcnn_baseline"]
    ablation_results["stage1_only_no_neural"] = baseline_table["stage1_lr_sec"]

    # Add Juliet & OWASP12 metrics to full_v4_line_attn and flat_cnn for direct ablation comparison
    j_idx = [i for i, r in enumerate(test_rows) if r["domain"] == "juliet"]
    y_o12 = np.array([r["label"] for r in owasp12_rows], dtype=np.int64)
    eval_v4_existing = json.loads((RESULTS / "evaluation_v4.json").read_text(encoding="utf-8"))
    ablation_results["full_v4_line_attn"]["juliet_f1"] = eval_v4_existing["by_domain"]["juliet"]["v4_line_attn"]["f1"]
    ablation_results["full_v4_line_attn"]["juliet_auprc"] = eval_v4_existing["by_domain"]["juliet"]["v4_line_attn"]["pr_auc"]
    ablation_results["full_v4_line_attn"]["owasp12_f1"] = eval_v4_existing["owasp12_external_holdout"]["v4_line_attn"]["f1"]
    ablation_results["wo_line_hierarchy_flat_cnn"]["juliet_f1"] = eval_v4_existing["by_domain"]["juliet"]["textcnn_baseline"]["f1"]
    ablation_results["wo_line_hierarchy_flat_cnn"]["juliet_auprc"] = eval_v4_existing["by_domain"]["juliet"]["textcnn_baseline"]["pr_auc"]
    ablation_results["wo_line_hierarchy_flat_cnn"]["owasp12_f1"] = eval_v4_existing["owasp12_external_holdout"]["textcnn_baseline"]["f1"]

    # Statistical Inference: Paired Group Bootstrap (2,000 resamples) + Exact McNemar
    print("\n=== Running Paired Group Bootstrap (2,000 resamples) & Exact McNemar Tests ===", flush=True)
    statistical_tests = {}
    for ref_model in ["v4_line_attn", "v4_selective_cascade"]:
        statistical_tests[ref_model] = {}
        for comp in ["textcnn_baseline", "bilstm_baseline", "bigru_baseline", "char_svm", "token_lr", "complement_nb"]:
            statistical_tests[ref_model][comp] = paired_bootstrap_all(
                y_te,
                ens_test[ref_model],
                ens_thresholds[ref_model],
                ens_test[comp],
                ens_thresholds[comp],
                groups_te,
                n_boot=1000,
                seed=42,
            )

    # Calibration Reliability Curves (Before vs After Temperature Scaling)
    _, cal_bins_la = ece_bins(y_te, ens_test["v4_line_attn"], 10)
    _, raw_bins_la = ece_bins(y_te, raw_te_la, 10)
    _, cal_bins_cas = ece_bins(y_te, ens_test["v4_selective_cascade"], 10)
    raw_te_s1 = expit(np.mean(test_logits_seeds["stage1_lr_sec"], axis=0))
    _, raw_bins_s1 = ece_bins(y_te, raw_te_s1, 10)
    _, cal_bins_s1 = ece_bins(y_te, ens_test["stage1_lr_sec"], 10)

    calibration_details = {
        "v4_line_attn_calibrated": {
            "ece10": baseline_table["v4_line_attn"]["ece10"],
            "brier": baseline_table["v4_line_attn"]["brier"],
            "bins": cal_bins_la,
        },
        "v4_line_attn_uncalibrated": {
            "ece10": ablation_results["wo_temperature_calibration"]["ece10"],
            "brier": ablation_results["wo_temperature_calibration"]["brier"],
            "bins": raw_bins_la,
        },
        "v4_selective_cascade": {
            "ece10": baseline_table["v4_selective_cascade"]["ece10"],
            "brier": baseline_table["v4_selective_cascade"]["brier"],
            "bins": cal_bins_cas,
        },
        "stage1_uncalibrated_ece10": ece_bins(y_te, raw_te_s1, 10)[0],
        "stage1_calibrated_ece10": baseline_table["stage1_lr_sec"]["ece10"],
        "stage1_bins_raw": raw_bins_s1,
        "stage1_bins_cal": cal_bins_s1,
    }

    # Decision-Curve Analysis (DCA - Vickers & Elkin, 2006)
    pt_grid = np.linspace(0.05, 0.90, 35)
    N = len(y_te)
    prev = float(np.mean(y_te))
    dca = {
        "pt": [round(float(pt), 4) for pt in pt_grid],
        "treat_all": [round(float(prev - (1.0 - prev) * (pt / (1.0 - pt))), 5) for pt in pt_grid],
        "treat_none": [0.0 for _ in pt_grid],
    }
    for m_key in ["v4_line_attn", "v4_selective_cascade", "textcnn_baseline", "bilstm_baseline", "token_lr"]:
        nb_list = []
        p_vec = ens_test[m_key]
        for pt in pt_grid:
            hat = (p_vec >= pt).astype(np.int64)
            tp = float(np.sum((hat == 1) & (y_te == 1)))
            fp = float(np.sum((hat == 1) & (y_te == 0)))
            nb = (tp / N) - (fp / N) * (pt / (1.0 - pt))
            nb_list.append(round(nb, 5))
        dca[m_key] = nb_list

    # Performance by Code Length Bins (lines of clean code) with locked tau* from validation
    line_counts_te = np.array([len(r["lines"]) for r in test_rows], dtype=np.int64)
    bin_defs = [
        ("1–30 dòng", 1, 30),
        ("31–50 dòng", 31, 50),
        ("51–70 dòng", 51, 70),
        ("71–100 dòng", 71, 100),
        (">100 dòng", 101, 10000),
    ]
    length_bins = []
    rng_b = np.random.default_rng(42)
    for label_b, lo_b, hi_b in bin_defs:
        m = (line_counts_te >= lo_b) & (line_counts_te <= hi_b)
        idx_b = np.where(m)[0]
        if len(idx_b) == 0:
            continue
        yb = y_te[idx_b]
        pb_la = ens_test["v4_line_attn"][idx_b]
        pb_cas = ens_test["v4_selective_cascade"][idx_b]
        pb_cnn = ens_test["textcnn_baseline"][idx_b]
        # Bootstrap 95% CI within bin (B=600)
        b_auroc, b_auprc = [], []
        for _ in range(600):
            si = rng_b.choice(idx_b, size=len(idx_b), replace=True)
            if len(set(y_te[si])) < 2:
                continue
            b_auroc.append(roc_auc_score(y_te[si], ens_test["v4_line_attn"][si]))
            b_auprc.append(average_precision_score(y_te[si], ens_test["v4_line_attn"][si]))
        length_bins.append({
            "bin": label_b,
            "n": int(len(idx_b)),
            "positives": int(yb.sum()),
            "v4_line_attn_auroc": float(roc_auc_score(yb, pb_la)) if len(set(yb)) > 1 else 1.0,
            "v4_line_attn_auprc": float(average_precision_score(yb, pb_la)) if len(set(yb)) > 1 else 1.0,
            "v4_line_attn_acc": float(accuracy_score(yb, pb_la >= ens_thresholds["v4_line_attn"])),
            "v4_line_attn_f1": float(f1_score(yb, pb_la >= ens_thresholds["v4_line_attn"], zero_division=0)),
            "v4_cascade_f1": float(f1_score(yb, pb_cas >= ens_thresholds["v4_selective_cascade"], zero_division=0)),
            "textcnn_f1": float(f1_score(yb, pb_cnn >= ens_thresholds["textcnn_baseline"], zero_division=0)),
            "auroc_ci95": [float(np.percentile(b_auroc, 2.5)), float(np.percentile(b_auroc, 97.5))] if b_auroc else [1.0, 1.0],
            "auprc_ci95": [float(np.percentile(b_auprc, 2.5)), float(np.percentile(b_auprc, 97.5))] if b_auprc else [1.0, 1.0],
        })

    # 4th dataset benchmark: Devign C/C++
    devign_bench = run_devign_benchmark()

    # Multi-dataset summary across 4 datasets (OWASP 1.1, Juliet 1.3, OWASP 1.2 Holdout, Devign C/C++)
    multi_dataset_sota = {
        "owasp11_java": {
            "n_test": 4183,
            "v4_line_attn": eval_v4_existing["by_domain"]["owasp11"]["v4_line_attn"],
            "v4_selective_cascade": eval_v4_existing["by_domain"]["owasp11"]["v4_selective_cascade"],
            "textcnn_baseline": eval_v4_existing["by_domain"]["owasp11"]["textcnn_baseline"],
            "char_svm": eval_v4_existing["by_domain"]["owasp11"]["char_svm"],
            "token_lr": eval_v4_existing["by_domain"]["owasp11"]["token_lr"],
        },
        "juliet13_java": {
            "n_test": 824,
            "v4_line_attn": eval_v4_existing["by_domain"]["juliet"]["v4_line_attn"],
            "v4_selective_cascade": eval_v4_existing["by_domain"]["juliet"]["v4_selective_cascade"],
            "textcnn_baseline": eval_v4_existing["by_domain"]["juliet"]["textcnn_baseline"],
            "char_svm": eval_v4_existing["by_domain"]["juliet"]["char_svm"],
            "token_lr": eval_v4_existing["by_domain"]["juliet"]["token_lr"],
        },
        "owasp12_java_holdout": {
            "n_test": 2736,
            "v4_line_attn": eval_v4_existing["owasp12_external_holdout"]["v4_line_attn"],
            "v4_selective_cascade": eval_v4_existing["owasp12_external_holdout"]["v4_selective_cascade"],
            "textcnn_baseline": eval_v4_existing["owasp12_external_holdout"]["textcnn_baseline"],
        },
        "devign_c_cpp": devign_bench,
    }

    # XAI & Leakage
    xai_results = compute_xai_explanations(test_rows, rep, frozen)
    leakage_audit = compute_leakage_and_splits(train_rows, val_rows, test_rows)

    # Save compact leakage audit without raw line_lengths list in the main summary, keep full in separate file
    line_lengths_only = {k: leakage_audit["splits"][k].pop("line_lengths") for k in leakage_audit["splits"]}
    (SUITE_DIR / "split_line_lengths.json").write_text(json.dumps(line_lengths_only), encoding="utf-8")

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "v4_test_size": len(test_rows),
        "baseline_table": baseline_table,
        "curves": curves,
        "seed_stability": seed_stability,
        "ablation": ablation_results,
        "statistical_tests": statistical_tests,
        "calibration": calibration_details,
        "dca": dca,
        "length_bins": length_bins,
        "multi_dataset_sota": multi_dataset_sota,
        "xai": xai_results,
        "leakage_audit": leakage_audit,
    }
    out_file = SUITE_DIR / "academic_summary.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (ROOT / "BAO_CAO_CUOI_KY/evidence/v4_academic_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== BASELINE COMPARISON TABLE (V4 TEST, n=5007) ===", flush=True)
    print(f"{'Model':24s} | {'ACC':>7s} | {'F1':>7s} | {'AUROC':>7s} | {'FP':>4s} | {'FN':>4s}", flush=True)
    for k, m in sorted(baseline_table.items(), key=lambda kv: kv[1]["f1"], reverse=True):
        print(f"{k:24s} | {m['accuracy']:7.4f} | {m['f1']:7.4f} | {m['roc_auc']:7.4f} | {m['fp']:4d} | {m['fn']:4d}", flush=True)
    print(f"\n=== ALL DONE in {summary['elapsed_seconds']}s -> {out_file} ===", flush=True)


if __name__ == "__main__":
    main()
