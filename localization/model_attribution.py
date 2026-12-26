"""Model-level line & token attribution for DT074-V4 (native Line-Attention) and frozen V3 (LR + TextCNN CAM).

Attribution highlights code lines that most strongly drove a machine-learning alert. It is
presented separately from SAST findings so users can audit ML predictions transparently.
"""
from collections import defaultdict
from pathlib import Path
import sys

import joblib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.v3_ast.serving import Serving as ServingV3
from experiments.v4_multidomain.preprocess import extract_clean_lines
from experiments.v4_multidomain.serving import ServingV4, is_available as v4_available

V3_DIR = ROOT / 'experiments/v3_ast'
SEEDS = [42, 123, 2026]

_CACHE = {}


def _get_v3_resources():
    if 'v3' not in _CACHE:
        svc = ServingV3()
        rep = joblib.load(V3_DIR / 'models/representations.joblib')
        lr_models = [joblib.load(V3_DIR / f'models/seed{s}/classifiers.joblib')['token_lr'] for s in SEEDS]
        coef_mean = np.mean([m.coef_[0] for m in lr_models], axis=0)
        _CACHE['v3'] = {
            'svc': svc,
            'word': rep.legacy.word,
            'coef_mean': coef_mean,
        }
    return _CACHE['v3']


def _get_v4_service():
    if not v4_available():
        return None
    if 'v4' not in _CACHE:
        _CACHE['v4'] = ServingV4()
    return _CACHE['v4']


def reset_cache():
    _CACHE.clear()


def _v3_line_attribution(raw_code, used_cnn=False, top_k=5):
    """Project frozen V3 Token-LR coefficients and TextCNN 1D activations back onto original 1-based lines."""
    res = _get_v3_resources()
    svc = res['svc']
    word = res['word']
    coef = res['coef_mean']
    vocab_w = word.vocabulary_

    clean_lines = extract_clean_lines(raw_code)
    raw_lines = raw_code.replace('\r\n', '\n').replace('\r', '\n').split('\n')

    # 1. Stage-1 Token LR positive contributions per original line
    lr_scores = defaultdict(float)
    lr_tokens = defaultdict(list)
    for ln, tok_str in clean_lines:
        toks = tok_str.split()
        terms = toks + [f'{toks[i]} {toks[i + 1]}' for i in range(len(toks) - 1)]
        pos_hits = []
        for t in set(terms):
            idx = vocab_w.get(t)
            if idx is not None and coef[idx] > 0.25:
                pos_hits.append((float(coef[idx]), t))
        if pos_hits:
            pos_hits.sort(reverse=True)
            lr_scores[ln] = sum(w for w, _ in pos_hits[:4])
            lr_tokens[ln] = [t for _, t in pos_hits[:4]]

    # 2. TextCNN 1D Class Activation Map mapped from token positions back to original line numbers
    cnn_scores = defaultdict(float)
    flat_tokens = []
    flat_line_map = []
    for ln, tok_str in clean_lines:
        for tok in tok_str.split():
            flat_tokens.append(tok)
            flat_line_map.append(ln)

    if flat_tokens:
        max_len = svc.encoder.length
        if len(flat_tokens) > max_len:
            half = max_len // 2
            flat_tokens = flat_tokens[:half] + flat_tokens[-half:]
            flat_line_map = flat_line_map[:half] + flat_line_map[-half:]
        ids = [svc.encoder.vocab.get(t, 1) for t in flat_tokens]
        x = np.zeros((1, max_len), dtype=np.int64)
        x[0, :len(ids)] = ids
        xt = torch.from_numpy(x)
        pos_imp = np.zeros(len(ids), dtype=np.float64)

        with torch.inference_mode():
            for seed in SEEDS:
                net = svc.nets[seed]
                emb = net.embedding(xt).transpose(1, 2)  # (1, 48, L)
                fc_w = net.fc.weight[0].numpy()  # (144,)
                offset = 0
                for conv in net.convs:
                    k = conv.kernel_size[0]
                    act = torch.relu(conv(emb))[0].numpy()  # (48, L - k + 1)
                    ch = act.shape[0]
                    w_slice = fc_w[offset:offset + ch]
                    offset += ch
                    # Max-pool winners weighted by positive fc weights
                    argm = act.argmax(axis=1)
                    vals = act.max(axis=1)
                    for c_i in range(ch):
                        contrib = float(vals[c_i] * w_slice[c_i])
                        if contrib > 0:
                            start_p = int(argm[c_i])
                            for p in range(start_p, min(len(ids), start_p + k)):
                                pos_imp[p] += contrib / (k * len(SEEDS))

        for p, val in enumerate(pos_imp):
            if val > 0:
                cnn_scores[flat_line_map[p]] += float(val)

    all_lns = sorted(set(lr_scores) | set(cnn_scores))
    max_lr = max(lr_scores.values(), default=0.0)
    max_cnn = max(cnn_scores.values(), default=0.0)
    combined = []
    for ln in all_lns:
        if not (1 <= ln <= len(raw_lines)):
            continue
        s_lr = lr_scores[ln] / max_lr if max_lr > 1e-9 else 0.0
        s_cnn = cnn_scores[ln] / max_cnn if max_cnn > 1e-9 else 0.0
        score = 0.65 * s_cnn + 0.35 * s_lr if used_cnn else 0.75 * s_lr + 0.25 * s_cnn
        if score < 0.18:
            continue
        combined.append({
            'line': int(ln),
            'code': raw_lines[ln - 1],
            'suspicion': round(float(score), 4),
            'trigger_tokens': lr_tokens.get(ln, []),
            'source_model': 'DT074-V3 TextCNN CAM + LR' if used_cnn else 'DT074-V3 Token LR',
        })
    combined.sort(key=lambda r: r['suspicion'], reverse=True)
    return combined[:top_k]


def explain_java_models(raw_code, v3_result=None, top_k=5):
    """Return transparent cascade routing details and ML line-level suspicion for Java code."""
    v3_used_cnn = bool(v3_result.get('selective_used_cnn', False)) if v3_result else False
    v3_lr_row = next((r for r in (v3_result or {}).get('results', []) if r['key'] == 'token_lr'), None)
    v3_sel_row = next((r for r in (v3_result or {}).get('results', []) if r['key'] == 'selective'), None)
    v3_route = (
        'Điểm Token LR nằm trong vùng (0.05; 0.60) → chuyển sang ensemble TextCNN (3 seed)'
        if v3_used_cnn
        else (
            'Tầng 1 Token LR chốt sớm (score ≤ 0.05 → âm tính)'
            if v3_lr_row and v3_lr_row['score'] <= 0.05
            else 'Tầng 1 Token LR chốt sớm (score ≥ 0.60 → dương tính)'
        )
    )

    v3_lines = _v3_line_attribution(raw_code, used_cnn=v3_used_cnn, top_k=top_k)

    v4_svc = _get_v4_service()
    v4_info = None
    primary_lines = v3_lines
    primary_source = 'DT074-V3 SelectiveCNN (LR/CNN Attribution)'

    if v4_svc is not None:
        v4_info = v4_svc.explain_single(raw_code, top_k_lines=top_k)
        if v4_info['suspicious_lines']:
            primary_lines = [
                {
                    'line': row['line'],
                    'code': row['code'],
                    'suspicion': row['suspicion'],
                    'attention': row['attention'],
                    'line_vuln_prob': row['line_vuln_prob'],
                    'trigger_tokens': row.get('trigger_tokens', []),
                    'source_model': 'DT074-V4 LineAttnNet',
                }
                for row in v4_info['suspicious_lines']
            ]
            primary_source = 'DT074-V4 LineAttnNet (Line-Level MIL Attention)'

    any_alert = bool((v3_sel_row and v3_sel_row['predicted_vulnerable']) or (v4_info and v4_info['predicted_vulnerable']))
    return {
        'v3_used_cnn': v3_used_cnn,
        'v3_route_reason': v3_route,
        'v4': v4_info,
        'primary_source': primary_source,
        'any_ml_alert': any_alert,
        'suspicious_lines': primary_lines if any_alert else [],
        'v3_lines': v3_lines if (v3_sel_row and v3_sel_row['predicted_vulnerable']) else [],
        'disclaimer': (
            'Vùng nghi ngờ được trích trực tiếp từ trọng số mô hình học máy (Line-Attention / CNN CAM / Token LR) '
            'để hỗ trợ rà soát khi phân tích tĩnh chưa phủ tới; không thay thế bằng chứng SAST hoặc xác minh khai thác.'
        ),
    }
