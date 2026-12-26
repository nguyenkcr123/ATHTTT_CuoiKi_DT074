"""Fast CPU inference and native line-level explainability for DT074-V4 Selective LineAttn Cascade."""
import json
from pathlib import Path
import sys

import joblib
import numpy as np
from scipy import sparse
from scipy.special import expit
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.v4_multidomain.model import (
    LineAttnNet,
    MAX_LINES,
    MAX_LINE_TOKS,
    apply_temperature,
    encode_lines_batch,
)
from experiments.v4_multidomain.preprocess import normalize_multiline, security_features_v4

HERE = Path(__file__).resolve().parent
MODELS = HERE / 'models'
RESULTS = HERE / 'results'
SEEDS = [42, 123, 2026]


class ServingV4:
    """Three-seed ensemble serving for DT074-V4 with calibrated routing and native line attribution."""

    def __init__(self):
        self.rep = joblib.load(MODELS / 'representations.joblib')
        self.frozen = json.loads((RESULTS / 'frozen_v4.json').read_text(encoding='utf-8'))
        self.vocab = self.rep['vocab']
        self.cwe_labels = self.rep['cwe_labels']
        self.word = self.rep['word']
        self.scaler = self.rep['scaler']
        self.stage1 = {}
        self.nets = {}
        for seed in SEEDS:
            lin = joblib.load(MODELS / f'seed{seed}/linear_models.joblib')
            self.stage1[seed] = lin['stage1_lr_sec']
            ck = torch.load(MODELS / f'seed{seed}/line_attn.pt', map_location='cpu', weights_only=False)
            net = LineAttnNet(vocab_size=ck['vocab_size'], num_cwes=ck['num_cwes'])
            net.load_state_dict(ck['state_dict'])
            net.eval()
            self.nets[seed] = net

    def _stage1_features(self, flat_codes):
        w = self.word.transform(flat_codes)
        s = self.scaler.transform(security_features_v4(flat_codes)).astype(np.float32)
        return sparse.hstack([w, sparse.csr_matrix(s * 0.15)], format='csr')

    def stage1_probs(self, flat_codes):
        x = self._stage1_features(flat_codes)
        logits = np.mean([self.stage1[s].decision_function(x) for s in SEEDS], axis=0)
        temp = self.frozen['ensemble']['stage1_lr_sec']['temperature']
        return apply_temperature(logits, temp), logits

    def neural_forward(self, lines_batch):
        x_np, mask_np, line_nums = encode_lines_batch(lines_batch, self.vocab, MAX_LINES, MAX_LINE_TOKS)
        x = torch.from_numpy(x_np)
        m = torch.from_numpy(mask_np)
        logits_list, cwe_list, alpha_list, line_sig_list = [], [], [], []
        with torch.inference_mode():
            for seed in SEEDS:
                out = self.nets[seed](x, m)
                logits_list.append(out['logit'].numpy().astype(np.float64))
                cwe_list.append(torch.softmax(out['cwe_logits'], dim=-1).numpy().astype(np.float64))
                alpha_list.append(out['alpha'].numpy().astype(np.float64))
                line_sig_list.append(torch.sigmoid(out['line_logits']).numpy().astype(np.float64))
        logits = np.mean(logits_list, axis=0)
        temp = self.frozen['ensemble']['v4_line_attn']['temperature']
        probs = apply_temperature(logits, temp)
        cwe_probs = np.mean(cwe_list, axis=0)
        alpha = np.mean(alpha_list, axis=0)
        line_sig = np.mean(line_sig_list, axis=0)
        return probs, logits, cwe_probs, alpha, line_sig, line_nums

    def predict(self, raw_codes, method='cascade', precomputed=None):
        """Predict calibrated probabilities for raw_codes or precomputed [(flat, lines), ...]."""
        if precomputed is not None:
            flats = [p[0] for p in precomputed]
            lines_batch = [p[1] for p in precomputed]
        else:
            parsed = [normalize_multiline(c) for c in raw_codes]
            flats = [p[0] for p in parsed]
            lines_batch = [p[1] for p in parsed]

        if method == 'neural':
            probs, _, _, _, _, _ = self.neural_forward(lines_batch)
            return probs, np.ones(len(flats), dtype=bool)

        p1, _ = self.stage1_probs(flats)
        gate = self.frozen['ensemble']['v4_selective_cascade']
        hard = (p1 > gate['low']) & (p1 < gate['high'])
        out = p1.copy()
        if hard.any():
            hard_idx = np.flatnonzero(hard)
            p_nn, _, _, _, _, _ = self.neural_forward([lines_batch[i] for i in hard_idx])
            out[hard_idx] = p_nn
        return out, hard

    def explain_single(self, raw_code, top_k_lines=5):
        """Run full V4 cascade + native line-level attention + Stage-1 token attribution on one file."""
        flat, lines = normalize_multiline(raw_code)
        raw_lines = raw_code.replace('\r\n', '\n').replace('\r', '\n').split('\n')
        gate = self.frozen['ensemble']['v4_selective_cascade']
        p1_arr, _ = self.stage1_probs([flat])
        p1 = float(p1_arr[0])
        used_neural = bool(gate['low'] < p1 < gate['high'])

        # Compute primary LineAttnNet prediction & attribution alongside fast Cascade variant
        p_nn_arr, _, cwe_probs, alpha, line_sig, line_nums = self.neural_forward([lines])
        p_nn = float(p_nn_arr[0])
        la_threshold = float(self.frozen['ensemble']['v4_line_attn']['threshold'])
        cascade_score = p_nn if used_neural else p1
        cascade_threshold = float(gate['threshold'])
        predicted = bool(p_nn >= la_threshold)

        # Combine Line-Attention weight with per-line MIL vulnerability probability
        nums = line_nums[0]
        raw_scores = []
        if nums:
            a_vec = alpha[0, :len(nums)]
            s_vec = line_sig[0, :len(nums)]
            combined = a_vec * s_vec
            c_max = float(combined.max()) if combined.size else 0.0
            for idx_pos, ln in enumerate(nums):
                if 1 <= ln <= len(raw_lines):
                    raw_scores.append({
                        'line': int(ln),
                        'code': raw_lines[ln - 1],
                        'attention': round(float(a_vec[idx_pos]), 4),
                        'line_vuln_prob': round(float(s_vec[idx_pos]), 4),
                        'suspicion': round(float(combined[idx_pos] / c_max) if c_max > 1e-9 else 0.0, 4),
                    })
            raw_scores.sort(key=lambda r: (r['suspicion'], r['line_vuln_prob']), reverse=True)

        # Top Stage-1 positive token weights per line for transparent lexical evidence
        vocab_w = self.word.vocabulary_
        w_dim = len(vocab_w)
        coef_mean = np.mean([self.stage1[s].coef_[0, :w_dim] for s in SEEDS], axis=0)
        token_hits = []
        for ln, tok_str in lines:
            toks = tok_str.split()
            terms = toks + [f'{toks[i]} {toks[i + 1]}' for i in range(len(toks) - 1)]
            pos_terms = []
            for t in set(terms):
                idx = vocab_w.get(t)
                if idx is not None and coef_mean[idx] > 0.25:
                    pos_terms.append((float(coef_mean[idx]), t))
            if pos_terms:
                pos_terms.sort(reverse=True)
                token_hits.append({
                    'line': int(ln),
                    'weight': round(sum(w for w, _ in pos_terms[:3]), 3),
                    'tokens': [t for _, t in pos_terms[:4]],
                })
        token_hits.sort(key=lambda r: r['weight'], reverse=True)
        token_by_line = {h['line']: h['tokens'] for h in token_hits}

        top_lines = []
        for item in raw_scores[:top_k_lines]:
            if item['line_vuln_prob'] < 0.15 and not predicted:
                continue
            item['trigger_tokens'] = token_by_line.get(item['line'], [])
            top_lines.append(item)

        # Top-3 predicted CWE classes
        top_cwe_idx = np.argsort(cwe_probs[0])[::-1][:3]
        top_cwes = [
            {'cwe': f'CWE-{self.cwe_labels[i]}' if self.cwe_labels[i] != 'other' else 'Khác',
             'prob': round(float(cwe_probs[0, i]), 4)}
            for i in top_cwe_idx
        ]

        return {
            'model': 'DT074-V4 LineAttnNet (Primary)',
            'score': round(p_nn, 6),
            'cascade_score': round(cascade_score, 6),
            'cascade_threshold': round(cascade_threshold, 6),
            'stage1_score': round(p1, 6),
            'neural_score': round(p_nn, 6),
            'threshold': round(la_threshold, 6),
            'gate_low': gate['low'],
            'gate_high': gate['high'],
            'used_neural': True,
            'cascade_used_neural': used_neural,
            'route_reason': (
                f'Mô hình chính LineAttnNet chạy đầy đủ (Biến thể Cascade: p₁={p1*100:.1f}% '
                + ('nằm trong cổng → gọi LineAttnNet)' if used_neural else 'chốt sớm ở Tầng 1)')
            ),
            'predicted_vulnerable': predicted,
            'top_cwes': top_cwes,
            'suspicious_lines': top_lines,
        }


def is_available():
    return (RESULTS / 'frozen_v4.json').is_file() and (MODELS / 'representations.joblib').is_file()
