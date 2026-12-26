"""DT074 V4 Hierarchical Line-Attention Network with Line-MIL, Auxiliary CWE, and Calibration."""
from collections import Counter
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
import torch
from torch import nn
import torch.nn.functional as F

from experiments.v4_multidomain.preprocess import select_lines

MAX_LINES = 64
MAX_LINE_TOKS = 24


def build_vocab(records, max_vocab=20000):
    counts = Counter()
    for r in records:
        for _, line_toks in r['lines']:
            counts.update(line_toks.split())
    return {tok: i + 2 for i, (tok, _) in enumerate(counts.most_common(max_vocab - 2))}


def encode_lines_batch(records_lines, vocab, max_lines=MAX_LINES, max_toks=MAX_LINE_TOKS):
    """Encode list of [(line_no, token_str), ...] into (token_ids, line_mask, orig_line_nums)."""
    selected_all = [select_lines(lines, max_lines=max_lines) for lines in records_lines]
    batch_max_l = max(1, max(len(s) for s in selected_all))
    b = len(selected_all)
    x = np.zeros((b, batch_max_l, max_toks), dtype=np.int64)
    mask = np.zeros((b, batch_max_l), dtype=np.bool_)
    line_nums = []
    for i, sel in enumerate(selected_all):
        nums = []
        for j, (ln, tok_str) in enumerate(sel):
            toks = tok_str.split()[:max_toks]
            if not toks:
                continue
            x[i, j, :len(toks)] = [vocab.get(t, 1) for t in toks]
            mask[i, j] = True
            nums.append(int(ln))
        line_nums.append(nums)
    return x, mask, line_nums


class LineAttnNet(nn.Module):
    """Hierarchical Line-Level Conv1D + Context Mixing + Gated MIL Attention + CWE Head."""

    def __init__(self, vocab_size, num_cwes, embed_dim=32, line_ch=24, dropout=0.25):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, line_ch, kernel_size=k, padding=k // 2)
            for k in (2, 3, 5)
        ])
        d = line_ch * 3  # 72
        self.line_norm = nn.LayerNorm(d)
        self.ctx_conv = nn.Conv1d(d, d, kernel_size=3, padding=1)
        self.ctx_norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

        # Gated MIL attention (Ilse et al., ICML 2018)
        self.att_v = nn.Linear(d, d // 2)
        self.att_u = nn.Linear(d, d // 2)
        self.att_w = nn.Linear(d // 2, 1)

        # Per-line vulnerability head (weakly-supervised MIL)
        self.line_head = nn.Linear(d, 1)

        # File-level binary and auxiliary CWE heads
        self.file_head = nn.Linear(d * 2, 1)
        self.cwe_head = nn.Linear(d * 2, num_cwes)

    def forward(self, x, mask):
        # x: (B, L, T), mask: (B, L) bool
        b, l, t = x.shape
        emb = self.embed(x.reshape(b * l, t)).transpose(1, 2)  # (B*L, E, T)
        feats = [F.relu(conv(emb)).amax(dim=-1) for conv in self.convs]
        h = torch.cat(feats, dim=-1).reshape(b, l, -1)  # (B, L, d)
        h = self.line_norm(h)
        m_f = mask.unsqueeze(-1).float()
        h = h * m_f

        # Adjacent-line context mixing with residual connection
        ctx = F.relu(self.ctx_conv(h.transpose(1, 2))).transpose(1, 2)
        h = self.ctx_norm(h + self.drop(ctx)) * m_f

        # Per-line MIL vulnerability logits
        line_logits = self.line_head(self.drop(h)).squeeze(-1)  # (B, L)
        masked_line_logits = line_logits.masked_fill(~mask, -1e4)
        mil_logit = masked_line_logits.amax(dim=1)  # (B,)

        # Gated attention pooling across valid lines
        att_h = torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h))
        att_logits = self.att_w(att_h).squeeze(-1).masked_fill(~mask, -1e9)
        alpha = torch.softmax(att_logits, dim=1)  # (B, L)
        alpha = alpha * mask.float()
        alpha = alpha / alpha.sum(dim=1, keepdim=True).clamp(min=1e-8)

        z_att = torch.bmm(alpha.unsqueeze(1), h).squeeze(1)  # (B, d)
        h_for_max = h.masked_fill(~mask.unsqueeze(-1), -1e4)
        z_max = h_for_max.amax(dim=1)  # (B, d)
        z = self.drop(torch.cat([z_att, z_max], dim=-1))  # (B, 2d)

        file_logit = self.file_head(z).squeeze(-1)  # (B,)
        cwe_logits = self.cwe_head(z)  # (B, num_cwes)
        combined_logit = 0.7 * file_logit + 0.3 * mil_logit
        return {
            'logit': combined_logit,
            'file_logit': file_logit,
            'mil_logit': mil_logit,
            'cwe_logits': cwe_logits,
            'alpha': alpha,
            'line_logits': line_logits,
        }


def fit_temperature(logits, y_true):
    """Fit scalar temperature T > 0 on validation logits by minimizing NLL."""
    logits = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)

    def nll(temp):
        z = np.clip(logits / temp, -40.0, 40.0)
        # Stable binary cross entropy from logits
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    res = minimize_scalar(nll, bounds=(0.15, 8.0), method='bounded')
    return float(res.x)


def apply_temperature(logits, temp):
    return expit(np.clip(np.asarray(logits, dtype=np.float64) / float(temp), -40.0, 40.0))
