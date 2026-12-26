"""Unit tests for DT074-V4 preprocessing, LineAttnNet masking/attribution, and v2 localization."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.v4_multidomain.model import LineAttnNet, apply_temperature, encode_lines_batch, fit_temperature
from experiments.v4_multidomain.preprocess import extract_clean_lines, normalize_multiline, select_lines
from localization.engine import detect_language


class TestV4Integrity(unittest.TestCase):
    def test_comments_removed_preserving_exact_line_numbers(self):
        raw = (
            "// line 1 comment\n"
            "/* line 2\n"
            "   line 3 */\n"
            "class BenchmarkTest00001 {\n"
            "  void bad(Request r) {\n"
            "    String x = r.getParameter(\"id\");\n"
            "  }\n"
            "}\n"
        )
        lines = extract_clean_lines(raw)
        line_map = dict(lines)
        self.assertIn(4, line_map)
        self.assertIn(6, line_map)
        self.assertNotIn('BenchmarkTest00001', line_map[4])
        self.assertNotIn('bad', line_map[5])
        self.assertIn('getParameter', line_map[6])

    def test_select_lines_keeps_security_lines_in_long_files(self):
        lines = [(i, f'int v{i} = {i} ;') for i in range(1, 120)]
        lines[59] = (60, 'stmt . executeQuery ( "SELECT " + user ) ;')
        selected = select_lines(lines, max_lines=32)
        self.assertEqual(len(selected), 32)
        nums = [ln for ln, _ in selected]
        self.assertEqual(nums, sorted(nums))
        self.assertIn(60, nums)

    def test_line_attn_net_forward_and_mask(self):
        vocab = {'stmt': 2, 'executeQuery': 3, 'user': 4, 'safe': 5}
        batch = [
            [(1, 'stmt executeQuery user'), (2, 'safe')],
            [(10, 'safe')],
        ]
        x_np, mask_np, nums = encode_lines_batch(batch, vocab, max_lines=8, max_toks=8)
        self.assertEqual(nums, [[1, 2], [10]])
        net = LineAttnNet(vocab_size=10, num_cwes=4)
        out = net(torch.from_numpy(x_np), torch.from_numpy(mask_np))
        self.assertEqual(out['logit'].shape, (2,))
        self.assertEqual(out['cwe_logits'].shape, (2, 4))
        # Padded line slot for second sample must have zero attention weight
        self.assertAlmostEqual(float(out['alpha'][1, 1].detach()), 0.0, places=6)
        self.assertAlmostEqual(float(out['alpha'][1].detach().sum()), 1.0, places=5)

    def test_temperature_scaling_improves_overconfident_nll(self):
        rng = np.random.default_rng(7)
        y = rng.integers(0, 2, size=400)
        # Overconfident logits with 15% label noise
        logits = np.where(y == 1, 8.0, -8.0) + rng.normal(0, 1.0, size=400)
        flip = rng.random(400) < 0.15
        y_noisy = np.where(flip, 1 - y, y)
        t = fit_temperature(logits, y_noisy)
        self.assertGreater(t, 1.5)
        p_raw = apply_temperature(logits, 1.0)
        p_cal = apply_temperature(logits, t)
        nll_raw = -np.mean(y_noisy * np.log(np.clip(p_raw, 1e-7, 1 - 1e-7)) + (1 - y_noisy) * np.log(np.clip(1 - p_raw, 1e-7, 1 - 1e-7)))
        nll_cal = -np.mean(y_noisy * np.log(np.clip(p_cal, 1e-7, 1 - 1e-7)) + (1 - y_noisy) * np.log(np.clip(1 - p_cal, 1e-7, 1 - 1e-7)))
        self.assertLess(nll_cal, nll_raw)

    def test_language_detection(self):
        self.assertEqual(detect_language('def f(): pass', 'app.py'), 'python')
        self.assertEqual(detect_language('class A {}', 'A.java'), 'java')
        self.assertEqual(detect_language('import hashlib\ndef run():\n    hashlib.md5(b"x")', ''), 'python')


if __name__ == '__main__':
    unittest.main()
