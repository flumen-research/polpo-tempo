import unittest
from pathlib import Path
from unittest.mock import patch
import tempfile
import numpy as np
import torch
from polpo_finance import FinanceNano, from_hub

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "base"
HEAD = ROOT / "Coupling-37.safetensors"


class Release(unittest.TestCase):
    def test_reference(self):
        x = np.loadtxt(ROOT / "history.csv", delimiter=",").T
        model = FinanceNano(BASE, HEAD)
        def draw():
            return model.sample(x, mode="price", seed=37, num_samples=2048)
        y = draw()
        self.assertTrue(torch.equal(y, draw()))
        w = 100000 * (y[0].numpy() / x[:, -1:]).mean(1)
        self.assertEqual((w.min(1) < 95000).sum(), 277)
        np.testing.assert_allclose(np.quantile(w[:, -1], [.05, .5, .95]),
                                   [94142.80, 100071.43, 105921.36], rtol=0, atol=.03)

    def test_invalid(self):
        m = FinanceNano(BASE, HEAD)
        for x in [np.zeros((1, 32)), np.zeros((101, 32)), np.zeros((2, 31)),
                  np.full((2, 32), np.nan), np.ones(32)]:
            self.assertRaises(ValueError, m.sample, x)
        for kw in [dict(mode="price"), dict(horizon=261), dict(horizon=0), dict(num_samples=0)]:
            self.assertRaises(ValueError, m.sample, np.zeros((2, 32)), **kw)

    def test_identity(self):
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "head"
            self.assertRaises(FileNotFoundError, FinanceNano, BASE, bad)
            bad.write_bytes(b"invalid")
            self.assertRaises(ValueError, FinanceNano, BASE, bad)

    def test_snapshot(self):
        with patch("huggingface_hub.snapshot_download", return_value=ROOT) as fetch:
            self.assertIsInstance(from_hub(), FinanceNano)
            self.assertEqual(fetch.call_args.kwargs["revision"], "v0.1.0")
