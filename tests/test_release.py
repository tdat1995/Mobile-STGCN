"""Offline checks using only the released states and synthetic inputs."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from evaluate import PAPER, ROOT, load_model
from mobilestgcn.data import SPLITS, features
from mobilestgcn.distillation import read_teacher
from mobilestgcn.ema import MultiDecayEMA
from mobilestgcn.jmda import mix
from mobilestgcn.model import BUDGETS
from train import learning_rate


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(17)

    @torch.inference_mode()
    def test_all_checkpoints_and_export(self):
        keys = {f"{split}/{name}" for split in SPLITS for name in BUDGETS}
        paths = {
            p.relative_to(ROOT / "weights").with_suffix("").as_posix()
            for p in (ROOT / "weights").rglob("*.pt")
        }
        self.assertEqual(keys, paths)
        self.assertEqual(keys, set(PAPER))
        x = torch.randn(2, 9, 64, 25, 2)
        x[0, :, :, :, 1] = 0
        for key in sorted(keys):
            with self.subTest(key=key):
                split, name = key.split("/")
                self.assertEqual(PAPER[key]["samples"], SPLITS[split][3])
                model = load_model(split, name)
                y = model(x)
                self.assertEqual(tuple(y.shape), (2, SPLITS[split][0]))
                self.assertTrue(torch.isfinite(y).all())
                torch.testing.assert_close(model.export()(x), y, rtol=0, atol=0)

    def test_missing_person(self):
        raw = np.random.RandomState(17).normal(size=(1, 80, 25, 3)).astype(np.float32)
        cfg = {
            "data": {"frames": 64},
            "evaluation": {"primary": "E2-64", "center_crop": [0.95]},
            "augmentation": {},
            "skeletal_axis_alignment": True,
        }
        x, valid = features(raw, cfg, False, None)
        self.assertEqual(x.shape, (9, 64, 25, 2))
        self.assertFalse(x[..., 1].any())
        self.assertTrue(valid[:, 0].all())
        self.assertFalse(valid[:, 1].any())
        self.assertFalse(x[6:, -1].any())

    def test_mix_conserves_labels(self):
        labels = torch.arange(8)
        for classes in (60, 120):
            x = torch.randn(8, 9, 64, 25, 2)
            valid = torch.ones(8, 64, 2, dtype=torch.bool)
            _, q, w = mix(x, labels, valid, classes)
            self.assertEqual(q.size(1), classes)
            torch.testing.assert_close(q[:, :8], w)
            torch.testing.assert_close(w.sum(1), torch.ones(8))

    def test_schedule_and_ema(self):
        for epoch, lr in [
            (1, 0.01),
            (5, 0.05),
            (110, 0.05),
            (111, 0.005),
            (120, 0.005),
            (121, 0.0005),
        ]:
            self.assertAlmostEqual(learning_rate(epoch), lr)
        net = torch.nn.BatchNorm1d(2)
        ema = MultiDecayEMA(net, 1)
        self.assertFalse(ema.after_optimizer_step(net, 1))
        self.assertTrue(ema.after_optimizer_step(net, 2))
        with torch.no_grad():
            net.weight.add_(1)
            net.running_mean.add_(1)
        self.assertTrue(ema.after_optimizer_step(net, 3))
        shadow = ema.evaluation_module("ema_medium", net)
        torch.testing.assert_close(shadow.weight, torch.full((2,), 1.001))
        torch.testing.assert_close(shadow.running_mean, torch.full((2,), 0.001))

    def test_cache_alignment(self):
        items = [dict(frame_dir="a", label=0), dict(frame_dir="b", label=1)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache.npz"
            logits = np.eye(2, dtype=np.float32)
            np.savez(path, ids=["b", "a"], labels=[1, 0], logits=logits)
            torch.testing.assert_close(
                read_teacher(path, items, 2), torch.from_numpy(logits).flip(0)
            )
            np.savez(path, ids=["a", "a"], labels=[0, 0], logits=logits)
            with self.assertRaises(ValueError):
                read_teacher(path, items, 2)
