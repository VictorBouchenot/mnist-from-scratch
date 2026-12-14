import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from data_mnist import load
from src.model import Dense
from src.shift import random_shift, shift


class TranslationTests(unittest.TestCase):
    def setUp(self):
        self.image = np.arange(9).reshape(3, 3)

    def test_identity(self):
        np.testing.assert_array_equal(shift(self.image), self.image)

    def test_right_no_wrap(self):
        np.testing.assert_array_equal(shift(self.image, 1), [[0,0,1],[0,3,4],[0,6,7]])

    def test_left_no_wrap(self):
        np.testing.assert_array_equal(shift(self.image, -1), [[1,2,0],[4,5,0],[7,8,0]])

    def test_vertical_sign(self):
        np.testing.assert_array_equal(shift(self.image, dy=1), [[0,0,0],[0,1,2],[3,4,5]])
        np.testing.assert_array_equal(shift(self.image, dy=-1), [[3,4,5],[6,7,8],[0,0,0]])

    def test_diagonal(self):
        np.testing.assert_array_equal(shift(self.image, 1, -1), [[0,3,4],[0,6,7],[0,0,0]])

    def test_no_overlap(self):
        self.assertFalse(shift(self.image, dy=3).any())

    def test_zero_augmentation_is_identity(self):
        x = self.image[None, :, :]
        np.testing.assert_array_equal(random_shift(x, np.random.default_rng(0), 0), x)

    def test_augmentation_reproducible(self):
        x = np.repeat(self.image[None, :, :], 20, axis=0)
        np.testing.assert_array_equal(random_shift(x, np.random.default_rng(7), 2),
                                      random_shift(x, np.random.default_rng(7), 2))


class ModelTests(unittest.TestCase):
    def test_all_gradients_numerically(self):
        m = Dense((4,5,3), 12, np.float64)
        x = np.random.default_rng(41).normal(size=(6,4))
        y = np.array([0,1,2,0,1,2])
        _, grads = m.loss_grad(x,y)
        for w,b,(dw,db) in zip(m.weights,m.biases,grads):
            for p, dp in [(w,dw),(b,db)]:
                for idx in np.ndindex(p.shape):
                    old = p[idx]
                    p[idx] = old+1e-5
                    hi = m.loss_grad(x,y)[0]
                    p[idx] = old-1e-5
                    lo = m.loss_grad(x,y)[0]
                    p[idx] = old
                    self.assertAlmostEqual((hi-lo)/2e-5, dp[idx], places=7)

    def test_large_logits_finite(self):
        m = Dense((2,2), 12)
        m.biases[0][:] = [10000, -10000]
        loss, grads = m.loss_grad(np.zeros((1,2), dtype=np.float32), np.array([1]))
        self.assertEqual(loss, 20000)
        self.assertTrue(np.isfinite(grads[0][1]).all())

    def test_inputs_are_not_modified(self):
        x = np.ones((2,4)); m = Dense((4,5,3), 12)
        m.loss_grad(x, np.array([0,2])); np.testing.assert_array_equal(x, 1)

    def test_bad_dataset_hash_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/'train-images-idx3-ubyte.gz').write_bytes(b'not MNIST')
            with patch('data_mnist.urlopen') as network:
                with self.assertRaisesRegex(ValueError, 'SHA-256'):
                    load(p, 'train', 60000)
                network.assert_not_called()

    def test_result_controls_match_shift_csv(self):
        s = json.loads(Path('results/rognage.json').read_text())
        with Path('results/decalages.csv').open() as f:
            rows = {(r['modele'], int(r['seed']), int(r['dx']), int(r['dy'])): int(r['corrects'])
                    for r in csv.DictReader(f)}
        self.assertEqual(len(rows), 153)
        for name, vals in s['modeles'].items():
            for r in vals:
                self.assertEqual(rows[name, r['seed'], 0, 0], r['original'])
                self.assertEqual(rows[name, r['seed'], 4, 0], r['decalage'])
                self.assertLessEqual(r['sans_perte_original'], s['sans_perte'])
