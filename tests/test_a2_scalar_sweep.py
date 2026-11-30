"""Independent check of pooled scalar Monte Carlo uncertainty."""
import unittest
import numpy as np
from experiments.a2.p31_scalar.sweep import pool


class ScalarSweepTests(unittest.TestCase):
    def test_pooled_statistics_match_concatenated_trajectories(self):
        rng = np.random.default_rng(37)
        # Deliberately different replicate means test the between-group term.
        samples = [rng.normal(i, i+1, 512)**2 for i in range(8)]
        rows = [dict(batch=4, lr=.01, loss=float(x.mean()),
                     se=float(x.std(ddof=1)/np.sqrt(len(x))), samples=len(x),
                     seed=i, source=f'replicate_{i}.npz') for i,x in enumerate(samples)]
        result = pool(rows)[0]
        combined = np.concatenate(samples)
        self.assertAlmostEqual(result['loss'], combined.mean())
        self.assertAlmostEqual(result['se'], combined.std(ddof=1)/np.sqrt(len(combined)))
        self.assertEqual(result['samples'], 4096)
        self.assertEqual(result['replicates'], 8)
        self.assertEqual(len(result['sources']), 8)
        self.assertEqual(len(result['seeds']), 8)
        # A distinct LR must remain a distinct setting.
        other = dict(rows[0], lr=.02)
        grouped = pool(rows+[other])
        self.assertEqual(len(grouped), 2)
        self.assertEqual(next(r for r in grouped if r['lr']==.02), other)


if __name__ == '__main__':
    unittest.main()
