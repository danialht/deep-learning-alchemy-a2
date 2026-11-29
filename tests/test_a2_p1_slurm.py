"""P1(c) CLI routing checks; no scheduler, CUDA, or Modal access."""
import contextlib
import io
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from experiments.a2 import p1_learning_rate as p1


class P1SlurmTests(unittest.TestCase):
    def setUp(self):
        helper = ModuleType('experiments.a2.cluster_launcher')
        helper.config = Mock(side_effect=lambda **kwargs: SimpleNamespace(weight_decay=.1, **kwargs))
        helper.launch_training_jobs = Mock(return_value=[{'slurm_job_id': '123_0'}])
        self.helper = helper
        self.modules = patch.dict(sys.modules, {'experiments.a2.cluster_launcher': helper})
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def call(self, *options):
        with contextlib.redirect_stdout(io.StringIO()):
            return p1.main(['--predicted-lrs', '.003727', '.002227', *options])

    def test_preview_never_submits_and_builds_requested_five(self):
        self.call()
        self.helper.launch_training_jobs.assert_not_called()
        calls = [c.kwargs for c in self.helper.config.call_args_list]
        self.assertEqual([c['learning_rate'] for c in calls], [.0015,.003,.006,.003727,.002227])
        self.assertTrue(all(c['tokens'] == 4_915_200_000 for c in calls))

    def test_execute_uses_slurm_union_and_forwards_options(self):
        self.call('--execute', '--max-parallel-runs', '5', '--time-limit', '12:00:00')
        self.helper.launch_training_jobs.assert_called_once()
        kwargs = self.helper.launch_training_jobs.call_args.kwargs
        self.assertEqual(kwargs['gpu'], 'any')
        self.assertEqual(kwargs['max_parallel_runs'], 5)
        self.assertEqual(kwargs['time_limit'], '12:00:00')
        self.assertFalse(kwargs['dry_run'])

    def test_dry_run_does_not_submit(self):
        self.call('--dry-run', '--gpu', 'H200')
        kwargs = self.helper.launch_training_jobs.call_args.kwargs
        self.assertTrue(kwargs['dry_run'])
        self.assertEqual(kwargs['gpu'], 'H200')

    def test_duplicate_and_invalid_predictions(self):
        self.assertEqual(len(p1.runs([.0015, .003])), 3)
        for values in ([0,.003], [float('nan'),.003], [.003], [float('inf'),.003]):
            with self.assertRaises(ValueError):
                p1.runs(values)


if __name__ == '__main__':
    unittest.main()
