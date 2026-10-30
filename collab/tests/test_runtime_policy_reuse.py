"""A newly authorized run can reuse the installed policy without a dummy code change."""
import importlib.util
from pathlib import Path
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('runner_policy_reuse_test', ROOT / 'collab/runner.py')
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


class RuntimePolicyReuseTest(unittest.TestCase):
    def test_unchanged_fingerprints_are_checked_in_both_checkouts(self):
        baseline = {'collab/runner.py': 'installed', 'collab.json': 'fixed'}
        state = {'protected': baseline, 'worktree': '/test/worktree'}
        with mock.patch.object(r, 'protected_hashes', return_value=baseline) as hashes:
            self.assertEqual(r.validate_runtime_migration(Path('/test/root'), state,
                {'before': baseline, 'after': dict(baseline)}), baseline)
        self.assertEqual(hashes.call_args_list,
                         [mock.call(Path('/test/root')), mock.call(Path('/test/worktree'))])

    def test_unchanged_manifest_cannot_hide_control_drift(self):
        baseline = {'collab/runner.py': 'installed', 'collab.json': 'fixed'}
        state = {'protected': baseline, 'worktree': '/test/worktree'}
        for changed_index in (0, 1):
            values = [dict(baseline), dict(baseline)]
            values[changed_index]['collab.json'] = 'changed'
            with self.subTest(checkout=changed_index), \
                 mock.patch.object(r, 'protected_hashes', side_effect=values), \
                 self.assertRaises(r.StopRun):
                r.validate_runtime_migration(Path('/test/root'), state,
                    {'before': baseline, 'after': dict(baseline)})

    def test_reuse_cannot_add_or_drop_protected_entries(self):
        baseline = {'collab/runner.py': 'installed', 'collab.json': 'fixed'}
        state = {'protected': baseline, 'worktree': '/test/worktree'}
        for after in ({'collab/runner.py': 'installed'}, dict(baseline, extra='x')):
            with self.subTest(after=after), self.assertRaises(r.StopRun):
                r.validate_runtime_migration(Path('/test/root'), state,
                    {'before': baseline, 'after': after})


if __name__ == '__main__':
    unittest.main()
