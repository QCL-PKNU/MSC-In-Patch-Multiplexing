"""Opt-in runtime amendments: default limits and scientific checks remain enforced."""
import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('runner_runtime_test', ROOT / 'collab/runner.py')
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


class RuntimeAmendmentTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.worktree = self.root / '.worktrees/current'
        self.worktree.mkdir(parents=True)
        self.folder = self.root / '.collab/runs/current'
        self.folder.mkdir(parents=True)
        self.project = r.Project(ROOT, json.loads((ROOT / 'collab.json').read_text()))
        self.policy = dict(unlimited_checks=True, unlimited_rounds=True, notifications_only=True,
                           user_instruction='Actual user: continue without time or round caps.',
                           operator_notes='Keep all required checks and scientific acceptance criteria.')
        self.options = dict(self.project.limits, task_class='research', class_reason='test',
                            operating_policy=self.policy)

    def proposal(self, options=None):
        with mock.patch.object(r.execution, 'fingerprint', return_value={'path': 'fake', 'version': 'fake'}):
            return r.execution.proposal(self.project, options or self.options,
                {'allow_unknown_cost': True, 'allow_unverified_codex_model': True})

    def test_explicit_policy_and_default_round_limits(self):
        self.assertEqual(r.operating_policy({}), {})
        for value in (None, False, '', {'unlimited_checks': True}, dict(self.policy, user_instruction=' ')):
            with self.subTest(value=value), self.assertRaises(r.StopRun):
                r.operating_policy({'operating_policy': value})
        for key in ('max_plan_rounds', 'max_code_rounds'):
            self.assertTrue(r.round_limit_reached(self.project.limits, key, 100))
            self.assertFalse(r.round_limit_reached(self.options, key, 100))

    def test_notifications_do_not_create_a_new_question_when_authorized(self):
        cli = r.CLI(ROOT, self.worktree, self.folder, self.options, self.project)
        with contextlib.redirect_stdout(io.StringIO()):
            cli.progress_notice('claude', 'implement', 1, 1,
                {'elapsed_seconds': 1800, 'idle_seconds': 1, 'output_bytes': 12})
        self.assertIsNone(r.continuation_question(self.folder))
        self.assertEqual(json.loads((self.folder / 'latest-notification.json').read_text())['kind'], 'progress_only')

    def test_policy_is_part_of_confirmation_hash(self):
        proposal = self.proposal()
        r.execution.verify_confirmation(proposal, proposal['sha256'])
        proposal['limits']['operating_policy']['unlimited_checks'] = False
        with self.assertRaises(ValueError):
            r.execution.verify_confirmation(proposal, proposal['sha256'])

    def test_manual_policy_requires_confirmation_and_exact_checkout(self):
        state = {'id': 'current', 'worktree': str(self.worktree), 'options': self.options,
                 'protected': r.protected_hashes(self.root), 'execution_approval': self.proposal()}
        path = self.folder / 'state.json'
        r.save(path, state)
        with mock.patch.dict(os.environ, {'COLLAB_OPERATING_STATE': str(path)}):
            policy, stop_file = r.confirmed_check_policy(self.worktree)
            self.assertEqual(policy, self.policy)
            self.assertEqual(stop_file, self.folder / 'STOP')
            with self.assertRaises(r.StopRun):
                r.confirmed_check_policy(self.root)
            state['options']['test_timeout'] = 301
            r.save(path, state)
            with self.assertRaises(r.StopRun):
                r.confirmed_check_policy(self.worktree)
            state['options']['test_timeout'] = 300
            state['execution_approval'] = None
            r.save(path, state)
            with self.assertRaises(ValueError):
                r.confirmed_check_policy(self.worktree)

    def test_control_drift_blocks_inherited_policy(self):
        state = {'id': 'current', 'worktree': str(self.worktree), 'options': self.options,
                 'protected': r.protected_hashes(self.root), 'execution_approval': self.proposal()}
        path = self.folder / 'state.json'
        r.save(path, state)
        (self.worktree / 'collab.json').write_text('{}')
        with mock.patch.dict(os.environ, {'COLLAB_OPERATING_STATE': str(path)}), self.assertRaises(r.StopRun):
            r.confirmed_check_policy(self.worktree)

    def test_migration_rejects_unrelated_or_unmatched_changes(self):
        before = {'collab/runner.py': 'old', 'collab.json': 'fixed'}
        after = dict(before, **{'collab/runner.py': 'new'})
        state = {'protected': before, 'worktree': str(self.worktree)}
        with mock.patch.object(r, 'protected_hashes', return_value=after):
            self.assertEqual(r.validate_runtime_migration(self.root, state, {'before': before, 'after': after}), after)
            with self.assertRaises(r.StopRun):
                r.validate_runtime_migration(self.root, state, {'before': {}, 'after': after})
            with self.assertRaises(r.StopRun):
                r.validate_runtime_migration(self.root, state,
                    {'before': before, 'after': dict(after, **{'collab.json': 'changed'})})
        with mock.patch.object(r, 'protected_hashes', side_effect=[after, before]), self.assertRaises(r.StopRun):
            r.validate_runtime_migration(self.root, state, {'before': before, 'after': after})

    def test_automatic_checks_keep_failures_and_metrics_with_unlimited_time(self):
        command = {'id': 'pytest', 'argv': ['fake'], 'cwd': str(self.worktree), 'timeout': 300}
        plan = {'validation_checks': [{'id': 'pytest', 'targets': []}], 'research_validation': []}
        for unlimited in (False, True):
            opts = self.options if unlimited else self.project.limits
            cli = r.CLI(ROOT, self.worktree, self.folder, opts, self.project)
            def execute(*args, **kwargs):
                kwargs['stdout'].write_text('check output')
                kwargs['stderr'].write_text('')
                return 0
            with mock.patch.object(self.project, 'commands', return_value=[command]), \
                 mock.patch.object(r, 'prepare_check', return_value=(command, {})), \
                 mock.patch.object(r, 'execute', side_effect=execute) as run, \
                 mock.patch.object(r, 'numeric_result', return_value=[{'passed': False}]):
                result = cli.verify(plan, int(unlimited))
            self.assertFalse(result['passed'])
            self.assertEqual(run.call_args.kwargs['timeout'], None if unlimited else 300)
            self.assertEqual(run.call_args.kwargs['stop_file'], self.folder / 'STOP')

    def test_manual_checks_keep_default_limit_and_explicit_stop(self):
        command = {'id': 'pytest', 'argv': ['fake'], 'cwd': str(self.worktree), 'timeout': 300}
        for unlimited in (False, True):
            root = self.root / str(unlimited)
            root.mkdir()
            def execute(*args, **kwargs):
                kwargs['stdout'].write_text('failed')
                kwargs['stderr'].write_text('')
                return 1
            with mock.patch.object(r.Project, 'load', return_value=self.project), \
                 mock.patch.object(self.project, 'commands', return_value=[command]), \
                 mock.patch.object(r, 'confirmed_check_policy', return_value=(self.policy if unlimited else {}, self.folder/'STOP' if unlimited else None)), \
                 mock.patch.object(r, 'prepare_check', return_value=(command, {})), \
                 mock.patch.object(r.policy, 'snapshot', return_value={}), \
                 mock.patch.object(r, 'execute', side_effect=execute) as run, \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(r.cli_check(root, ['pytest'], []), 1)
            self.assertEqual(run.call_args.kwargs['timeout'], None if unlimited else 300)
            self.assertEqual(run.call_args.kwargs['stop_file'], self.folder/'STOP' if unlimited else None)

    def test_amendment_preserves_research_approval_and_does_not_launch_models(self):
        old_options = dict(self.project.limits, task_class='research', class_reason='test')
        previous = self.proposal(old_options)
        before = {'collab/runner.py': 'old'}
        after = {'collab/runner.py': 'new'}
        state = {'id': 'current', 'worktree': str(self.worktree), 'status': 'interrupted',
                 'active_call': None, 'protected': before, 'options': old_options,
                 'config': self.project.data, 'config_sha256': self.project.sha256,
                 'execution_approval': previous, 'user_plan_approval': 'existing approval',
                 'plan': {'scientific_criteria': 'unchanged'}, 'phase': 'implement'}
        authority = self.folder / 'authority.json'
        manifest = self.folder / 'migration.json'
        r.save(authority, self.policy)
        r.save(manifest, {'before': before, 'after': after})
        with mock.patch.object(r, 'ROOT', self.root), \
             mock.patch.object(r, 'find_run', return_value=(self.folder, state)), \
             mock.patch.object(r, 'validate_runtime_migration', return_value=after), \
             mock.patch.object(r.policy, 'check_protections') as protections, \
             mock.patch.object(r.execution, 'fingerprint', return_value={'path': 'fake', 'version': 'fake'}), \
             mock.patch.object(r, 'write_report'), \
             mock.patch.object(r.CLI, 'call', side_effect=AssertionError('model launched')), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(r.main(['operating-policy', 'current', '--authority-file', str(authority),
                                    '--migration-file', str(manifest)]), 0)
        protections.assert_called_once()
        self.assertEqual(state['user_plan_approval'], 'existing approval')
        self.assertEqual(state['plan'], {'scientific_criteria': 'unchanged'})
        self.assertEqual(state['phase'], 'implement')
        self.assertNotIn('execution_approval', state)
        self.assertEqual(state['pending_questions'][0]['stage'], 'execution')
        self.assertTrue((self.folder / 'before-operating-policy-state.json').exists())
        self.assertFalse((self.root / '.collab/operating-policy-link.json').exists())


if __name__ == '__main__':
    unittest.main()
