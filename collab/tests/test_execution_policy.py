"""Controller policy checks; no provider/model calls or research workloads."""
import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('runner_policy_test', ROOT / 'collab/runner.py')
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


class ExecutionPolicyTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.raw = json.loads((ROOT / 'collab.json').read_text())
        self.project = r.Project(ROOT, self.raw)
        self.cli = r.CLI(ROOT, ROOT, self.folder, self.project.limits, self.project)

    def notice(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.cli.progress_notice('codex', 'code_review', 8, 1,
                {'elapsed_seconds': 1800, 'idle_seconds': 12, 'output_bytes': 2048})
        return r.continuation_question(self.folder)

    def test_unlimited_model_time_keeps_bounded_checks(self):
        self.assertIsNone(self.cli.timeout('call_timeout'))
        self.assertEqual(self.cli.timeout('test_timeout'), 300)
        self.assertIsNone(self.project.data['idle_timeout'])
        self.assertIsNone(self.project.data['max_cost_usd'])
        self.assertEqual(self.project.data['models'], {
            'claude': {'model': 'claude-fable-5-1', 'effort': 'high'},
            'codex': {'model': 'gpt-6-astra', 'effort': 'high'}})

    def test_legacy_config_normalization_preserved(self):
        path = ROOT / '.collab/runs/20261013-095054-b03373/state.json'
        if not path.exists():
            self.skipTest('Historical local run is not present in this checkout')
        state = json.loads(path.read_text())
        self.assertEqual(r.Project(ROOT, state['config']).sha256, state['config_sha256'])

    def test_finite_limits_still_apply(self):
        options = dict(self.project.limits, call_timeout=15, wall_timeout=60)
        cli = r.CLI(ROOT, ROOT, self.folder, options, self.project)
        self.assertEqual(cli.timeout('call_timeout'), 15)
        cli.deadline = r.time.monotonic() - 1
        with self.assertRaises(r.StopRun):
            cli.timeout('call_timeout')

    def test_reject_invalid_limits_and_watch(self):
        for path, value in [('test_timeout', None), ('call_timeout', 0), ('wall_timeout', True)]:
            raw = copy.deepcopy(self.raw)
            raw['limits'][path] = value
            with self.assertRaises(r.ConfigError):
                r.Project(ROOT, raw)
        for value in (0, -1, True, None):
            raw = copy.deepcopy(self.raw)
            raw['continuation_watch']['notify_interval'] = value
            with self.assertRaises(r.ConfigError):
                r.Project(ROOT, raw)

    def test_watch_is_bound_to_execution_confirmation(self):
        options = dict(self.project.limits, task_class='research', class_reason='test')
        with mock.patch.object(r.execution, 'fingerprint', return_value={'path': 'fake', 'version': 'fake'}):
            proposal = r.execution.proposal(self.project, options, {
                'allow_unknown_cost': True, 'allow_unverified_codex_model': True})
        r.execution.verify_confirmation(proposal, proposal['sha256'])
        proposal['continuation_watch']['notify_interval'] = 1
        with self.assertRaises(ValueError):
            r.execution.verify_confirmation(proposal, proposal['sha256'])

    def test_all_model_stages_receive_high_without_time_or_cost_cap(self):
        options = dict(self.project.limits, task_class='research', class_reason='test')
        fingerprint = {'path': 'fake', 'version': 'fake'}
        with mock.patch.object(r.execution, 'fingerprint', return_value=fingerprint):
            proposal = r.execution.proposal(self.project, options, {
                'allow_unknown_cost': True, 'allow_unverified_codex_model': True})
            cli = r.CLI(ROOT, ROOT, self.folder, options, self.project, execution_approval=proposal)
            for number, (who, stage) in enumerate((('claude', 'plan'), ('claude', 'implement'),
                    ('codex', 'plan_review'), ('codex', 'code_review')), 1):
                with self.subTest(who=who, stage=stage), \
                     mock.patch.object(r, 'digest', return_value='unchanged'), \
                     mock.patch.object(r, 'execute', side_effect=r.RequestedStop('mock stop')) as execute:
                    with self.assertRaises(r.RequestedStop):
                        cli.call(who, stage, '{}', r.REVIEW, number)
                    argv = execute.call_args.args[0]
                    kwargs = execute.call_args.kwargs
                    self.assertIsNone(kwargs['timeout'])
                    self.assertIsNone(kwargs['idle_timeout'])
                    self.assertEqual(kwargs['notice_interval'], 1800)
                    self.assertNotIn('--max-budget-usd', argv)
                    self.assertEqual(argv[argv.index('--model') + 1], self.raw['models'][who]['model'])
                    if who == 'claude':
                        self.assertEqual(argv[argv.index('--effort') + 1], 'high')
                    else:
                        self.assertIn('model_reasoning_effort="high"', argv)

    def test_unanswered_notice_is_not_replaced_or_approved(self):
        first = self.notice()
        self.assertEqual(first, self.notice())
        self.assertIn('codex/code_review', first['reason'])
        questions = r.visible_questions(self.folder, {'pending_questions': [
            {'stage': 'plan_approval', 'question': 'plan'}]})
        self.assertEqual([q['stage'] for q in questions], ['plan_approval', 'continuation'])

    def test_continue_requires_current_id_and_actual_answer_does_not_launch(self):
        first = self.notice()
        answer = self.folder / 'answer.txt'
        answer.write_text('계속 진행해 주세요')
        with mock.patch.object(r, 'find_run', return_value=(self.folder, {})), \
             mock.patch.object(r.CLI, 'call', side_effect=AssertionError('model launched')), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(r.main(['continue', '--request-id', 'stale', '--answer-file', str(answer)]), 2)
            self.assertEqual(r.main(['continue', '--request-id', first['request_id'], '--answer-file', str(answer)]), 0)
        self.assertIsNone(r.continuation_question(self.folder))
        second = self.notice()
        self.assertNotEqual(first['request_id'], second['request_id'])
        self.assertIsNotNone(r.continuation_question(self.folder))

    def test_empty_answer_does_not_approve(self):
        first = self.notice()
        answer = self.folder / 'empty.txt'
        answer.write_text(' ')
        with mock.patch.object(r, 'find_run', return_value=(self.folder, {})), \
             contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(r.main(['continue', '--request-id', first['request_id'], '--answer-file', str(answer)]), 2)
        self.assertIsNotNone(r.continuation_question(self.folder))

    def test_workflow_waits_before_any_next_step(self):
        self.notice()
        state = {'id': 'fixture', 'config': self.project.data, 'config_sha256': self.project.sha256,
            'worktree': str(ROOT), 'options': self.project.limits, 'phase': 'plan_review'}
        provider = mock.Mock()
        workflow = r.Workflow(ROOT, self.folder, state, provider, self.project)
        with mock.patch.object(workflow, 'checkpoint'), mock.patch.object(workflow, 'event'):
            with self.assertRaises(r.NeedsUser):
                workflow.run()
        self.assertEqual(state['status'], 'awaiting_user')
        self.assertEqual(state['phase'], 'plan_review')
        provider.call.assert_not_called()

    def test_unlimited_process_finishes_with_notices(self):
        notices = []
        code = r.execute([sys.executable, '-c', 'import time; time.sleep(1.3); print("finished")'],
            cwd=self.folder, env=os.environ.copy(), prompt='', stdout=self.folder/'out',
            stderr=self.folder/'err', timeout=None, progress=notices.append, notice_interval=0.05)
        self.assertEqual(code, 0)
        self.assertTrue(notices)
        self.assertIn('finished', (self.folder/'out').read_text())

    def test_stop_works_during_unlimited_supervised_call(self):
        stop = self.folder / 'STOP'
        with (self.folder/'lease').open('w') as lease:
            with self.assertRaises(r.RequestedStop):
                r.execute([sys.executable, '-c', 'import time; time.sleep(20)'],
                    cwd=self.folder, env=os.environ.copy(), prompt='', stdout=self.folder/'out',
                    stderr=self.folder/'err', timeout=None, stop_file=stop, lease_fd=lease.fileno(),
                    progress=lambda _: stop.write_text('stop'), notice_interval=0.05)

    def test_finite_execute_timeout_still_fails(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            r.execute([sys.executable, '-c', 'import time; time.sleep(20)'],
                cwd=self.folder, env=os.environ.copy(), prompt='', stdout=self.folder/'out',
                stderr=self.folder/'err', timeout=0.05)
