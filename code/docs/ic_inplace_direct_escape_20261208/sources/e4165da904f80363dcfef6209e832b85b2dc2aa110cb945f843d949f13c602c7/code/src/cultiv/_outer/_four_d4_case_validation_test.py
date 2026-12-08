"""Complete signed actual body checks for individually verified d3 cases."""

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from cultiv._outer import REPO_ROOT, _four_seam as fs, _four_d4_flow as fast
from cultiv._outer import _four_d4_case_body as body
from cultiv._outer import _four_d4_frame_instrument_test as certificate
from cultiv._outer._boundary_frame_algebra import bits
from cultiv._outer._expanded_frame_instrument_test import _shared_input_harness


def load_case_context(c, *, check=None):
    if c not in (1, 2, 3):
        raise ValueError('no captured body bound for this case')
    check = check or {1: '20261118-182702-448379', 2: '20261118-204204-757439',
                      3: '20261118-204206-416004'}[c]
    side = 'S' if c == 3 else 'N'
    name = f'd3c{c}{side}_g3o0k'+('B' if c == 2 else 'A')
    window_origin = REPO_ROOT/'.collab/checks/20261118-113838-411257/pytest-outer-diagnostic'/name
    candidate_path = REPO_ROOT/f'code/docs/outer/d4_{name}_frame_candidate_20261118.json'
    ctx = body.load_context(origin=REPO_ROOT/f'.collab/checks/{check}/pytest-outer-diagnostic',
                            program_name=f'd4_d3c{c}{side}_actual_post2.json',
                            window_origin=window_origin, candidate_path=candidate_path, side=side)
    ctx.update(window_origin=window_origin, candidate_path=candidate_path, side=side, case_name=name)
    return ctx


def install_case_context(monkeypatch, c):
    ctx = load_case_context(c)
    window, _, old_rows, corrections, details, wend, gend, candidate_sha = certificate._context(
        origin=ctx['window_origin'], path=ctx['candidate_path'])
    rows = {j: (sum(1 << r for r in rs), sign) for j, (rs, sign) in ctx['record_map'].items()}
    perm = ctx['permutation']
    move = lambda mask: sum(1 << perm[r] for r in bits(mask))
    assert all(rows[j] == (move(mask), sign) for j, (mask, sign) in old_rows.items())
    corrections = [(x, z, move(mask), sign) for x, z, mask, sign in corrections]
    details = [dict(f, records=[perm[r] for r in f['records']]) for f in details]
    shared, _ = _shared_input_harness(ctx['gate'], window)
    monkeypatch.setattr(certificate, '_context', lambda *a, **kw:
                        (window, shared, rows, corrections, details, wend, gend, candidate_sha))
    monkeypatch.setattr(certificate, 'fs', SimpleNamespace(**dict(fs.__dict__, flows_symbolic=fast.flows_symbolic)))
    return ctx


@pytest.mark.parametrize('c', [1, 2, 3])
def test_other_actual_body_complete_instrument(tmp_path, monkeypatch, c):
    ctx = install_case_context(monkeypatch, c)
    parent = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    folder = parent/f"d3c{c}{ctx['side']}"
    folder.mkdir(exist_ok=True)
    for preterminal in (True, False):
        report = certificate.certify_complete_frame(folder, preterminal=preterminal)
        assert report['projected_signed_instrument_equal']
        event = {k: v for k, v in ctx['event_map'].items() if k != 'record_map'}
        report.update(scope='actual physical body under unchanged shared-code-input and terminal harness',
                      program_digest=ctx['program_digest'], record_transport=event,
                      physical_comparison_sha256=hashlib.sha256(str(ctx['gate']).encode()).hexdigest(),
                      actual_input_frame_bridge_verified=False, production_acceptance=False)
        (folder/f'd4_actual_body_instrument_{preterminal}.json').write_text(json.dumps(report, indent=2)+'\n')
    sign_row = min(set(ctx['candidate']['variable_rows'])-set(ctx['candidate']['output_rows']))
    certificate.certify_frame_negatives(sign_row=sign_row)
