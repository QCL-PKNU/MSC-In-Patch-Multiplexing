"""Complete signed instrument of actual production body with shared input."""

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from cultiv._outer import _four_d4_body_context as body
from cultiv._outer import _four_d4_flow as fast
from cultiv._outer import _four_d4_frame_instrument_test as certificate
from cultiv._outer import _four_seam as fs
from cultiv._outer._boundary_frame_algebra import bits
from cultiv._outer._expanded_frame_instrument_test import _shared_input_harness


def install_actual_context(monkeypatch):
    ctx = body.load_context()
    window, _, old_rows, corrections, details, wend, gend, candidate_sha = certificate._context()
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


@pytest.mark.parametrize('preterminal', [True, False])
def test_actual_body_complete_signed_instrument(tmp_path, monkeypatch, preterminal):
    ctx = install_actual_context(monkeypatch)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    report = certificate.certify_complete_frame(folder, preterminal=preterminal)
    report.update(scope='actual production physical body; unchanged shared-code-input and terminal harness',
                  program_digest=ctx['program_digest'],
                  physical_comparison_sha256=hashlib.sha256(str(ctx['gate']).encode()).hexdigest(),
                  actual_input_frame_bridge_verified=False, production_acceptance=False)
    (folder/f'd4_actual_body_instrument_{preterminal}.json').write_text(json.dumps(report, indent=2)+'\n')


def test_actual_body_frame_negative_controls(monkeypatch):
    install_actual_context(monkeypatch)
    certificate.certify_frame_negatives()
