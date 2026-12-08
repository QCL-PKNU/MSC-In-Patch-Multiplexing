"""Same approved post cadence on the other individually verified d3 seams."""

import json
import os
from pathlib import Path

import pytest

from cultiv._outer import _four_seam as fs, _four_d4_post as post
from cultiv._outer._four_d4_production_test import run_computational_adapters


@pytest.mark.parametrize('c,side,cand', [(1, 'N', 'g3o0kA'), (2, 'N', 'g3o0kB'), (3, 'S', 'g3o0kA')])
def test_other_actual_d3_production_post(tmp_path, monkeypatch, c, side, cand):
    from cultiv._outer._four_d4_body_audit_test import install_body_capture
    install_body_capture(tmp_path, monkeypatch)
    from cultiv._outer._four_d4_post_audit_test import install_post_audit
    _, audit = install_post_audit(tmp_path, monkeypatch)
    monkeypatch.setattr(fs, 'actual_instance', post.actual_instance)
    result = run_computational_adapters(tmp_path, monkeypatch, factorized=True, verified_prefix=True,
                                        case=(3, c, side, cand))
    assert result['program_flow']['ok'] and not result['boundary_state_problems']
    ledger = result['production_window_correspondence']['ledger']
    assert ledger['p_post_rounds'] == ledger['n_rounds_completed_in_post'] == 2
    stage = 16 if c == 1 else 12
    assert ledger['interval'][1]-ledger['interval'][0] == 2*stage
    start = ledger['interval'][0]
    assert ledger['n_completions'] == [start+6, start+stage+6]
    assert ledger['p_post_round_layers'] == [stage, stage]
    assert ledger['selected_active_layers_in_post'] == 12 and ledger['n_phase_at_split_end'] == 0
    assert ledger['elapsed_alignment_wait_omitted'] == (4 if c == 1 else 0)
    assert not result['production_window_correspondence']['gap']['differences']
    assert not result['production_acceptance'] and not result['common_layout_accepted']
    assert audit['artifact']['program_sha256'] == result['program_digest']
    assert audit['artifact']['cost']['post_layers'] == 2*stage
    result.update(post_cadence_source_sha256=post.SOURCE_SHA256,
                  actual_frame_transport_verified=False,
                  scope='actual program and approved post cadence in individual tentative layout; common layout and full frame transport separate')
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    (folder/f'd4_d3c{c}{side}_actual_post2.json').write_text(json.dumps(result, indent=2)+'\n')
