import copy
import json
from pathlib import Path

import pytest
import stim

from cultiv._outer import REPO_ROOT
from cultiv._outer._four_d4_frame_candidate import apply_candidate


@pytest.mark.parametrize('case,source', [
    ('d3c0W_g3o0kB', '20261118-105005-136691/pytest-outer-diagnostic'),
    ('d3c1N_g3o0kA', '20261118-113838-411257/pytest-outer-diagnostic/d3c1N_g3o0kA'),
    ('d3c2N_g3o0kB', '20261118-113838-411257/pytest-outer-diagnostic/d3c2N_g3o0kB'),
    ('d3c3S_g3o0kA', '20261118-113838-411257/pytest-outer-diagnostic/d3c3S_g3o0kA'),
])
def test_actual_frame_binding_and_negative_controls(case, source):
    origin = REPO_ROOT / '.collab/checks' / source
    path = Path(__file__).resolve().parents[3] / f'docs/outer/d4_{case}_frame_candidate_20261118.json'
    candidate = json.loads(path.read_text())
    window = json.loads((origin / 'd4_window_metadata.json').read_text())
    window['circuit'] = stim.Circuit((origin / 'd4_window_ideal.stim').read_text())
    gate = stim.Circuit((origin / 'd4_window_gate.stim').read_text())
    gmap = json.loads((origin / 'd4_window_mapping.json').read_text())
    gmap['record_map'] = {int(j): (rs, s) for j, (rs, s) in gmap['record_map'].items()}
    before = str(gate), copy.deepcopy(gmap)
    result = apply_candidate(candidate, window, gate, gmap)
    assert result['boundary_frame_candidate']['output_frame'] == candidate['output_frame']
    assert len(result['boundary_frame_candidate']['changed_rows']) == 54
    assert str(gate) == before[0] and gmap == before[1]
    changed_gate = gate + stim.Circuit('I 0')
    with pytest.raises(ValueError, match='circuit binding'):
        apply_candidate(candidate, window, changed_gate, gmap)
    changed_map = copy.deepcopy(gmap)
    changed_map['tick_of_slice'][0] += 1
    with pytest.raises(ValueError, match='mapping context'):
        apply_candidate(candidate, window, gate, changed_map)
    bad = dict(candidate, output_frame=[])
    with pytest.raises(ValueError, match='coverage mismatch'):
        apply_candidate(bad, window, gate, gmap)
    bad = copy.deepcopy(candidate)
    bad['output_frame'][0]['records'] = []
    with pytest.raises(ValueError, match='does not match'):
        apply_candidate(bad, window, gate, gmap)
    forged = copy.deepcopy(candidate)
    body_row = min(set(candidate['variable_rows'])-set(candidate['output_rows']))
    forged['record_map'][str(body_row)][1] ^= 1
    forged['candidate_source_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='verified pin'):
        apply_candidate(forged, window, gate, gmap)
