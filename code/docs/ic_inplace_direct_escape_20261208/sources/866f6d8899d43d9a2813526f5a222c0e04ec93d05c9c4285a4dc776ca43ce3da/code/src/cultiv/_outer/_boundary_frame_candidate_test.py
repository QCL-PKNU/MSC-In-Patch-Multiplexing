import copy

import pytest

from cultiv._outer import REPO_ROOT
from cultiv._outer import _four_boundary_frame_test as bf
from cultiv._outer import _four_boundary_frame_validation_test as audit
from cultiv._outer import _four_response_span_test as prior
from cultiv._outer._boundary_frame_candidate import apply_candidate
from cultiv._outer._expanded_frame_instrument_test import _SHARED_CANDIDATE


def test_bound_candidate_application_and_rejections():
    path = REPO_ROOT / 'code/docs/outer/boundary_frame_candidate_20261118.json'
    candidate = prior._read_bound(path, 'be899b24bb08e1b3ed3ad25b997f43ec18c051b76a6d42f707837058c9b5e1f3')
    expected = prior._read_bound(REPO_ROOT / _SHARED_CANDIDATE[0], _SHARED_CANDIDATE[1])
    rows, _, _, _, gate = bf._inputs()
    _, window = audit._full_snapshot()
    gmap = {'record_map': {int(j): (list(rs), s) for j, (rs, s) in rows['rmap'].items()}}
    before = copy.deepcopy(gmap)
    gc, wc = str(gate), str(window)
    out = apply_candidate(candidate, window, gate, gmap)
    assert {str(j): [rs, s] for j, (rs, s) in out['record_map'].items()} == expected['record_map']
    assert gmap == before and str(gate) == gc and str(window) == wc
    assert out['boundary_frame_candidate']['output_frame'] == candidate['output_frame']
    bad_gate = gate.copy()
    bad_gate.append('X', [0])
    with pytest.raises(ValueError, match='binding mismatch'):
        apply_candidate(candidate, window, bad_gate, gmap)
    bad_map = copy.deepcopy(gmap)
    bad_map['record_map'][340] = ([341], 0)
    with pytest.raises(ValueError, match='binding mismatch'):
        apply_candidate(candidate, window, gate, bad_map)
    bad = copy.deepcopy(candidate)
    bad['row_patch']['340'] = [[340], 0]
    with pytest.raises(ValueError, match='54 rows'):
        apply_candidate(bad, window, gate, gmap)
    bad = copy.deepcopy(candidate)
    old = bad['body_rows'][0]
    bad['body_rows'][0] = 340
    bad['row_patch']['340'] = bad['row_patch'].pop(str(old))
    with pytest.raises(ValueError, match='54 rows'):
        apply_candidate(bad, window, gate, gmap)
    bad = copy.deepcopy(candidate)
    bad['output_frame'][0]['sign'] ^= 1
    with pytest.raises(ValueError, match='frame parity'):
        apply_candidate(bad, window, gate, gmap)
