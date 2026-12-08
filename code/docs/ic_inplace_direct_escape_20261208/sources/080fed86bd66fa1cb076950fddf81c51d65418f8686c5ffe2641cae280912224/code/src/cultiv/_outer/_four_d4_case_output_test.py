import pytest
import stim
import json
import os
from pathlib import Path

from cultiv._outer import REPO_ROOT
from cultiv._outer._four_d4_case_output import verify_output_suffix, certify_output_frame
from cultiv._outer._four_d4_case_validation_test import load_case_context


def test_output_suffix_uses_split_boundary_with_and_without_h2():
    post = stim.Circuit('R 0 1\nTICK\nM 1\nTICK')
    args = dict(split_end=2, qubit_map={10: 0, 11: 1}, output_support={10})
    assert verify_output_suffix(post, h_qubits=set(), **args)['suffix_layers'] == 0
    with_h = post + stim.Circuit('H 0\nR 1\nTICK')
    assert verify_output_suffix(with_h, h_qubits={10}, **args)['h2_qubits'] == 1
    for bad, expected, message in [
        (post, {10}, 'suffix length'),
        (with_h, set(), 'suffix length'),
        (post + stim.Circuit('H 1\nTICK'), {10}, 'H2 support'),
        (post + stim.Circuit('H 0\nM 1\nTICK'), {10}, 'suffix operation'),
        (post + stim.Circuit('H 0\nR 0\nTICK'), {10}, 'reset data'),
    ]:
        with pytest.raises(AssertionError, match=message):
            verify_output_suffix(bad, h_qubits=expected, **args)


@pytest.mark.parametrize('c,side,actual,bridge', [
    (1, 'N', '20261118-182702-448379', '20261118-185023-449007'),
    (2, 'N', '20261118-204204-757439', '20261118-210039-842562'),
    (3, 'S', '20261118-204206-416004', '20261118-210003-635788'),
])
def test_captured_case_output_suffix(tmp_path, c, side, actual, bridge):
    origin = REPO_ROOT/f'.collab/checks/{actual}/pytest-outer-diagnostic'
    mapping = json.loads((REPO_ROOT/f'.collab/checks/{bridge}/pytest-outer-diagnostic/d4_actual_global_record_map.json').read_text())
    folder = (Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path)/f'd3c{c}{side}'
    folder.mkdir(exist_ok=True)
    certify_output_frame(folder, ctx=load_case_context(c),
        physical=json.loads((origin/'d4_actual_body_records.json').read_text()),
        program=json.loads((origin/f'd4_d3c{c}{side}_actual_post2.json').read_text()),
        mapping=mapping, pn=stim.Circuit((origin/'actual_snapshot_1.stim').read_text()), c=c, side=side)
