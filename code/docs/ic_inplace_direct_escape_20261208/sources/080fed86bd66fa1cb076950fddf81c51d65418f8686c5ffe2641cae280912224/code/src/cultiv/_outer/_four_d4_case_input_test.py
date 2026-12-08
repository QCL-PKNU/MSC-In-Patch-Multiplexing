"""Actual d3 input parities, global records, and complete signed composition."""

import copy
import json
import os
from pathlib import Path

import pytest
import stim

from cultiv._outer import REPO_ROOT
from cultiv._outer import _four_d4_actual_records as records
from cultiv._outer import _four_d4_frame_instrument_test as certificate
from cultiv._outer._four_d4_case_validation_test import load_case_context
from cultiv._outer._four_d4_input_frame_test import certify_input_stabilizer_signs
from cultiv._outer._four_d4_input_body_test import certify_signed_composition, certify_input_body_mechanisms
from cultiv._outer._four_d4_input_logical_test import certify_logical_input
from cultiv._outer._four_d4_case_output import certify_output_frame


def certify_case_input(tmp_path, *, origin, c, side, cand, ctx, prefix_certificate):
    name = f'd4_d3c{c}{side}_actual_post2.json'
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    signs, qmap = certify_input_stabilizer_signs(folder, origin=origin, program_name=name,
        window_origin=ctx['window_origin'], side=side, snapshot_name='actual_snapshot_1.stim')
    physical = json.loads((origin/'d4_actual_body_records.json').read_text())
    program = json.loads((origin/name).read_text())
    post = json.loads((origin/'d4_post_physical_projection.json').read_text())
    pn = stim.Circuit((origin/'actual_snapshot_1.stim').read_text())
    prefix = stim.Circuit((origin/'actual_prefix.stim').read_text())
    mapping = records.global_record_map(pn, physical, post, program, prefix_records=prefix.num_measurements)
    assert mapping['qubit_map'] == qmap
    mapping.update(program_digest=program['program_digest'], production_acceptance=False,
        input_stabilizers=[dict(row, global_records=[mapping['record_map'][r] for r in row['pn_records']])
                          for row in signs['verified_rows']])
    assert all(r < physical['segments'][0]['records'][0]
               for row in mapping['input_stabilizers'] for r in row['global_records'])
    with pytest.raises(ValueError, match='captured body'):
        records.global_record_map(pn, physical, post, program, prefix_records=prefix.num_measurements+1)
    bad = copy.deepcopy(physical)
    next(op for op in bad['ops'] if op['n_records'])['record_base'] += 1
    with pytest.raises(ValueError, match='captured body'):
        records.global_record_map(pn, bad, post, program, prefix_records=prefix.num_measurements)
    wrong_cadence = copy.deepcopy(post)
    wrong_cadence['stages'][0]['layers'][1] -= 4
    with pytest.raises(ValueError, match='post stage cadence'):
        records.global_record_map(pn, physical, wrong_cadence, program, prefix_records=prefix.num_measurements)
    mapping['negative_controls_rejected'] = ['wrong prefix anchor', 'wrong captured record', 'wrong post cadence']
    (folder/'d4_actual_global_record_map.json').write_text(json.dumps(mapping, indent=2)+'\n')
    certify_logical_input(folder, origin=origin, program_name=name,
        snapshot_name='actual_snapshot_1.stim', mapping=mapping, c=c, side=side, candidate=cand,
        prefix_certificate=prefix_certificate)
    context = certificate._context(origin=ctx['window_origin'], path=ctx['candidate_path'])
    supplied = ctx, physical, program, mapping, signs, pn, side, context
    for preterminal in (True, False):
        certify_signed_composition(folder, preterminal=preterminal, supplied=supplied)
    certify_input_body_mechanisms(folder, supplied=supplied)
    certify_output_frame(folder, ctx=ctx, physical=physical, program=program,
        mapping=mapping, pn=pn, c=c, side=side)


def test_c1_actual_input_and_global_record_bridge(tmp_path):
    certify_case_input(tmp_path, origin=REPO_ROOT/'.collab/checks/20261118-182702-448379/pytest-outer-diagnostic',
        c=1, side='N', cand='g3o0kA', ctx=load_case_context(1),
        prefix_certificate=(REPO_ROOT/'code/docs/outer/d4_d3c1N_actual_prefix_certificate_20261118.json',
            'e85d01d604b9f58c246e7ab03df6f879d99b8afc536710b5484b896931773d3f'))


@pytest.mark.parametrize('c,side,cand,check,pin', [
    (2, 'N', 'g3o0kB', '20261118-204204-757439',
     '6c9b64441122873f737f64c5f68e940a0c825fa186049e92170b1820c92c0b72'),
    (3, 'S', 'g3o0kA', '20261118-204206-416004',
     '5292e31b763c72ab8b72d8688c21160261d3f2025bdccb8fa232ac3e753659ee'),
], ids=['c2', 'c3'])
def test_other_actual_input_and_global_record_bridge(tmp_path, c, side, cand, check, pin):
    # The earlier fresh-prefix proof is reusable only when both actual inputs
    # match its pinned hashes. The newly captured body/post remain check-bound.
    certify_case_input(tmp_path,
        origin=REPO_ROOT/f'.collab/checks/{check}/pytest-outer-diagnostic',
        c=c, side=side, cand=cand, ctx=load_case_context(c, check=check),
        prefix_certificate=(REPO_ROOT/f'code/docs/outer/d4_d3c{c}{side}_actual_prefix_certificate_20261118.json', pin))
