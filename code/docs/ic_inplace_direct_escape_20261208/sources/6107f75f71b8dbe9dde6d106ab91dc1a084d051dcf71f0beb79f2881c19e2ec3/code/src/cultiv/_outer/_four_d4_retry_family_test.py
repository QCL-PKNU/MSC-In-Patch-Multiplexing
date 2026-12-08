"""Complete k0..6 construction, with independent k1/k6 assembly anchors."""
import hashlib
import json
import os
from pathlib import Path
import pytest
import stim
from cultiv._outer import REPO_ROOT, _metrics
from cultiv._outer._four_d4_retry_family import RetryFamily
from cultiv._outer._four_d4_full_program_test import CASES
from cultiv._outer._four_d4_retry_transport_test import RETRY_CHECKS as K1

K6 = ['20261118-231743-717896', '20261118-231746-947976',
      '20261119-011930-535931', '20261119-011934-668279']


def load_family(case):
    c, side, colour, check, name, pin = case
    root = REPO_ROOT/'.collab/checks'
    origin = root/check/'pytest-outer-diagnostic'
    program = json.loads((origin/name).read_text())
    body = json.loads((origin/'d4_actual_body_records.json').read_text())
    assert program['program_digest'] == pin
    capture = '20261118-212400-350370' if c < 2 else '20261118-212401-664355'
    source = root/capture/'pytest-outer-diagnostic'/f'd3c{c}{side}'
    meta = json.loads((source/'program.json').read_text())
    raw = (source/'program_noisy.stim').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == meta['noisy_program_digest']
    circuit = stim.Circuit(raw.decode())
    if c == 0:
        frame_path = REPO_ROOT/'code/docs/outer/d4_d3c0W_actual_global_frame_candidate_20261118.json'
        key = 'physical_output_frame'
    else:
        frame_check = {1:'20261118-185023-449007',2:'20261118-210039-842562',3:'20261118-210629-979776'}[c]
        frame_path = root/frame_check/'pytest-outer-diagnostic/d4_actual_physical_output_frame.json'
        key = 'output_frame'
    frame = json.loads(frame_path.read_text())
    assert frame['program_digest'] == pin
    return RetryFamily(corner=c, selected=side, program=program, noisy_source=circuit,
                       body=body, output_frame=frame[key])


def run_complete_retry_family(case, *, k6_anchor=True):
    c, side, *_ = case
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    name = f'd3c{c}{side}'
    family = load_family(case)
    for bad in (-1,7,True,1.5):
        with pytest.raises(ValueError): family.compile(bad)
    baseline = family._baseline
    family._baseline = {'changed_pending_buffer':True}
    with pytest.raises(ValueError, match='native state'): family.prefix(1)
    family._baseline = baseline
    rows = []
    for k, built in family.iter_programs():
        circuit, proof = built['circuit'], built['proof']
        digest = hashlib.sha256(str(circuit.without_noise()).encode()).hexdigest()
        independently_assembled = False
        if k == 1 or (k == 6 and k6_anchor):
            check = (K1 if k == 1 else K6)[c]
            path = REPO_ROOT/f'.collab/checks/{check}/pytest-outer-diagnostic'/f'd4_d3c{c}{side}_retry{k}.json'
            actual = json.loads(path.read_text())
            assert digest == actual['program_digest']
            assert actual['program_flow']['ok'] and actual['prefix_contract']['ok']
            assert actual['restart_certificate']['ok']
            independently_assembled = True
        if k == 0: assert digest == family.source_digest
        dr = proof['record_shift']
        assert built['output_frame'] == [dict(r, records=[v+dr for v in r['records']]) for r in family.frame]
        text = str(circuit)
        noisy_digest = hashlib.sha256(text.encode()).hexdigest()
        rows.append(dict(proof, program_digest=digest, noisy_program_digest=noisy_digest,
            records=circuit.num_measurements, layers=circuit.num_ticks+1,
            independent_full_assembly_equal=independently_assembled,
            output_frame=built['output_frame']))
        (folder/f'{name}_family_progress.json').write_text(json.dumps({'last_completed_k':k})+'\n')
        if k == 6:
            (folder/f'{name}_retry6_noisy.stim').write_text(text)
        del text, circuit, built
    report = {'case':[3,c,side], 'programs':rows, 'complete_programs_constructed':7,
              'independent_signed_prefix_checks':[0,1,6] if k6_anchor else [0,1],
              'other_signed_prefixes_not_claimed':[2,3,4,5] if k6_anchor else [2,3,4,5,6],
              'native_pending_buffer_negative_rejected':True,
              'production_acceptance':False, 'full_goal_complete':False}
    (folder/f'{name}_complete_retry_family.json').write_text(json.dumps(report,indent=2)+'\n')
    _metrics.record('four_d4_retry_family_mismatch_count',name,[],report)


@pytest.mark.parametrize('case', CASES, ids=['c0','c1','c2','c3'])
def test_complete_retry_family(case):
    run_complete_retry_family(case)
