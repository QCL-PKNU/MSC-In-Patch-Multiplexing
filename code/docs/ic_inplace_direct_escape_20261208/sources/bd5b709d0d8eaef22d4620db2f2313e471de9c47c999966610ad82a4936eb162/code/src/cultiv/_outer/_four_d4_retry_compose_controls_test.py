import pytest
import stim

from cultiv._outer._four_d4_retry_compose import compose


def fixture():
    prefix = stim.Circuit('R 0 1\nTICK\nM 0 1\nDETECTOR(0,0,0,0,0,0) rec[-1]')
    suffix = stim.Circuit('R 1\nTICK\nM 1\nDETECTOR(0,0,1,0,0,0) rec[-1] rec[-2]')
    source = prefix+stim.Circuit('TICK')+suffix
    extra = stim.Circuit('R 0\nTICK\nM 0\nTICK\nTICK\nTICK\nTICK\nTICK')
    incoming = extra+prefix
    args = dict(boundary=2, layer_shift=6, side_qubits={'N': {1}}, selected='N', resume_layer=100)
    return source, incoming, args


def test_clock_and_external_record_transport():
    source, prefix, args = fixture()
    out, report = compose(source, prefix, **args)
    expected = prefix+stim.Circuit('TICK\nR 1\nTICK\nM 1\nDETECTOR(0,0,2,0,0,0) rec[-1] rec[-2]')
    assert out == expected and report['external_record_producers_checked'] == 1
    # A resumed selected memory starts its own time counter and must not
    # inherit the elapsed retry rounds of continuing spectator memories.
    out, report = compose(source, prefix, **dict(args, resume_layer=2))
    assert out[-1].gate_args_copy()[2] == 1 and report['continuous_memory_detectors_shifted'] == 0


@pytest.mark.parametrize('fault', ['phase', 'boundary', 'producer', 'cross_detector', 'overlap', 'coordinate'])
def test_suffix_reuse_rejects_invalid_input(fault):
    source, prefix, args = fixture()
    if fault == 'phase': args['layer_shift'] = 5
    elif fault == 'boundary': args['boundary'] = 3
    elif fault == 'producer': prefix = stim.Circuit(str(prefix).replace('M 0 1', 'M 0\nMX 1'))
    elif fault == 'cross_detector': source.append('DETECTOR', [stim.target_rec(-1), stim.target_rec(-3)], [0]*6)
    elif fault == 'overlap': args['side_qubits']['E'] = {1}
    elif fault == 'coordinate': source.append('SHIFT_COORDS', [], [1, 2])
    with pytest.raises(ValueError): compose(source, prefix, **args)
