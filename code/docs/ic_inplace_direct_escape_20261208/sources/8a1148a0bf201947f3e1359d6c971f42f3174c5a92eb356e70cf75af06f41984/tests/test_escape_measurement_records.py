"""A reset must not detach first-round syndrome from later repeated checks."""
import numpy as np
import pytest
import stim

import gen
from cultiv._construction._escape_measurement_records import with_round_measurement_records
from cultiv._construction._integration import flow_to_extra_coords


@pytest.mark.parametrize('basis', ['X', 'Z'])
def test_initialized_check_retains_actual_measurement_record(basis):
    # A parity ancilla measures one data qubit; all ideal results are fixed
    # after initializing the data. This reproduces the ambiguous auto flow.
    if basis == 'Z':
        physical = stim.Circuit('R 1\nTICK\nCX 0 1\nTICK\nM 1\nTICK')
        reset = stim.Circuit('R 0\nTICK')
    else:
        physical = stim.Circuit('RX 1\nTICK\nCX 1 0\nTICK\nMX 1\nTICK')
        reset = stim.Circuit('RX 0\nTICK')
    p = gen.PauliMap({0: basis})
    prepare = gen.Flow(end=p, measurement_indices='auto', center=1, flags={f'basis={basis}'})
    measure = gen.Flow(start=p, measurement_indices='auto', center=1, flags={f'basis={basis}'})
    raw = gen.Chunk(circuit=physical, q2i={0:0, 1:1}, flows=[prepare, measure])
    raw.verify()
    auto = gen.Chunk(circuit=reset+physical, q2i=raw.q2i, flows=[prepare])
    assert auto.flows[0].measurement_indices == ()
    attached, = with_round_measurement_records([prepare], raw)
    assert attached.measurement_indices == (0,)
    initialized = gen.Flow(measurement_indices=(0,), center=1, flags={f'basis={basis}'})
    fixed = gen.Chunk(circuit=reset+physical, q2i=raw.q2i, flows=[attached, initialized])
    fixed.verify()
    compiled = gen.compile_chunks_into_circuit([fixed, raw], add_mpp_boundaries=True,
                                               flow_to_extra_coords_func=flow_to_extra_coords)
    # A first-round measurement error must hit both its initial endpoint and
    # the next comparison. Retaining only the initial flag would hide this
    # information from an ordinary matching decoder.
    noisy = stim.Circuit()
    inserted = False
    for inst in compiled.flattened():
        if not inserted and inst.name in ('M', 'MX'):
            noisy.append(inst.name, inst.targets_copy(), .01)
            inserted = True
        else:
            noisy.append(inst)
    dem = noisy.detector_error_model()
    faults = [i for i in dem if i.type == 'error']
    assert len(faults) == 1
    assert sum(t.is_relative_detector_id() for t in faults[0].targets_copy()) == 2
    assert all(len(c)>4 and c[4] in (6,7) for c in compiled.get_detector_coordinates().values())
    det, obs = compiled.compile_detector_sampler(seed=123).sample(16, separate_observables=True)
    assert not det.any() and not obs.any()


def test_preceding_measurements_have_an_explicit_offset():
    p = gen.PauliMap(zs=[0])
    flow = gen.Flow(end=p, measurement_indices='auto', center=0, flags={'basis=Z'})
    raw = gen.Chunk(circuit=stim.Circuit('M 0'), q2i={0:0}, flows=[flow])
    shifted, = with_round_measurement_records([flow], raw, measurement_offset=2)
    assert shifted.measurement_indices == (2,)
    assert shifted.flags == flow.flags
    with pytest.raises(ValueError, match='not measured'):
        with_round_measurement_records([flow.with_edits(end=gen.PauliMap(xs=[0]))], raw)
