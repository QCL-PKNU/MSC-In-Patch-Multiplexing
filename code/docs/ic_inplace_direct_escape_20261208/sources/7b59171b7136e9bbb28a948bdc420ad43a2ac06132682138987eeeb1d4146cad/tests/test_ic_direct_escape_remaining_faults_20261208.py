"""Locate rejected physical faults without changing the acceptance criterion."""
import hashlib
import json
import time

import gen
import pytest
import stim

from test_ic_direct_escape_completion_20261208 import OUT, write


@pytest.mark.parametrize('scheme,key', [
    ('flagged', 'd5_D15_j0119'),
    ('flagged_knownfirst', 'd3_D15_j0075'),
])
def test_locate_remaining_faults(scheme, key):
    from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
    from cultiv._decoding._desaturation_sampler import _DemError
    started = time.monotonic()
    folder = OUT / 'physical_v2' / scheme / key
    saved = json.loads((folder / 'audit.json').read_text())
    source = folder / 'circuit.stim'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == saved['circuit_sha256']
    c = stim.Circuit(source.read_text())
    noisy = gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(c)
    decoder = AnchoredDesaturationDecoder(noisy)
    instructions = [i for i in decoder.dem.flattened() if i.type == 'error']
    faults = [_DemError.from_error_instruction(i) for i in instructions]
    seen = {}; pairs = []; undetected = []
    for i, f in enumerate(faults):
        if not f.det_set and f.obs_mask:
            undetected.append(i)
        previous = seen.get(f.det_set)
        if previous is not None and faults[previous].obs_mask != f.obs_mask:
            pairs.append((previous, i))
        seen[f.det_set] = i
    expected = saved['audit']['single_faults']
    assert len(pairs) == expected['opposite_observable_collisions']
    assert len(undetected) == expected['undetected']
    filt = stim.DetectorErrorModel()
    for i in sorted(set(undetected) | {i for pair in pairs for i in pair}):
        filt.append(instructions[i])
    explanations = noisy.explain_detector_error_model_errors(
        dem_filter=filt, reduce_to_one_representative_error=True)
    post = decoder.compiled.postselected_detectors
    rows = []
    for e in explanations:
        rows.append(dict(
            dem_terms=str(e).split('CircuitErrorLocation')[0],
            locations=[dict(tick=location.tick_offset,
                pauli=[dict(pauli=str(p.gate_target), coords=list(p.coords))
                       for p in location.flipped_pauli_product],
                detail=str(location)) for location in e.circuit_error_locations]))
    write(f'{key}_{scheme}_remaining_faults.json', dict(
        source=str(source.relative_to(OUT)), circuit_sha256=saved['circuit_sha256'],
        scientific_accepted=False, undetected=len(undetected), collision_pairs=len(pairs),
        hard_kept_collision_pairs=sum(not (faults[a].det_set & post) for a, b in pairs),
        pairs=[[str(instructions[a]), str(instructions[b])] for a, b in pairs],
        explanations=rows, seconds=time.monotonic()-started))
