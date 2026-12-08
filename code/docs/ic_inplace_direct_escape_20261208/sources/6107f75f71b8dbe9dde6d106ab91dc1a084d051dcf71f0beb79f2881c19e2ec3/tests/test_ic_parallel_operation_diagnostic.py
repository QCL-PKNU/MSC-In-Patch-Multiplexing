"""IC-only operating equivalence for translated arrays, using existing Y proxy.

No new T-state fidelity, Escape, fault-distance, or early-abort claim. Preserve
the optimized single-IC schedule, ideal terminal MPP convention, and independent
uniform circuit noise. An error-model comparison checks the complete detector /
observable distribution, rather than just estimated marginal discard rates.
"""
import json
import math
import os
from pathlib import Path

import stim

import cultiv
import gen
from cultiv import _ic_packing as geo
from cultiv._construction._integration import (
    _interleave_circuits, _reindex_circuit, _translate_circuit,
)


def _models_by_site(circuit, count, *, tagged):
    per_site = [{} for _ in range(count)]
    detector_map = {}
    counters = [0]*count
    for d, coords in sorted(circuit.get_detector_coordinates().items()):
        site = int(coords[5]) if tagged else 0
        detector_map[d] = (site, counters[site])
        counters[site] += 1
    # Default rejects nondeterministic detectors and logical observables.
    dem = circuit.detector_error_model().flattened()
    for inst in dem:
        if inst.type != 'error':
            continue
        owners, signature = set(), []
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                site, local = detector_map[t.val]
                owners.add(site)
                signature.append(('D', local))
            elif t.is_logical_observable_id():
                owners.add(t.val if tagged else 0)
                signature.append(('L', 0))
            else:
                raise AssertionError(t)
        if not owners:
            continue
        assert len(owners) == 1, ('cross-site error mechanism', inst)
        site = next(iter(owners))
        key = tuple(sorted(signature))
        p = inst.args_copy()[0]
        old = per_site[site].get(key, 0)
        per_site[site][key] = old + p - 2*old*p
    return per_site, counters


def test_parallel_ic_preserves_single_site_operation():
    out = Path(os.environ['COLLAB_METRICS_FILE']).parent
    rows = []
    noise = gen.NoiseModel.uniform_depolarizing(0.001)
    for d in (3, 5):
        base = cultiv.make_inject_and_cultivate_circuit(
            dcolor=d, inject_style='unitary', basis='Y')
        assert base.num_observables == 1
        coordinates = {i: complex(*a[:2]) for i,a in base.get_final_qubit_coordinates().items()}
        assert set(coordinates.values()) == set(geo.ic_sites(d))
        noisy_base = noise.noisy_circuit_skipping_mpp_boundaries(base)
        expected, expected_counts = _models_by_site(noisy_base, 1, tagged=False)
        assert expected[0]
        base_raw_dets, base_raw_obs = base.compile_m2d_converter(
            skip_reference_sample=True).convert(
                measurements=base.compile_sampler(seed=0).sample(32),
                separate_observables=True)
        assert (base_raw_dets == base_raw_dets[0]).all()
        assert (base_raw_obs == base_raw_obs[0]).all()
        u0,u1,v0,v1 = geo.rectangle(coordinates.values())['bounds_uv']
        width, height = u1-u0, v1-v0
        du, dv = math.floor(width)+1, math.floor(height)+1
        for D in (15,17,19,21,25):
            available, _ = geo.standard_patch(D)
            master = {q:i for i,q in enumerate(sorted(available,key=lambda q:(q.real,q.imag)))}
            nx = math.floor((D-1-width)/du)+1
            ny = math.floor((D-1-height)/dv)+1
            circuits, occupied = [], set()
            for ix in range(nx):
                for iy in range(ny):
                    site = len(circuits)
                    shift = geo.physical(-u0+ix*du, -v0+iy*dv)
                    physical = {i:q+shift for i,q in coordinates.items()}
                    assert set(physical.values()) <= available
                    assert not occupied.intersection(physical.values())
                    occupied.update(physical.values())
                    translated = _translate_circuit(
                        base, qubit_offset=0, dx=shift.real, dy=shift.imag,
                        obs_offset=site)
                    circuits.append(_reindex_circuit(translated, {i:master[q] for i,q in physical.items()}))
            merged = stim.Circuit()
            for q,i in master.items():
                merged.append('QUBIT_COORDS', [i], [q.real,q.imag])
            merged += _interleave_circuits(circuits)
            assert merged.num_ticks == base.num_ticks
            assert merged.num_measurements == len(circuits)*base.num_measurements
            assert merged.num_detectors == len(circuits)*base.num_detectors
            assert merged.num_observables == len(circuits)
            # Check reference-relative flips, then raw parity signs independently.
            converter = merged.compile_m2d_converter()
            samples = merged.compile_sampler(seed=0).sample(256)
            dets, obs = converter.convert(measurements=samples, separate_observables=True)
            assert not dets.any()
            assert not obs.any()
            raw_dets, raw_obs = merged.compile_m2d_converter(
                skip_reference_sample=True).convert(
                    measurements=samples, separate_observables=True)
            tagged_coords = merged.get_detector_coordinates()
            for site in range(len(circuits)):
                indices = [i for i,coords in sorted(tagged_coords.items())
                           if int(coords[5]) == site]
                assert (raw_dets[:,indices] == base_raw_dets[0]).all()
                assert (raw_obs[:,site] == base_raw_obs[0,0]).all()
            noisy = noise.noisy_circuit_skipping_mpp_boundaries(merged)
            actual, counts = _models_by_site(noisy, len(circuits), tagged=True)
            max_delta = 0.0
            for site, model in enumerate(actual):
                assert counts[site] == expected_counts[0]
                assert model.keys() == expected[0].keys(), (d,D,site)
                for key in model:
                    delta = abs(model[key]-expected[0][key])
                    max_delta = max(max_delta, delta)
                    assert delta < 1e-12, (d,D,site,key,delta)
            rows.append({
                'd1':d, 'd2':D, 'sites':len(circuits),
                'ticks_parallel':merged.num_ticks, 'ticks_single':base.num_ticks,
                'detectors_each':base.num_detectors,
                'observables_parallel':merged.num_observables,
                'ideal_shots':256, 'ideal_detector_or_observable_flips':0,
                'raw_detector_and_observable_signs_match_single':True,
                'cross_site_error_mechanisms':0,
                'single_site_error_mechanisms':len(expected[0]),
                'max_probability_difference':max_delta,
            })
            if d == 5 and D == 19:
                (out/'ic_d5_d19_nine_sites_ideal.stim').write_text(str(merged)+'\n')
                (out/'ic_d5_d19_nine_sites_noisy.stim').write_text(str(noisy)+'\n')
    report = {
        'scope':'Existing Y-basis stabilizer IC proxy; no Escape or new T-state fidelity claim',
        'noise':'Independent uniform depolarizing p=0.001, including idle noise',
        'full_patch_unused_sites':'Included in qubit allocation; no interactions with IC',
        'schedule':'Exact single-IC TICK schedule retained; no early abort',
        'boundary':'Same ideal MPP boundary convention as single IC',
        'criterion':'Full per-site detector/observable error-model equality plus no cross-site mechanisms',
        'rows':rows,
    }
    (out/'ic_parallel_operation_diagnostic.json').write_text(json.dumps(report,indent=2)+'\n')
