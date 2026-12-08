"""Structural escape diagnostics; no new rare-event fidelity claim."""
import itertools
import json
import math
import os
from pathlib import Path

import pytest
import sinter
import stim

import gen
from cultiv import _ic_packing as geo
from cultiv._construction._positioned_escape import (
    EscapeOutsideAllocation, SiteFrame, make_positioned_escape,
    make_positioned_escape_branches,
)
from cultiv._decoding._desaturation_sampler import CompiledDesaturationSampler


def _out():
    return Path(os.environ['COLLAB_METRICS_FILE']).parent


# Provisional diagnostic allocation, never treated as the original fixed patch.
_DIAGNOSTIC_PLANE = frozenset(complex(x, y) for x in range(-70, 100) for y in range(-70, 100))


def _site(d, D, frame=SiteFrame()):
    return make_positioned_escape(
        dcolor=d, dsurface=D, frame=frame, allocation=_DIAGNOSTIC_PLANE,
        r_growing=d, r_end=2,
    )


def _frames(d, D):
    u0,u1,v0,v1 = geo.rectangle(geo.ic_sites(d))['bounds_uv']
    du,dv = math.floor(u1-u0)+1, math.floor(v1-v0)+1
    nx = math.floor((D-1-(u1-u0))/du)+1
    ny = math.floor((D-1-(v1-v0))/dv)+1
    return [SiteFrame(origin=geo.physical(-u0+i*du, -v0+j*dv))
            for i,j in itertools.product(range(nx),range(ny))]


def _physical_checks(circuit):
    coords = {i:complex(*v[:2]) for i,v in circuit.get_final_qubit_coordinates().items()}
    busy = set()
    edges = 0
    for inst in circuit.flattened():
        if inst.name == 'TICK':
            busy.clear()
        elif inst.name in ('CX', 'CZ', 'CY', 'SWAP', 'ISWAP', 'SQRT_XX', 'SQRT_YY', 'SQRT_ZZ'):
            ts = inst.targets_copy()
            for a,b in zip(ts[::2],ts[1::2]):
                assert a.is_qubit_target and b.is_qubit_target
                assert a.value != b.value
                assert a.value not in busy and b.value not in busy
                busy.update([a.value,b.value])
                assert abs(coords[a.value]-coords[b.value]) == 1
                edges += 1
    return edges


def _strip_coordinates(circuit):
    result = stim.Circuit()
    for inst in circuit.flattened():
        if inst.name not in ('QUBIT_COORDS','DETECTOR','SHIFT_COORDS'):
            result.append(inst)
    return result


def test_frame_validation_and_allocation_guard():
    for kwargs in ({'x_axis':2}, {'origin':.5j}, {'origin':complex(float('nan'),0)}):
        with pytest.raises(ValueError):
            SiteFrame(**kwargs)
    base = _site(3,15)
    lost = next(iter(base.required_qubits))
    with pytest.raises(EscapeOutsideAllocation) as ex:
        make_positioned_escape(dcolor=3,dsurface=15,frame=SiteFrame(),
                               allocation=base.required_qubits-{lost})
    assert ex.value.missing == {lost}
    with pytest.raises(ValueError,match='overlap'):
        make_positioned_escape_branches([base,base],allocation=base.required_qubits)


@pytest.mark.parametrize('d,D',[(3,15),(5,19)])
def test_transformed_chunks_preserve_operations_and_flows(d,D):
    base = _site(d,D)
    rows = []
    for axis,reflection in itertools.product((1,-1,1j,-1j),(False,True)):
        frame = SiteFrame(origin=13+7j,x_axis=axis,reflected=reflection)
        moved = _site(d,D,frame)
        moved.hybrid_code.verify()
        moved.final_code.verify()
        for a,b in zip(base.escape_chunks,moved.escape_chunks):
            b.verify()
            if isinstance(a,gen.ChunkReflow):
                continue
            aa = a.flattened()
            bb = b.flattened()
            for c,e in zip(aa,bb):
                assert _strip_coordinates(c.circuit) == _strip_coordinates(e.circuit)
                assert e.q2i == {frame(q):i for q,i in c.q2i.items()}
                assert list(e.flows) == [f.with_transformed_coords(frame) for f in c.flows]
        circuit = moved.connected_circuit()
        edges = _physical_checks(circuit)
        dets,obs = circuit.compile_detector_sampler(seed=0).sample(64,separate_observables=True)
        assert not dets.any() and not obs.any()
        rows.append({'axis':geo.xy(axis),'reflected':reflection,'two_qubit_gates':edges,
                     'noiseless_shots':64,'flips':0})
    (_out()/f'escape_isometries_d{d}.json').write_text(json.dumps(rows,indent=2)+'\n')


def test_all_previously_checked_ic_positions_have_explicit_footprint_results():
    rows = []
    for d,D in itertools.product((3,5),(15,17,19,21,25)):
        reference = _site(d,D)
        available,_ = geo.standard_patch(D)
        frames = _frames(d,D)
        details = []
        union = set(available)
        for frame_index,frame in enumerate(frames):
            required = {frame(q) for q in reference.required_qubits}
            union.update(required)
            missing = required-available
            # The production entry point must reject every actual mismatch.
            if missing and frame_index == len(frames)//2:
                with pytest.raises(EscapeOutsideAllocation) as ex:
                    make_positioned_escape(dcolor=d,dsurface=D,frame=frame,
                                           allocation=available,r_growing=d,r_end=2)
                assert ex.value.missing == missing
            elif not missing:
                make_positioned_escape(dcolor=d,dsurface=D,frame=frame,
                                       allocation=available,r_growing=d,r_end=2)
            details.append({'origin_xy':geo.xy(frame.origin),
                            'outside_qubits':len(missing),
                            'fits_original_domain':not missing})
        rows.append({'d1':d,'d2':D,'sites':len(frames),'original_qubits':len(available),
                     'union_qubits_for_translated_escape':len(union),
                     'fits_original_domain_count':sum(r['fits_original_domain'] for r in details),
                     'placements':details})
    (_out()/'positioned_escape_footprints.json').write_text(json.dumps({
        'construction':'rigid embedding of full reference escape patch',
        'not_claimed':'interior graft with fixed outer boundary', 'rows':rows,
    },indent=2)+'\n')


def _winning_model(circuit, winner=None):
    """Project the full DEM onto the selected IC plus escape detectors."""
    coords = circuit.get_detector_coordinates()
    selected = [i for i,v in coords.items() if winner is None or int(v[5]) == winner]
    remap = {d:i for i,d in enumerate(selected)}
    result = {}
    for inst in circuit.detector_error_model().flattened():
        if inst.type != 'error':
            continue
        key = []
        for t in inst.targets_copy():
            if t.is_relative_detector_id() and t.val in remap:
                key.append(('D',remap[t.val]))
            elif t.is_logical_observable_id():
                key.append(('L',t.val))
        if not key:
            continue
        key = tuple(sorted(key))
        p = inst.args_copy()[0]
        old = result.get(key,0)
        result[key] = old+p-2*old*p
    return result, selected


@pytest.mark.parametrize('d,D',[(3,15),(5,19)])
def test_parallel_ic_to_each_escape_branch(d,D):
    # Include low-side/corner-adjacent, side, and strictly interior seeds.
    frames = _frames(d,D)
    sites = [_site(d,D,f) for f in frames]
    original,_ = geo.standard_patch(D)
    allocation = frozenset(original | set().union(*(s.required_qubits for s in sites)))
    family = make_positioned_escape_branches(sites,allocation=allocation)
    noise = gen.NoiseModel.uniform_depolarizing(.001)
    noisy_family = make_positioned_escape_branches(sites,allocation=allocation,noise_model=noise)
    rows = []
    for winner,site in enumerate(sites):
        single = site.connected_circuit()
        branch = family.branch(winner)
        _physical_checks(branch)
        assert branch.num_ticks == single.num_ticks
        dets,obs = branch.compile_detector_sampler(seed=0).sample(64,separate_observables=True)
        assert not dets.any() and not obs.any()
        noisy_single = noise.noisy_circuit_skipping_mpp_boundaries(single)
        noisy_branch = noisy_family.branch(winner)
        expected,_ = _winning_model(noisy_single)
        actual,indices = _winning_model(noisy_branch,winner)
        assert expected.keys() == actual.keys(), (d,D,winner)
        delta = max(abs(expected[k]-actual[k]) for k in expected)
        assert delta < 1e-12, (d,D,winner,delta)
        # Raw parity signs, independent of Stim's reference-relative convention.
        raw,raw_obs = branch.compile_m2d_converter(skip_reference_sample=True).convert(
            measurements=branch.compile_sampler(seed=0).sample(16),separate_observables=True)
        ref,ref_obs = single.compile_m2d_converter(skip_reference_sample=True).convert(
            measurements=single.compile_sampler(seed=0).sample(16),separate_observables=True)
        assert (raw[:,indices] == ref[0]).all()
        assert (raw_obs == ref_obs[0]).all()
        dem = noisy_single.detector_error_model(decompose_errors=True,ignore_decomposition_failures=True)
        decoder = CompiledDesaturationSampler.from_task(sinter.Task(circuit=noisy_single,detector_error_model=dem))
        assert decoder.gap_decoder.num_nodes > 0
        rows.append({'winner':winner,'origin_xy':geo.xy(site.frame.origin),
                     'ideal_flips':0,'max_winning_dem_probability_difference':delta,
                     'matching_decoder_constructed':True,'ticks':branch.num_ticks,
                     'qubits_allocated':len(allocation)})
        if winner == len(sites)//2:
            (_out()/f'positioned_escape_d{d}_D{D}_winner{winner}.stim').write_text(str(branch)+'\n')
    (_out()/f'positioned_escape_branches_d{d}.json').write_text(json.dumps({
        'scope':'fixed-winner structural diagnostics with explicit expanded allocation',
        'not_claimed':'adaptive selection acceptance, T fidelity, fixed-boundary interior graft',
        'noise':.001,'rows':rows,
    },indent=2)+'\n')


@pytest.mark.parametrize('d,D',[(3,15),(5,19)])
def test_reference_final_distance_and_matching_decode(d,D):
    site = _site(d,D)
    # Code-capacity graphlike search, not a proof of circuit fault distance.
    distance = site.final_code.find_distance(max_search_weight=2)
    assert distance == D
    circuit = gen.NoiseModel.uniform_depolarizing(.001).noisy_circuit_skipping_mpp_boundaries(
        site.connected_circuit())
    dem = circuit.detector_error_model(decompose_errors=True,ignore_decomposition_failures=True)
    decoder = CompiledDesaturationSampler.from_task(sinter.Task(circuit=circuit,detector_error_model=dem))
    prediction,gap = decoder.decode_det_set(set())
    assert not prediction
    assert gap >= 0
    decoder.gap_circuit_sampler = decoder.gap_circuit.compile_detector_sampler(seed=0)
    smoke = decoder.sample(64)
    assert smoke.shots == 64
    assert smoke.errors <= smoke.shots-smoke.discards
    (_out()/f'positioned_escape_reference_distance_d{d}.json').write_text(json.dumps({
        'd1':d,'d2':D,'code_capacity_graphlike_distance':distance,
        'empty_syndrome_prediction':bool(prediction),'empty_syndrome_gap':float(gap),
        'decoder_smoke_shots':smoke.shots,'discards':smoke.discards,'errors':smoke.errors,
        'scope':'decoder execution only; 64 shots do not establish logical fidelity',
    },indent=2)+'\n')
