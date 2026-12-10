"""Same-hardware d3/d5 IC comparison; no new Escape construction.

All circuits come from existing production constructors. Geometry bounds refer
to complete, disjoint IC supports, not to operational Escape capacity.
"""
from functools import lru_cache
from pathlib import Path
import json
import math
import time

import numpy as np
import stim
import gen
from scipy.optimize import Bounds, LinearConstraint, milp, linprog
from scipy.sparse import coo_matrix

from .ic_capacity import (existing_allocation, order, xy, digest,
                         qubit_operation_traces, dem_entries)
from ._ic_packing import ic_support
from ._construction._cultivation_stage import (
    make_inject_and_cultivate_chunks_d3, make_inject_and_cultivate_chunks_d5)
from ._construction._positioned_escape import (
    SiteFrame, _chunk_qubits, make_positioned_escape)


@lru_cache(None)
def footprint(d):
    if d not in (3, 5):
        raise ValueError(d)
    factory = make_inject_and_cultivate_chunks_d3 if d == 3 else make_inject_and_cultivate_chunks_d5
    support = _chunk_qubits(factory(style='unitary'))
    info = ic_support(d)
    assert support == info['declared'] == info['active']
    assert len(support) == {3: 15, 5: 42}[d]
    return support


@lru_cache(None)
def placements(d, D):
    available = existing_allocation(D)
    result, seen = [], set()
    for reflected in (False, True):
        for turn in range(4):
            shape = frozenset((1j**turn) * (q.conjugate() if reflected else q)
                              for q in footprint(d))
            anchor = min(shape, key=order)
            for target in sorted(available, key=order):
                origin = target - anchor
                support = frozenset(q + origin for q in shape)
                if support <= available and support not in seen:
                    seen.add(support)
                    result.append((SiteFrame(origin, 1j**turn, reflected), support))
    return tuple(result)


def incidence(d, D):
    candidates = placements(d, D)
    qi = {q: i for i, q in enumerate(sorted(existing_allocation(D), key=order))}
    rows, cols = [], []
    for j, (_, support) in enumerate(candidates):
        for q in support:
            rows.append(qi[q])
            cols.append(j)
    return coo_matrix((np.ones(len(rows)), (rows, cols)),
                      shape=(len(qi), len(candidates))).tocsc()


def pack_record(d, D, ids):
    candidates = placements(d, D)
    occupied = set()
    records = []
    for i in ids:
        frame, support = candidates[i]
        assert not occupied & support
        assert support == frozenset(frame(q) for q in footprint(d))
        occupied.update(support)
        records.append(dict(candidate_index=int(i),
            origin=[frame.origin.real, frame.origin.imag],
            quarter_turns=next(t for t in range(4) if 1j**t == frame.x_axis),
            reflected=frame.reflected, support_xy=xy(support)))
    return dict(d1=d, D=D, allocation_qubits=len(existing_allocation(D)),
        allocation_xy=xy(existing_allocation(D)), qubits_per_IC=len(footprint(d)),
        candidate_count=len(candidates), lower_bound=len(ids), placements=records)


def integer_cover(d, D):
    a = incidence(d, D)
    cover = linprog(np.ones(a.shape[0]), A_ub=-a.T,
                    b_ub=-np.ones(a.shape[1]), bounds=(0, None), method='highs')
    assert cover.success
    scale = 1000000
    weights = np.ceil(np.maximum(cover.x, 0) * scale).astype(np.int64)
    # Independently checked as Python integers, rather than floating tolerance.
    weight = dict(zip(sorted(existing_allocation(D), key=order), map(int, weights)))
    assert all(sum(weight[q] for q in support) >= scale
               for _, support in placements(d, D))
    return dict(scale=scale, weights=weights.tolist(),
                upper_bound=sum(map(int, weights)) // scale, fractional_bound=float(cover.fun))


def search(d, D, seconds=120):
    a = incidence(d, D)
    start = time.monotonic()
    result = milp(-np.ones(a.shape[1]), integrality=np.ones(a.shape[1]),
        bounds=Bounds(0, 1), constraints=LinearConstraint(a, 0, 1),
        options={'time_limit': seconds, 'mip_rel_gap': 0.0, 'threads': 1})
    if result.x is None:
        raise RuntimeError(result.message)
    rounded = np.rint(result.x)
    assert max(abs(result.x - rounded)) < 1e-5
    assert max(a @ rounded) <= 1
    row = pack_record(d, D, np.flatnonzero(rounded).tolist())
    certificate = integer_cover(d, D)
    solver_bound = math.floor(-result.mip_dual_bound + 1e-6)
    row.update(upper_bound=min(certificate['upper_bound'], solver_bound),
        integer_cover=certificate, solver_upper_bound=solver_bound,
        solver_status=int(result.status), solver_message=result.message,
        elapsed_seconds=time.monotonic() - start)
    row['proven_optimal'] = row['lower_bound'] == row['upper_bound']
    row['scope'] = 'IC-only finite geometry; no Escape feasibility assumption'
    return row


@lru_cache(None)
def prefix(d):
    from ._decoding._shared_qubit_sampler import (
        _ic_measurement_count, _split_tick_index, _to_physical_frame, _as_circuit)
    site = make_positioned_escape(dcolor=d, dsurface=15, frame=SiteFrame(),
                                  r_growing=d, r_end=2)
    full = site.connected_circuit().flattened()
    split = _split_tick_index(full, _ic_measurement_count(site.ic_chunks))
    qi = {q: i for i, q in enumerate(sorted(footprint(d), key=order))}
    remap = {i: qi[complex(*p[:2])] for i, p in full.get_final_qubit_coordinates().items()
             if complex(*p[:2]) in qi}
    trimmed = stim.Circuit()
    for inst in full[:split+1]:
        if inst.name == 'QUBIT_COORDS' and inst.targets_copy()[0].value not in remap:
            continue
        trimmed.append(inst)
    result = _as_circuit(_to_physical_frame(trimmed, remap, 0, 0))
    assert result.num_qubits == len(footprint(d))
    assert result.num_ticks == {3: 41, 5: 96}[d]
    assert all(inst.name != 'MPP' for inst in result)
    return result


def parallel(packing):
    from ._decoding._shared_qubit_sampler import (
        _to_physical_frame, _as_circuit, _interleave_with_record_map)
    d, D = packing['d1'], packing['D']
    master = {q: i for i, q in enumerate(sorted(existing_allocation(D), key=order))}
    circuits, maps, owner = [], [], {}
    for site, p in enumerate(packing['placements']):
        frame = SiteFrame(complex(*p['origin']), 1j**p['quarter_turns'], p['reflected'])
        support = frozenset(frame(q) for q in footprint(d))
        assert support == frozenset(complex(*q) for q in p['support_xy'])
        assert support <= master.keys()
        placed = gen.stim_circuit_with_transformed_coords(prefix(d), frame)
        remap = {i: master[complex(*p[:2])] for i, p in placed.get_final_qubit_coordinates().items()}
        for i in remap.values():
            assert i not in owner
            owner[i] = site
        circuits.append(_to_physical_frame(placed, remap, 0, site))
        maps.append(remap)
    merged, _ = _interleave_with_record_map(circuits)
    result = stim.Circuit()
    for q, i in master.items():
        result.append('QUBIT_COORDS', [i], [q.real, q.imag])
    result += _as_circuit(merged)
    assert result.num_ticks == prefix(d).num_ticks
    return result, maps, owner


def wilson(k, n):
    z = 1.959963984540054
    p = k/n
    den = 1 + z*z/n
    mid = (p + z*z/(2*n))/den
    half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return [max(0., mid-half), min(1., mid+half)]


def audit_and_sample(packing, *, shots=100000, noise_strength=1e-4, seed=2026112601):
    d = packing['d1']
    ideal, maps, owner = parallel(packing)
    noise = gen.NoiseModel.uniform_depolarizing(noise_strength)
    noisy = noise.noisy_circuit_skipping_mpp_boundaries(ideal)
    single = noise.noisy_circuit_skipping_mpp_boundaries(prefix(d))
    traces, expected = qubit_operation_traces(noisy), qubit_operation_traces(single)
    for mapping in maps:
        for q, atoms in expected.items():
            assert traces[mapping[q]] == [
                (t, name, args, tuple(mapping[x] for x in qs)) for t, name, args, qs in atoms]
    coordinates = {i: complex(*p[:2]) for i, p in ideal.get_final_qubit_coordinates().items()}
    busy = set()
    for inst in ideal:
        if inst.name == 'TICK':
            busy.clear()
        if inst.name == 'CX':
            targets = inst.targets_copy()
            for a, b in zip(targets[::2], targets[1::2]):
                assert a.value not in busy and b.value not in busy
                busy.update((a.value, b.value))
                assert owner[a.value] == owner[b.value]
                assert abs(coordinates[a.value] - coordinates[b.value]) == 1
    # The connected-prefix OBSERVABLE_INCLUDEs are unfinished logical
    # fragments (d5: nondeterministic without the Escape suffix). They are
    # never IC acceptance conditions. Preserve the execution circuit and all
    # detectors; omit only these annotations in the detector-only DEM audit.
    def detector_only(circuit):
        out = stim.Circuit()
        for inst in circuit:
            if inst.name != 'OBSERVABLE_INCLUDE':
                out.append(inst)
        return out
    dem = detector_only(noisy).detector_error_model(allow_gauge_detectors=False)
    groups = [[] for _ in maps]
    det_owner = {}
    for i, coords in dem.get_detector_coordinates().items():
        site = int(coords[5])
        groups[site].append(i)
        det_owner[i] = site
    n_det = prefix(d).num_detectors
    assert all(len(ids) == n_det for ids in groups)
    for inst in dem.flattened():
        if inst.type == 'error':
            owners = {det_owner[t.val] for t in inst.targets_copy() if t.is_relative_detector_id()}
            owners.update(t.val for t in inst.targets_copy() if t.is_logical_observable_id())
            assert len(owners) <= 1
    reference = dem_entries(detector_only(single).detector_error_model(), {i: i for i in range(n_det)})
    max_delta = 0.
    for site, ids in enumerate(groups):
        actual = dem_entries(dem, {i: j for j, i in enumerate(ids)}, site)
        assert actual.keys() == reference.keys()
        delta = max(abs(actual[k]-reference[k]) for k in actual)
        assert delta < 1e-12
        max_delta = max(max_delta, delta)
    assert not ideal.compile_detector_sampler(seed=seed).sample(256).any()
    # Batches cap memory; detector samples, including failed shots, are counted.
    sampler = noisy.compile_detector_sampler(seed=seed)
    site_passes = np.zeros(len(maps), dtype=np.int64)
    hist = np.zeros(len(maps)+1, dtype=np.int64)
    for start in range(0, shots, 2048):
        dets = sampler.sample(min(2048, shots-start))
        passed = np.array([~dets[:, ids].any(axis=1) for ids in groups])
        site_passes += passed.sum(axis=1)
        hist += np.bincount(passed.sum(axis=0), minlength=len(maps)+1)
    total_pass = int(site_passes.sum())
    n = len(maps)
    a = total_pass/(n*shots)
    ci = wilson(total_pass, n*shots)
    any_count = shots - int(hist[0])
    return dict(d1=d, D=packing['D'], parallel_ICs=n, shots=shots, seed=seed,
        p=noise_strength, prefix_ticks=ideal.num_ticks, IC_detectors=n_det,
        active_qubits=len(owner), allocation_qubits=len(existing_allocation(packing['D'])),
        individual_passes=total_pass, individual_attempts=n*shots,
        individual_acceptance=a, individual_wilson95=ci,
        at_least_one_passed=any_count, any_pass_wilson95=wilson(any_count, shots),
        all_fail_probability_model=(1-a)**n,
        all_fail_probability_model_interval=[(1-ci[1])**n, (1-ci[0])**n],
        model_formula='(1-a)^N, justified only by exact restricted circuits and independent noise factors',
        per_site_passes=site_passes.tolist(), passed_count_histogram=hist.tolist(),
        noiseless_shots=256, noisy_per_wire_trace_equal=True,
        projected_detector_DEM_equal=True, max_DEM_probability_delta=max_delta,
        unfinished_observable_fragments='retained in saved circuits, excluded only from IC detector DEM analysis',
        no_cross_IC_noise_mechanisms=True, nearest_neighbor_CX=True,
        no_simultaneous_CX_collisions=True, ideal_sha256=digest(ideal), noisy_sha256=digest(noisy),
        final_Escape_acceptance=None,
        scope='IC postselection only; not escaped magic-state yield; Clifford/Y proxy'), ideal, noisy


def reference_escape_allocation(d, D, packing=None):
    """Containment evidence, not a claim that another graft is impossible."""
    base = make_positioned_escape(dcolor=d, dsurface=D, frame=SiteFrame(), r_growing=d, r_end=2)
    available = existing_allocation(D)
    rows = []
    for turn in range(4):
        center = D-1
        f = SiteFrame(center - 1j**turn*center, 1j**turn)
        missing = frozenset(f(q) for q in base.required_qubits) - available
        rows.append(dict(turn=turn, missing_qubits=len(missing), missing_xy=xy(missing)))
    chosen = []
    if packing is not None:
        for p in packing['placements']:
            f = SiteFrame(complex(*p['origin']), 1j**p['quarter_turns'], p['reflected'])
            missing = frozenset(f(q) for q in base.required_qubits) - available
            chosen.append(dict(candidate_index=p['candidate_index'], missing_qubits=len(missing)))
    return dict(d1=d, D=D, corner_reference_containment=rows,
        selected_packing_whole_reference_Escape_containment=chosen,
        interpretation='only unchanged whole-reference embeddings; arbitrary graft not tested')

