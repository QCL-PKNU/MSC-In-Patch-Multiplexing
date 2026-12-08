"""Resume direct Escape research while retaining all previous evidence.

Diagnostic success is not candidate acceptance. All outputs live separately
from the frozen direct-layout contract and previously rejected circuits.
"""
from pathlib import Path
import hashlib
import json
import time
import pytest

import gen
import stim

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'code/docs'
PREVIOUS = DOCS / 'ic_inplace_direct_escape_20261208'
OUT = DOCS / 'ic_direct_escape_completion_20261208'


def write(name, payload):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(payload, indent=2) + '\n')


def test_saved_cat_information_audit():
    from cultiv._construction._anchored_graft import _add, _reduce
    from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
    from cultiv._decoding._desaturation_sampler import _DemError
    start = time.monotonic()
    path = PREVIOUS / 'verified_cat/physical/d3_D15_j0075/circuit.stim'
    c = stim.Circuit(path.read_text()).flattened()
    pivots = {}; obs = 0; measurements = 0
    for inst in c:
        if inst.name in ('DETECTOR', 'OBSERVABLE_INCLUDE'):
            mask = 0
            for t in inst.targets_copy(): mask ^= 1 << (measurements + t.value)
            if inst.name == 'DETECTOR': _add(mask, pivots)
            else: obs ^= mask
        else:
            one = stim.Circuit(); one.append(inst); measurements += one.num_measurements
    row = dict(source_circuit=str(path.relative_to(ROOT)),
               circuit_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               scientific_accepted=False, measurements=measurements,
               determined=c.count_determined_measurements(), detector_rank=len(pivots),
               detectors=c.num_detectors, observable_independent=bool(_reduce(obs, pivots)))
    write('saved_cat_information_audit.json', row)
    noisy = gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(c)
    decoder = AnchoredDesaturationDecoder(noisy)
    instructions = [i for i in decoder.dem.flattened() if i.type == 'error']
    faults = [_DemError.from_error_instruction(i) for i in instructions]
    previous = {}; pairs = []
    for i, f in enumerate(faults):
        prior = previous.get(f.det_set)
        if prior is not None and faults[prior].obs_mask != f.obs_mask:
            pairs.append((prior, i))
        previous[f.det_set] = i
    post = decoder.compiled.postselected_detectors
    kept_pairs = [p for p in pairs if not (faults[p[0]].det_set & post)]
    filter = stim.DetectorErrorModel()
    ids = {i for pair in kept_pairs for i in pair}
    for i in sorted(ids): filter.append(instructions[i])
    explanations = noisy.explain_detector_error_model_errors(
        dem_filter=filter, reduce_to_one_representative_error=True)
    row.update(terms=len(faults), collision_pairs=len(pairs), hard_kept_collision_pairs=len(kept_pairs),
               kept_collision_terms=[[str(instructions[i]) for i in pair] for pair in kept_pairs],
               kept_collision_explanations=[str(e) for e in explanations], seconds=time.monotonic()-start)
    write('saved_cat_information_audit.json', row)
    assert len(pairs) == 58


def test_preparation_pairs_and_port_access():
    from collections import deque
    import ic_corner_inclusive_20261126 as study
    from cultiv._construction._inplace_encoded_site import make_encoded_site_graft
    from cultiv._construction._inplace_preparation_repetition import candidate, protect_preparations
    from cultiv._construction._inplace_surface_ablation import pad_shared_data_domain, padding_resource_prefix
    from cultiv._construction._inplace_transition_diagnostic import ideal_round
    from cultiv._construction._anchored_graft import make_connected_candidate
    from cultiv._decoding._desaturation_sampler import _DemError
    from test_ic_inplace_compact_preparation_20261208 import search_compact
    study.configure()
    jobs = json.loads((PREVIOUS / 'contract.json').read_text())['jobs']
    results = []
    for key in ('d3_D15_j0075', 'd5_D15_j0119', 'd5_D15_j0280'):
        started = time.monotonic()
        j = jobs[key]['input']; d, D = j['d'], j['D']
        allocation = study.allocation(D)
        if j['reflected_allocation']:
            allocation = frozenset(D-1+(q-(D-1)).conjugate() for q in allocation)
        g = make_encoded_site_graft(d, D, complex(*j['origin_xy']), allocation,
                reflected=j['reflected_allocation'], reuse_measurement_pair=False,
                preferred_contraction_basis='X', protect_input_channel=True)
        best, search = search_compact(g)
        assert best is not None
        score, init, pattern = best
        g, init, protection = protect_preparations(g, init, allocation, distance=d, D=D)
        g, distances = pad_shared_data_domain(g, allocation, D)
        for step in g.padding:
            q = complex(*step['extra_xy'])
            if q not in init:
                init[q] = 'Z' if step['lengthened_error_basis'] == 'X' else 'X'
        c = candidate(g); c.dcolor = d; c.dsurface = D
        ideal = ideal_round(c)
        prefix = padding_resource_prefix(g, ideal.q2i)
        circuit, _ = make_connected_candidate(c, init, rounds=2, round_factory=lambda _: ideal,
                            preserve_boundary_detectors=True, measured_round_records=True,
                            growth_prefix=lambda _: prefix, growth_prefix_is_resource=True)
        coords = {i: complex(*p[:2]) for i, p in circuit.get_final_qubit_coordinates().items()}
        noisy = stim.Circuit()
        for inst in circuit.flattened():
            noisy.append(inst)
            if inst.name in ('R', 'RZ', 'RX'):
                targets = [t.value for t in inst.targets_copy() if coords[t.value] in init]
                if targets:
                    noisy.append('Z_ERROR' if inst.name == 'RX' else 'X_ERROR', targets, .0001)
        dem = noisy.detector_error_model().flattened()
        instructions = [i for i in dem if i.type == 'error']
        faults = [_DemError.from_error_instruction(i) for i in instructions]
        seen = {}; pairs = []; undetected = []
        for i, f in enumerate(faults):
            if not f.det_set and f.obs_mask: undetected.append(i)
            prior = seen.get(f.det_set)
            if prior is not None and faults[prior].obs_mask != f.obs_mask:
                pairs.append((prior, i))
            seen[f.det_set] = i
        ids = set(undetected) | {i for p in pairs for i in p}
        filtered = stim.DetectorErrorModel()
        for i in sorted(ids): filtered.append(instructions[i])
        explanations = noisy.explain_detector_error_model_errors(
                dem_filter=filtered, reduce_to_one_representative_error=False)
        # Accessible exterior component when all initial IC data are protected.
        allowed = set(allocation)-set(g.initial.data_set)
        exterior = set(); queue = deque([min(allowed, key=lambda q:(q.real,q.imag))])
        while queue:
            q = queue.popleft()
            if q in exterior: continue
            exterior.add(q)
            queue.extend(q+delta for delta in (1,-1,1j,-1j)
                         if q+delta in allowed and q+delta not in exterior)
        inaccessible = [q for q in g.initial.data_set
                        if not any(q+delta in exterior for delta in (1,-1,1j,-1j))]
        port_info = {}
        for basis in 'XZ':
            port_info[basis] = [dict(support=[[q.real,q.imag] for q in sorted(p,key=lambda q:(q.real,q.imag))],
                                    inaccessible=[[q.real,q.imag] for q in p if q in inaccessible])
                               for p in g.initial_ports[basis]]
        row = dict(case=key, scientific_accepted=False, initialization_terms=len(faults),
                   undetected=len(undetected), collision_pairs=len(pairs),
                   explanations=[str(e) for e in explanations], initial_ports=port_info,
                   inaccessible_IC_data=[[q.real,q.imag] for q in sorted(inaccessible,key=lambda q:(q.real,q.imag))],
                   existing_protection=protection, seconds=time.monotonic()-started)
        results.append(row)
        write('preparation_pairs_and_port_access.json', results)


def preparation_fault_pairs(g, init, d, D):
    from cultiv._construction._inplace_preparation_repetition import candidate
    from cultiv._construction._inplace_transition_diagnostic import ideal_round
    from cultiv._construction._inplace_surface_ablation import padding_resource_prefix
    from cultiv._construction._anchored_graft import make_connected_candidate
    from cultiv._decoding._desaturation_sampler import _DemError
    c = candidate(g); c.dcolor = d; c.dsurface = D
    raw = ideal_round(c)
    prefix = padding_resource_prefix(g, raw.q2i)
    circuit, _ = make_connected_candidate(c, init, rounds=2, round_factory=lambda _:raw,
            preserve_boundary_detectors=True, measured_round_records=True,
            growth_prefix=lambda _:prefix, growth_prefix_is_resource=True)
    coords = {i:complex(*p[:2]) for i,p in circuit.get_final_qubit_coordinates().items()}
    noisy = stim.Circuit()
    for inst in circuit.flattened():
        noisy.append(inst)
        if inst.name in ('R','RZ','RX'):
            ts = [t.value for t in inst.targets_copy() if coords[t.value] in init]
            if ts: noisy.append('Z_ERROR' if inst.name == 'RX' else 'X_ERROR', ts, .0001)
    instructions = [i for i in noisy.detector_error_model().flattened() if i.type == 'error']
    faults = [_DemError.from_error_instruction(i) for i in instructions]
    by_syndrome = {}; collisions = []; undetected = []
    for index, f in enumerate(faults):
        if not f.det_set and f.obs_mask: undetected.append(index)
        old = by_syndrome.get(f.det_set)
        if old is not None and faults[old].obs_mask != f.obs_mask: collisions.append((old,index))
        by_syndrome[f.det_set] = index
    coordinates = {}
    for index in set(undetected) | {i for pair in collisions for i in pair}:
        filt = stim.DetectorErrorModel(); filt.append(instructions[index])
        explanations = noisy.explain_detector_error_model_errors(dem_filter=filt,
                                                    reduce_to_one_representative_error=False)
        roots = set()
        for e in explanations:
            for location in e.circuit_error_locations:
                assert len(location.flipped_pauli_product) == 1
                q = complex(*location.flipped_pauli_product[0].coords[:2])
                assert q in init
                roots.add(q)
        coordinates[index] = roots
    # Each combination of the two equivalent-syndrome classes must be split.
    edges = {(a,b) for u,v in collisions for a in coordinates[u] for b in coordinates[v]}
    required = set().union(*(coordinates[i] for i in undetected))
    return dict(terms=len(faults), undetected=len(undetected), collision_pairs=len(collisions)), edges, required


def minimum_covers(edges, required):
    from itertools import combinations
    order = lambda q:(q.real,q.imag)
    vertices = sorted({q for edge in edges for q in edge}-required, key=order)
    for n in range(len(vertices)+1):
        found = 0
        for choice in combinations(vertices,n):
            cover = set(choice)|required
            if all(a in cover or b in cover for a,b in edges):
                yield cover
                found += 1
                if found >= 32: return
        if found: return


def prepare_repaired_candidate(key, revision='v2'):
    import ic_corner_inclusive_20261126 as study
    from cultiv._construction._inplace_encoded_site import make_encoded_site_graft
    from cultiv._construction._inplace_preparation_repetition import protect_preparations
    from cultiv._construction._inplace_preparation_completion import protect_preparation_roots
    from cultiv._construction._inplace_surface_ablation import pad_shared_data_domain
    from test_ic_inplace_compact_preparation_20261208 import search_compact
    study.configure()
    j = json.loads((PREVIOUS/'contract.json').read_text())['jobs'][key]['input']
    d,D = j['d'],j['D']; A = study.allocation(D)
    if j['reflected_allocation']: A = frozenset(D-1+(q-(D-1)).conjugate() for q in A)
    base = make_encoded_site_graft(d,D,complex(*j['origin_xy']),A,
        reflected=j['reflected_allocation'], reuse_measurement_pair=False,
        preferred_contraction_basis='X', protect_input_channel=True)
    best, info = search_compact(base)
    assert best is not None
    _, initial, pattern = best
    def pad(g, init):
        g, distances = pad_shared_data_domain(g,A,D)
        for step in g.padding:
            q = complex(*step['extra_xy'])
            if q not in init: init[q] = 'Z' if step['lengthened_error_basis']=='X' else 'X'
        return g,init,distances
    g,init,_ = protect_preparations(base,initial,A,distance=d,D=D)
    g,init,distances = pad(g,init)
    baseline,edges,required = preparation_fault_pairs(g,init,d,D)
    report = dict(case=key, baseline=baseline, attempts=[], physical_accepted=False)
    output_name = f'{key}_preparation_repair_{revision}.json'
    write(output_name,report)
    for roots in minimum_covers(edges,required):
        row = dict(roots=[[q.real,q.imag] for q in sorted(roots,key=lambda q:(q.real,q.imag))])
        report['attempts'].append(row)
        try:
            g,init,protection = protect_preparation_roots(base,initial,A,roots=roots,distance=d,D=D)
            g,init,distances = pad(g,init)
            screen,_,_ = preparation_fault_pairs(g,init,d,D)
            row.update(screen=screen,protection=protection,distances=distances)
            if screen['undetected'] == screen['collision_pairs'] == 0:
                report['preparation_screen_passed'] = True
                write(output_name,report)
                return j,A,g,init,report
        except Exception as ex:
            row['error'] = repr(ex)
        write(output_name,report)
    raise AssertionError('No pair-separated preparation candidate found; see saved attempts')


@pytest.mark.parametrize('key',['d3_D15_j0075','d5_D15_j0119','d5_D15_j0280'])
def test_repaired_preparation(key):
    prepare_repaired_candidate(key)


def test_repaired_cat_undetected_location():
    path = OUT/'physical/d3_D15_j0075/circuit.stim'
    circuit = stim.Circuit(path.read_text())
    noisy = gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(circuit)
    explanations = noisy.explain_detector_error_model_errors(
        dem_filter=stim.DetectorErrorModel('error(1) L0'),reduce_to_one_representative_error=False)
    write('repaired_cat_undetected.json', dict(scientific_accepted=False,
        source_circuit=str(path.relative_to(ROOT)), circuit_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        explanations=[str(e) for e in explanations]))
    assert explanations
