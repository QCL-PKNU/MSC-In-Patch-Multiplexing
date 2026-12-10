"""Compare actual direct-Escape support with three distinct patch boundaries.

Read-only audit of saved circuits; geometry success does not certify faults.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import gen
import stim

from cultiv._construction._cultivation_stage import (
    make_inject_and_cultivate_chunks_d3, make_inject_and_cultivate_chunks_d5)
from cultiv._construction._surface_code import make_surface_code
from cultiv._decoding._shared_qubit_sampler import _ic_measurement_count, _split_tick_index

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'code/docs/ic_inplace_direct_escape_20261208'
OUT = ROOT / 'code/docs/ic_direct_escape_footprint_audit_20261209'


def xy(points):
    return [[q.real, q.imag] for q in sorted(points, key=lambda q: (q.real, q.imag))]


def hull(points):
    points = sorted({(q.real, q.imag) for q in points})
    def cross(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
    def half(seq):
        result = []
        for p in seq:
            while len(result) >= 2 and cross(result[-2], result[-1], p) <= 0:
                result.pop()
            result.append(p)
        return result
    return half(points)[:-1] + half(reversed(points))[:-1]


def outside_hull(q, boundary):
    return any((b[0]-a[0])*(q.imag-a[1]) - (b[1]-a[1])*(q.real-a[0]) < -1e-8
               for a, b in zip(boundary, boundary[1:]+boundary[:1]))


def outside_outline(q, D):
    return not (0 <= (q.real-q.imag)/2 <= D-1 and 0 <= (q.real+q.imag)/2 <= D-1)


@lru_cache(None)
def ic_measurements(d):
    factory = make_inject_and_cultivate_chunks_d3 if d == 3 else make_inject_and_cultivate_chunks_d5
    return _ic_measurement_count(factory(style='unitary'))


def inspect(circuit, d, D, allocation):
    circuit = circuit.flattened()
    coords = {i: complex(*p[:2]) for i, p in circuit.get_final_qubit_coordinates().items()}
    declared = set(coords.values())
    standard = make_surface_code(D, D)
    boundary = hull(standard.used_set)
    split = _split_tick_index(circuit, ic_measurements(d))
    active = set(); escape = set(); terminal = set(); first_outside = None
    tick = 0
    ignored = {'QUBIT_COORDS', 'DETECTOR', 'OBSERVABLE_INCLUDE', 'SHIFT_COORDS', 'TICK'}
    for index, inst in enumerate(circuit):
        tick += inst.name == 'TICK'
        if inst.name in ignored:
            continue
        ids = {t.value for t in inst.targets_copy()
               if t.is_qubit_target or t.is_x_target or t.is_y_target or t.is_z_target}
        points = {coords[i] for i in ids}
        if inst.name == 'MPP':
            if index > split:
                terminal.update(points)
            continue
        active.update(points)
        if index > split:
            escape.update(points)
            outside = {q for q in points if outside_hull(q, boundary)}
            if outside and first_outside is None:
                first_outside = dict(tick=tick, instruction_index=index,
                                     instruction=str(inst), outside_xy=xy(outside))
    assert active <= declared
    return dict(
        declared_qubits=len(declared), active_IC_and_Escape_qubits=len(active),
        active_Escape_qubits=len(escape),
        declared_outside_allocation=xy(declared-set(allocation)),
        escape_outside_allocation=xy(escape-set(allocation)),
        escape_outside_standard_sites=xy(escape-standard.used_set),
        escape_outside_standard_hull=xy(q for q in escape if outside_hull(q, boundary)),
        escape_outside_data_outline=xy(q for q in escape if outside_outline(q, D)),
        terminal_support_outside_standard_sites=xy(terminal-standard.used_set),
        terminal_support_outside_data_outline=xy(q for q in terminal if outside_outline(q, D)),
        first_escape_operation_outside_standard_hull=first_outside,
    )


def test_saved_direct_escape_footprints():
    import ic_corner_inclusive_20261126 as study

    hashes = {}
    def read(path):
        hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return json.loads(path.read_text())
    contract = read(BASE / 'contract.json')
    routes = read(BASE / 'direct_only_routes.json')
    hardware = []
    for D in (15, 19, 23):
        A = {complex(*p) for p in contract['layouts'][f'd3_D{D}']['allocation']}
        assert A == study.allocation(D)
        assert A == {complex(*p) for p in contract['layouts'][f'd5_D{D}']['allocation']}
        standard = make_surface_code(D, D)
        boundary = hull(standard.used_set)
        hardware.append(dict(D=D, allocation_qubits=len(A), standard_data_qubits=len(standard.data_set),
                             standard_measurement_qubits=len(standard.measure_set),
                             standard_total_qubits=len(standard.used_set),
                             standard_sites_outside_allocation=xy(standard.used_set-A),
                             allocation_extra_sites=xy(A-standard.used_set),
                             allocation_outside_standard_hull=xy(q for q in A if outside_hull(q, boundary)),
                             standard_hull_xy=boundary))
    rows = []
    for case in routes['cases']:
        d, D = map(int, case['case'][1:].split('_D'))
        A = {complex(*p) for p in contract['layouts'][case['case']]['allocation']}
        for site in case['sites']:
            if not site['requested_direct_route_available']:
                continue
            jp = ROOT / site['evidence']; job = read(jp); cp = jp.with_suffix('.stim')
            payload = cp.read_bytes(); hashes[str(cp.relative_to(ROOT))] = hashlib.sha256(payload).hexdigest()
            circuit = stim.Circuit(payload.decode())
            assert hashlib.sha256(str(circuit).encode()).hexdigest() == job['circuit_sha256']
            center = D-1
            def transform(q):
                z = q-center
                return center + 1j**site['turn']*(z.conjugate() if site['reflected'] else z)
            assert transform(complex(*job['origin_xy'])) == complex(*site['origin_xy'])
            placed = gen.stim_circuit_with_transformed_coords(circuit, transform)
            rows.append(dict(case=case['case'], site_index=site['index'], location=site['location'],
                             group='retained_direct', evidence=str(cp.relative_to(ROOT)),
                             turn=site['turn'], reflected=site['reflected'],
                             **inspect(placed, d, D, A)))
    assert len(rows) == 39
    for ap in sorted((ROOT / 'code/docs/ic_direct_escape_resume_20261209/physical').glob('*/*/audit.json')):
        row = read(ap); cp = ap.with_name('circuit.stim'); payload = cp.read_bytes()
        digest = hashlib.sha256(payload).hexdigest(); assert digest == row['circuit_sha256']
        hashes[str(cp.relative_to(ROOT))] = digest
        job = row['input']; D = job['D']; A = study.allocation(D)
        if job['reflected_allocation']:
            A = {D-1+(q-(D-1)).conjugate() for q in A}
        rows.append(dict(case=row['case'], variant=row['variant'], group='latest_rejected_candidate',
                         physical_accepted=row['passed'], evidence=str(cp.relative_to(ROOT)),
                         **inspect(stim.Circuit(payload.decode()), job['d'], D, A)))
    assert len(rows) == 44
    summary = []
    for case in routes['cases']:
        chosen = [r for r in rows if r['case'] == case['case'] and r['group'] == 'retained_direct']
        summary.append(dict(case=case['case'], direct_sites=len(chosen),
            sites_outside_fixed_allocation=sum(bool(r['declared_outside_allocation']) for r in chosen),
            sites_with_escape_outside_standard_hull=sum(bool(r['escape_outside_standard_hull']) for r in chosen),
            escape_qubits_outside_standard_sites_range=[min(len(r['escape_outside_standard_sites']) for r in chosen),
                                                       max(len(r['escape_outside_standard_sites']) for r in chosen)],
            escape_qubits_outside_standard_hull_range=[min(len(r['escape_outside_standard_hull']) for r in chosen),
                                                      max(len(r['escape_outside_standard_hull']) for r in chosen)]))
    hashes[str(Path(__file__).relative_to(ROOT))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    report = dict(date='2026-12-09', scope='39 retained direct branches and 5 latest rejected canonical candidates',
                  definitions=dict(data_outline='0 <= (x-y)/2, (x+y)/2 <= D-1',
                                   standard_sites='make_surface_code(D,D).used_set: data plus syndrome ancillas',
                                   standard_hull='convex hull of standard_sites, including boundary syndrome ancillas',
                                   fixed_allocation='frozen corner-inclusive allocation used by existing research'),
                  physical_gates_exclude='Annotations and ideal MPP analysis boundaries; includes resets and measurements.',
                  fault_acceptance_unchanged=True, hardware=hardware, summary=summary, circuits=rows,
                  source_sha256=hashes)
    (OUT / 'audit.json').write_text(json.dumps(report, indent=2)+'\n')
    assert all(not r['declared_outside_allocation'] for r in rows)
