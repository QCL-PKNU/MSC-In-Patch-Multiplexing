"""Repair the d3/D19 regular placement using inward-compatible Escape sites.

All earlier layout and circuit evidence is read-only. Run individual stages
through collab.sh check pytest-outer-diagnostic --target this file::<test>.
"""
from pathlib import Path
import math
import multiprocessing
import shutil

import pytest
import stim

import test_ic_edge_first_layout_20261207 as geometry
import test_ic_edge_first_validation_20261207 as v
import ic_regular_escape_branch_audit_20261207 as branches

g = geometry.g
ROOT = g.ROOT
OUT = ROOT / 'code/docs/ic_d3_d19_inward_20261207'
LAYOUTS = OUT / 'layouts'
PRIOR = ROOT / 'code/docs/ic_regular_escape_combined_20261207'
OLD = ROOT / 'code/docs/ic_edge_first_validation_20261207'
DEFORM = [ROOT / 'code/docs' / f'ic_regular_escape_{name}_20261207'
          for name in ('deformation', 'allocated', 'transport')]
D = 19
d = 3


def test_01_choose_inward_layout():
    v.study.configure()
    ip = g.SOURCE / 'd3_D19/inventory.json'
    pp = g.SOURCE / 'd3_D19/packing.json'
    oldlp = v.LAYOUTS / 'd3_D19.json'
    hashes = {str(p.relative_to(ROOT)): g.sha(p) for p in (ip, pp, oldlp)}
    inv, pack, previous = map(g.read, (ip, pp, oldlp))
    seed = g.support(next(s for s in inv['sites'] if g.original(s, D) and s['turn'] == 0))
    allocation = frozenset(complex(*q) for q in inv['allocation_xy'])
    passed = set(pack['passed_jobs'])
    screening = []
    eligible_jobs = set()
    reference_supports = {}
    for job in inv['jobs']:
        o = complex(*job['origin_xy'])
        u, w = geometry.uv(o)
        maximum = math.floor(min(D-u, D-w))
        A = allocation
        if job['reflected_allocation']:
            A = frozenset((D-1)+(q-(D-1)).conjugate() for q in A)
        fits = []
        if min(u, w) >= 0:
            for size in range(maximum, 2*d-1, -1):
                if size not in reference_supports:
                    reference_supports[size] = v.study.reference(d, size).required_qubits
                if all(q+o in A for q in reference_supports[size]):
                    fits.append(size)
        eligible = bool(fits) or job['job'] in passed
        if eligible:
            eligible_jobs.add(job['job'])
        screening.append(dict(job=job['job'],origin_xy=job['origin_xy'],
                              maximum_directional_width=maximum,
                              contained_reference_sizes=fits,
                              prior_direct_escape_passed=job['job'] in passed,
                              eligible=eligible))
    # Geometry eligibility is only a prefilter. Every selected circuit still
    # needs channel/single-fault and actual full-parallel branch validation.
    sites = [s for s in inv['sites'] if s['job'] in eligible_jobs]
    corners, edges = geometry.regular_edges(sites, D, seed)
    interior = geometry.interior_lattice(sites, corners+edges['selected'], D, seed)
    chosen = corners+edges['selected']+interior['selected']
    g.check_layout(corners+edges['selected'], allocation, D, seed, c4=True)
    g.check_layout(chosen, allocation, D, seed, c4=False)
    desc = g.describe(chosen, D, seed, passed)
    assert desc['corner'] == 4
    assert desc['edge'] == previous['layout']['edge'] == 16
    assert edges['n'] == edges['max_per_side_without_centering'] == 4
    assert inv['allocation_xy'] == previous['allocation_xy']
    record = dict(d=d,D=D,allocation_xy=inv['allocation_xy'],corners=corners,
                  edges=edges,interior=interior,layout=desc,source_sha256=hashes,
                  analysis_source_sha256=g.sha(Path(__file__)),
                  geometry_only=True,circuit_validation_required=True,
                  policy='Four original corners, maximum inward-compatible regular edge row, then maximum screened uniform interior lattice.')
    g.write(LAYOUTS / 'd3_D19.json', record)
    jobs = {s['job'] for s in chosen}
    g.write(OUT / 'plan.json',dict(jobs=[j for j in inv['jobs'] if j['job'] in jobs],
        screening=screening,layout_sha256=g.sha(LAYOUTS/'d3_D19.json'),
        source_sha256=hashes,source_runner_sha256=g.sha(Path(__file__)),
        unchanged_hardware=True,previous_layout_counts={k:previous['layout'][k]
            for k in ('N','corner','edge','interior')},
        proposed_layout_counts={k:desc[k] for k in ('N','corner','edge','interior')}))
    assert hashes == {p:g.sha(ROOT/p) for p in hashes}
    print('New layout:',{k:desc[k] for k in ('N','corner','edge','interior')},
          'edge family',edges['family'],'gaps',edges['end_gaps'])


def route_worker(job):
    v.study.configure()
    name = f"{job['job']:04d}.json"
    folder = OUT / 'd3_D19/jobs'
    folder.mkdir(parents=True,exist_ok=True)
    attempts = []
    selected = None
    for source in [PRIOR,OLD,*DEFORM,g.SOURCE]:
        p = source / 'd3_D19/jobs' / name
        if not p.exists():
            continue
        row = g.read(p)
        if row.get('passed'):
            assert row['origin_xy'] == job['origin_xy']
            assert row['reflected_allocation'] == job['reflected_allocation']
            assert row['audit']['passed']
            protocol = row.get('selected_protocol',
                source.name if source in DEFORM else 'previous_direct_graft')
            selected = (p,row,protocol)
            break
    if selected is None:
        import test_ic_regular_escape_deformation_20261207 as fixed
        import test_ic_regular_escape_allocated_20261207 as allocated
        import test_ic_regular_escape_transport_20261207 as transported
        for name_of_route, module in [('fixed',fixed),('allocated',allocated),('transported',transported)]:
            original_out = module.OUT
            module.OUT = OUT / 'attempts' / name_of_route
            try:
                row = module.worker(job)
                p = module.OUT / 'd3_D19/jobs' / name
            finally:
                module.OUT = original_out
            attempts.append(dict(route=name_of_route,status=row['status'],passed=row['passed'],
                                 evidence=str(p.relative_to(ROOT)),sha256=g.sha(p)))
            if row['passed']:
                selected = (p,row,'inward_'+name_of_route+'_boundary_deformation')
                break
    if selected is None:
        row = dict(job,passed=False,completed=True,status='all_current_routes_failed',attempts=attempts)
    else:
        p,row,protocol = selected
        cp = p.with_suffix('.stim')
        assert v.study.atlas.cmp.digest(stim.Circuit(cp.read_text())) == row['circuit_sha256']
        row = dict(row,selected_protocol=protocol,selected_source=str(p.relative_to(ROOT)),
                   selected_source_sha256=g.sha(p),selected_circuit_file_sha256=g.sha(cp),
                   attempts_for_revised_layout=attempts)
        shutil.copyfile(cp,folder/name.replace('.json','.stim'))
    g.write(folder/name,row)
    return row


def test_02_validate_selected_routes():
    plan = g.read(OUT/'plan.json')
    assert plan['layout_sha256'] == g.sha(LAYOUTS/'d3_D19.json')
    done = []
    with multiprocessing.get_context('spawn').Pool(4) as pool:
        for row in pool.imap_unordered(route_worker,plan['jobs']):
            done.append(row)
            g.write(OUT/'route_progress.json',dict(completed=len(done),total=len(plan['jobs']),
                passed=sum(r['passed'] for r in done),
                failures=[dict(job=r['job'],status=r['status']) for r in done if not r['passed']]))
    assert len(done) == len(plan['jobs'])
    assert all(r['passed'] for r in done), [(r['job'],r['status']) for r in done if not r['passed']]


def test_03_parallel_ic_million(monkeypatch):
    monkeypatch.setattr(v,'OUT',OUT)
    monkeypatch.setattr(v,'LAYOUTS',LAYOUTS)
    v.test_parallel_ic_million(d,D)


def test_04_all_winners_and_noisy_selection(monkeypatch):
    monkeypatch.setattr(v,'OUT',OUT)
    monkeypatch.setattr(v,'LAYOUTS',LAYOUTS)
    branches.test_all_winners_in_full_parallel_layout(d,D)
    result = g.read(OUT/'d3_D19/branch_validation.json')
    assert result['all_sites_escape_validated']
    assert result['unresolved_branches'] == 0
