"""Existing D31 packing objectives after necessary fixed-logical role filters.

This is a new static candidate search only. Original inventory, geometric
results, proposals, frozen layouts and circuit evidence remain untouched.
"""
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint
from scipy.sparse import lil_matrix

import ic_d31_extension_20261210 as ex
import test_ic_d31_d5_replacement_geometry_20261210 as diagnostic
from cultiv._construction._escape_stage import (
    make_hybrid_color_surface_code, make_post_escape_matchable_code)


OUT = ex.OUT / 'filtered_geometry'


def test_d5_filtered_geometry_same_objectives():
    ex.configure()
    inventory_path = ex.OUT / 'd5_D31/inventory.json'
    original_geometry_path = ex.OUT / 'd5_D31/geometry.json'
    original_proposal_path = ex.OUT / 'proposals/d5_D31.json'
    inventory = ex.read(inventory_path)
    original_geometry = ex.read(original_geometry_path)
    original_proposal = ex.read(original_proposal_path)
    jobs = {job['job']: job for job in inventory['jobs']}
    all_groups = {}
    for site in inventory['sites']:
        all_groups.setdefault(site['job'], []).append(site)
    target = ex.make_surface_code(31, 31)
    target_data = set(target.data_set)
    right_x = {q for q in target_data if (q.real - q.imag) / 2 == 30}
    right_z = {q for q in target_data if (q.real + q.imag) / 2 == 30}
    references = {
        'grown': make_hybrid_color_surface_code(dcolor=5, dsurface=31, obs_location='right'),
        'ablated': make_post_escape_matchable_code(dcolor=5, dsurface=31),
    }
    groups, exclusions, admitted = {}, [], []
    for jobid in original_geometry['eligible_jobs']:
        job = jobs[jobid]
        assert job['d'] == 5 and job['D'] == 31
        assert not job['reflected_allocation'] and not job['local_missing_xy']
        assert all(x % 2 == 0 for x in job['origin_xy'])
        orbit = sorted(all_groups[jobid], key=lambda site: site['turn'])
        assert len(orbit) == 4 and {s['turn'] for s in orbit} == {0, 1, 2, 3}
        assert all(not site['reflected'] for site in orbit)
        assert min(ex.distance(a, b) for a, b in combinations(orbit, 2)) >= 2
        if job['origin_xy'] != [0, 0]:
            assert all(ex.support(site) <= target.used_set for site in orbit)
        stages = {}
        for stage, code in references.items():
            local = diagnostic._local_patch(code, complex(*job['origin_xy']))
            stages[stage] = diagnostic._fixed_logical_compatibility(
                local, target_data, right_x, right_z)
        record = dict(job=jobid, origin_xy=job['origin_xy'],
                      location_class=job['location_class'], stages=stages)
        if all(check['passed'] for check in stages.values()):
            groups[jobid] = orbit
            admitted.append(record)
        else:
            exclusions.append(record)

    keys = sorted(groups)
    n = len(keys)
    corner = next(jobid for jobid in keys if jobs[jobid]['origin_xy'] == [0, 0])
    folder = OUT / 'd5_D31'
    source_paths = [Path(__file__), Path(ex.__file__), Path(diagnostic.__file__),
        inventory_path, original_geometry_path, original_proposal_path,
        ex.ROOT / 'code/src/cultiv/_construction/_anchored_graft.py',
        ex.ROOT / 'code/src/cultiv/_construction/_escape_stage.py',
        ex.ROOT / 'code/src/cultiv/_construction/_direct_graft.py']
    sources = {str(path.relative_to(ex.ROOT)): ex.study.sha(path) for path in source_paths}
    filter_evidence = dict(
        completed=True, d=5, D=31, original_eligible_orbits=len(original_geometry['eligible_jobs']),
        admitted_orbits=n, eligible_jobs=keys, admitted=admitted, excluded=exclusions,
        original_fixed_right_XZ_preserved=True,
        original_local_grown_and_ablated_templates_preserved=True,
        filter_scope='Necessary current-constructor conditions only: fixed logicals avoid original '
            'local measurement ancillas and commute with all original local fixed stabilizers, '
            'in both grown and ablated stages. No circuit feasibility conclusion.',
        source_sha256=sources)
    ex.write(folder / 'filter.json', filter_evidence)

    gaps = {(i, j): min(ex.distance(a, b) for a in groups[keys[i]] for b in groups[keys[j]])
            for i, j in combinations(range(n), 2)}
    conflicts = [(i, j) for (i, j), gap in gaps.items() if gap < 2]
    matrix = lil_matrix((len(conflicts), n))
    for k, (i, j) in enumerate(conflicts):
        matrix[k, i] = matrix[k, j] = 1
    matrix = matrix.tocsr()
    lower = np.zeros(n)
    lower[keys.index(corner)] = 1
    # Identical first objective, constraints and solver budget to ex.geometry.
    result = ex.study.atlas.single_thread_milp(
        -np.ones(n), integrality=np.ones(n), bounds=Bounds(lower, 1),
        constraints=LinearConstraint(matrix, 0, 1),
        options=dict(time_limit=600, mip_rel_gap=0))
    assert result.x is not None, result.message
    count = int(round(sum(result.x)))
    chosen = [jobid for jobid, value in zip(keys, result.x) if value > .5]
    assert len(chosen) == count
    progress = dict(completed_cardinality=True, finite_candidate_orbits=n,
        sites=4 * count, chosen_jobs=chosen, solver_status=int(result.status),
        message=result.message, finite_filtered_geometry_optimal=result.status == 0)
    ex.write(folder / 'geometry_progress.json', progress)

    # Identical secondary objectives: prefer balanced edge/interior counts,
    # then minimize inverse-square orbit proximity with the same tie weight.
    allowed = [pair for pair, gap in gaps.items() if gap >= 2]
    size = n + len(allowed)
    augmented = lil_matrix((len(conflicts) + 2 + len(allowed), size))
    augmented[:len(conflicts), :n] = matrix
    augmented[len(conflicts), :n] = np.ones(n)
    edge = np.array([jobs[jobid]['location_class'] == 'edge' for jobid in keys], float)
    augmented[len(conflicts) + 1, :n] = edge
    lo = np.r_[np.zeros(len(conflicts)), count, 0, np.full(len(allowed), -np.inf)]
    hi = np.r_[np.ones(len(conflicts)), count, 0, np.ones(len(allowed))]
    objective = np.zeros(size)
    objective[:n] = np.arange(n) * 1e-4
    for k, (i, j) in enumerate(allowed):
        row = len(conflicts) + 2 + k
        augmented[row, i] = augmented[row, j] = 1
        augmented[row, n + k] = -1
        objective[n + k] = 1000 / gaps[i, j] ** 2
    balanced = None
    balance_attempts = []
    for ecount in sorted(range(count), key=lambda e: (abs(e - (count - 1 - e)), -e)):
        lo[len(conflicts) + 1] = hi[len(conflicts) + 1] = ecount
        tied = ex.study.atlas.single_thread_milp(
            objective, integrality=np.ones(size),
            bounds=Bounds(np.r_[lower, np.zeros(size - n)], 1),
            constraints=LinearConstraint(augmented.tocsr(), lo, hi),
            options=dict(time_limit=180, mip_rel_gap=0))
        balance_attempts.append(dict(edge_orbits=ecount, status=int(tied.status),
            feasible=tied.x is not None, message=tied.message))
        ex.write(folder / 'balance_progress.json', dict(attempts=balance_attempts))
        if tied.x is not None:
            balanced = tied
            break
        if tied.status != 2:
            break
    if balanced is not None:
        chosen = [jobid for jobid, value in zip(keys, balanced.x[:n]) if value > .5]
    chosen.sort(key=lambda jobid: (jobid != corner, jobs[jobid]['location_class'] != 'edge', jobid))
    assert len(chosen) == count and corner in chosen
    selected = [site for jobid in chosen for site in groups[jobid]]
    gap = min(ex.distance(a, b) for a, b in combinations(selected, 2))
    assert gap >= 2
    counts = Counter(site['location_class'] for site in selected)

    retained_jobs = [jobid for jobid in original_proposal['canonical_jobs']
                     if jobid != diagnostic.REJECTED_JOB]
    assert len(retained_jobs) == 6
    retained_eligible = all(jobid in groups for jobid in retained_jobs)
    retained_sites = [site for site in original_proposal['layout']['selected']
                      if site['job'] in retained_jobs]
    retained_gap = min(ex.distance(a, b) for a, b in combinations(retained_sites, 2))
    retained_feasible = retained_eligible and retained_gap >= 2
    comparison = dict(
        original_proposed_sites=original_proposal['layout']['N'],
        original_rejected_job=diagnostic.REJECTED_JOB,
        original_remaining_jobs=retained_jobs, original_remaining_sites=len(retained_sites),
        original_remaining_orbits_satisfy_filter=retained_eligible,
        original_remaining_support_gap=retained_gap,
        original_remaining_layout_feasible_under_filter=retained_feasible,
        original_remaining_24_is_finite_filtered_optimum=(
            retained_feasible and result.status == 0 and count == 6),
        filtered_28_site_construction_found=len(selected) >= 28,
        optimum_not_proved=result.status != 0)
    proposal = dict(
        d=5, D=31, layout=dict(N=len(selected), selected=selected,
            **{k: counts[k] for k in ('corner', 'edge', 'interior')}),
        allocation_xy=inventory['allocation_xy'], canonical_jobs=chosen,
        geometry_only=True, IC_verified=False, direct_Escape_verified=False,
        full_C4_symmetry=True, finite_candidate_orbits=n,
        cardinality_solver_status=int(result.status),
        finite_geometry_optimal=result.status == 0,
        balanced_solver_status=None if balanced is None else int(balanced.status),
        unrestricted_maximum_claimed=False,
        rule='Original corners; even-even nonreflected C4 orbits; full IC support Manhattan gap>=2; '
            'noncorner IC on standard D31 hardware; unchanged fixed output X/Z compatible with '
            'the original local grown and ablated measurement/data roles and stabilizers.',
        filtered_static_compatibility_only=True,
        source_sha256=sources)
    ex.write(OUT / 'proposals/d5_D31.json', proposal)
    ex.write(folder / 'geometry.json', dict(
        completed=True, proposal=proposal, eligible_jobs=keys,
        chosen_origins=[jobs[jobid]['origin_xy'] for jobid in chosen],
        minimum_support_distance=gap, balance_attempts=balance_attempts,
        comparison_to_original=comparison, source_sha256=sources))
    ex.write(OUT / 'summary.json', dict(
        completed=True, d=5, D=31, sites=len(selected), canonical_jobs=chosen,
        origins=[jobs[jobid]['origin_xy'] for jobid in chosen], counts=dict(counts),
        original_eligible_orbits=len(original_geometry['eligible_jobs']), filtered_eligible_orbits=n,
        excluded_orbits=len(exclusions), optimal=result.status == 0,
        comparison_to_original=comparison,
        circuit_validation_performed=False, original_artifacts_modified=False,
        unrestricted_capacity_claimed=False, source_sha256=sources))
