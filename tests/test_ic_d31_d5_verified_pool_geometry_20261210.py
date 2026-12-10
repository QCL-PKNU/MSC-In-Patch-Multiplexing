"""Backup packing of a frozen pool of individually passed d5 D31 circuits.

This static search does not choose the final layout or validate parallel IC
or winner branches. All original artifacts and selections remain untouched.
"""
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint
from scipy.sparse import lil_matrix

import ic_d31_extension_20261210 as ex


OUT = ex.OUT / 'verified_pool_geometry'
INVENTORY_SHA = 'edf32fccb18e0c1aceb65542b41067bef2cc5e2becd7694d2455fd7102f44542'
# Explicit completed inputs frozen when this backup was prepared. Tuple:
# attempt directory, exact result.json SHA-256, exact result.stim SHA-256.
INPUTS = {
    1: ('j0001_t0_free', '2e9011699d9352728299a4c6241eae880e8e70292d2401f73a92db6527bd630a', '384386f94d82550e94df8f7473449e8c89613ed595f10920c97cae43c3e0f9ce'),
    114: ('j0114_t0_free', '3647095aa93befa27df9d5e4bea4d87660b8edbd9f52da83cafc0db599914f98', '12cc6243a6ff5e50883126fb26999cf281b5c2bb3145e8813c78b79d40492acd'),
    159: ('j0159_t6000_free', '33b9afff6cc94020e07f8ba98e611015aa2d8b1e0decdf02ad52f42c7521f914', '58459a27822e7116353fc253da7426f8a64f6f00b369bba56c2fd55e7f13be8a'),
    196: ('j0196_t1000_free', 'f6b490bf6b69cb3d6b9cf75c289f5507cfc2cd4ec20007b770fccb4c244ddd63', 'a1eb312f356c018671317288a4319a480091c6712ab01c4cd38e497aac7a9fa3'),
    399: ('j0399_t6000_free', '1de676667933f5911a5466dcb9bc4cc241729784a3893d6f457390f5d8dcac62', '5729d122836eb799b9d0c2c7fcc8c57e423b5ed89fa9298cbad4d90dc375f947'),
    419: ('j0419_t0_free', '609f41aba17af1bf2f170e1105b27854be889e01097ce14bbfffc1fb55ef9d53', '5f28816ba35de564ff675acf00c8342e1d6ffe26a7aee3215fb73784ed436d8f'),
    945: ('j0945_t6000_free', '89c061336ad5432756e7f9ca6a70b45d09e72e4ff00ba56dfea56fe75a8d23b2', '929dc9e05ba717ca3a0a4c9b716c93e2800d55e374b751224d5e340b972da3b6'),
    957: ('j0957_t1000_free', '93ceeb4ccedabedf0bb46c05f8792e38dc3f92ea98ceec46ffd230ecf2313478', 'ac43903db58cbb237e84669de9657f3c3c4fbd15b95a8c3bc0936c0d10f76a83'),
    1097: ('j1097_t6000_free', '6cc76518c3ebea804d09891f26b6ebf04691c97d537d43d440fb7fff5b92cbb7', '1b81ab6c06816a9056e6021fb378d42e46b951f66e10155f3d3d3c3d7f7e0e66'),
    1249: ('j1249_t0_free', '9d28a34a498b0bae0ac211f7d8205ecc99409306d2655f47d8c3265eaa117688', 'b188572e78a861f65a7bad03777fd1e841084308db188c8b1a4370ffeded381f'),
}


def test_frozen_passed_pool_geometry():
    ex.configure()
    ip = ex.OUT / 'd5_D31/inventory.json'
    assert ex.study.sha(ip) == INVENTORY_SHA
    inventory = ex.read(ip)
    jobs = {job['job']: job for job in inventory['jobs']}
    groups, records = {}, []
    sources = {str(ip.relative_to(ex.ROOT)): INVENTORY_SHA,
        str(Path(__file__).relative_to(ex.ROOT)): ex.study.sha(__file__),
        str(Path(ex.__file__).relative_to(ex.ROOT)): ex.study.sha(ex.__file__)}
    for jobid, (tag, json_sha, stim_sha) in INPUTS.items():
        path = ex.OUT / f'attempts/d5/{tag}/result.json'
        cp = path.with_suffix('.stim')
        assert ex.study.sha(path) == json_sha and ex.study.sha(cp) == stim_sha
        row = ex.read(path)
        assert row['completed'] and row['passed']
        assert (row['d'], row['D'], row['job']) == (5, 31, jobid)
        assert row['origin_xy'] == jobs[jobid]['origin_xy']
        assert row['audit']['complete_channel']['quantum_channel_preserved']
        assert all(row['audit']['single_faults'][key] == 0 for key in
            ('misdecoded', 'undetected', 'opposite_observable_collisions'))
        assert row['construction']['schedule'] == [5, 2]
        orbit = sorted([site for site in inventory['sites'] if site['job'] == jobid],
                       key=lambda site: site['turn'])
        assert len(orbit) == 4 and {site['turn'] for site in orbit} == {0, 1, 2, 3}
        assert not jobs[jobid]['reflected_allocation'] and not jobs[jobid]['local_missing_xy']
        assert all(x % 2 == 0 for x in row['origin_xy'])
        assert all(not site['reflected'] for site in orbit)
        assert min(ex.distance(a, b) for a, b in combinations(orbit, 2)) >= 2
        for site in orbit:
            used = {30 + 1j ** site['turn'] * (complex(*q)-30) for q in row['required_xy']}
            assert used <= ex.study.allocation(31)
            if row['origin_xy'] != [0, 0]:
                assert used <= ex.make_surface_code(31, 31).used_set
                assert ex.support(site) <= ex.make_surface_code(31, 31).used_set
        groups[jobid] = orbit
        sources[str(path.relative_to(ex.ROOT))] = json_sha
        sources[str(cp.relative_to(ex.ROOT))] = stim_sha
        records.append(dict(job=jobid, origin_xy=row['origin_xy'],
            location_class=row['location_class'], source=str(path.relative_to(ex.ROOT)),
            source_sha256=json_sha, circuit_file_sha256=stim_sha,
            individual_physical_audit_passed=True))
    inputs = dict(completed=True, d=5, D=31, canonical_jobs=sorted(INPUTS),
        records=records, source_sha256=sources, frozen_explicit_pool=True,
        full_parallel_verification_claimed=False)
    input_path = OUT / 'inputs.json'
    if input_path.exists():
        assert ex.read(input_path) == inputs
    else:
        ex.write(input_path, inputs)

    keys = sorted(groups)
    n = len(keys)
    corner = next(jobid for jobid in keys if jobs[jobid]['origin_xy'] == [0, 0])
    gaps = {(i, j): min(ex.distance(a, b) for a in groups[keys[i]] for b in groups[keys[j]])
            for i, j in combinations(range(n), 2)}
    conflicts = [(i, j) for (i, j), gap in gaps.items() if gap < 2]
    matrix = lil_matrix((len(conflicts), n))
    for k, (i, j) in enumerate(conflicts):
        matrix[k, i] = matrix[k, j] = 1
    matrix = matrix.tocsr()
    lower = np.zeros(n)
    lower[keys.index(corner)] = 1
    result = ex.study.atlas.single_thread_milp(-np.ones(n), integrality=np.ones(n),
        bounds=Bounds(lower, 1), constraints=LinearConstraint(matrix, 0, 1),
        options=dict(time_limit=600, mip_rel_gap=0))
    assert result.x is not None, result.message
    count = int(round(sum(result.x)))
    chosen = [jobid for jobid, value in zip(keys, result.x) if value > .5]
    assert len(chosen) == count
    ex.write(OUT / 'geometry_progress.json', dict(completed_cardinality=True,
        sites=4 * count, chosen_jobs=chosen, solver_status=int(result.status),
        message=result.message, finite_frozen_pool_optimal=result.status == 0))

    allowed = [pair for pair, gap in gaps.items() if gap >= 2]
    size = n + len(allowed)
    augmented = lil_matrix((len(conflicts) + 2 + len(allowed), size))
    augmented[:len(conflicts), :n] = matrix
    augmented[len(conflicts), :n] = np.ones(n)
    augmented[len(conflicts) + 1, :n] = np.array(
        [jobs[jobid]['location_class'] == 'edge' for jobid in keys], float)
    lo = np.r_[np.zeros(len(conflicts)), count, 0, np.full(len(allowed), -np.inf)]
    hi = np.r_[np.ones(len(conflicts)), count, 0, np.ones(len(allowed))]
    objective = np.zeros(size)
    objective[:n] = np.arange(n) * 1e-4
    for k, (i, j) in enumerate(allowed):
        row = len(conflicts) + 2 + k
        augmented[row, i] = augmented[row, j] = 1
        augmented[row, n + k] = -1
        objective[n + k] = 1000 / gaps[i, j] ** 2
    balanced, attempts = None, []
    for ecount in sorted(range(count), key=lambda e: (abs(e - (count - 1 - e)), -e)):
        lo[len(conflicts) + 1] = hi[len(conflicts) + 1] = ecount
        tied = ex.study.atlas.single_thread_milp(objective, integrality=np.ones(size),
            bounds=Bounds(np.r_[lower, np.zeros(size - n)], 1),
            constraints=LinearConstraint(augmented.tocsr(), lo, hi),
            options=dict(time_limit=180, mip_rel_gap=0))
        attempts.append(dict(edge_orbits=ecount, status=int(tied.status),
            feasible=tied.x is not None, message=tied.message))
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
    proposal = dict(d=5, D=31,
        layout=dict(N=len(selected), selected=selected,
            **{key: counts[key] for key in ('corner', 'edge', 'interior')}),
        allocation_xy=inventory['allocation_xy'], canonical_jobs=chosen,
        geometry_only=True, IC_verified=False, direct_Escape_verified=False,
        all_canonical_circuits_individually_audited=True,
        full_parallel_IC_and_winner_branches_verified=False,
        full_C4_symmetry=True, finite_candidate_orbits=n,
        cardinality_solver_status=int(result.status), finite_geometry_optimal=result.status == 0,
        balanced_solver_status=None if balanced is None else int(balanced.status),
        unrestricted_maximum_claimed=False,
        rule='Frozen individually passed canonical pool; original corners; even-even nonreflected '
            'C4 orbits; full IC support Manhattan gap>=2; existing hardware and unchanged physical criteria.',
        frozen_inputs=str(input_path.relative_to(ex.ROOT)), frozen_inputs_sha256=ex.study.sha(input_path),
        source_sha256=sources)
    ex.write(OUT / 'proposals/d5_D31.json', proposal)
    ex.write(OUT / 'summary.json', dict(completed=True, d=5, D=31,
        sites=len(selected), canonical_jobs=chosen,
        origins=[jobs[jobid]['origin_xy'] for jobid in chosen], counts=dict(counts),
        minimum_support_distance=gap, optimal=result.status == 0,
        twenty_eight_sites_found=len(selected) >= 28,
        twenty_four_is_proven_maximum_within_frozen_pool=result.status == 0 and len(selected) == 24,
        balance_attempts=attempts, frozen_pool_jobs=keys,
        full_parallel_verification_claimed=False, final_layout_selected=False,
        original_artifacts_modified=False, unrestricted_capacity_claimed=False,
        frozen_inputs_sha256=ex.study.sha(input_path), source_sha256=sources))
