"""Diagnose one rejected d5 orbit and list compatible replacement candidates.

This check does not construct or accept Escape circuits, select a replacement,
or modify a frozen layout. It retains the other six proposed C4 orbits.
"""
from itertools import combinations
from pathlib import Path

import gen
import ic_d31_extension_20261210 as ex
from cultiv._construction._escape_stage import (
    make_hybrid_color_surface_code, make_post_escape_matchable_code)
from cultiv._construction._positioned_escape import SiteFrame


REJECTED_JOB = 1169


def _local_patch(code, origin):
    return gen.Patch([tile.with_transformed_coords(SiteFrame(origin=origin))
        for tile in code.tiles
        if not tile.flags & {'cycle=shingle', 'cycle=shingle-boundary'}])


def _tile_record(tile):
    return dict(basis=tile.basis,
        measure_xy=[tile.measure_qubit.real, tile.measure_qubit.imag],
        data_xy=ex.study.atlas.cmp.xy(tile.data_set), flags=sorted(tile.flags))


def _fixed_logical_compatibility(local, target_data, right_x, right_z):
    # These are the fixed representatives and candidate-data formula used by
    # make_anchored_graft_candidate. Nothing is shortened or rerouted here.
    assert not local.measure_set & local.data_set
    data = (target_data - local.measure_set) | local.data_set
    overlaps = {
        'X': ex.study.atlas.cmp.xy(right_x & local.measure_set),
        'Z': ex.study.atlas.cmp.xy(right_z & local.measure_set),
    }
    conflicts = []
    for tile in local.tiles:
        opposite = right_z if tile.basis == 'X' else right_x
        if len(tile.data_set & opposite) % 2:
            conflicts.append(dict(tile=_tile_record(tile),
                fixed_logical_basis='Z' if tile.basis == 'X' else 'X',
                overlap_xy=ex.study.atlas.cmp.xy(tile.data_set & opposite)))
    missing = ex.study.atlas.cmp.xy((right_x | right_z) - data)
    return dict(
        passed=not overlaps['X'] and not overlaps['Z'] and not conflicts,
        fixed_logical_measurement_overlaps=overlaps,
        fixed_logical_data_missing_xy=missing,
        local_fixed_logical_anticommutations=conflicts)


def test_d5_rejected_orbit_and_replacement_candidates():
    ex.configure()
    layout_path = ex.OUT / 'proposals/d5_D31.json'
    inventory_path = ex.OUT / 'd5_D31/inventory.json'
    geometry_path = ex.OUT / 'd5_D31/geometry.json'
    layout, inventory, geometry = map(ex.read,
        (layout_path, inventory_path, geometry_path))
    assert layout['d'] == 5 and layout['D'] == 31
    assert REJECTED_JOB in layout['canonical_jobs']
    retained_jobs = [j for j in layout['canonical_jobs'] if j != REJECTED_JOB]
    assert len(retained_jobs) == 6
    retained = [site for site in layout['layout']['selected']
                if site['job'] != REJECTED_JOB]
    assert len(retained) == 24
    assert min(ex.distance(a, b) for a, b in combinations(retained, 2)) >= 2
    jobs = {job['job']: job for job in inventory['jobs']}
    rejected = jobs[REJECTED_JOB]
    assert rejected['origin_xy'] == [38, 6]
    target = ex.make_surface_code(31, 31)
    target_data = set(target.data_set)
    right_x = {q for q in target_data if (q.real - q.imag) / 2 == 30}
    right_z = {q for q in target_data if (q.real + q.imag) / 2 == 30}
    reference = make_hybrid_color_surface_code(dcolor=5, dsurface=31, obs_location='right')
    post_reference = make_post_escape_matchable_code(dcolor=5, dsurface=31)
    origin = complex(*rejected['origin_xy'])
    local = _local_patch(reference, origin)
    post_local = _local_patch(post_reference, origin)
    conflict = _fixed_logical_compatibility(local, target_data, right_x, right_z)
    q = 45 + 15j
    assert q == origin + 7 + 9j
    assert q in right_z and q in local.measure_set and q not in local.data_set
    assert q in post_local.measure_set and q not in post_local.data_set
    flags = [tile for tile in local.tiles if tile.measure_qubit == q]
    post_flags = [tile for tile in post_local.tiles if tile.measure_qubit == q]
    assert len(flags) == len(post_flags) == 1
    for tile in [*flags, *post_flags]:
        assert tile.basis == 'X' and not tile.data_set and 'cycle=superdense' in tile.flags
    assert not conflict['passed']
    assert [45, 15] in conflict['fixed_logical_data_missing_xy']
    failed_path = ex.OUT / 'attempts/d5/j1169_t0_free/result.json'
    failed = ex.read(failed_path)
    assert failed['completed'] and not failed['passed']
    assert failed['job'] == REJECTED_JOB and failed['error'] == 'KeyError((45+15j))'

    source_paths = [layout_path, inventory_path, geometry_path, failed_path, Path(__file__),
        ex.ROOT / 'code/src/cultiv/_construction/_anchored_graft.py',
        ex.ROOT / 'code/src/cultiv/_construction/_escape_stage.py',
        ex.ROOT / 'code/src/cultiv/_construction/_direct_graft.py']
    sources = {str(path.relative_to(ex.ROOT)): ex.study.sha(path) for path in source_paths}
    diagnostic = dict(
        completed=True, d=5, D=31, job=REJECTED_JOB, origin_xy=rejected['origin_xy'],
        offending_qubit_xy=[45, 15], relative_qubit_xy=[7, 9],
        fixed_right_Z_contains_qubit=True, qubit_is_standard_surface_data=True,
        grown_local_tile=_tile_record(flags[0]),
        final_local_tile=_tile_record(post_flags[0]),
        fixed_logical_compatibility=conflict,
        original_failure_source=str(failed_path.relative_to(ex.ROOT)),
        original_failure_error=failed['error'],
        local_template_geometry_checked=True, actual_round_gate_audit_executed=False,
        physical_role_note='The retained empty X superdense partner is a measurement ancilla. '
            'The existing round builder resets/measures X ancillas and includes their Bell pairs; '
            'this diagnostic checks the unchanged tile role, not a new physical round simulation.',
        conclusion='Current fixed-logical support overlaps a required local measurement ancilla. '
            'This is a constructor compatibility rejection, not a location impossibility proof.',
        source_sha256=sources)
    ex.write(ex.OUT / 'd5_job1169_logical_role_diagnostic.json', diagnostic)

    groups = {}
    for site in inventory['sites']:
        groups.setdefault(site['job'], []).append(site)
    candidates, rejected_candidates = [], []
    for jobid in geometry['eligible_jobs']:
        if jobid in retained_jobs or jobid == REJECTED_JOB:
            continue
        job = jobs[jobid]
        orbit = sorted(groups[jobid], key=lambda site: site['turn'])
        assert len(orbit) == 4 and {s['turn'] for s in orbit} == {0, 1, 2, 3}
        assert not job['reflected_allocation'] and not job['local_missing_xy']
        assert all(x % 2 == 0 for x in job['origin_xy'])
        assert all(not s['reflected'] and ex.support(s) <= target.used_set for s in orbit)
        own_gap = min(ex.distance(a, b) for a, b in combinations(orbit, 2))
        gap = min(ex.distance(a, b) for a in orbit for b in retained)
        if own_gap < 2 or gap < 2:
            continue
        candidate_local = _local_patch(reference, complex(*job['origin_xy']))
        compatibility = _fixed_logical_compatibility(candidate_local, target_data, right_x, right_z)
        record = dict(
            job=jobid, origin_xy=job['origin_xy'], location_class=job['location_class'],
            minimum_support_distance_to_retained=gap,
            minimum_support_distance_within_orbit=own_gap,
            origin_Manhattan_shift_from_rejected=sum(abs(a-b)
                for a, b in zip(job['origin_xy'], rejected['origin_xy'])),
            fixed_logical_compatibility=compatibility,
            site_indices=[site['index'] for site in orbit],
            IC_verified=False, direct_Escape_verified=False)
        (candidates if compatibility['passed'] else rejected_candidates).append(record)
    candidates.sort(key=lambda r: (-r['minimum_support_distance_to_retained'],
        r['origin_Manhattan_shift_from_rejected'], r['job']))
    ex.write(ex.OUT / 'd5_replacement_geometry.json', dict(
        completed=True, d=5, D=31, replaced_job=REJECTED_JOB,
        retained_canonical_jobs=retained_jobs, retained_sites=24,
        eligible_candidate_count=len(candidates), candidates=candidates,
        shortlist=candidates[:12], rejected_by_current_fixed_logicals=rejected_candidates,
        candidate_order='Larger support gap to retained sites, then smaller origin shift, then job ID; '
            'ranking only, not a selected replacement.',
        original_physical_constraints_unchanged=True,
        complete_local_reference_kept=True,
        fixed_right_XZ_supports_unchanged=True,
        full_IC_support_Manhattan_gap_at_least=2,
        full_C4_orbits=True, layout_selected=False, layouts_modified=False,
        circuit_validation_performed=False, candidate_sites_proved_possible=False,
        source_sha256=sources))
