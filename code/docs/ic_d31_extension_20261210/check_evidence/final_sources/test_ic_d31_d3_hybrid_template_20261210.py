"""Optional same-D far-bulk plus translated local-IC seam guidance.

The synthetic template is never passed circuit evidence. Existing admission
filters, mandatory third-stage constraints and all physical audits remain in
the unchanged common builder. The saved full-D31 first seam is replayed exactly.
"""
import multiprocessing
from pathlib import Path

import pytest

import ic_d31_reuse_seams_20261210 as reuse


c = reuse.c


def _key(item):
    return (item['basis'], tuple(sorted(tuple(q) for q in item['data'])),
            tuple(tuple(q) for q in item['ancillas']))


def worker(task):
    """task=(job, first_recipe_path, accepted_source_path, rank, seconds)."""
    jobid, first_path, source_path, rank, seconds = task
    assert isinstance(rank, int) and rank > 0 and rank % 1000 == 0 and seconds > 0
    first_path, source_path = reuse._path(first_path), reuse._path(source_path)
    job = next(job for job in c.ex.read(c.ex.OUT / 'd3_D31/inventory.json')['jobs']
               if job['job'] == jobid)
    assert job['d'] == 3 and job['D'] == 31 and job['location_class'] == 'interior'
    origin = complex(*job['origin_xy'])
    first = c.ex.read(first_path)
    owner = c.ex.read(first_path.with_name('result.json'))
    assert (owner['d'], owner['D'], owner['job']) == (3, 31, jobid)
    assert owner['origin_xy'] == job['origin_xy']
    assert first['diagnosis']['encoded_qubits'] == 1
    assert first['diagnosis']['anticommuting_pairs'] == 0
    assert first['solver']['reference_initialization']
    old = c.ex.read(source_path)
    assert old['completed'] and old['passed'] and (old['d'], old['D']) == (3, 31)
    old_origin = complex(*old['origin_xy'])
    delta = origin - old_origin
    old_selected = old['construction']['third_recipe']['selected']
    remote, local = [], []
    for item in old_selected:
        data = [complex(*q) for q in item['data']]
        assert data
        if all(abs(q-old_origin) > 14 and abs(q-origin) > 14 for q in data):
            remote.append(dict(item))
        translated = dict(item)
        for key in ('data', 'ancillas'):
            translated[key] = [[q.real, q.imag] for q in
                               (complex(*xy)+delta for xy in item[key])]
        if min(abs(complex(*q)-origin) for q in translated['data']) <= 6:
            local.append(translated)
    selected, seen = [], set()
    for item in [*remote, *local]:
        key = _key(item)
        if key not in seen:
            selected.append(item)
            seen.add(key)
    assert selected
    paths = [first_path, source_path, Path(__file__), Path(reuse.__file__), Path(c.__file__)]
    hashes = {str(path.relative_to(c.ex.ROOT)): c.ex.study.sha(path) for path in paths}
    payload = dict(
        d=3, D=31, job=jobid, origin_xy=job['origin_xy'],
        construction=dict(first_recipe=first['recipe'], third_recipe=dict(selected=selected)),
        template_only=True, template_initialization_used=False,
        source_circuit_is_accepted=True,
        synthetic_template_is_not_circuit_evidence=True,
        first_source=str(first_path.relative_to(c.ex.ROOT)),
        accepted_third_source=str(source_path.relative_to(c.ex.ROOT)),
        source_origin_xy=old['origin_xy'], translation_xy=[delta.real, delta.imag],
        remote_radius_strictly_greater_than=14, local_radius_at_most=6,
        radius_metric='Euclidean data-qubit distance',
        remote_rule='Keep original coordinates only when every data qubit is farther than14 '
            'from both source and target IC origins.',
        local_rule='Translate data and ancillas, then keep checks with at least one data qubit '
            'within6 of the target IC origin.',
        middle_band_discarded=True,
        untransformed_remote_checks=remote, translated_local_checks=local,
        untransformed_remote_count=len(remote), translated_local_count=len(local),
        combined_deduplicated_count=len(selected),
        duplicates_removed=len(remote)+len(local)-len(selected),
        rank=rank, per_stage_search_seconds=seconds, source_sha256=hashes,
        first_stage_full_replay_required=True,
        mandatory_third_constraints_preserved=True,
        optional_checks_admitted_only_by_existing_pool_fixed_compatibility=True,
        all_physical_and_channel_acceptance_gates_unchanged=True)
    template_path = c.ex.OUT / f'hybrid_templates/j{jobid:04d}_t{rank}.json'
    if template_path.exists():
        assert c.ex.read(template_path) == payload, 'Use a new rank for changed hybrid guidance.'
    else:
        c.ex.write(template_path, payload)
    cached = c.ex.OUT / f'attempts/d3/j{jobid:04d}_t{rank}_free/result.json'
    if cached.exists():
        prior = c.ex.read(cached)
        assert prior.get('completed'), 'An attempt with this tag is still active.'
        info = prior.get('construction', {}).get('first_search', {})
        assert info.get('template_source') == str(template_path.relative_to(c.ex.ROOT))
        assert info.get('template_sha256') == c.ex.study.sha(template_path)

    previous_sources, previous_solver = c.ranked_sources, c.make_solver
    c.ranked_sources = lambda _: [(template_path, payload)]

    def make_solver(*args, **kwargs):
        solve = previous_solver(*args, **kwargs)

        def checked_replay(candidate, **constraints):
            first_stage = constraints.get('final_fixed_candidate') is None
            result, initialization, info = solve(candidate, **constraints)
            if first_stage:
                assert result is not None
                assert info.get('method') == 'Full frozen seam replay and independent full-D constraints'
                actual = c.ex.study.atlas.recipe(result, initialization)
                assert actual['selected'] == first['recipe']['selected']
                prep = lambda recipe: {tuple(item['xy']): item['basis']
                                       for item in recipe['initialization']}
                assert prep(actual) == prep(first['recipe'])
            return result, initialization, info

        return checked_replay

    c.make_solver = make_solver
    try:
        return c.worker((3, jobid, rank, True, seconds))
    finally:
        c.ranked_sources, c.make_solver = previous_sources, previous_solver


def task_for(jobid):
    return (jobid, c.ex.OUT / f'attempts/d3/j{jobid:04d}_t0_free/first_recipe.json',
        c.ex.OUT / 'attempts/d3/j0922_t3000_free/result.json', 11000, 900)


def run_batch(jobids=(1210, 1353)):
    """Optional batch entry point; coordinating checks decide when to call it."""
    tasks = [task_for(jobid) for jobid in jobids]
    assert tasks
    rows = []
    with multiprocessing.get_context('spawn').Pool(min(2, len(tasks))) as pool:
        for row in pool.imap_unordered(worker, tasks):
            rows.append(row)
            c.ex.write(c.ex.OUT / 'd3_hybrid_template_progress.json', dict(
                completed=len(rows), total=len(tasks),
                rows=[dict(job=r['job'], passed=r['passed'], status=r['status']) for r in rows]))
    c.ex.write(c.ex.OUT / 'd3_hybrid_template_summary.json', dict(completed=True, rows=rows))
    assert all(row['completed'] for row in rows)
    return rows


@pytest.mark.parametrize('jobid', [1210, 1353])
def test_optional_hybrid_third(jobid):
    row = worker(task_for(jobid))
    c.ex.write(c.ex.OUT / f'd3_hybrid_j{jobid:04d}.json', dict(completed=True, row=row))
    assert row['completed']
