"""Reuse a frozen D31 first seam while varying optional third-stage guidance.

Numerical workers must be launched through a collab.sh check test. This module
does not launch experiments on import. A worker task is
(job_id, first_recipe_path, accepted_third_source_path, local_radius, rank, seconds).
Use local_radius=None for the full translated third template, otherwise a
nonnegative Euclidean radius about the new IC origin. Rank must be a unique
positive multiple of 1000; a different source/filter/budget requires a new rank.
"""
from pathlib import Path

import ic_d31_circuits_20261210 as c


def _path(value):
    path = Path(value)
    if not path.is_absolute():
        path = c.ex.ROOT / path
    path = path.resolve(strict=True)
    path.relative_to(c.ex.ROOT)
    return path


def worker(task):
    jobid, first_recipe_path, third_source_path, radius, rank, seconds = task
    assert isinstance(rank, int) and rank > 0 and rank % 1000 == 0
    assert radius is None or radius >= 0
    assert seconds > 0
    jobs = {j['job']: j for j in c.ex.read(c.ex.OUT / 'd3_D31/inventory.json')['jobs']}
    job = jobs[jobid]
    assert job['d'] == 3 and job['D'] == 31 and job['location_class'] == 'interior'
    origin = complex(*job['origin_xy'])
    first_path, third_path = _path(first_recipe_path), _path(third_source_path)
    first = c.ex.read(first_path)
    owner = c.ex.read(first_path.with_name('result.json'))
    assert (owner['d'], owner['D'], owner['job']) == (3, 31, jobid)
    assert owner['origin_xy'] == job['origin_xy']
    assert first['diagnosis']['encoded_qubits'] == 1
    assert first['diagnosis']['anticommuting_pairs'] == 0
    assert first['solver']['reference_initialization']
    old = c.ex.read(third_path)
    assert old['d'] == 3 and old['completed'] and old['passed']
    assert old['construction']['third_recipe']
    delta = origin - complex(*old['origin_xy'])
    selected = []
    original_count = len(old['construction']['third_recipe']['selected'])
    for item in old['construction']['third_recipe']['selected']:
        translated = dict(item)
        for key in ('data', 'ancillas'):
            translated[key] = [[q.real, q.imag] for q in (
                complex(*xy) + delta for xy in item[key])]
        if radius is not None and min(abs(complex(*q) - origin)
                                      for q in translated['data']) > radius:
            continue
        selected.append(translated)

    source = c.ex.OUT / f'reuse_seam_templates/j{jobid:04d}_t{rank}.json'
    payload = dict(
        d=3, D=31, job=jobid, origin_xy=job['origin_xy'],
        construction=dict(first_recipe=first['recipe'], third_recipe=dict(selected=selected)),
        template_only=True, template_initialization_used=False,
        third_template_original_checks=original_count,
        third_template_retained_checks=len(selected),
        third_local_radius=radius, radius_metric='minimum Euclidean distance of data support to IC origin',
        rank=rank, per_stage_search_seconds=seconds,
        first_source=str(first_path.relative_to(c.ex.ROOT)),
        third_source=str(third_path.relative_to(c.ex.ROOT)),
        source_sha256={
            str(path.relative_to(c.ex.ROOT)): c.ex.study.sha(path)
            for path in (first_path, third_path, Path(__file__), Path(c.__file__))},
        acceptance_constraints_unchanged=True,
        mandatory_third_constraints_preserved=True,
        local_filter_only_removes_optional_translated_template_constraints=True,
        first_stage_full_replay_required=True)
    if source.exists():
        assert c.ex.read(source) == payload, 'Choose a new rank for changed template inputs.'
    else:
        c.ex.write(source, payload)

    cached = c.ex.OUT / f'attempts/d3/j{jobid:04d}_t{rank}_free/result.json'
    if cached.exists():
        prior = c.ex.read(cached)
        assert prior.get('completed'), 'Choose a new rank; an attempt with this tag is active.'
        used = prior.get('construction', {}).get('first_search', {})
        assert used.get('template_source') == str(source.relative_to(c.ex.ROOT))
        assert used.get('template_sha256') == c.ex.study.sha(source)

    previous_sources, previous_solver = c.ranked_sources, c.make_solver
    c.ranked_sources = lambda _: [(source, payload)]

    def make_solver(*args, **kwargs):
        solve = previous_solver(*args, **kwargs)

        def checked_replay(candidate, **constraints):
            first_stage = constraints.get('final_fixed_candidate') is None
            result, initialization, info = solve(candidate, **constraints)
            if first_stage:
                # The existing replay path rechecks the complete full-D31
                # algebra, degree constraints and reference input syndrome.
                # A fresh SAT first seam would violate this controlled reuse.
                assert result is not None
                assert info.get('method') == 'Full frozen seam replay and independent full-D constraints'
                actual = c.ex.study.atlas.recipe(result, initialization)
                assert actual['selected'] == first['recipe']['selected']
                prep = lambda r: {tuple(item['xy']): item['basis'] for item in r['initialization']}
                assert prep(actual) == prep(first['recipe'])
            return result, initialization, info

        return checked_replay

    c.make_solver = make_solver
    try:
        return c.worker((3, jobid, rank, True, seconds))
    finally:
        c.ranked_sources, c.make_solver = previous_sources, previous_solver
