"""Optional restricted-preparation search for two unresolved D31 third seams.

No active builder or SAT module is edited. Each test freezes the existing
first seam, restricts a translated local subset of already-allowed X/Z product
preparations, and retains all original circuit and physical acceptance gates.
"""
from pathlib import Path
import time

import pytest

import ic_d31_reuse_seams_20261210 as reuse
import ic_d31_fixed_initialization_sat_20261210 as guided
import ic_site_atlas_cryptosat_20261126 as native


c = reuse.c


def _native_guided(candidate, *, seconds, progress, fixed_initialization, **kwargs):
    deadline = time.monotonic() + seconds

    class Budgeted(native.NativeXorSolver):
        def solve_limited(self, *, assumptions, expect_interrupt):
            while not self.stopped and time.monotonic() < deadline:
                found, values = self.solver.solve(assumptions=assumptions,
                    time_limit=min(30, deadline-time.monotonic()))
                c.ex.write(progress, dict(status='restricted_preparation_search',
                    fixed_preparations=len(fixed_initialization), last_sat_result=found,
                    seconds_left=max(0, deadline-time.monotonic())))
                if found is None:
                    continue
                if found:
                    # Includes every original clause, the new unit clauses,
                    # and all rank-dependency cuts accumulated by the solver.
                    assert all(any((values[abs(v)] if v > 0 else not values[abs(v)])
                                   for v in clause) for clause in self.clauses)
                    self.model = [i if value else -i for i, value in enumerate(values) if i]
                return found
            return None

    previous_solver, card = guided.Solver, guided.CardEnc

    class Cardinality:
        @staticmethod
        def atmost(*args, **kwargs):
            kwargs['encoding'] = guided.EncType.cardnetwrk
            return card.atmost(*args, **kwargs)

        @staticmethod
        def atleast(*args, **kwargs):
            kwargs['encoding'] = guided.EncType.cardnetwrk
            return card.atleast(*args, **kwargs)

    guided.Solver, guided.CardEnc = Budgeted, Cardinality
    try:
        result, initialization, info = guided.solve_sat(candidate, time_limit=seconds,
            fixed_initialization=fixed_initialization, **kwargs)
        info.update(engine='CryptoMiniSat native XOR with optional fixed-preparation unit clauses',
            returned_witness_original_and_guidance_CNF_clauses_rechecked=result is not None,
            physical_acceptance_gates_unchanged=True)
        return result, initialization, info
    finally:
        guided.Solver, guided.CardEnc = previous_solver, card


def worker(task):
    """task=(job, first_path, third_source, prep_radius, seam_radius, rank, seconds)."""
    jobid, first_path, source_path, prep_radius, seam_radius, rank, seconds = task
    assert prep_radius >= 0 and (seam_radius is None or seam_radius >= 0)
    assert isinstance(rank, int) and rank > 0 and rank % 1000 == 0
    first_path, source_path = reuse._path(first_path), reuse._path(source_path)
    old = c.ex.read(source_path)
    assert old['d'] == 3 and old['completed'] and old['passed']
    old_recipe = old['construction']['third_recipe']
    assert old_recipe['initialization']
    job = next(job for job in c.ex.read(c.ex.OUT / 'd3_D31/inventory.json')['jobs']
               if job['job'] == jobid)
    origin = complex(*job['origin_xy'])
    delta = origin - complex(*old['origin_xy'])
    paths = [first_path, source_path, Path(__file__), Path(guided.__file__),
        Path(reuse.__file__), Path(c.__file__), Path(native.__file__),
        c.ex.ROOT / 'tests/ic_d5_d23_free_initialization_sat_20261209.py']
    hashes = {str(path.relative_to(c.ex.ROOT)): c.ex.study.sha(path) for path in paths}
    spec = dict(
        job=jobid, d=3, D=31, origin_xy=job['origin_xy'], rank=rank,
        first_recipe_source=str(first_path.relative_to(c.ex.ROOT)),
        third_recipe_source=str(source_path.relative_to(c.ex.ROOT)),
        preparation_radius=prep_radius, optional_seam_radius=seam_radius,
        radius_metric='Euclidean distance to the target IC origin',
        per_stage_search_seconds=seconds, source_sha256=hashes,
        original_first_seam_frozen=True, initial_IC_data_never_in_preparation_subset=True,
        restriction_is_search_heuristic_only=True,
        reference_initialization_restoration_allowed_if_independently_compatible=True,
        all_existing_acceptance_criteria_unchanged=True)
    spec_path = c.ex.OUT / f'preparation_guidance_specs/j{jobid:04d}_t{rank}.json'
    if spec_path.exists():
        assert c.ex.read(spec_path) == spec, 'Use a new rank for changed preparation guidance.'
    else:
        c.ex.write(spec_path, spec)

    previous_native = c.native_solve

    def solve(candidate, *, seconds, free, progress, **kwargs):
        if kwargs.get('final_fixed_candidate') is None:
            return previous_native(candidate, seconds=seconds, free=free,
                                   progress=progress, **kwargs)
        assert free
        assert candidate.frame.origin == origin
        new_data = set(candidate.data) - candidate.initial.data_set
        fixed = {}
        for item in old_recipe['initialization']:
            q = complex(*item['xy']) + delta
            if q in new_data and abs(q-origin) <= prep_radius:
                assert item['basis'] in ('X', 'Z')
                assert q not in fixed or fixed[q] == item['basis']
                fixed[q] = item['basis']
        assert fixed, 'The requested translated local preparation subset is empty.'
        assert not set(fixed) & candidate.initial.data_set
        records = [dict(xy=[q.real, q.imag], basis=fixed[q])
                   for q in sorted(fixed, key=lambda q: (q.real, q.imag))]
        evidence = dict(spec, preparation_guidance=records,
            fixed_initialization_count=len(fixed), candidate_new_data_count=len(new_data),
            mandatory_third_constraints_preserved=True,
            subset_restriction_mechanism='Hard unit clauses on existing preparation variables',
            restricted_UNSAT_is_not_unrestricted_graft_UNSAT=True,
            source_initialization_translation_xy=[delta.real, delta.imag],
            guidance_spec=str(spec_path.relative_to(c.ex.ROOT)),
            guidance_spec_sha256=c.ex.study.sha(spec_path))
        evidence_path = progress.with_name('preparation_guidance.json')
        c.ex.write(evidence_path, evidence)
        result, initialization, info = _native_guided(candidate, seconds=seconds,
            progress=progress, fixed_initialization=fixed, **kwargs)
        if result is not None:
            assert all(initialization[q] == basis for q, basis in fixed.items())
        info.update(preparation_guidance_evidence=str(evidence_path.relative_to(c.ex.ROOT)),
            preparation_guidance_evidence_sha256=c.ex.study.sha(evidence_path),
            guidance_spec_sha256=c.ex.study.sha(spec_path),
            guidance_source_sha256=hashes,
            fixed_subset_independently_checked_before_optional_reference_restoration=result is not None,
            physical_initialization_after_reference_restoration_is_recorded_in_recipe=True)
        return result, initialization, info

    c.native_solve = solve
    try:
        return reuse.worker((jobid, first_path, source_path, seam_radius, rank, seconds))
    finally:
        c.native_solve = previous_native


@pytest.mark.parametrize('jobid', [1210, 1353])
def test_optional_preparation_guided_third(jobid):
    source = (c.ex.OUT / 'attempts/d3/j1475_t3000_free/result.json' if jobid == 1210 else
              c.ex.OUT / 'attempts/d3/j0590_t2000_free/result.json')
    first = c.ex.OUT / f'attempts/d3/j{jobid:04d}_t0_free/first_recipe.json'
    row = worker((jobid, first, source, 6, 8, 7000, 900))
    c.ex.write(c.ex.OUT / f'd3_preparation_guided_j{jobid:04d}.json',
               dict(completed=True, restricted_search_only=True, row=row))
    assert row['completed']
