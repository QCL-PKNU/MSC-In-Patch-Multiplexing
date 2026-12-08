"""Repeat the 100-shot capacity experiment after correcting Escape records.

This does not introduce arbitrary-position Escape or change a physical circuit.
Capacity is an exact maximum over the 12 supported sites, not over all lattice
placements. Crosstalk is absent; disjoint IC qubit supports suffice. Escape
footprints may overlap because only one selected Escape is executed per shot.
"""
import hashlib
import itertools
import json
import math
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pymatching
import pytest
import stim
from test_current_escape_audit import strip_coords

from cultiv.direct_graft_escape import DirectGraftEscapeSampler, make_direct_graft_escape
from cultiv._construction._positioned_escape import _chunk_qubits


ROOT = Path(__file__).resolve().parents[1]
SITES = tuple(itertools.product(('corner', 'edge', 'interior'), range(4)))
SIZES = (15, 19, 23)
SHOTS = 100
NOISE = 0.0001
GAP = 20
SEED_BASE = 2026112500


def digest(circuit):
    return hashlib.sha256(str(circuit).encode()).hexdigest()


def write(name, value):
    out = Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out / (name + '.json')).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def source_hashes():
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT / 'code/src').rglob('*'))
            if p.is_file() and p.suffix in ('.py', '.json')}


@lru_cache(None)
def layout(D):
    examples = tuple(make_direct_graft_escape(kind=k, quarter_turns=r, dsurface=D)
                     for k, r in SITES)
    supports = tuple(_chunk_qubits(e.ic_chunks) for e in examples)
    baseline = ROOT / 'code/docs/escape_postselection_fix_20261125/baseline'
    for (kind, turn), e in zip(SITES, examples):
        old = stim.Circuit((baseline / f'{kind}_D{D}.stim').read_text())
        assert strip_coords(e.circuit) == strip_coords(old)
        assert e.target == examples[0].target
        assert not e.metadata['seed_moved']
    conflicts = [(a, b) for a, b in itertools.combinations(range(len(SITES)), 2)
                 if supports[a] & supports[b]]
    # Enumerate every subset. Resolve ties before seeing random outcomes:
    # maximize total sites, then the smallest type count, then corner count;
    # the first lexicographic subset wins any remaining tie.
    valid = []
    for mask in range(1 << len(SITES)):
        if not any((mask >> a) & (mask >> b) & 1 for a, b in conflicts):
            valid.append(tuple(i for i in range(len(SITES)) if mask >> i & 1))
    def key(ids):
        counts = Counter(SITES[i][0] for i in ids)
        return len(ids), min(counts[k] for k in ('corner', 'edge', 'interior')), counts['corner']
    best = max(valid, key=key)
    maximum = max(map(len, valid))
    assert len(best) == maximum
    row = dict(D=D, dcolor=3, candidate_count=len(SITES), subsets_examined=1 << len(SITES),
               maximum_supported_parallel_ICs=maximum,
               number_of_maximum_subsets=sum(len(v) == maximum for v in valid),
               chosen_indices=list(best), chosen_sites=[list(SITES[i]) for i in best],
               counts_by_kind=dict(Counter(SITES[i][0] for i in best)),
               conflict_pairs=[dict(sites=[list(SITES[a]), list(SITES[b])],
                   overlapping_positions=[[q.real, q.imag] for q in sorted(
                       supports[a] & supports[b], key=lambda q: (q.real, q.imag))])
                   for a, b in conflicts],
               candidates=[dict(kind=k, turn=r, origin=[e.frame.origin.real, e.frame.origin.imag],
                   support_size=len(s), support=[[q.real, q.imag] for q in sorted(
                       s, key=lambda q: (q.real, q.imag))], circuit_sha256=digest(e.circuit))
                   for (k, r), e, s in zip(SITES, examples, supports)],
               scope='exact maximum among 12 audited sites, not geometric packing capacity',
               physical_gates_and_observables_unchanged=True)
    return row


@pytest.mark.parametrize('D', SIZES)
def test_supported_capacity(D):
    write(f'capacity_D{D}', layout(D))


def projected_dem(circuit, selected):
    remap = {d: i for i, d in enumerate(selected)}
    result = {}
    for inst in circuit.detector_error_model(allow_gauge_detectors=False).flattened():
        if inst.type != 'error':
            continue
        key = []
        for t in inst.targets_copy():
            if t.is_relative_detector_id() and t.val in remap:
                key.append(('D', remap[t.val]))
            elif t.is_logical_observable_id():
                key.append(('L', t.val))
        if key:
            key = tuple(sorted(key))
            p = inst.args_copy()[0]
            old = result.get(key, 0.0)
            result[key] = old + p - 2 * old * p
    return result


def check_parallel_prefix(sampler):
    coords = {i: complex(*p[:2]) for i, p in
              sampler.branches.prefix.get_final_qubit_coordinates().items()}
    owner = {}
    for site, e in enumerate(sampler.examples):
        for q in _chunk_qubits(e.ic_chunks):
            assert q not in owner
            owner[q] = site
    busy = set()
    pairs = 0
    for inst in sampler.branches.prefix.flattened():
        if inst.name == 'TICK':
            busy.clear()
        if inst.name == 'CX':
            ts = inst.targets_copy()
            for a, b in zip(ts[::2], ts[1::2]):
                assert a.is_qubit_target and b.is_qubit_target
                assert a.value not in busy and b.value not in busy
                busy.update((a.value, b.value))
                assert owner[coords[a.value]] == owner[coords[b.value]]
                assert abs(coords[a.value] - coords[b.value]) == 1
                pairs += 1
    return dict(disjoint_IC_supports=True, no_cross_IC_CX=True,
                no_CX_resource_collision=True, local_CX=True, CX_pairs=pairs,
                parallel_prefix_ticks=sampler.branches.prefix.num_ticks)


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    den = 1 + z*z / n
    mid = (p + z*z / (2*n)) / den
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return [max(0., mid-half), min(1., mid+half)]


@pytest.mark.parametrize('D', SIZES)
def test_100_shot_experiment(D):
    frozen = source_hashes()
    row = layout(D)
    sites = tuple(tuple(s) for s in row['chosen_sites'])
    seed = SEED_BASE + D
    # Separate validation samples, excluded from the 100 noisy trials.
    ideal = DirectGraftEscapeSampler(sites=sites, dsurface=D, noise_strength=0,
                                    seed=seed, batch_size=32)
    checks = check_parallel_prefix(ideal)
    noiseless = ideal.sample_batch(32)
    assert noiseless.passed.all() and noiseless.kept.all() and not noiseless.errors.any()
    # Every branch, including any not randomly selected, has a deterministic
    # complete diagnostic circuit and the same physical support as its IC.
    for site in range(len(sites)):
        det, obs = ideal.branches.branch(site).compile_detector_sampler(seed=seed+site).sample(
            8, separate_observables=True)
        assert not det.any() and not obs.any()
    sampler = DirectGraftEscapeSampler(sites=sites, dsurface=D, noise_strength=NOISE,
                                      seed=seed, batch_size=SHOTS)
    assert check_parallel_prefix(sampler) == checks
    batch = sampler.sample_batch(SHOTS)
    previous = next(r for r in json.loads(
        (ROOT / 'code/docs/current_capacity_100shots_20261125.json').read_text()
    )['results'] if r['D'] == D)
    assert digest(sampler.branches.prefix) == previous['noisy_parallel_prefix_sha256']
    for i, old in enumerate(previous['shot_records']):
        assert np.flatnonzero(batch.passed[:, i]).tolist() == old['passing_sites']
        assert int(batch.winners[i]) == old['winner']
    for shot, winner in enumerate(batch.winners):
        if winner < 0:
            assert not batch.passed[:, shot].any()
        else:
            assert batch.passed[winner, shot]
    assert np.array_equal(batch.winners >= 0, batch.passed.any(axis=0))
    assert np.isfinite(batch.gaps[batch.kept]).all()
    gap_kept = batch.kept & (batch.gaps >= GAP)
    site_rows = []
    for site, (kind, turn) in enumerate(sites):
        chosen = batch.winners == site
        kept = chosen & batch.kept
        decoder = sampler.decoders[site]
        assert isinstance(decoder.compiled.gap_decoder, pymatching.Matching)
        assert decoder.num_doublets > 0
        site_rows.append(dict(kind=kind, turn=turn,
            origin=[sampler.examples[site].frame.origin.real, sampler.examples[site].frame.origin.imag],
            ic_passed=int(batch.passed[site].sum()), selected=int(chosen.sum()),
            kept=int(kept.sum()), decoded_errors=int(batch.errors[kept].sum()),
            gap20_kept=int((chosen & gap_kept).sum()),
            gap20_decoded_errors=int(batch.errors[chosen & gap_kept].sum()),
            doublets=decoder.num_doublets))
    result = dict(D=D, dcolor=3, sites=len(sites), counts_by_kind=row['counts_by_kind'],
        seed=seed, shots=SHOTS, physical_error_probability=NOISE,
        noise_model='uniform_depolarizing', simulation='Clifford/Y proxy',
        gap_threshold=GAP, winner_rule='uniform over the actual passing ICs in each shot',
        IC_passes_and_winners_identical_to_previous_100_shots=True,
        previous_acceptance=previous['escape_postselection_accepted'],
        retry_after_escape_failure=False, loser_reset='ideal and zero duration',
        crosstalk=False, allocation_qubits=sampler.num_qubits,
        ic_active_qubits=sum(len(_chunk_qubits(e.ic_chunks)) for e in sampler.examples),
        at_least_one_IC_passed=int((batch.winners >= 0).sum()),
        IC_attempts=SHOTS*len(sites), IC_passes=int(batch.passed.sum()),
        escape_postselection_accepted=int(batch.kept.sum()),
        accepted_decoded_errors=int(batch.errors[batch.kept].sum()),
        gap20_accepted=int(gap_kept.sum()),
        gap20_decoded_errors=int(batch.errors[gap_kept].sum()),
        acceptance_probability=float(batch.kept.mean()),
        acceptance_wilson95=wilson(int(batch.kept.sum()), SHOTS),
        gap20_probability=float(gap_kept.mean()),
        gap20_wilson95=wilson(int(gap_kept.sum()), SHOTS),
        by_site=site_rows, checks=checks, separate_ideal_validation_shots=32,
        fixed_branch_ideal_validation_shots=8,
        source_hashes_before=frozen,
        single_circuit_hashes=[digest(c) for c in sampler.branches.single_circuits],
        noisy_parallel_prefix_sha256=digest(sampler.branches.prefix),
        shot_records=[dict(shot=i, passing_sites=np.flatnonzero(batch.passed[:, i]).tolist(),
            winner=int(batch.winners[i]), accepted=bool(batch.kept[i]),
            decoded_error=bool(batch.errors[i]) if batch.kept[i] else None,
            gap=float(batch.gaps[i]) if np.isfinite(batch.gaps[i]) else None,
            gap20_accepted=bool(gap_kept[i])) for i in range(SHOTS)])
    # Save statistical outcomes before the more expensive independent branch
    # equivalence audit; failed audits must never erase the observations.
    write(f'experiment_D{D}', result)
    for site in range(len(sites)):
        c = sampler.branches.single_circuits[site]
        branch = sampler.branches.branch(site)
        selected = list(sampler.ic_detectors[site]) + list(range(
            sampler.num_ic_detectors, branch.num_detectors))
        actual = projected_dem(branch, selected)
        expected = projected_dem(c, range(c.num_detectors))
        assert actual.keys() == expected.keys()
        delta = max((abs(actual[k] - expected[k]) for k in actual), default=0.)
        assert delta < 1e-12
        site_rows[site]['projected_branch_DEM_matches_standalone'] = True
        site_rows[site]['max_DEM_probability_difference'] = delta
        write(f'experiment_D{D}', result)
    assert source_hashes() == frozen
    result['scientific_sources_unchanged'] = True
    result['all_branch_continuity_audits_passed'] = True
    write(f'experiment_D{D}', result)
