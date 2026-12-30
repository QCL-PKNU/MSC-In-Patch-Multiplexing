"""Portable sampling of the frozen full-layout end-to-end experiment.

The IC state is copied into the winning physical suffix. Mandatory rejection,
the paper coordinate cost mask, flag decoding, and the final 20 dB threshold
remain separate, as in the validated research implementation.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import stim
from ._models import decode_original
from ._certificates import certificate, focus_certificate, classify
from . import statistics


def select_passing_site(passed: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Uniform choice among passing sites per shot; -1 means every site failed."""
    passed = np.asarray(passed, dtype=np.bool_)
    if passed.ndim != 2 or passed.shape[0] == 0:
        raise ValueError('passed must have shape (positive site count, shot count)')
    counts = passed.sum(axis=0)
    ranks = rng.integers(np.maximum(counts, 1))
    winners = np.argmax(passed.cumsum(axis=0) > ranks, axis=0)
    winners[counts == 0] = -1
    return winners


def block_seed(root, case, part):
    d, D, p = case['d'], case['D'], round(case['p'] * 10000)
    if case['method'] == 'Gidney':
        if d == 3:
            return int(np.random.SeedSequence(int(root, 16), spawn_key=(3, p, D, 0, part))
                       .generate_state(1, dtype=np.uint64)[0])
        return np.random.SeedSequence(int(root, 16), spawn_key=(5, p, D, 0, part)) \
            .generate_state(4).astype('<u4').tobytes().hex()
    if d == 3:
        return hashlib.sha256(f'd3-precision-mux-20261228:{root}:{D}:{p}:{part}'.encode()).hexdigest()[:32]
    return np.random.SeedSequence(int(root, 16), spawn_key=(5, D, p, part, 20261223)) \
        .generate_state(4).astype('<u4').tobytes().hex()


def first_failure(detectors, ids, layers, sentinel):
    ids = np.asarray(sorted(ids), dtype=np.int64)
    result = np.full(detectors.shape[1], sentinel, dtype=np.int16)
    if len(ids):
        fired = detectors[ids]
        mask = fired.any(axis=0)
        result[mask] = layers[ids[np.argmax(fired[:, mask], axis=0)]]
    return result


def coordinate_mask(circuit, site=None):
    keep = []
    for index, coords in circuit.get_detector_coordinates().items():
        if site is not None:
            assert len(coords) == 6 and (site < 0 or coords[-1] == site)
            coords = coords[:5]
        if len(coords) == 3 or coords[-1] == -9 or coords[4] in (0, 4):
            keep.append(index)
    return np.asarray(keep, dtype=np.int64)


def _sample_d3_control(case, models, count, seed):
    circuit = case['full_circuit']
    metadata = case['decoder_metadata'][0]['original']
    profile = case['tails'][0]['profile']
    I, L = profile['I'], profile['L']
    layer = np.asarray([*case['timing'], *profile['dl']])
    coord = coordinate_mask(circuit)
    assert len(layer) == circuit.num_detectors
    raw = dict(first=np.empty(count, np.int16), paper=np.empty(count, np.int16),
               gap=np.full(count, np.nan), actual=np.full(count, -1, np.int8),
               pred=np.full(count, -1, np.int8))
    sampler = circuit.compile_detector_sampler(seed=seed)
    for start in range(0, count, 1024):
        size = min(1024, count-start)
        bits, obs = sampler.sample(size, bit_packed=True, separate_observables=True)
        def stop(ids):
            idx = np.asarray(ids, dtype=np.int64)
            hits = (bits[:, idx // 8] >> (idx % 8).astype(np.uint8)) & 1
            return np.where(hits, layer[idx], L+1).min(axis=1, initial=L+1)
        first = stop(metadata['post'])
        raw['first'][start:start+size] = first
        raw['paper'][start:start+size] = stop(coord)
        active = np.flatnonzero(first == L+1)
        if len(active):
            syn = np.unpackbits(bits[active], count=circuit.num_detectors, axis=1, bitorder='little')
            pred, gaps = decode_original(models.get(0)[0], syn)
            raw['pred'][start+active] = pred
            raw['actual'][start+active] = obs[active, 0]
            raw['gap'][start+active] = gaps
    raw['winner'] = np.where(raw['first'] > I, 0, -1).astype(np.int16)
    raw['ic'] = np.minimum(raw['first'], I+1)[None, :].astype(np.int16)
    return raw


def sample(case, models, count, seed):
    if case['method'] == 'Gidney' and case['d'] == 3:
        return _sample_d3_control(case, models, count, seed)
    d, p = case['d'], round(case['p'] * 10000)
    control = case['method'] == 'Gidney'
    prefix, tails, groups = case['prefix'], case['tails'], case['groups']
    timing = np.asarray(case['timing'], dtype=np.int16)
    I = tails[0]['profile']['I']
    batch = ({10: 1024, 20: 1024, 30: 512, 40: 256}[p] if control
             else 2048 if d == 3 else 256)
    raw = {name: np.empty(count, np.int16) for name in ('first', 'paper', 'winner')}
    raw['ic'] = np.empty((len(tails), count), np.int16)
    if control:
        raw.update(gap=np.full(count, np.nan), pred=np.full(count, -1, np.int8),
                   actual=np.full(count, -1, np.int8))
    survivors = {}
    d3rng = np.random.default_rng([int(seed, 16), case['D'], p, 0]) if d == 3 else None
    offset = 14 if d == 3 else 89
    for step, start in enumerate(range(0, count, batch)):
        size = min(batch, count-start)
        rng = d3rng if d3rng is not None else np.random.default_rng([int(seed, 16), step])
        sim = stim.FlipSimulator(batch_size=size, num_qubits=prefix.num_qubits,
                                 seed=int(rng.integers(0, 2**63)))
        sim.do(prefix)
        det = sim.get_detector_flips()
        ic = np.asarray([first_failure(det, g, timing, I+1) for g in groups])
        winner = select_passing_site(ic > I, rng)
        raw['ic'][:, start:start+size] = ic
        raw['winner'][start:start+size] = winner
        raw['first'][start:start+size] = ic.max(axis=0)
        raw['paper'][start:start+size] = ic.max(axis=0)
        seeds = rng.integers(0, 2**63, size=len(tails))
        for j in np.unique(winner[winner >= 0]):
            item = tails[int(j)]
            rep, profile = item['rep'], item['profile']
            L = profile['L']
            frozen = case['decoder_metadata'][rep]
            policy = frozen['policy']
            hard = np.asarray([f-offset for f in policy['fixed'] if f >= offset], dtype=np.int64)
            soft = np.asarray([f-offset for f in policy['soft']], dtype=np.int64)
            dl = np.asarray(profile['dl'], dtype=np.int16)
            paper = coordinate_mask(item['circuit'], None if control else int(j))
            coord = paper if control else np.intersect1d(hard, paper)
            selected = np.flatnonzero(winner == j)
            branch = sim.copy(seed=int(seeds[j]))
            branch.do(item['circuit'])
            bits = branch.get_detector_flips(bit_packed=True)[len(det):]
            def stop(ids):
                fired = np.unpackbits(bits[ids], axis=1, bitorder='little')[:, selected]
                if control:
                    return np.where(fired.any(axis=0), dl[ids][fired.argmax(axis=0)], L+1)
                return np.where(fired, dl[ids, None], L+1).min(axis=0, initial=L+1)
            first = stop(hard)
            raw['first'][start+selected] = first
            raw['paper'][start+selected] = stop(coord)
            live = selected[first > L]
            if not len(live):
                continue
            syn = np.zeros((len(live), offset+len(bits)), np.uint8)
            syn[:, offset:] = (bits[:, live//8].T >> (live%8).astype(np.uint8)[:, None]) & 1
            assert not syn[:, policy['fixed']].any()
            actual = branch.get_observable_flips(observable_index=int(j))[live].astype(np.int8)
            if control:
                pred, gaps = decode_original(models.get(rep)[0], syn)
                raw['pred'][start+live] = pred
                raw['actual'][start+live] = actual
                raw['gap'][start+live] = gaps
                continue
            flags = syn[:, policy['soft']]
            frequency = frozen['frequency']
            factors = [int(frequency[str(f)]) for f in policy['soft']]
            paths = [math.prod(factors[t] for t in np.flatnonzero(row)) if row.any() else 0 for row in flags]
            survivors.setdefault(rep, []).append((start+live,
                np.packbits(syn, axis=1, bitorder='little'), actual,
                np.asarray([str(x) for x in paths]), flags.sum(axis=1)))
    for rep, parts in survivors.items():
        for name, values in zip(('idx', 'syn', 'actual', 'paths', 'flags'), zip(*parts)):
            raw[f'{name}{rep}'] = np.concatenate(values)
    assert np.array_equal(raw['winner'] >= 0, raw['ic'].max(axis=0) > I)
    assert np.all(raw['paper'] >= raw['first'])
    return raw


def decode(case, models, raw, checkpoint=None):
    """Decode raw survivors; cache individual expensive certificate decisions."""
    n = len(raw['first'])
    out = dict(decision=np.full(n, -2, np.int8), actual=np.full(n, -1, np.int8),
               exact_gap=np.full(n, np.nan))
    if case['method'] == 'Gidney':
        live = np.isfinite(raw['gap'])
        out['decision'][live] = np.where(raw['gap'][live] >= 20, raw['pred'][live], -1)
        out['actual'] = raw['actual'].copy()
        out['exact_gap'] = raw['gap'].copy()
        return out
    threshold = 96 if case['d'] == 3 and case['p'] < .002 else 32
    for rep in sorted(case['references']):
        if f'idx{rep}' not in raw:
            continue
        original, conditional, factory = models.get(rep)
        idx = raw[f'idx{rep}']
        sy = np.unpackbits(raw[f'syn{rep}'], axis=1, count=original.m['nd'], bitorder='little')
        paths = [int(x) for x in raw[f'paths{rep}']]
        out['actual'][idx] = raw[f'actual{rep}']
        ordinary = np.asarray([x == 0 for x in paths])
        easy = np.asarray([0 < x <= threshold for x in paths])
        if ordinary.any():
            pred, gap = decode_original(original, sy[ordinary])
            out['exact_gap'][idx[ordinary]] = gap
            out['decision'][idx[ordinary]] = np.where(gap >= 20, pred, -1)
        if easy.any():
            pred, gap, _ = conditional.decode(sy[easy])
            out['exact_gap'][idx[easy]] = gap
            out['decision'][idx[easy]] = np.where(gap >= 20, pred, -1)
        for index in np.flatnonzero(~ordinary & ~easy):
            key = f'r{rep}_i{int(index)}'
            record = checkpoint(key, None) if checkpoint else None
            if record is None:
                if case['d'] == 3 and paths[index] >= 1024:
                    record = focus_certificate(conditional, sy[index], factory)
                if record is None or record['decision'] is None:
                    record = certificate(conditional, sy[index], factory, cut=20)
                assert record['paths'] == paths[index]
                assert record['decision'] == classify(record['lo'], record['hi'], 20)
                record.update(shot=int(idx[index]), rep=rep)
                if checkpoint:
                    checkpoint(key, record)
            assert record['shot'] == int(idx[index]) and record['rep'] == rep
            assert record['paths'] == paths[index]
            assert record['decision'] == classify(record['lo'], record['hi'], 20)
            out['decision'][idx[index]] = record['decision']
    selected = np.maximum(raw['winner'], 0)
    end = np.asarray([x['profile']['L'] for x in case['tails']])[selected]
    assert np.array_equal(out['decision'] != -2, raw['first'] > end)
    return out


def account(case, raw, decoded):
    """Exact failed-inclusive Figure15 cost and measured-round accounting."""
    profiles = [item['profile'] for item in case['tails']]
    first, paper, winner = [np.asarray(raw[key], dtype=np.int64)
                            for key in ('first', 'paper', 'winner')]
    selected = np.maximum(winner, 0)
    end = np.asarray([r['L'] for r in profiles], np.int64)[selected]
    escape = np.asarray([r['E'] for r in profiles], np.int64)[selected]
    I = profiles[0]['I']
    accepted = decoded['decision'] >= 0
    errors = accepted & (decoded['decision'] != decoded['actual'])
    assert np.all(first >= 1) and np.all(paper >= first) and np.all(paper <= end+1)
    assert np.array_equal(winner >= 0, first > I)
    assert np.array_equal(winner >= 0, (raw['ic'] > I).any(axis=0))
    assert np.array_equal(decoded['decision'] != -2, first > end)
    qr = np.zeros(len(first), np.int64)
    for site, row in enumerate(profiles):
        choose = selected == site
        q = np.asarray(row['q'], np.int64)
        assert row['L'] == row['E']+10 == len(q)
        qr[choose] = np.r_[0, q.cumsum()][np.minimum(paper[choose], len(q)-1)] + 2*q[-1]*accepted[choose]
    rounds = np.minimum(first, end)
    stats = statistics.block_stats(qr, rounds, accepted, errors,
        q_min=min(r['q'][0] for r in profiles),
        q_max=max(sum(r['q'])+r['q'][-1] for r in profiles),
        t_min=1, t_max=max(r['L'] for r in profiles))
    stages = dict(ic=int((first>I).sum()), escape=int((first>escape).sum()),
                  memory=int((first>end).sum()))
    assert stages['ic'] >= stages['escape'] >= stages['memory'] >= stats['k']
    return stats, stages
