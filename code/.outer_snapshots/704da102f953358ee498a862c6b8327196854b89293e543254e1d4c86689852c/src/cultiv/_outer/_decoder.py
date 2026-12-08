"""R7 decoder ledger and single-mechanism scientific records.

* ``ledger(dem)``: one row per mechanism of the ORIGINAL flattened DEM (probability, detectors, observables)
  with ``dem_keys_sha256``; ``ledger_problems`` requires a 1:1 correspondence (never edge-count equality).
* ``single_mechanism_records(dem, decode, frozen)``: every mechanism alone is classified ``corrected`` /
  ``logical_error`` / ``rejected_by_frozen_mask`` / ``N0`` (no detector).  These are scientific records,
  never a gate; the counts are reported, never asserted.  Tool correctness is checked against an independent
  brute-force minimum-weight oracle on small DEMs.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from typing import Any, Callable, Iterable

import stim

CLASSES = ('corrected', 'logical_error', 'rejected_by_frozen_mask', 'N0')


def ledger(dem: stim.DetectorErrorModel) -> dict[str, Any]:
    rows = []
    for inst in dem.flattened():
        if inst.type != 'error':
            continue
        dets = sorted(t.val for t in inst.targets_copy() if t.is_relative_detector_id())
        obs = sorted(t.val for t in inst.targets_copy() if t.is_logical_observable_id())
        rows.append({'p': float(inst.args_copy()[0]), 'D': dets, 'L': obs})
    keys = sorted(json.dumps([r['D'], r['L']]) for r in rows)
    return {'rows': rows, 'n': len(rows), 'dem_keys_sha256': hashlib.sha256('\n'.join(keys).encode()).hexdigest()}


def ledger_problems(led: dict[str, Any], dem: stim.DetectorErrorModel) -> list[str]:
    ref = ledger(dem)
    probs = []
    if led.get('dem_keys_sha256') != ref['dem_keys_sha256']:
        probs.append('dem_keys_sha256 differs from the original DEM')
    a = sorted((json.dumps([r['D'], r['L']]), round(r['p'], 15)) for r in led.get('rows', []))
    b = sorted((json.dumps([r['D'], r['L']]), round(r['p'], 15)) for r in ref['rows'])
    if a != b:
        probs.append(f'ledger rows differ from the DEM mechanisms ({len(a)} vs {len(b)})')
    if led.get('complete') and led.get('n') != ref['n']:
        probs.append('ledger marked complete by a count that is not the mechanism count')
    return probs


def single_mechanism_records(dem: stim.DetectorErrorModel, decode: Callable[[list[int]], list[int] | None],
                             frozen: Iterable[int] = ()) -> dict[str, Any]:
    """decode(detectors) -> predicted observables (None = decoder declares failure: a TOOL failure, reported
    separately from scientific outcomes)."""
    frozen = set(frozen)
    out = {k: 0 for k in CLASSES}
    tool_failures = 0
    rows = []
    for r in ledger(dem)['rows']:
        if not r['D']:
            cls = 'N0'                      # no detector fires (rows keep L: an undetected logical flip is visible)
        elif set(r['D']) & frozen:
            cls = 'rejected_by_frozen_mask'
        else:
            pred = decode(r['D'])
            if pred is None:
                tool_failures += 1
                rows.append({**r, 'class': 'tool_failure'})
                continue
            cls = 'corrected' if sorted(pred) == r['L'] else 'logical_error'
        out[cls] += 1
        rows.append({**r, 'class': cls})
    return {'counts': out, 'tool_failures': tool_failures, 'rows': rows,
            'label': 'scientific record (single mechanisms); not a gate, logical_error count not asserted'}


def brute_force_decoder(dem: stim.DetectorErrorModel, max_weight: int = 3) -> Callable[[list[int]], list[int] | None]:
    """Independent oracle: minimum number of mechanisms reproducing the syndrome (ties: smallest index tuple)."""
    rows = ledger(dem)['rows']

    def dec(dets: list[int]) -> list[int] | None:
        want = set(dets)
        for w in range(1, max_weight + 1):
            for combo in itertools.combinations(range(len(rows)), w):
                s, o = set(), set()
                for i in combo:
                    s ^= set(rows[i]['D'])
                    o ^= set(rows[i]['L'])
                if s == want:
                    return sorted(o)
        return None
    return dec


def pymatching_decoder(dem: stim.DetectorErrorModel) -> Callable[[list[int]], list[int] | None]:
    import numpy as np
    import pymatching
    m = pymatching.Matching.from_detector_error_model(dem)
    nd = dem.num_detectors

    def dec(dets: list[int]) -> list[int] | None:
        syn = np.zeros(nd, dtype=np.uint8)
        syn[dets] = 1
        pred = m.decode(syn)
        return [i for i, v in enumerate(pred) if v]
    return dec


TOY_DEM = stim.Circuit.generated('repetition_code:memory', distance=3, rounds=2,
                                 after_clifford_depolarization=0.01).detector_error_model(decompose_errors=True)


def fixtures() -> dict[str, Any]:
    dem = TOY_DEM
    led = ledger(dem)
    neg = {}
    neg['row_deleted'] = bool(ledger_problems(dict(led, rows=led['rows'][1:]), dem))
    neg['probability_changed'] = bool(ledger_problems(dict(led, rows=[dict(led['rows'][0], p=0.5)] + led['rows'][1:]), dem))
    neg['edge_count_only_complete'] = bool(ledger_problems({'rows': led['rows'][:-1] + [led['rows'][0]], 'n': led['n'],
                                                            'complete': True, 'dem_keys_sha256': led['dem_keys_sha256']}, dem))
    a = single_mechanism_records(dem, pymatching_decoder(dem))
    b = single_mechanism_records(dem, brute_force_decoder(dem))
    oracle_mismatch = sum(1 for x, y in zip(a['rows'], b['rows']) if x['class'] != y['class'])
    relabel = dict(a, tool_failures=a['tool_failures'] + a['counts']['logical_error'],
                   counts=dict(a['counts'], logical_error=0))
    neg['scientific_error_relabelled_as_tool_failure'] = relabel_detected(a, relabel)
    # the actual-cell path (P-keep matcher + graph oracle) on the toy: the oracle agrees and is exercised
    from cultiv._construction import _surface_finish_decode as sfd
    circ = stim.Circuit.generated('repetition_code:memory', distance=3, rounds=2, after_clifford_depolarization=0.01)
    pk = sfd.PKeep(circ.detector_error_model(), TOY_DEM, source='fixture')
    cell = cell_single_mechanism_records(pk, [])
    oracle_mismatch += cell['oracle']['mismatch']
    # a forged decoder (every prediction's observable 0 flipped) must be caught by the oracle
    neg['oracle_detects_flipped_prediction'] = cell_single_mechanism_records(pk, [], forge_flip=True)['oracle']['mismatch'] > 0
    return {'ledger_ok': not ledger_problems(led, dem), 'oracle_mismatch': oracle_mismatch, 'counts': a['counts'],
            'cell_path': {'counts': cell['counts'], 'oracle': cell['oracle']},
            'cell_path_oracle_exercised': cell['oracle']['agree'] > 0,
            'negatives': neg, 'misses': [k for k, v in neg.items() if not v]}


def graph_oracle(read: list, dets_list: list[tuple[int, ...]], n_obs: int, bounds: list[float | None] | None = None
                 ) -> list[int | None | str]:
    """Independent exact minimum-weight matching for syndromes of one or two defects on the matcher's actual
    edges G_read ((a, b, mask, p, weight), b = -1 boundary): Dijkstra on the observable-parity cover of the graph.
    One defect a: min over masks of d(a -> boundary).  Two defects a, b: min of d(a -> b) and d(a -> B) + d(b -> B)
    per resulting mask.  ``bounds``: an upper bound of the optimum per syndrome (weight of a known explanation);
    the search radius is the largest bound (exact: the optimum never exceeds its bound); a syndrome without a
    bound is not applicable.  Returns per syndrome the unique minimum mask, 'tie' (several masks attain the
    minimum) or None (not applicable)."""
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    M = 1 << n_obs
    nodes = sorted({a for a, *_ in read} | {b for _, b, *_ in read})
    idx = {v: i for i, v in enumerate(nodes)}
    N = len(nodes)
    rows, cols, wts = [], [], []
    for a, b, m, _, w in read:
        for s in range(M):
            for u, v in ((idx[a] * M + s, idx[b] * M + (s ^ m)), (idx[b] * M + s, idx[a] * M + (s ^ m))):
                rows.append(u)
                cols.append(v)
                wts.append(max(float(w), 1e-12))
    g = coo_matrix((wts, (rows, cols)), shape=(N * M, N * M)).tocsr()
    bounds = list(bounds) if bounds is not None else [None] * len(dets_list)
    use = [1 <= len(ds) <= 2 and bd is not None and all(x in idx for x in ds) for ds, bd in zip(dets_list, bounds)]
    need: dict[int, float] = {}         # per source: the largest bound of a syndrome containing it (search radius)
    for ds, bd, u in zip(dets_list, bounds, use):
        if u:
            for x in ds:
                need[x] = max(need.get(x, 0.0), bd)
    srcs = sorted(need, key=lambda x: (need[x], x))
    dist: dict[int, Any] = {}
    for s0 in range(0, len(srcs), 256):
        batch = srcs[s0:s0 + 256]
        limit = max(need[x] for x in batch) * (1 + 2e-3) + 1e-6       # covers the near-tie band above the optimum
        D = dijkstra(g, directed=True, indices=[idx[x] * M for x in batch], limit=limit)
        for x, row in zip(batch, D):
            dist[x] = row
    bnd = idx.get(-1)
    out: list[int | None | str] = []
    for ds, u in zip(dets_list, use):
        if not u:
            out.append(None)
            continue
        best = np.full(M, np.inf)
        a = ds[0]
        if len(ds) == 1:
            if bnd is not None:
                best = np.array([dist[a][bnd * M + m] for m in range(M)])
        else:
            b = ds[1]
            best = np.array([dist[a][idx[b] * M + m] for m in range(M)])
            if bnd is not None:
                for m1 in range(M):
                    for m2 in range(M):
                        best[m1 ^ m2] = min(best[m1 ^ m2], dist[a][bnd * M + m1] + dist[b][bnd * M + m2])
        lo = best.min()
        if not np.isfinite(lo):
            out.append(None)
            continue
        # near-ties within the matcher's integer weight discretisation (relative 1e-3) count as ties
        arg = [m for m in range(M) if best[m] <= lo + 1e-3 * max(1.0, abs(lo))]
        out.append(arg[0] if len(arg) == 1 else 'tie')
    return out


def cell_single_mechanism_records(pk: Any, frozen: Iterable[int], *, chunk: int = 4096, forge_flip: bool = False) -> dict[str, Any]:
    """Every mechanism of the ORIGINAL flattened DEM of an actual cell (P-keep mechanism list) decoded on its own
    syndrome with the production P-keep matcher: corrected / logical_error / rejected_by_frozen_mask / N0 (no
    detector; L != 0) / trivial.  Scientific record, never a gate.  Tool check: for every syndrome of one or two
    defects the prediction is compared with the independent exact oracle ``graph_oracle`` on G_read (a tie is
    reported, not a mismatch)."""
    import numpy as np
    A = set(frozen)
    counts = {k: 0 for k in CLASSES + ('trivial',)}
    dec_idx, dec_dets = [], []
    cls: list[str | None] = []
    for i, (dets, L, _) in enumerate(pk.mechs):
        if not dets:
            cls.append('N0' if L else 'trivial')
        elif A & set(dets):
            cls.append('rejected_by_frozen_mask')
        else:
            cls.append(None)
            dec_idx.append(i)
            dec_dets.append(dets)
    preds: dict[int, int] = {}
    if pk.matching is None:
        return {'decoded': False, 'counts': None, 'reason': 'P-keep graph not loaded'}
    for s in range(0, len(dec_idx), chunk):
        blk = dec_dets[s:s + chunk]
        mat = np.zeros((len(blk), pk.n_real), dtype=np.uint8)
        for r, dets in enumerate(blk):
            mat[r, list(dets)] = 1
        pred = pk.decode(mat)
        for r in range(len(blk)):
            preds[dec_idx[s + r]] = int(sum(1 << k for k in range(pk.n_obs) if pred[r, k])) ^ (1 if forge_flip else 0)
    sample = []
    for i, c in enumerate(cls):
        if c is None:
            L = pk.mechs[i][1]
            c = 'corrected' if preds[i] == L else 'logical_error'
            cls[i] = c
            if c == 'logical_error' and len(sample) < 8:
                sample.append({'detectors': list(pk.mechs[i][0])[:12], 'obs': L, 'predicted': preds[i], 'p': pk.mechs[i][2]})
        counts[c] += 1
    load4 = [e for e in pk.load if len(e) == 4]
    w_of = lambda k: math.log((1 - load4[k][3]) / load4[k][3])
    bounds = [None if pk.certs[i] is None else sum(w_of(k) for k in pk.certs[i]) for i in dec_idx]
    oracle = graph_oracle(pk.read, [pk.mechs[i][0] for i in dec_idx], pk.n_obs, bounds)
    mism, ties, na, agree = [], 0, 0, 0
    for i, o in zip(dec_idx, oracle):
        if o is None:
            na += 1
        elif o == 'tie':
            ties += 1
        elif o != preds[i]:
            mism.append({'mechanism': i, 'detectors': list(pk.mechs[i][0]), 'oracle': o, 'decoder': preds[i]})
        else:
            agree += 1
    return {'decoded': True, 'counts': counts, 'n_mechanisms': len(pk.mechs), 'logical_error_sample': sample,
            'class_sha256': hashlib.sha256(''.join((c or '?')[0] for c in cls).encode()).hexdigest(),
            'oracle': {'agree': agree, 'ties': ties, 'not_applicable_more_than_two_defects': na, 'mismatch': len(mism),
                       'mismatch_sample': mism[:8], 'method': 'exact MWPM by Dijkstra on the parity cover of G_read (<= 2 defects)'},
            'label': 'scientific record (single mechanisms); not a gate, logical_error count not asserted'}


def relabel_detected(true: dict[str, Any], claimed: dict[str, Any]) -> bool:
    """A claimed record must keep every row's class; moving logical errors into tool failures is rejected."""
    return claimed['counts'] != true['counts'] or claimed['tool_failures'] != true['tool_failures']
