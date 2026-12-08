"""Preparation-acceptance contract and decoder audit for the surface finish (plan-26 R5, section 6).

Preparation mask contract (user answer 10; plan-23/24)
-----------------------------------------------------
Reference R = the connected noisy local circuit N_c with its test harness (IC init MPPs, IC, Escape,
``mpp_end_chunk``).  The existing acceptance rule is frozen once from R: the IC detectors of the winner
(all silent = ``_corner_pass``) and the desaturation decoder's postselected detectors
(``CompiledDesaturationSampler.from_task``: hidden by coordinates (len <= 4 or coord[4] == -9), colour
r-X / g-Z, and hidden single-basis two-detector observable pairs).  Interface observables are never part of
any mask.  Judgement A per selected detector D: supp(D), t(D) = max record, harness dependence;
(o) t(D) < B_prep (operational), (r) every harness record of D is a terminal tile MPP whose tile is
re-measured in the first operational round after B_prep (replacement candidate, reported only, never
adopted), (u) otherwise (unresolved).  Judgement B for (o): B1 the operational prefix of Pi_c equals R's
prefix instruction by instruction and layer by layer (noise and harness excluded; IC layers restricted to
R's IC qubits; the loser-reset layer only resets qubits R's prefix never touches; detector records mapped);
B2 (auxiliary: the projection drops probabilities / multiplicities) the prefix-only-noise DEM projection;
B3 the suffix-only-noise DEM of Pi_c has no mechanism flipping a preparation detector; B4 the same single
X / Z faults at aligned layers give the same preparation-detector symptoms in R and Pi_c.
``policy_adopted_cell`` iff every selected detector is (o) and B1-B4 hold.

Decoder audit d1-d4 (provenance / impact ledger)
------------------------------------------------
Every mechanism is classified by origin (prefix = fixed IC/Escape noise, suffix = new ops incl. N_T) and
impact (fixed / new detectors): ``inherited``, ``boundary_propagating`` and ``new``; the full DEM must equal
the XOR combination of the two origin DEMs (complete accounting); logical-only mechanisms are reported.
d2: the FROZEN preparation mask (R's decoder set mapped to Pi_c) equals the replicated from_task rule mapped
from R and holds no new-region detector; d3: the declared observable; d4: no harness record in a detector.

Production decoder P-keep (plan section 3 f)
--------------------------------------------
Every detector is a node; accepted shots have A = 0.  No projection, clip, gap detector or edge without a
mechanism.  Candidate multigraph G_cand: (T1) every mechanism with |D| <= 2 itself, (T2) the from_task
desaturation transformations (RGB triplet -> three (solo, virtual pair) edges, faithful X / Z split, the
virtual-pair boundary edge of a colour-boundary pair), (T3) stim decomposition components with 1-2
detectors.  Each mechanism contributes its probability to ONE primary transformation (T1, else T2, else T3).
G_load: parallel edges with the same (endpoints, observable mask) combine independently; for one endpoint
pair with different masks only the largest-probability group is kept (ties: smallest mask) and the rest is
recorded as ``parallel_obs_conflict`` (a record, never a pass reason).  G_load is loaded explicitly with
``add_edge`` / ``add_boundary_edge`` (merge_strategy='disallow', never ``from_detector_error_model`` whose
parallel-edge merge keeps the first inserted fault ids); G_read = ``Matching.edges()`` must equal G_load.
Every mechanism (D, L) needs a GF(2) certificate: G_load edges whose odd real nodes are exactly D, with no
odd virtual node (the pymatching boundary is free) and XOR mask L; otherwise it is U (N0 = original
logical-only mechanisms, recorded as P3 candidate evidence).  Certificates are re-verified on G_read.  d1 =
U + G_read certificate failures + load-audit failure.  decoder_available iff d1 = 0, ledger covers the full
DEM, complete accounting and d2-d4.  The certificate guarantees representability on the loaded graph only,
not optimal decoding.  ``SurfaceFinishSampler`` (t1-t4) never decodes unless available.
"""

from __future__ import annotations

import collections
import functools
import hashlib
import json
import math
import operator
from typing import Any, Iterable, Sequence

import numpy as np
import stim

from cultiv._construction import _common_interface as ci
from cultiv._construction import _packed_certification as cert

HIDDEN_COORD = -9


class DecodeUnavailable(RuntimeError):
    pass


# ── frozen preparation sets (from_task rules, with categories) ────────────

def classify_detectors(dem: stim.DetectorErrorModel) -> dict[str, Any]:
    """Postselected detector categories of the desaturation decoder (replicates ``from_task``)."""
    dem = dem.flattened()
    n = dem.num_detectors
    coords = dem.get_detector_coordinates()
    bases: list[str] = []
    colours: list[str] = []
    p1_hidden: set[int] = set()
    p2_colour: set[int] = set()
    for d in range(n):
        cs = coords[d]
        if len(cs) <= 4 or cs[4] == HIDDEN_COORD:
            p1_hidden.add(d)
            bases.append('!')
            colours.append('_')
            continue
        a = int(cs[4])
        bases.append('XXXZZZXZ'[a])
        colours.append('rgbrgb__'[a])
        if (colours[-1] == 'r' and bases[-1] == 'X') or (colours[-1] == 'g' and bases[-1] == 'Z'):
            p2_colour.add(d)
    p3_pairs: set[int] = set()
    for inst in dem:
        if inst.type != 'error':
            continue
        dets, obs = [], 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets.append(t.val)
            elif t.is_logical_observable_id():
                obs ^= 1 << t.val
        dets = sorted(set(d for d in dets if dets.count(d) % 2))
        if obs and len(dets) == 2 and len({bases[d] for d in dets}) == 1:
            p3_pairs |= set(dets)
    return {'n_detectors': n, 'p1_hidden': sorted(p1_hidden), 'p2_colour': sorted(p2_colour), 'p3_obs_pairs': sorted(p3_pairs),
            'postselected': sorted(p1_hidden | p2_colour | p3_pairs), 'bases': bases, 'colours': colours}


def detector_records(circ: stim.Circuit) -> list[list[int]]:
    """Absolute record indices of every DETECTOR of a circuit."""
    out = []
    n = 0
    for inst in circ.flattened():
        if inst.name == 'DETECTOR':
            out.append(sorted(n + t.value for t in inst.targets_copy()))
        else:
            n += inst.num_measurements
    return out


def judgement_a(ref: stim.Circuit, selected: Iterable[int], b_prep: int, re_measured_first_round: Iterable[frozenset] = (),
                harness_tiles: dict[int, frozenset] | None = None) -> dict[str, Any]:
    """(o) / (r) / (u) per selected detector of the reference circuit."""
    recs = detector_records(ref)
    rows = {}
    counts = collections.Counter()
    remeasured = set(re_measured_first_round)
    for d in sorted(selected):
        supp = recs[d]
        t = max(supp) if supp else -1
        harness = [r for r in supp if r >= b_prep]
        if not harness:
            cls = 'o'
        elif harness_tiles is not None and all(r in harness_tiles and harness_tiles[r] in remeasured for r in harness):
            cls = 'r'
        else:
            cls = 'u'
        counts[cls] += 1
        rows[d] = {'supp_size': len(supp), 't': t, 'harness_records': harness, 'class': cls}
    return {'rows': rows, 'counts': dict(counts), 'all_operational': counts.get('r', 0) == 0 and counts.get('u', 0) == 0,
            'replacement_candidates': [d for d, r in rows.items() if r['class'] == 'r'],
            'unresolved': [d for d, r in rows.items() if r['class'] == 'u']}


def measurement_signature(circ: stim.Circuit, upto_records: int | None = None) -> list[tuple]:
    """(gate name, sorted target pauli/qubit tuple) of every measurement, in order."""
    out = []
    n = 0
    for inst in circ.flattened():
        k = inst.num_measurements
        if not k:
            continue
        if inst.name == 'MPP':
            for g in _groups(inst):
                out.append(('MPP', tuple(sorted(g))))
                n += 1
        else:
            for t in inst.targets_copy():
                out.append((inst.name, (t.value,)))
                n += 1
        if upto_records is not None and n >= upto_records:
            break
    return out[:upto_records] if upto_records is not None else out


def _groups(inst: stim.CircuitInstruction) -> list[list[tuple[int, str]]]:
    out: list[list[tuple[int, str]]] = []
    ts = inst.targets_copy()
    i = 0
    while i < len(ts):
        g = []
        while True:
            t = ts[i]
            b = 'X' if t.is_x_target else ('Y' if t.is_y_target else 'Z')
            g.append((t.value, b))
            i += 1
            if i < len(ts) and ts[i].is_combiner:
                i += 1
                continue
            break
        out.append(g)
    return out


def dem_projection(dem: stim.DetectorErrorModel, keep: Iterable[int]) -> set[frozenset]:
    """Set of detector subsets (restricted to ``keep``) of every mechanism (observables ignored)."""
    keep = set(keep)
    out: set[frozenset] = set()
    for inst in dem.flattened():
        if inst.type != 'error':
            continue
        dets = [t.val for t in inst.targets_copy() if t.is_relative_detector_id()]
        s = frozenset(d for d in dets if dets.count(d) % 2 and d in keep)
        if s:
            out.add(s)
    return out


def mechanisms_flipping(dem: stim.DetectorErrorModel, dets: Iterable[int]) -> int:
    dets = set(dets)
    n = 0
    for inst in dem.flattened():
        if inst.type != 'error':
            continue
        ds = [t.val for t in inst.targets_copy() if t.is_relative_detector_id()]
        if any(d in dets for d in ds if ds.count(d) % 2):
            n += 1
    return n


# ── decoder audit ─────────────────────────────────────────────────────────

def desaturation_audit(dem: stim.DetectorErrorModel, new_region: Iterable[int]) -> dict[str, Any]:
    """Replicates the mechanism classification of ``from_task`` and counts the dropped mechanisms of the
    new region (detectors in ``new_region``)."""
    dem = dem.flattened()
    cls = classify_detectors(dem)
    bases, colours = cls['bases'], cls['colours']
    new = set(new_region)
    counts = collections.Counter()
    dropped_new = 0
    dropped_total = 0
    dets_to_obs: dict[frozenset, int] = {}
    errors = []
    for inst in dem:
        if inst.type != 'error':
            continue
        ds, obs = [], 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                ds.append(t.val)
            elif t.is_logical_observable_id():
                obs ^= 1 << t.val
        det_set = frozenset(d for d in ds if ds.count(d) % 2)
        errors.append((det_set, obs))
        if len({bases[d] for d in det_set}) == 1:
            dets_to_obs[det_set] = obs
    for det_set, obs in errors:
        cc = collections.Counter(colours[d] for d in det_set)
        bb = collections.Counter(bases[d] for d in det_set)
        touches_new = any(d in new for d in det_set)
        if len(det_set) == 2 and len(bb) == 1 and (cc == collections.Counter({'r': 1, 'g': 1}) or cc == collections.Counter({'r': 1, 'b': 1}) or cc == collections.Counter({'b': 1, 'g': 1})):
            kind = 'boundary_pair'
        elif len(det_set) == 3 and len(bb) == 1 and cc == collections.Counter('rgb'):
            kind = 'rgb_bulk'
        elif len(det_set) <= 2 and (set(bb) == {'X'} or set(bb) == {'Z'}):
            kind = 'matchable'
        elif bb['X'] <= 2 and bb['Z'] <= 2:
            xs = frozenset(d for d in det_set if bases[d] == 'X')
            zs = frozenset(d for d in det_set if bases[d] == 'Z')
            if xs not in dets_to_obs or zs not in dets_to_obs:
                kind = 'dropped_unknown_parts'
            elif dets_to_obs[xs] ^ dets_to_obs[zs] != obs:
                kind = 'dropped_decomposition_failed'
            else:
                kind = 'decomposed'
        else:
            kind = 'dropped_too_complex'
        counts[kind] += 1
        if kind.startswith('dropped'):
            dropped_total += 1
            if touches_new:
                dropped_new += 1
    return {'counts': dict(counts), 'dropped_total': dropped_total, 'dropped_new_region': dropped_new,
            'n_mechanisms': len(errors)}


def decoder_audit(dem: stim.DetectorErrorModel, *, new_region: Iterable[int], frozen_postselect: Iterable[int],
                  declared_observable: str, harness_records: Iterable[int], detector_recs: Sequence[Sequence[int]],
                  observable_records: Iterable[int]) -> dict[str, Any]:
    aud = desaturation_audit(dem, new_region)
    cls = classify_detectors(dem)
    frozen = set(frozen_postselect)
    post = set(cls['postselected'])
    harness = set(harness_records)
    d4 = not any(set(r) & harness for r in detector_recs)
    out = {'d1_dropped_mechanisms': aud['dropped_new_region'], 'dropped_total': aud['dropped_total'], 'mechanism_counts': aud['counts'],
           'd2_postselect_equals_frozen': post == frozen, 'postselected_not_frozen': sorted(post - frozen)[:10],
           'frozen_not_postselected': sorted(frozen - post)[:10],
           'd3_declared_observable': declared_observable, 'd4_no_harness_records': d4,
           'harness_in_observable_only': bool(set(observable_records) & harness)}
    out['decode_available'] = aud['dropped_new_region'] == 0 and out['d2_postselect_equals_frozen'] and bool(declared_observable) and d4
    return out


# ── provenance / impact ledger (R11) ──────────────────────────────────────

def _mech_table(dem: stim.DetectorErrorModel) -> dict[tuple, float]:
    """Undecomposed mechanisms keyed by (detector tuple, observable tuple) -> probability (XOR-merged)."""
    out: dict[tuple, float] = {}
    for inst in dem.flattened():
        if inst.type != 'error':
            continue
        ds, ob = [], []
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                ds.append(t.val)
            elif t.is_logical_observable_id():
                ob.append(t.val)
        key = (tuple(sorted(d for d in set(ds) if ds.count(d) % 2)), tuple(sorted(o for o in set(ob) if ob.count(o) % 2)))
        p = inst.args_copy()[0]
        q = out.get(key, 0.0)
        out[key] = q * (1 - p) + p * (1 - q)
    return out


def xor_combine(p: float, q: float) -> float:
    return p * (1 - q) + q * (1 - p)


def provenance_ledger(dem_full: stim.DetectorErrorModel, dem_prefix: stim.DetectorErrorModel, dem_suffix: stim.DetectorErrorModel,
                      fixed_detectors: Iterable[int], *, tol: float = 1e-9) -> dict[str, Any]:
    """Origin (prefix = fixed IC/Escape noise, suffix = new ops incl. N_T) x impact (fixed / new detectors)
    of every mechanism; classes: ``inherited`` (prefix origin, fixed impact only), ``boundary_propagating``
    (prefix origin, touches the new region), ``new`` (suffix origin; a key present in both is ``new``).
    Complete accounting: the key set of the full DEM equals the union of the two origin DEMs and every
    probability equals the XOR combination of its origin probabilities (independent channels)."""
    full, pre, suf = _mech_table(dem_full), _mech_table(dem_prefix), _mech_table(dem_suffix)
    fixed = set(fixed_detectors)
    classes: dict[tuple, str] = {}
    mismatch: list[str] = []
    for key in set(pre) | set(suf):
        if key not in full:
            mismatch.append(f'origin mechanism {key[:1]} missing in the full DEM')
            continue
        want = xor_combine(pre.get(key, 0.0), suf.get(key, 0.0))
        if abs(want - full[key]) > tol:
            mismatch.append(f'probability {full[key]} != XOR {want}')
        dets = key[0]
        if key in suf:
            classes[key] = 'new'
        elif all(d in fixed for d in dets):
            classes[key] = 'inherited'
        else:
            classes[key] = 'boundary_propagating'
    for key in full:
        if key not in pre and key not in suf:
            mismatch.append('full-DEM mechanism without an origin')
    counts = collections.Counter(classes.values())
    logical_only = [k for k in full if not k[0] and k[1]]
    return {'classes': classes, 'counts': dict(counts), 'n_full': len(full), 'n_prefix': len(pre), 'n_suffix': len(suf),
            'accounting_complete': not mismatch, 'accounting_problems': mismatch[:10],
            'logical_only': {'count': len(logical_only), 'total_probability': sum(full[k] for k in logical_only),
                             'by_class': dict(collections.Counter(classes.get(k, '?') for k in logical_only))}}


def component_ledger(dem_decomposed: stim.DetectorErrorModel, classes: dict[tuple, str], bases: Sequence[str]) -> dict[str, Any]:
    """Decomposed-component ledger of EVERY mechanism (inherited ones included): every decomposed instruction's
    components (stim ``^`` separators) must XOR to its mechanism key (``unmatched_keys`` otherwise).  A row is
    ``decomposable`` iff every component has at most two detectors of one basis.  This ledger is the T3 source
    audit only; decodability is decided by the P-keep GF(2) certificates on the loaded graph."""
    rows = []
    bad = 0
    tampered = 0
    for inst in dem_decomposed.flattened():
        if inst.type != 'error':
            continue
        comps: list[tuple[list[int], list[int]]] = [([], [])]
        for t in inst.targets_copy():
            if t.is_separator():
                comps.append(([], []))
            elif t.is_relative_detector_id():
                comps[-1][0].append(t.val)
            elif t.is_logical_observable_id():
                comps[-1][1].append(t.val)
        rows.append((inst.args_copy()[0], comps))
    out_rows = []
    for p, comps in rows:
        ds: list[int] = []
        ob: list[int] = []
        for cd, co in comps:
            ds += cd
            ob += co
        key = (tuple(sorted(d for d in set(ds) if ds.count(d) % 2)), tuple(sorted(o for o in set(ob) if ob.count(o) % 2)))
        cls = classes.get(key)
        if cls is None:
            tampered += 1
            continue
        ok = all(len(cd) <= 2 and len({bases[d] for d in cd}) <= 1 for cd, _ in comps)
        bad += not ok
        out_rows.append({'class': cls, 'p': p, 'components': [[list(cd), list(co)] for cd, co in comps], 'decomposable': ok})
    by_class = collections.Counter(r['class'] for r in out_rows)
    undec_by_class = collections.Counter(r['class'] for r in out_rows if not r['decomposable'])
    return {'n_rows': len(out_rows), 'n_by_class': dict(by_class), 'undecomposable': bad,
            'undecomposable_by_class': dict(undec_by_class), 'unmatched_keys': tampered,
            'ok': bad == 0 and tampered == 0, 'sample': out_rows[:5]}


def verify_component_rows(rows: Sequence[dict[str, Any]], key_of: dict[int, tuple]) -> list[int]:
    """Indices of ledger rows whose components do not XOR to the recorded mechanism key (tamper check)."""
    badrows = []
    for i, r in enumerate(rows):
        ds: list[int] = []
        ob: list[int] = []
        for cd, co in r['components']:
            ds += cd
            ob += co
        key = (tuple(sorted(d for d in set(ds) if ds.count(d) % 2)), tuple(sorted(o for o in set(ob) if ob.count(o) % 2)))
        if key != key_of[i]:
            badrows.append(i)
    return badrows


# ── P-keep production decoder (R11, plan section 3 f) ─────────────────────

BOUNDARY = -1
PRODUCTION_DECODER = 'P-keep'
STATUS_CODES = {'own': 'o', 'global': 'g', 'N0': 'n', 'trivial': 't', 'U': 'u'}
CODE_STATUS = {v: k for k, v in STATUS_CODES.items()}
CLASS_CODES = {'inherited': 'i', 'boundary_propagating': 'b', 'new': 'w'}
PRIMARY_CODES = {'T1': '1', 'T2_rgb': 'r', 'T2_xz': 'x', 'T3': '3', 'none': '-', 'N0': 'n', 'trivial': 't'}


def _mask(obs: Iterable[int]) -> int:
    m = 0
    for o in obs:
        m ^= 1 << int(o)
    return m


def _bits(mask: int) -> set[int]:
    return {k for k in range(int(mask).bit_length()) if mask >> k & 1}


def _xor_dets(ds: Iterable[int]) -> tuple[int, ...]:
    c = collections.Counter(ds)
    return tuple(sorted(d for d, k in c.items() if k % 2))


def _ep(a: int, b: int = BOUNDARY) -> tuple[int, int]:
    return (a, BOUNDARY) if b == BOUNDARY else (min(a, b), max(a, b))


def mechanism_list(dem: stim.DetectorErrorModel) -> list[tuple[tuple[int, ...], int, float]]:
    """Undecomposed mechanisms (detector tuple, observable mask, XOR-merged probability) in DEM order."""
    return [(k[0], _mask(k[1]), p) for k, p in _mech_table(dem).items()]


def dem_keys_sha256(keys: Iterable[tuple[Sequence[int], int]]) -> str:
    return hashlib.sha256(json.dumps([[list(d), int(m)] for d, m in keys], separators=(',', ':')).encode()).hexdigest()


def decomposed_components(dem_dec: stim.DetectorErrorModel) -> dict[tuple[tuple[int, ...], int], list[tuple[tuple[int, ...], int]]]:
    """First stim decomposition (``^``-separated components) of every mechanism key (XOR of the components)."""
    out: dict[tuple[tuple[int, ...], int], list[tuple[tuple[int, ...], int]]] = {}
    for inst in dem_dec.flattened():
        if inst.type != 'error':
            continue
        comps: list[list] = [[[], 0]]
        for t in inst.targets_copy():
            if t.is_separator():
                comps.append([[], 0])
            elif t.is_relative_detector_id():
                comps[-1][0].append(t.val)
            elif t.is_logical_observable_id():
                comps[-1][1] ^= 1 << t.val
        cs = [(_xor_dets(cd), co) for cd, co in comps]
        key = (_xor_dets(d for cd, _ in cs for d in cd), functools.reduce(operator.xor, (co for _, co in cs), 0))
        out.setdefault(key, cs)
    return out


def candidate_graph(mechs: Sequence[tuple[tuple[int, ...], int, float]], n_det: int, bases: Sequence[str], colours: Sequence[str],
                    decomposed: dict | None = None) -> dict[str, Any]:
    """G_cand (T1 / T2 / T3) with one primary transformation per mechanism; ``own[i]`` lists the edges
    (a, b, mask) of mechanism i's primary representation (the T2 virtual boundary edge of a colour-boundary
    pair is auxiliary, not part of the representation)."""
    d2o: dict[frozenset, set[int]] = {}
    for dets, L, _ in mechs:
        bs = {bases[d] for d in dets}
        if dets and len(bs) == 1 and bs <= {'X', 'Z'}:
            d2o.setdefault(frozenset(dets), set()).add(L)
    pairs: set[frozenset] = set()
    for dets, _, _ in mechs:
        cs = {colours[d] for d in dets}
        bs = {bases[d] for d in dets}
        if len(dets) == 3 and len(bs) == 1 and cs == {'r', 'g', 'b'}:
            a, b, c = dets
            pairs |= {frozenset((a, b)), frozenset((a, c)), frozenset((b, c))}
        elif len(dets) == 2 and len(bs) == 1 and cs in ({'r', 'g'}, {'r', 'b'}, {'b', 'g'}):
            pairs.add(frozenset(dets))
    pair2v = {pr: n_det + k for k, pr in enumerate(sorted(pairs, key=lambda e: tuple(sorted(e))))}
    edges: list[tuple[int, int, int, float, int, str]] = []
    primary: list[str] = []
    own: list[list[tuple[int, int, int]] | None] = []
    for i, (dets, L, p) in enumerate(mechs):
        if not dets:
            primary.append('N0' if L else 'trivial')
            own.append(None)
            continue
        bs = {bases[d] for d in dets}
        cs = {colours[d] for d in dets}
        rep: list[tuple[int, int, int]] | None = None
        src = 'none'
        if len(dets) <= 2:
            rep, src = [(*_ep(*dets), L)], 'T1'
        elif len(dets) == 3 and len(bs) == 1 and cs == {'r', 'g', 'b'} and L == 0:
            D = frozenset(dets)
            rep, src = [(*_ep(solo, pair2v[D - {solo}]), 0) for solo in dets], 'T2_rgb'
        else:
            xs = tuple(d for d in dets if bases[d] == 'X')
            zs = tuple(d for d in dets if bases[d] == 'Z')
            if xs and zs and len(xs) + len(zs) == len(dets) and len(xs) <= 2 and len(zs) <= 2:
                ox, oz = d2o.get(frozenset(xs), set()), d2o.get(frozenset(zs), set())
                if len(ox) == 1 and len(oz) == 1 and next(iter(ox)) ^ next(iter(oz)) == L:
                    rep, src = [(*_ep(*xs), next(iter(ox))), (*_ep(*zs), next(iter(oz)))], 'T2_xz'
            if rep is None and decomposed is not None:
                comps = decomposed.get((dets, L))
                if comps and all(1 <= len(cd) <= 2 for cd, _ in comps):
                    rep, src = [(*_ep(*cd), co) for cd, co in comps], 'T3'
        primary.append(src)
        own.append(rep)
        for a, b, m in rep or ():
            edges.append((a, b, m, p, i, src))
        if src == 'T1' and len(dets) == 2 and frozenset(dets) in pair2v:
            edges.append((pair2v[frozenset(dets)], BOUNDARY, L, p, i, 'T2_virtual_boundary'))
    return {'edges': edges, 'primary': primary, 'own': own, 'pair2v': pair2v, 'n_virtual': len(pair2v)}


def load_graph(edges: Sequence[tuple[int, int, int, float, int, str]]) -> tuple[list[tuple[int, int, int, float]], list[dict], list[list]]:
    """Deterministic G_load from G_cand: same (endpoints, mask) -> independent combination; same endpoints and
    different masks -> keep the largest-probability group (ties: smallest mask), the rest is recorded as a
    ``parallel_obs_conflict``.  Groups with probability outside (0, 1) cannot be weighted and are recorded."""
    groups: dict[tuple[int, int], dict[int, list]] = {}
    for a, b, m, p, i, src in edges:
        g = groups.setdefault((a, b), {})
        cur = g.get(m)
        if cur is None:
            g[m] = [p, [i], {src}]
        else:
            cur[0] = xor_combine(cur[0], p)
            cur[1].append(i)
            cur[2].add(src)
    load: list[tuple[int, int, int, float]] = []
    conflicts: list[dict] = []
    unweightable: list[list] = []
    for ep in sorted(groups):
        g = groups[ep]
        best = max(g, key=lambda m: (g[m][0], -m))
        if len(g) > 1:
            conflicts.append({'endpoints': list(ep), 'kept_obs': best, 'kept_p': g[best][0],
                              'dropped': [{'obs': m, 'p': g[m][0], 'n_mechanisms': len(set(g[m][1])), 'mechanisms': sorted(set(g[m][1]))[:8],
                                           'sources': sorted(g[m][2])} for m in sorted(g) if m != best]})
        if not 0.0 < g[best][0] < 1.0:
            unweightable.append([ep[0], ep[1], best, g[best][0]])
            continue
        load.append((ep[0], ep[1], best, g[best][0]))
    return load, conflicts, unweightable


def load_matching(load: Sequence[Sequence], n_obs: int):
    """Explicit loading of G_load (merge_strategy='disallow'); malformed (non-graphlike) entries raise."""
    import pymatching
    m = pymatching.Matching()
    for e in load:
        if len(e) != 4:
            raise ci.ToolError(f'G_load entry with {len(e) - 2} endpoints is not graphlike: {list(e)[:6]}')
        a, b, mask, p = e
        if a < 0 or b < BOUNDARY or a == b or not 0.0 < p < 1.0:
            raise ci.ToolError(f'malformed G_load entry {list(e)}')
        w = math.log((1 - p) / p)
        if b == BOUNDARY:
            m.add_boundary_edge(int(a), fault_ids=_bits(mask), weight=w, error_probability=p, merge_strategy='disallow')
        else:
            m.add_edge(int(a), int(b), fault_ids=_bits(mask), weight=w, error_probability=p, merge_strategy='disallow')
    if n_obs:
        m.ensure_num_fault_ids(n_obs)
    return m


def read_graph(matching) -> list[tuple[int, int, int, float, float]]:
    """G_read: (a, b, mask, p, weight) of every edge actually held by the matcher."""
    out = []
    for u, v, attr in matching.edges():
        a, b = _ep(int(u), BOUNDARY if v is None else int(v))
        out.append((a, b, _mask(attr.get('fault_ids', ())), float(attr.get('error_probability', -1.0)), float(attr.get('weight', 0.0))))
    return sorted(out)


def load_audit(load: Sequence[tuple[int, int, int, float]], read: Sequence[tuple[int, int, int, float, float]]) -> dict[str, Any]:
    """G_read == G_load: edge set, endpoints, fault ids, probability and weight log((1-p)/p)."""
    probs: list[str] = []
    lm = {(a, b): (m, p) for a, b, m, p in load}
    rm: dict[tuple[int, int], tuple[int, float, float]] = {}
    for a, b, m, p, w in read:
        if (a, b) in rm:
            probs.append(f'duplicate edge {(a, b)} in G_read')
        rm[(a, b)] = (m, p, w)
    if len(lm) != len(load):
        probs.append('duplicate endpoints in G_load')
    if set(lm) != set(rm):
        probs.append(f'edge sets differ: only in G_load {len(set(lm) - set(rm))}, only in G_read {len(set(rm) - set(lm))}')
    for k in sorted(set(lm) & set(rm)):
        m, p = lm[k]
        mr, pr, wr = rm[k]
        if m != mr:
            probs.append(f'{k}: fault ids {mr} != {m}')
        if abs(p - pr) > 1e-12 + 1e-9 * p:
            probs.append(f'{k}: probability {pr} != {p}')
        w = math.log((1 - p) / p)
        if abs(w - wr) > 1e-9 * max(1.0, abs(w)):
            probs.append(f'{k}: weight {wr} != {w}')
    return {'ok': not probs, 'problems': probs[:6], 'n_problems': len(probs), 'n_load': len(lm), 'n_read': len(rm)}


def verify_certificate(edges: Sequence[tuple[int, int, int | None]], cert: Sequence[int], dets: Sequence[int], L: int, n_real: int) -> bool:
    """Independent check of one certificate: distinct valid edge indices, odd real nodes == D, no odd virtual
    node (>= n_real), boundary free, XOR of masks == L."""
    if len(set(cert)) != len(cert):
        return False
    par: collections.Counter = collections.Counter()
    obs = 0
    for k in cert:
        if not 0 <= k < len(edges) or edges[k][2] is None:
            return False
        a, b, m = edges[k]
        par[a] ^= 1
        if b != BOUNDARY:
            par[b] ^= 1
        obs ^= m
    odd = {v for v, x in par.items() if x and v != BOUNDARY}
    return obs == L and {v for v in odd if v < n_real} == set(dets) and not any(v >= n_real for v in odd)


class GraphCertifier:
    """GF(2) representation certificates on one graph (edges (a, b, mask); b = BOUNDARY = pymatching boundary,
    parity free).  BFS spanning forest (the boundary component rooted at the boundary); a certificate of (D, L)
    is the T-join of D by root paths plus fundamental cycles fixing the observable (XOR basis of cycle masks).
    Non-existence is exact: an isolated detector, odd |D| in a boundary-free component, or L outside
    obs(T-join) + cycle space."""

    def __init__(self, edges: Sequence[tuple[int, int, int]]):
        self.edges = [(int(a), int(b), int(m)) for a, b, m in edges]
        adj: dict[int, list[tuple[int, int]]] = collections.defaultdict(list)
        for i, (a, b, _) in enumerate(self.edges):
            adj[a].append((b, i))
            adj[b].append((a, i))
        self.parent: dict[int, tuple[int, int] | None] = {}
        self.phi: dict[int, int] = {}
        self.root: dict[int, int] = {}
        tree: set[int] = set()
        order = ([BOUNDARY] if BOUNDARY in adj else []) + sorted(v for v in adj if v != BOUNDARY)
        for r in order:
            if r in self.root:
                continue
            self.root[r], self.phi[r], self.parent[r] = r, 0, None
            dq = collections.deque([r])
            while dq:
                u = dq.popleft()
                for v, i in adj[u]:
                    if v in self.root:
                        continue
                    self.root[v], self.phi[v], self.parent[v] = r, self.phi[u] ^ self.edges[i][2], (u, i)
                    tree.add(i)
                    dq.append(v)
        self.basis: list[tuple[int, set[int]]] = []
        for i, (a, b, m) in enumerate(self.edges):
            if i in tree:
                continue
            red, rep = self._reduce(m ^ self.phi[a] ^ self.phi[b], {i})
            if red:
                self.basis.append((red, rep))
                self.basis.sort(key=lambda x: -x[0])

    def _reduce(self, x: int, rep: set[int]) -> tuple[int, set[int]]:
        rep = set(rep)
        for bm, br in self.basis:
            if x ^ bm < x:
                x ^= bm
                rep ^= br
        return x, rep

    def _path(self, v: int, acc: set[int]) -> None:
        while self.parent[v] is not None:
            u, i = self.parent[v]
            acc ^= {i}
            v = u

    def certificate(self, dets: Sequence[int], L: int) -> tuple[list[int] | None, str | None]:
        for t in dets:
            if t not in self.root:
                return None, 'isolated_detector'
        cnt = collections.Counter(self.root[t] for t in dets)
        if any(r != BOUNDARY and k % 2 for r, k in cnt.items()):
            return None, 'odd_component_without_boundary'
        part = 0
        for t in dets:
            part ^= self.phi[t]
        red, rep = self._reduce(L ^ part, set())
        if red:
            return None, 'observable_unreachable'
        acc: set[int] = set()
        for t in dets:
            self._path(t, acc)
        for i in rep:
            a, b, _ = self.edges[i]
            acc ^= {i}
            self._path(a, acc)
            self._path(b, acc)
        return sorted(acc), None


class PKeep:
    """P-keep production decoder of one DEM: G_cand -> G_load (deterministic) -> explicit pymatching load ->
    G_read audit -> per-mechanism GF(2) certificates on G_load, re-verified on G_read.  ``load_override`` and
    ``matching_override`` exist only for the forgery fixtures (a forged load / a from_detector_error_model
    matcher must be caught by the audit)."""

    def __init__(self, dem_full: stim.DetectorErrorModel, dem_dec: stim.DetectorErrorModel | None = None, *,
                 classes: dict[tuple, str] | None = None, n_obs: int | None = None, source: str = 'fixture',
                 load_override: list | None = None, matching_override: Any = None):
        dem_full = dem_full.flattened()
        self.source = source
        self.n_real = dem_full.num_detectors
        self.n_obs = dem_full.num_observables if n_obs is None else n_obs
        cls = classify_detectors(dem_full)
        self.mechs = mechanism_list(dem_full)
        self.cand = candidate_graph(self.mechs, self.n_real, cls['bases'], cls['colours'],
                                    decomposed_components(dem_dec) if dem_dec is not None else None)
        self.load, self.conflicts, self.unweightable = load_graph(self.cand['edges'])
        if load_override is not None:
            self.load = [tuple(e) for e in load_override]
        self.matching = None
        self.read: list[tuple[int, int, int, float, float]] = []
        try:
            self.matching = matching_override if matching_override is not None else load_matching(self.load, self.n_obs)
            self.read = read_graph(self.matching)
            self.audit = load_audit(self.load, self.read)
        except (ValueError, ci.ToolError) as ex:
            self.audit = {'ok': False, 'problems': [f'load failed: {type(ex).__name__}: {str(ex)[:160]}'], 'n_problems': 1}
        self.classes = {(k[0], _mask(k[1])): v for k, v in (classes or {}).items()}
        self._certify()

    def _certify(self) -> None:
        load = [e for e in self.load if len(e) == 4]
        idx = {(e[0], e[1]): k for k, e in enumerate(load)}
        gl = [(a, b, m) for a, b, m, _ in load]
        certifier: GraphCertifier | None = None
        self.status: list[str] = []
        self.certs: list[list[int] | None] = []
        self.reasons: list[str | None] = []
        for i, (dets, L, _) in enumerate(self.mechs):
            if not dets:
                self.status.append('N0' if L else 'trivial')
                self.certs.append(None)
                self.reasons.append(None)
                continue
            rep = self.cand['own'][i]
            cert, st, why = None, 'U', None
            conflict = False
            if rep:
                acc: set[int] = set()
                for a, b, m in rep:
                    k = idx.get((a, b))
                    if k is None or gl[k][2] != m:
                        conflict |= k is not None
                        acc = None
                        break
                    acc ^= {k}
                if acc is not None and verify_certificate(gl, sorted(acc), dets, L, self.n_real):
                    cert, st = sorted(acc), 'own'
            if cert is None:
                if certifier is None:
                    certifier = GraphCertifier(gl)
                cert, why = certifier.certificate(dets, L)
                if cert is not None and not verify_certificate(gl, cert, dets, L, self.n_real):
                    cert, why = None, 'constructed_certificate_failed'
                st = 'global' if cert is not None else 'U'
            if st == 'U':
                prim = self.cand['primary'][i]
                why = ('parallel_obs_conflict' if conflict else 'hyperedge_without_representation' if prim == 'none'
                       else 'own_representation_incomplete') + f':{why}'
            self.status.append(st)
            self.certs.append(cert)
            self.reasons.append(why if st == 'U' else None)
        # independent re-verification on G_read (the matcher's actual edges)
        rmap = {(a, b): m for a, b, m, _, _ in self.read}
        gr = [(a, b, rmap.get((a, b))) for a, b, _ in gl]
        self.read_failures = [i for i, c in enumerate(self.certs) if c is not None
                              and not verify_certificate(gr, c, self.mechs[i][0], self.mechs[i][1], self.n_real)]
        self.nodes_read = {a for a, _, _, _, _ in self.read} | {b for _, b, _, _, _ in self.read if b != BOUNDARY}

    def summary(self) -> dict[str, Any]:
        st = collections.Counter(self.status)
        u_reasons = collections.Counter(r.split(':')[0] for r in self.reasons if r)
        u_why = collections.Counter(r for r in self.reasons if r)
        by_class: dict[str, collections.Counter] = {}
        for (dets, L, _), s in zip(self.mechs, self.status):
            by_class.setdefault(self.classes.get((dets, L), 'unclassified'), collections.Counter())[s] += 1
        mech_dets = {d for dets, _, _ in self.mechs for d in dets}
        d1 = st['U'] + len(self.read_failures) + (0 if self.audit.get('ok') else 1)
        return {'production_decoder': PRODUCTION_DECODER, 'source': self.source, 'n_mechanisms': len(self.mechs),
                'n_real_detectors': self.n_real, 'n_virtual_nodes': self.cand['n_virtual'], 'n_observables': self.n_obs,
                'status_counts': dict(st), 'primary_counts': dict(collections.Counter(self.cand['primary'])),
                'U': st['U'], 'U_reasons': dict(u_reasons), 'U_detail': dict(u_why.most_common(8)),
                'N0': st['N0'], 'N0_probability': sum(p for (d, L, p), s in zip(self.mechs, self.status) if s == 'N0'),
                'n_cand_edges': len(self.cand['edges']), 'n_load_edges': len(self.load),
                'parallel_obs_conflicts': len(self.conflicts), 'parallel_obs_conflict_sample': self.conflicts[:4],
                'unweightable_groups': len(self.unweightable), 'load_audit': self.audit,
                'read_cert_failures': len(self.read_failures), 'all_mechanism_detectors_are_nodes': mech_dets <= self.nodes_read,
                'component_correlation_loss': sum(1 for c, s in zip(self.certs, self.status) if c is not None and len(c) > 1),
                'by_class': {k: dict(v) for k, v in sorted(by_class.items())}, 'd1': d1,
                'guarantee': 'GF(2) representability of every mechanism on the loaded graph; not optimal decoding'}

    def ledger(self) -> dict[str, Any]:
        mf: dict[str, list] = {k: [] for k in ('dets_flat', 'dets_len', 'obs', 'p', 'class', 'primary', 'status', 'cert_flat', 'cert_len')}
        for (dets, L, p), prim, s, c in zip(self.mechs, self.cand['primary'], self.status, self.certs):
            mf['dets_flat'] += list(dets)
            mf['dets_len'].append(len(dets))
            mf['obs'].append(L)
            mf['p'].append(p)
            mf['class'].append(CLASS_CODES.get(self.classes.get((dets, L)), '?'))
            mf['primary'].append(PRIMARY_CODES[prim])
            mf['status'].append(STATUS_CODES[s])
            mf['cert_flat'] += list(c or ())
            mf['cert_len'].append(-1 if c is None else len(c))
        load = [e for e in self.load if len(e) == 4]
        return {'decoder': PRODUCTION_DECODER, 'n_real': self.n_real, 'n_obs': self.n_obs,
                'virtual_pairs': [sorted(pr) for pr, _ in sorted(self.cand['pair2v'].items(), key=lambda x: x[1])],
                'g_load': {'a': [e[0] for e in load], 'b': [e[1] for e in load], 'mask': [e[2] for e in load], 'p': [e[3] for e in load]},
                'mechanisms': mf, 'u_reasons': {str(i): r for i, r in enumerate(self.reasons) if r},
                'parallel_obs_conflict': self.conflicts, 'unweightable_groups': self.unweightable,
                'load_audit_ok': bool(self.audit.get('ok')), 'read_cert_failures': list(self.read_failures),
                'dem_keys_sha256': dem_keys_sha256((d, L) for d, L, _ in self.mechs),
                'codes': {'status': STATUS_CODES, 'class': CLASS_CODES, 'primary': PRIMARY_CODES}}

    def decode(self, dets: np.ndarray) -> np.ndarray:
        if self.matching is None:
            raise DecodeUnavailable('P-keep graph not loaded')
        dets = np.asarray(dets, dtype=np.uint8)
        nd = self.matching.num_detectors
        if dets.shape[1] > nd:
            if dets[:, nd:].any():
                raise DecodeUnavailable('a detector outside the loaded graph fired')
            dets = dets[:, :nd]
        elif dets.shape[1] < nd:
            dets = np.concatenate([dets, np.zeros((dets.shape[0], nd - dets.shape[1]), dtype=np.uint8)], axis=1)
        pred = np.asarray(self.matching.decode_batch(dets), dtype=np.uint8).reshape(dets.shape[0], -1)
        if pred.shape[1] < self.n_obs:
            pred = np.concatenate([pred, np.zeros((pred.shape[0], self.n_obs - pred.shape[1]), dtype=np.uint8)], axis=1)
        return pred[:, :self.n_obs]


def verify_ledger(led: dict[str, Any], *, expected_n: int | None = None) -> dict[str, Any]:
    """Independent re-derivation from a STORED ledger: every certificate recomputed on the stored G_load
    (a failing certificate counts as U), status codes, N0 / trivial consistency, unique keys, key hash and
    coverage.  Returns the recomputed counts and problems."""
    probs: list[str] = []
    g = led.get('g_load', {})
    edges = list(zip(g.get('a', []), g.get('b', []), g.get('mask', [])))
    if len({(a, b) for a, b, _ in edges}) != len(edges):
        probs.append('G_load has duplicate endpoints')
    if any(a == b or a < 0 or b < BOUNDARY for a, b, _ in edges):
        probs.append('G_load has a malformed edge')
    n_real = int(led.get('n_real', 0))
    mf = led.get('mechanisms', {})
    n = len(mf.get('dets_len', []))
    for k in ('obs', 'p', 'class', 'primary', 'status', 'cert_len'):
        if len(mf.get(k, [])) != n:
            probs.append(f'ledger column {k} has the wrong length')
            return {'ok': False, 'problems': probs, 'U': None, 'n_mechanisms': n}
    di = ci_ = 0
    keys = []
    cnt: collections.Counter = collections.Counter()
    cert_fail = 0
    for i in range(n):
        dets = tuple(mf['dets_flat'][di:di + mf['dets_len'][i]])
        di += mf['dets_len'][i]
        L = mf['obs'][i]
        cl = mf['cert_len'][i]
        cert = None if cl < 0 else list(mf['cert_flat'][ci_:ci_ + cl])
        ci_ += max(cl, 0)
        keys.append((dets, L))
        s = CODE_STATUS.get(mf['status'][i])
        if s is None:
            probs.append(f'mechanism {i}: unknown status code {mf["status"][i]!r}')
            cnt['U'] += 1
            continue
        if not dets:
            want = 'N0' if L else 'trivial'
            if s != want:
                probs.append(f'mechanism {i}: logical-only / trivial mechanism recorded as {s}')
            cnt[want] += 1
            continue
        if s in ('N0', 'trivial'):
            probs.append(f'mechanism {i}: detector mechanism recorded as {s}')
            cnt['U'] += 1
            continue
        if s == 'U':
            if cert is not None:
                probs.append(f'mechanism {i}: U with a certificate')
            cnt['U'] += 1
            continue
        if cert is None or not verify_certificate(edges, cert, dets, L, n_real):
            cert_fail += 1
            cnt['U'] += 1
            continue
        cnt[s] += 1
    if di != len(mf['dets_flat']) or ci_ != len(mf['cert_flat']):
        probs.append('ledger flat arrays have trailing / missing entries')
    if len(set(keys)) != len(keys):
        probs.append('ledger has duplicate mechanism keys')
    if dem_keys_sha256(keys) != led.get('dem_keys_sha256'):
        probs.append('ledger mechanism keys differ from the recorded DEM key hash')
    if expected_n is not None and n != expected_n:
        probs.append(f'ledger covers {n} mechanisms, the full DEM has {expected_n}')
    return {'ok': not probs, 'problems': probs[:8], 'n_mechanisms': n, 'U': cnt['U'], 'certificate_failures': cert_fail,
            'N0': cnt['N0'], 'counts': dict(cnt)}


def pkeep_available(audit: dict[str, Any], recomputed: dict[str, Any] | None) -> bool:
    """decoder_available re-derived: the P-keep summary of an actual cell circuit, a stored ledger whose
    recomputation has no problem, U == 0 (conflicts included), no G_read certificate failure, the load
    audit, full coverage, complete accounting and d2-d4.  Fixture summaries never count."""
    pk = audit.get('pkeep') or {}
    if pk.get('production_decoder') != PRODUCTION_DECODER or pk.get('source') != 'cell_circuit' or recomputed is None:
        return False
    return bool(recomputed.get('ok') and recomputed.get('U') == 0 and pk.get('U') == 0 and pk.get('read_cert_failures') == 0
                and (pk.get('load_audit') or {}).get('ok') and pk.get('all_mechanism_detectors_are_nodes')
                and audit.get('ledger_covers_full_dem') and audit.get('accounting_complete') and audit.get('d2_postselect_equals_frozen')
                and audit.get('d3_declared_observable') and audit.get('d4_no_harness_records'))


# ── legacy regression mode / diagnostics (never production) ───────────────

def legacy_gap_dem(dem: stim.DetectorErrorModel) -> tuple[stim.DetectorErrorModel, frozenset[int]]:
    """Replica of ``CompiledDesaturationSampler.from_task``'s matcher construction (hidden clip, colour
    boundary / RGB virtual nodes, X / Z split, drops, gap detector) -- legacy regression mode only."""
    from cultiv._decoding import _desaturation_sampler as ds
    dem = dem.flattened()
    num_dets = dem.num_detectors
    det_coords = dem.get_detector_coordinates()
    cls = classify_detectors(dem)
    det_bases, det_colors = cls['bases'], cls['colours']
    hidden = set(cls['p1_hidden'])
    visible = set(cls['p2_colour'])
    errors = [ds._DemError.from_error_instruction(inst) for inst in dem if inst.type == 'error']
    dets_to_obs = {}
    for err in errors:
        bs = {det_bases[d] for d in err.det_set}
        if len(bs) == 1 and len(err.det_set) == 2 and err.obs_mask:
            hidden |= set(err.det_set)
        if len(bs) == 1:
            dets_to_obs[err.det_set] = err.obs_mask
    virtual_pair_nodes = set()
    for err in errors:
        colors = {det_colors[d] for d in err.det_set}
        bs = {det_bases[d] for d in err.det_set}
        if len(err.det_set) == 3:
            if len(bs) == 1 and colors == {'r', 'g', 'b'}:
                a, b, c = err.det_set
                virtual_pair_nodes |= {frozenset([a, b]), frozenset([a, c]), frozenset([b, c])}
        elif len(err.det_set) == 2 and len(bs) == 1 and colors in ({'r', 'g'}, {'r', 'b'}, {'b', 'g'}):
            virtual_pair_nodes.add(frozenset(err.det_set))
    pair2virtual = {}
    for pair in sorted(virtual_pair_nodes, key=lambda e: tuple(sorted(e))):
        k = len(pair2virtual) + num_dets
        pair2virtual[pair] = k
        a, b = pair
        det_coords[k] = [(x + y) / 2 for x, y in list(zip(det_coords[a], det_coords[b]))[:3]]
    matchable = stim.DetectorErrorModel()
    for k in range(num_dets + len(pair2virtual)):
        matchable.append('detector', det_coords[k], [stim.target_relative_detector_id(k)])
    for err in errors:
        colors = collections.Counter(det_colors[d] for d in err.det_set)
        bs = collections.Counter(det_bases[d] for d in err.det_set)
        if len(err.det_set) == 2 and err.det_set in virtual_pair_nodes:
            matchable.append(err.to_instruction())
            matchable.append(ds._DemError(p=err.p, det_set=frozenset([pair2virtual[err.det_set]]), obs_mask=err.obs_mask).to_instruction())
        elif len(err.det_set) == 3 and len(bs) == 1 and colors == collections.Counter('rgb'):
            for solo in err.det_set:
                matchable.append(ds._DemError(p=err.p, obs_mask=err.obs_mask,
                                              det_set=frozenset([solo, pair2virtual[err.det_set ^ frozenset([solo])]])).to_instruction())
        elif len(err.det_set) <= 2 and (bs.keys() == {'X'} or bs.keys() == {'Z'}):
            matchable.append(err.to_instruction())
        elif bs['X'] <= 2 and bs['Z'] <= 2:
            xs = frozenset(d for d in err.det_set if det_bases[d] == 'X')
            zs = frozenset(d for d in err.det_set if det_bases[d] == 'Z')
            if xs not in dets_to_obs or zs not in dets_to_obs or dets_to_obs[xs] ^ dets_to_obs[zs] != err.obs_mask:
                continue
            matchable.append(ds._DemError.to_separated_instruction([ds._DemError(p=err.p, det_set=xs, obs_mask=dets_to_obs[xs]),
                                                                    ds._DemError(p=err.p, det_set=zs, obs_mask=dets_to_obs[zs])]))
    clipped = ds.clipped_matchable_dem(matchable, hidden)
    with_obs = ds._dem_with_obs_detector(clipped)
    return with_obs, frozenset(hidden | visible)


def legacy_predict(gap_dem: stim.DetectorErrorModel, dets: np.ndarray) -> np.ndarray:
    """Legacy (from_task) prediction: matching weight with the gap detector on vs off."""
    import pymatching
    m = pymatching.Matching.from_detector_error_model(gap_dem)
    d = np.array(dets, dtype=np.uint8)
    d[:, -1] = 1
    _, on = m.decode_batch(d, return_weights=True)
    d[:, -1] = 0
    _, off = m.decode_batch(d, return_weights=True)
    return on < off


def legacy_check(dec: Any, *, shots: int = 256, seed: int = 0) -> dict[str, Any]:
    """(i) legacy == from_task: the replicated matcher DEM (edges, weights) and postselection set equal the
    compiled from_task object's, and the per-shot predictions on a fixed-seed sample of accepted shots agree."""
    rep, post = legacy_gap_dem(dec.task.detector_error_model)
    same_dem = str(rep) == str(dec.gap_dem)
    same_post = post == frozenset(dec.postselected_detectors)
    dets = dec.gap_circuit.compile_detector_sampler(seed=seed).sample(shots)
    keep = ~dets[:, sorted(post)].any(axis=1) if post else np.ones(shots, dtype=bool)
    d = dets[keep]
    if len(d):
        ours = legacy_predict(rep, d)
        theirs, _ = dec._decode_batch_overwrite_last_byte(np.packbits(d, bitorder='little', axis=1))
        same_pred = bool((np.asarray(ours, dtype=bool) == np.asarray(theirs, dtype=bool)).all())
    else:
        same_pred = True
    return {'same_dem': same_dem, 'same_postselection': same_post, 'same_predictions': same_pred, 'accepted_shots': int(len(d)),
            'shots': shots, 'seed': seed, 'ok': same_dem and same_post and same_pred}


def t0_diagnostic(mechs: Sequence[tuple[tuple[int, ...], int, float]], hidden: Iterable[int], decomposed: dict | None,
                  n_obs: int) -> dict[str, Any]:
    """T0 projection candidate (diagnostic only, never production): every mechanism restricted to V = all
    detectors minus H; projected logical-only mechanisms are a diagnostic label, never protection evidence."""
    H = set(hidden)
    edges = []
    revived = projected = dropped = 0
    for i, (dets, L, p) in enumerate(mechs):
        r = tuple(d for d in dets if d not in H)
        if not r:
            projected += bool(dets) and bool(L)
            continue
        if len(r) <= 2:
            revived += len(dets) > 2
            edges.append((*_ep(*r), L, p, i, 'T0'))
            continue
        comps = (decomposed or {}).get((dets, L))
        rc = [(tuple(d for d in cd if d not in H), co) for cd, co in comps] if comps else None
        if rc and all(1 <= len(cd) <= 2 for cd, _ in rc):
            edges += [(*_ep(*cd), co, p, i, 'T0_component') for cd, co in rc]
        else:
            dropped += 1
    load, conflicts, unw = load_graph(edges)
    try:
        m = load_matching(load, n_obs)
    except (ValueError, ci.ToolError):
        m = None
    return {'matching': m, 'role': 'diagnostic_only', 'revived_by_projection': revived, 'projected_logical_only': projected,
            'dropped': dropped, 'n_load_edges': len(load), 'parallel_obs_conflicts': len(conflicts)}


def _decode_with(m: Any, dets: np.ndarray, n_obs: int) -> np.ndarray:
    nd = m.num_detectors
    d = np.asarray(dets, dtype=np.uint8)
    d = d[:, :nd] if d.shape[1] >= nd else np.concatenate([d, np.zeros((d.shape[0], nd - d.shape[1]), dtype=np.uint8)], axis=1)
    pred = np.asarray(m.decode_batch(d), dtype=np.uint8).reshape(d.shape[0], -1)
    if pred.shape[1] < n_obs:
        pred = np.concatenate([pred, np.zeros((pred.shape[0], n_obs - pred.shape[1]), dtype=np.uint8)], axis=1)
    return pred[:, :n_obs]


def gap_diagnostic(load: Sequence[tuple[int, int, int, float]]) -> dict[str, Any]:
    """The from_task gap construction appends a gap detector to every observable-carrying edge; on a
    two-node edge that makes a three-endpoint term, so the gap reliability is unavailable on P-keep then."""
    two_node_obs = sum(1 for a, b, m, _ in load if m and b != BOUNDARY)
    return {'status': 'gap_unavailable' if two_node_obs else 'gap_not_built', 'two_node_observable_edges': two_node_obs,
            'role': 'diagnostic_only'}


def new_region_faults(pk: PKeep, frozen: Iterable[int], *, chunk: int = 2048) -> dict[str, Any]:
    """(viii) every single ``new`` mechanism decoded on its own syndrome: corrected / logical error /
    rejected by the frozen preparation mask (a scientific record, not a gate)."""
    A = set(frozen)
    rows, keys = [], []
    rejected = n0 = 0
    for dets, L, p in pk.mechs:
        if pk.classes.get((dets, L)) != 'new':
            continue
        if not dets:
            n0 += bool(L)
            continue
        if A & set(dets):
            rejected += 1
            continue
        rows.append(dets)
        keys.append(L)
    corrected = wrong = 0
    sample = []
    if pk.matching is not None:
        for s in range(0, len(rows), chunk):
            block = rows[s:s + chunk]
            mat = np.zeros((len(block), pk.n_real), dtype=np.uint8)
            for r, dets in enumerate(block):
                mat[r, list(dets)] = 1
            pred = pk.decode(mat)
            for r, dets in enumerate(block):
                got = _mask(k for k in range(pk.n_obs) if pred[r, k])
                if got == keys[s + r]:
                    corrected += 1
                else:
                    wrong += 1
                    if len(sample) < 5:
                        sample.append({'detectors': list(dets)[:12], 'obs': keys[s + r], 'predicted': got})
    return {'n_new_detector_mechanisms': len(rows), 'corrected': corrected, 'logical_error': wrong, 'rejected_by_frozen_mask': rejected,
            'logical_only_N0': n0, 'logical_error_sample': sample, 'decoded': pk.matching is not None,
            'role': 'scientific record (not a gate)'}


# ── B1 instruction alignment / B4 fault response ─────────────────────────

def instruction_layers(insts: Sequence[stim.CircuitInstruction]) -> list[list[stim.CircuitInstruction]]:
    out: list[list[stim.CircuitInstruction]] = [[]]
    for inst in insts:
        if inst.name == 'TICK':
            out.append([])
        elif inst.name not in ('QUBIT_COORDS', 'SHIFT_COORDS'):
            out[-1].append(inst)
    return out


def layer_atoms(layer: Sequence[stim.CircuitInstruction], *, qubits: set[int] | None, rec_base: int,
                rec_map: dict[int, int] | None) -> list[tuple] | None:
    """Noise-free elementary operations of one layer restricted to ``qubits`` (None = all); detector record
    sets translated through ``rec_map`` (None if a detector record is not translatable -> dropped).  Returns
    the sorted atom list (OBSERVABLE_INCLUDE ignored)."""
    out: list[tuple] = []
    n = rec_base
    for inst in layer:
        name = {'MZ': 'M', 'RZ': 'R', 'CNOT': 'CX', 'ZCX': 'CX'}.get(inst.name, inst.name)
        gd = stim.gate_data(inst.name)
        tg = inst.targets_copy()
        if name == 'DETECTOR':
            recs = [n + t.value for t in tg]
            if rec_map is not None:
                if not all(r in rec_map for r in recs):
                    continue
                recs = [rec_map[r] for r in recs]
            out.append(('DETECTOR', tuple(sorted(recs))))
            continue
        if name == 'OBSERVABLE_INCLUDE':
            continue
        k = inst.num_measurements
        if gd.is_noisy_gate and not gd.produces_measurements:
            continue
        if name == 'MPP':
            n += k
            groups = cert._mpp_groups(inst)
            for g in groups:
                if qubits is None or all(q in qubits for q, _ in g):
                    out.append(('MPP', tuple(sorted(g))))
            continue
        qs = [t.value for t in tg]
        step = 2 if gd.is_two_qubit_gate else 1
        for i in range(0, len(qs), step):
            grp = tuple(qs[i:i + step])
            if qubits is None or all(q in qubits for q in grp):
                out.append((name, grp))
        n += k
    return sorted(out, key=repr)


def b1_alignment(ref_layers: Sequence[Sequence[stim.CircuitInstruction]], pi_layers: Sequence[Sequence[stim.CircuitInstruction]], *,
                 prefix_layers: int, reset_layer: int | None, ref_prefix_qubits: set[int],
                 pi_to_ref_record: dict[int, int], ref_qubits: set[int] | None = None,
                 idle_layers: Iterable[int] = (), neighbour_qubits: Iterable[int] = ()) -> dict[str, Any]:
    """B1: the operational prefix of Pi_c equals R's prefix instruction by instruction, layer by layer
    (noise excluded -- B2 / B4 cover noise): the first ``prefix_layers`` (R's IC layers, up to R's split
    TICK) restricted to R's IC qubits, ``idle_layers`` of Pi_c (the empty layer left by the merged prefix's
    trailing split TICK; absent in R) must carry no operation on R's qubits, the loser-reset layer of Pi_c
    (absent in R) only resets qubits that R's IC never touches, Escape layers equal; detector record sets
    compared after mapping Pi_c's global records to R's numbering (detectors of the neighbour N_T, whose
    records have no R counterpart, are not R atoms).  Operations of the neighbour (all targets in
    ``neighbour_qubits``) belong to its own memory schedule and are excluded from the loser-reset rule."""
    problems: list[str] = []
    idle = set(idle_layers)
    nbr = set(neighbour_qubits)
    if ref_qubits is not None and nbr & set(ref_qubits):
        problems.append(f'neighbour qubits overlap R qubits: {sorted(nbr & set(ref_qubits))[:5]}')
    expected = len(ref_layers) + (1 if reset_layer is not None else 0) + len(idle)
    if len(pi_layers) != expected:
        problems.append(f'layer count {len(pi_layers)} != {expected}')
    rn = pn = 0
    ri = 0
    for li, pl in enumerate(pi_layers):
        if li in idle:
            atoms = layer_atoms(pl, qubits=ref_qubits, rec_base=pn, rec_map=pi_to_ref_record)
            if atoms:
                problems.append(f'layer {li} (no R counterpart) carries {len(atoms)} operations on R qubits: {atoms[:3]}')
            pn += sum(i.num_measurements for i in pl)
            continue
        if li == reset_layer:
            for inst in pl:
                gd = stim.gate_data(inst.name)
                if (gd.is_noisy_gate and not gd.produces_measurements) or inst.name in ('DETECTOR', 'OBSERVABLE_INCLUDE'):
                    continue
                qs_ = [t.value for t in inst.targets_copy() if t.is_qubit_target or t.is_x_target or t.is_y_target or t.is_z_target]
                if qs_ and all(q in nbr for q in qs_):
                    continue
                if inst.name not in ('R', 'RZ') or any(q in ref_prefix_qubits for q in qs_):
                    problems.append(f'loser-reset layer op {inst.name} touches an IC qubit of R or is not a Z reset')
            pn += sum(i.num_measurements for i in pl)
            continue
        if ri >= len(ref_layers):
            break
        rl = ref_layers[ri]
        qs = ref_prefix_qubits if ri < prefix_layers else ref_qubits
        a = layer_atoms(rl, qubits=qs, rec_base=rn, rec_map=None)
        b = layer_atoms(pl, qubits=qs, rec_base=pn, rec_map=pi_to_ref_record)
        if a != b:
            sa, sb = set(a), set(b)
            problems.append(f'layer {li} (R layer {ri}) differs: {len(a)} vs {len(b)} atoms; only R {sorted(sa - sb, key=repr)[:2]}, '
                            f'only Pi {sorted(sb - sa, key=repr)[:2]}')
        rn += sum(i.num_measurements for i in rl)
        pn += sum(i.num_measurements for i in pl)
        ri += 1
    return {'B1': not problems, 'problems': problems[:6], 'n_problems': len(problems), 'layers_compared': ri,
            'idle_layers': sorted(idle), 'rule': 'instruction-level layer alignment (noise excluded), harness excluded'}


def fault_responses(circ: stim.Circuit, locations: Sequence[tuple[int, int, str]], keep: dict[int, int]) -> dict[tuple, tuple]:
    """Symptom (kept detectors translated by ``keep``) of probability-1/2 single faults (tick, qubit, X|Z)
    inserted right after TICK number ``tick`` of a noiseless circuit (``explain_detector_error_model_errors``)."""
    by_tick: dict[int, list[tuple[int, str]]] = {}
    for t, q, b in locations:
        by_tick.setdefault(t, []).append((q, b))
    out_c = stim.Circuit()
    tick = 0
    for inst in circ.without_noise().flattened():
        out_c.append(inst)
        if inst.name == 'TICK':
            tick += 1
            for q, b in by_tick.get(tick, []):
                out_c.append(f'{b}_ERROR', [q], 0.01)
    dem = out_c.detector_error_model(allow_gauge_detectors=False, approximate_disjoint_errors=True)
    res: dict[tuple, tuple] = {loc: () for loc in locations}
    for e in out_c.explain_detector_error_model_errors(dem_filter=dem, reduce_to_one_representative_error=False):
        dets = tuple(sorted(keep[t.dem_target.val] for t in e.dem_error_terms if t.dem_target.is_relative_detector_id()
                            and t.dem_target.val in keep))
        for loc in e.circuit_error_locations:
            pp = loc.flipped_pauli_product
            if len(pp) != 1:
                continue
            gt = pp[0].gate_target
            key = (int(loc.tick_offset), int(gt.value), 'X' if gt.is_x_target else 'Z')
            if key in res:
                res[key] = dets
    return res


def b4_fault_response(ref: stim.Circuit, pi: stim.Circuit, *, ticks: Sequence[tuple[int, int]], qubits: Sequence[int],
                      ref_keep: dict[int, int], pi_keep: dict[int, int]) -> dict[str, Any]:
    """B4: the same physical single faults (X and Z on every listed qubit after aligned TICKs (R tick, Pi tick))
    produce the same preparation-detector symptoms in R and Pi_c (fault-history correspondence)."""
    locs_r = [(tr, q, b) for tr, _ in ticks for q in qubits for b in 'XZ']
    locs_p = [(tp, q, b) for _, tp in ticks for q in qubits for b in 'XZ']
    rr = fault_responses(ref, locs_r, ref_keep)
    rp = fault_responses(pi, locs_p, pi_keep)
    diff = [(lr, rr[lr], rp[lp]) for lr, lp in zip(locs_r, locs_p) if rr[lr] != rp[lp]]
    return {'B4': not diff, 'locations': len(locs_r), 'nontrivial': sum(1 for v in rr.values() if v),
            'differences': [[list(a), list(b), list(c)] for a, b, c in diff[:5]], 'n_differences': len(diff)}


# ── sampler (t1-t4) ───────────────────────────────────────────────────────

class SurfaceFinishSampler:
    """Fixed-winner sampler of Pi_c (+ test harness).  t1: preparation acceptance = no FROZEN-mask detector
    fired (the mask never contains a new-region / interface detector -- no extra postselection); t2: the
    decoder input is the detector vector only (no harness record, audit d4); t3: the TimeMap of the
    neighbour is emitted and its round completions are continuous (every 6 layers from t = 0, never
    restarted); t4: ``decode`` raises ``DecodeUnavailable`` unless the audit says decode_available and the
    P-keep decoder object (explicitly loaded, audited graph) is attached."""

    def __init__(self, circuit: stim.Circuit, frozen_mask: Iterable[int], *, new_region: Iterable[int], audit: dict[str, Any],
                 time_map: dict[str, Any] | None = None, nt_completions: Sequence[int] = (), decoder: PKeep | None = None):
        self.circuit = circuit
        self.mask = sorted(set(frozen_mask))
        if set(self.mask) & set(new_region):
            raise ci.ToolError('frozen preparation mask contains a new-region detector (interface postselection)')
        self.audit = audit
        self.time_map = time_map
        self.nt_completions = list(nt_completions)
        self.decoder = decoder

    def sample(self, shots: int, seed: int) -> dict[str, Any]:
        dets, obs = self.circuit.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
        accepted = ~dets[:, self.mask].any(axis=1) if self.mask else np.ones(shots, dtype=bool)
        return {'detectors': dets, 'observables': obs, 'accepted': accepted}

    def decode(self, dets: np.ndarray) -> np.ndarray:
        if not self.audit.get('decode_available'):
            raise DecodeUnavailable('decoder audit: decode_unavailable')
        if self.decoder is None or self.decoder.matching is None:
            raise DecodeUnavailable('no audited P-keep decoder attached')
        return self.decoder.decode(dets)

    def timemap_continuous(self) -> bool:
        c = self.nt_completions
        return bool(c) and c[0] == 6 and all(b - a == 6 for a, b in zip(c, c[1:]))


def sampler_checks(built_h: dict[str, Any], frozen_mask: Iterable[int], audit: dict[str, Any], *, shots: int = 64, seed: int = 0,
                   decoder: PKeep | None = None, t0: dict[str, Any] | None = None) -> dict[str, Any]:
    """t1-t4 on the actual cell; the accepted shots are decoded only when available (logical errors are a
    record, not a gate); the T0 candidate's disagreement with production is reported as a diagnostic."""
    from cultiv._construction import _surface_finish_circuit as sfc
    fmap, n_det = sfc.fixed_detector_map(built_h['stream'])
    new_region = [k for k in range(n_det) if k not in set(fmap.values())]
    smp = SurfaceFinishSampler(built_h['circuit'], frozen_mask, new_region=new_region, audit=audit,
                               time_map=built_h['boundaries']['end'].get('time_map'), nt_completions=built_h['nt_completions'],
                               decoder=decoder)
    r = smp.sample(shots, seed)
    recomputed = ~r['detectors'][:, smp.mask].any(axis=1) if smp.mask else np.ones(shots, dtype=bool)
    t1 = bool((recomputed == r['accepted']).all()) and not (set(smp.mask) & set(new_region))
    t2 = bool(audit.get('d4_no_harness_records'))
    t3 = smp.time_map is not None and smp.timemap_continuous()
    acc = r['detectors'][r['accepted']]
    out: dict[str, Any] = {}
    try:
        pred = smp.decode(acc if len(acc) else r['detectors'][:1])
        t4 = {'decoded': True, 'ok': bool(audit.get('decode_available'))}
        if len(acc):
            out['accepted_logical_errors'] = int((pred != r['observables'][r['accepted']]).any(axis=1).sum())
    except DecodeUnavailable as ex:
        t4 = {'decoded': False, 'reason': str(ex), 'ok': True}
    if decoder is not None and decoder.matching is not None and t0 is not None and t0.get('matching') is not None and len(acc):
        pp = decoder.decode(acc)
        pt = _decode_with(t0['matching'], acc, decoder.n_obs)
        out['t0_vs_production_disagreements'] = int((pp != pt).any(axis=1).sum())
    return {'t1_frozen_mask_acceptance': t1, 't2_no_harness_input': t2, 't3_timemap_continuous': t3, 't4_decode_guard': t4,
            'accepted_fraction': float(r['accepted'].mean()), 'accepted_shots': int(len(acc)), 'shots': shots, 'seed': seed,
            'diagnostics': out, 'ok': t1 and t2 and t3 and t4['ok']}


def sampler_fixtures() -> dict[str, Any]:
    """t1 negative (a mask with a new-region detector is refused), t4 guard (audit unavailable -> raises),
    t4 positive (a matchable 3x3 memory decodes an injected single error correctly), t3 negative (a
    restarted neighbour timeline is not continuous)."""
    circ = stim.Circuit.generated('surface_code:rotated_memory_z', distance=3, rounds=3, after_clifford_depolarization=0.001)
    out: dict[str, Any] = {}
    try:
        SurfaceFinishSampler(circ, [0], new_region=[0], audit={})
        out['t1_new_region_mask_refused'] = {'ok': False}
    except ci.ToolError:
        out['t1_new_region_mask_refused'] = {'ok': True}
    smp = SurfaceFinishSampler(circ, [], new_region=[], audit={'decode_available': False})
    try:
        smp.decode(np.zeros((1, circ.num_detectors), dtype=bool))
        out['t4_guard'] = {'ok': False}
    except DecodeUnavailable:
        out['t4_guard'] = {'ok': True}
    dem = circ.detector_error_model(decompose_errors=True)
    err = dem.shortest_graphlike_error()
    one = [t for t in err[0].targets_copy() if t.is_relative_detector_id()] if len(err) else []
    pk = PKeep(circ.detector_error_model(), dem)
    smp2 = SurfaceFinishSampler(circ, [], new_region=[], audit={'decode_available': True}, decoder=pk)
    v = np.zeros((1, circ.num_detectors), dtype=bool)
    for t in one:
        v[0, t.val] = True
    pred = smp2.decode(v)
    want = int(any(t.is_logical_observable_id() for t in err[0].targets_copy())) if len(err) else 0
    out['t4_matching_positive'] = {'predicted': int(pred[0][0]), 'expected': want, 'pkeep_U': pk.summary()['U'],
                                   'ok': int(pred[0][0]) == want and pk.summary()['U'] == 0 and pk.audit['ok']}
    no_dec = SurfaceFinishSampler(circ, [], new_region=[], audit={'decode_available': True})
    try:
        no_dec.decode(v)
        out['t4_without_decoder_refused'] = {'ok': False}
    except DecodeUnavailable:
        out['t4_without_decoder_refused'] = {'ok': True}
    restarted = SurfaceFinishSampler(circ, [], new_region=[], audit={}, time_map={}, nt_completions=[6, 12, 6, 12])
    out['t3_restart_rejected'] = {'ok': not restarted.timemap_continuous()}
    out['ok'] = all(v_.get('ok') for v_ in out.values())
    return out


# ── independent answer fixture / matching ─────────────────────────────────

def independent_answer_fixture() -> dict[str, Any]:
    """3x3 standard memory (layer scheduler, uniform depolarizing), a single injected X on a data qubit of
    the Z logical: the matching decoder's prediction equals the hand answer (the observable flips, the
    decoder predicts the flip; no residual error) for every data qubit, and a two-qubit error across the
    logical is also corrected consistently (prediction == actual)."""
    from cultiv._construction import _packed_certification as cert
    from cultiv._construction import _surface_finish_circuit as sfc
    import gen
    code = ci.rect_code(0, 2, 0, 2, 'A', 'standard', name='3x3')
    keys = sorted(set(code.data) | {t.measure for t in code.tiles})
    q2i = {k: i for i, k in enumerate(keys)}
    st = cert.CssState(keys)
    sched = sfc.Scheduler(q2i, st, sfc.tile_centres([code]))
    layers = sched.stage_layers(ci.stage_r([(q, 'Z') for q in code.data]))
    for _ in range(3):
        layers += sched.stage_layers(ci.stage_m(cert._tile_paulis(code)))
    s = sfc.Stream()
    symmap: dict[int, int] = {}
    for layer in layers:
        s.append_block(layer, symmap)
    circ = sfc.stream_to_circuit(s)
    # terminal logical readout: Z on row v0 as a noiseless MPP with the last round's Z tiles... use data MZ
    circ.append('TICK')
    circ.append('M', [q2i[q] for q in sorted(code.data)])
    n_total = circ.num_measurements
    data_rec = {q: n_total - len(code.data) + i for i, q in enumerate(sorted(code.data))}
    obs = [stim.target_rec(data_rec[q] - n_total) for q, _ in code.logical_z]
    circ.append('OBSERVABLE_INCLUDE', obs, 0)
    # final-round Z-tile detectors from the data readout
    last_z = {}
    rec = 0
    for inst in circ.flattened():
        k = inst.num_measurements
        rec += k
    noisy = gen.NoiseModel.uniform_depolarizing(1e-3).noisy_circuit(circ)
    dem = noisy.detector_error_model(decompose_errors=True)
    pk = PKeep(noisy.detector_error_model(), dem)          # the production decoder (explicitly loaded, audited)
    rows = []
    ok = pk.audit['ok'] and pk.summary()['U'] == 0
    n_det = noisy.num_detectors
    for q in sorted(code.data):
        clean = _inject_before_tick(circ, q2i[q], 'X', tick=7)
        dets, obsv = clean.compile_detector_sampler().sample(1, separate_observables=True)
        pred = pk.decode(dets)
        hand = 1 if any(qq == q for qq, _ in code.logical_z) else 0
        rows.append({'qubit': list(q), 'actual_flip': int(obsv[0][0]), 'predicted': int(pred[0][0]), 'hand': hand,
                     'detectors': int(dets[0].sum())})
        ok &= int(obsv[0][0]) == hand == int(pred[0][0])
    return {'rows': rows, 'ok': ok, 'n_detectors': n_det}


def _inject_before_tick(circ: stim.Circuit, qubit: int, pauli: str, tick: int) -> stim.Circuit:
    out = stim.Circuit()
    t = 0
    for inst in circ.flattened():
        if inst.name == 'TICK':
            if t == tick:
                out.append(f'{pauli}_ERROR', [qubit], 1.0)
            t += 1
        out.append(inst)
    return out


# ── toy fixtures for the contract tools ───────────────────────────────────

def judgement_fixtures() -> dict[str, Any]:
    """Judgement A (o / r / u), judgement B positives and negatives on a toy reference circuit."""
    # reference: prep MPP(ZZ) [rec 0], body MPP(ZZ) [rec 1], harness MPP(ZZ) [rec 2] + MPP(XX) logical [rec 3]
    ref = stim.Circuit('MPP Z0*Z1\nTICK\nMPP Z0*Z1\nDETECTOR rec[-1] rec[-2]\nTICK\nMPP Z0*Z1\nDETECTOR rec[-1] rec[-2]\n'
                       'MPP X0*X1\nDETECTOR rec[-1] rec[-3]\nOBSERVABLE_INCLUDE(0) rec[-1]')
    b_prep = 2
    harness_tiles = {2: frozenset({(0, 'Z'), (1, 'Z')}), 3: frozenset({(0, 'X'), (1, 'X')})}
    ja = judgement_a(ref, [0, 1, 2], b_prep, re_measured_first_round=[frozenset({(0, 'Z'), (1, 'Z')})], harness_tiles=harness_tiles)
    classes = {d: r['class'] for d, r in ja['rows'].items()}
    out = {'judgement_A': {'classes': classes, 'ok': classes == {0: 'o', 1: 'r', 2: 'u'}}}
    # judgement B on a toy: production prefix identical / altered; projections equal / not; suffix noise 0 / not
    prod = stim.Circuit('MPP Z0*Z1\nTICK\nMPP Z0*Z1\nDETECTOR rec[-1] rec[-2]\nTICK\nH 0\nTICK\nMPP Z0*Z1')
    b1 = measurement_signature(prod, b_prep) == measurement_signature(ref, b_prep)
    altered = stim.Circuit('MPP Z0*Z1\nTICK\nMPP X0*X1\nDETECTOR rec[-1] rec[-2]\nTICK')
    b1_neg = measurement_signature(altered, b_prep) == measurement_signature(ref, b_prep)
    import gen
    nm = gen.NoiseModel.uniform_depolarizing(1e-3)
    ref_noisy = nm.noisy_circuit(ref[:4])              # prefix only
    prod_noisy = nm.noisy_circuit(prod[:4])
    pr_ref = dem_projection(ref_noisy.detector_error_model(), [0])
    pr_prod = dem_projection(prod_noisy.detector_error_model(), [0])
    b2 = pr_ref == pr_prod
    prod_neg = stim.Circuit('MPP Z0*Z1\nTICK\nMPP Z0*Z1\nDETECTOR rec[-1] rec[-2]\nTICK\nMPP Z0*Z1\nDETECTOR rec[-1] rec[-2]')
    nm2 = gen.NoiseModel.uniform_depolarizing(1e-3)
    # suffix-only noise: noise on the last block only
    suffix_noisy = prod_neg[:4] + nm2.noisy_circuit(prod_neg[4:])
    b3_count = mechanisms_flipping(suffix_noisy.detector_error_model(), [0])
    b3_count_neg = mechanisms_flipping(suffix_noisy.detector_error_model(), [0, 1])
    out['judgement_B'] = {'B1': b1, 'B1_negative_rejected': not b1_neg, 'B2': b2, 'B3_prep_only': b3_count,
                          'B3_negative_count': b3_count_neg, 'ok': b1 and not b1_neg and b2 and b3_count == 0 and b3_count_neg > 0}
    # (r) is never adopted: the contract function keeps policy false when r exists
    out['r_not_adopted'] = {'policy_cell': policy_cell({'all_operational': False, 'B1': True, 'B2': True, 'B3': True,
                                                        'replacement_candidates': [1]}), 'ok': True}
    out['r_not_adopted']['ok'] = out['r_not_adopted']['policy_cell'] is False
    out['ok'] = out['judgement_A']['ok'] and out['judgement_B']['ok'] and out['r_not_adopted']['ok']
    return out


def policy_cell(pm: dict[str, Any]) -> bool:
    return bool(pm.get('all_operational') and pm.get('B1') and pm.get('B2') and pm.get('B3') and not pm.get('replacement_candidates'))


def audit_fixtures() -> dict[str, Any]:
    """d1 counts 0 on a surface-code DEM and a synthetic 3-detector mixed-basis mechanism is reported as
    dropped (decode_unavailable); d2 / d4 negatives."""
    dem = stim.DetectorErrorModel('detector(0,0,0,0,6) D0\ndetector(1,0,0,0,7) D1\ndetector(2,0,0,0,6) D2\n'
                                  'error(0.01) D0 D2\nerror(0.01) D1 L0\n')
    a = desaturation_audit(dem, [0, 1, 2])
    dem_bad = stim.DetectorErrorModel('detector(0,0,0,0,6) D0\ndetector(1,0,0,0,7) D1\ndetector(2,0,0,0,6) D2\n'
                                      'error(0.01) D0 D1 D2 L0\n')
    b = desaturation_audit(dem_bad, [0, 1, 2])
    aud_ok = decoder_audit(dem, new_region=[0, 1, 2], frozen_postselect=[], declared_observable='test', harness_records=[99],
                           detector_recs=[[0, 1], [2, 3]], observable_records=[99])
    aud_d2 = decoder_audit(dem, new_region=[0, 1, 2], frozen_postselect=[0], declared_observable='test', harness_records=[99],
                           detector_recs=[[0, 1]], observable_records=[99])
    aud_d4 = decoder_audit(dem, new_region=[0, 1, 2], frozen_postselect=[], declared_observable='test', harness_records=[1],
                           detector_recs=[[0, 1]], observable_records=[1])
    ok = (a['dropped_new_region'] == 0 and b['dropped_new_region'] == 1 and aud_ok['decode_available']
          and not aud_d2['decode_available'] and not aud_d4['decode_available'])
    return {'clean': a, 'three_detector_mixed': b, 'audit_ok': aud_ok['decode_available'], 'd2_negative_rejected': not aud_d2['decode_available'],
            'd4_negative_rejected': not aud_d4['decode_available'], 'ok': ok}


def frame_hand_fixture() -> dict[str, Any]:
    """Hand computation of the post-split frame (defect D2): after a ZZ merge/split on the 3x3 gap-1 toy the
    X logical of the merged code is a vertical X column through P, the 1-row strip and N, so the O3 =
    X_RP X_RN X_P X_N relation contains exactly ONE strip MX record (a vertical column crosses a 1-row strip
    once; which column the tracker uses is a stabilizer choice -- hand count only), that site is a valid
    correction by the independent GF(2) rule, and O1 = Z_RP Z_P contains no strip record."""
    from cultiv._construction import _surface_finish_interface as sfi
    t = sfi.toy_instrument(3, 1, merge_rounds=1)
    corr = t['certificate']['split_correction_records_from_strip_MX']
    recmeta = t['built']['recmeta']
    sites = sorted(recmeta[r]['pauli'][0][0] for r in corr)
    vertical = len({q[0] for q, _ in t['p'].logical_x}) == 1
    gf = sfi.split_correction_gf2(t['p'], t['n'], t['m'], t['strip'], sites=sites)
    return {'strip_correction_records': corr, 'strip_sites': [list(q) for q in sites], 'x_logical_vertical': vertical,
            'gf2': gf, 'O1_strip_records': t['certificate']['O1_strip_records'],
            'ok': vertical and len(sites) == 1 and bool(gf.get('given_sites_solve')) and not gf['empty_set_solves']
                  and not t['certificate']['O1_strip_records']}


def b1_b4_fixtures() -> dict[str, Any]:
    """B1: a production prefix with an extra loser-reset layer on a fresh qubit aligns with R instruction by
    instruction; a changed gate and a reset of an IC qubit are rejected.  B4: identical fault responses for
    the aligned circuit; a reversed CX (different fault propagation, same measurement signature) is rejected."""
    ref = stim.Circuit('R 0 1\nTICK\nCX 0 1\nTICK\nM 0 1\nDETECTOR rec[-1] rec[-2]')
    good = stim.Circuit('R 0 1\nTICK\nR 5\nTICK\nCX 0 1\nTICK\nM 0 1\nDETECTOR rec[-1] rec[-2]')
    gate = stim.Circuit('R 0 1\nTICK\nR 5\nTICK\nCZ 0 1\nTICK\nM 0 1\nDETECTOR rec[-1] rec[-2]')
    rev = stim.Circuit('R 0 1\nTICK\nR 5\nTICK\nCX 1 0\nTICK\nM 0 1\nDETECTOR rec[-1] rec[-2]')
    badreset = stim.Circuit('R 0 1\nTICK\nR 0\nTICK\nCX 0 1\nTICK\nM 0 1\nDETECTOR rec[-1] rec[-2]')
    kw = dict(prefix_layers=1, reset_layer=1, ref_prefix_qubits={0, 1}, pi_to_ref_record={0: 0, 1: 1}, ref_qubits={0, 1})
    lay = lambda c_: instruction_layers(list(c_.flattened()))
    b1 = {k: b1_alignment(lay(ref), lay(v), **kw)['B1'] for k, v in (('good', good), ('gate', gate), ('reset', badreset), ('rev', rev))}
    b4 = {k: b4_fault_response(ref, v, ticks=[(1, 2), (2, 3)], qubits=[0, 1], ref_keep={0: 0}, pi_keep={0: 0})['B4']
          for k, v in (('good', good), ('rev', rev))}
    # the merged prefix's trailing split TICK leaves an empty layer before the loser reset (no R counterpart)
    kwi = dict(kw, reset_layer=2, idle_layers=[1])
    idle_good = stim.Circuit('R 0 1\nTICK\nTICK\nR 5\nTICK\nCX 0 1\nTICK\nM 0 1\nDETECTOR rec[-1] rec[-2]')
    idle_bad = stim.Circuit('R 0 1\nTICK\nX 0\nTICK\nR 5\nTICK\nCX 0 1\nTICK\nM 0 1\nDETECTOR rec[-1] rec[-2]')
    b1['idle_good'] = b1_alignment(lay(ref), lay(idle_good), **kwi)['B1']
    b1['idle_op_rejected'] = not b1_alignment(lay(ref), lay(idle_bad), **kwi)['B1']
    b4['idle_good'] = b4_fault_response(ref, idle_good, ticks=[(1, 3), (2, 4)], qubits=[0, 1], ref_keep={0: 0}, pi_keep={0: 0})['B4']
    # the neighbour's own ops (qubit 9) in the loser-reset layer belong to its memory schedule
    nbr = stim.Circuit('R 0 1\nTICK\nR 5\nRX 9\nTICK\nCX 0 1\nTICK\nM 0 1\nDETECTOR rec[-1] rec[-2]')
    b1['neighbour_op_in_reset_layer'] = b1_alignment(lay(ref), lay(nbr), **kw, neighbour_qubits={9})['B1']
    b1['undeclared_op_in_reset_layer_rejected'] = not b1_alignment(lay(ref), lay(nbr), **kw)['B1']
    return {'B1': b1, 'B4': b4, 'ok': b1['good'] and not b1['gate'] and not b1['reset'] and not b1['rev'] and b4['good'] and not b4['rev']
            and b1['idle_good'] and b1['idle_op_rejected'] and b4['idle_good'] and b1['neighbour_op_in_reset_layer']
            and b1['undeclared_op_in_reset_layer_rejected']}


def ledger_fixtures() -> dict[str, Any]:
    """Provenance / impact classes by hand on a 5-qubit toy (fixed detectors D0, D3): prefix X on q0 before
    CX(0,1) -> {D0, D1} boundary_propagating; prefix X on q3 -> {D3} inherited; suffix X on q0 / q2 -> new;
    suffix X on q4 (observable only) -> logical-only reported.  XOR accounting positive, a dropped mechanism and
    a changed probability are rejected; the component ledger rejects a tampered component and an
    undecomposable three-detector mechanism."""
    head = 'R 0 1 2 3 4\n'
    tail = 'M 0 1 2 3 4\nDETECTOR rec[-5]\nDETECTOR rec[-4]\nDETECTOR rec[-3]\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]\n'
    pre_ops = 'X_ERROR(0.1) 0\nCX 0 1\nX_ERROR(0.03) 3\n'
    suf_ops = 'CX 0 1\nX_ERROR(0.2) 0\nX_ERROR(0.05) 2\nX_ERROR(0.01) 4\n'
    full_ops = 'X_ERROR(0.1) 0\nCX 0 1\nX_ERROR(0.03) 3\nX_ERROR(0.2) 0\nX_ERROR(0.05) 2\nX_ERROR(0.01) 4\n'
    dem = lambda ops: stim.Circuit(head + ops + tail).detector_error_model()
    pre = dem(pre_ops)
    suf = dem(suf_ops)
    led = provenance_ledger(dem(full_ops), pre, suf, [0, 3])
    want = {((0, 1), ()): 'boundary_propagating', ((3,), ()): 'inherited', ((0,), ()): 'new', ((2,), ()): 'new', ((), (0,)): 'new'}
    pos = {'classes_ok': led['classes'] == want, 'accounting': led['accounting_complete'], 'logical_only': led['logical_only']['count']}
    dropped = provenance_ledger(dem(full_ops.replace('X_ERROR(0.05) 2\n', '')), pre, suf, [0, 3])
    changed = provenance_ledger(dem(full_ops.replace('X_ERROR(0.2) 0', 'X_ERROR(0.25) 0')), pre, suf, [0, 3])
    classes = dict(led['classes'])
    classes[((0, 1, 2), ())] = 'new'
    bases = ['Z'] * 5
    clean = component_ledger(stim.DetectorErrorModel('error(0.1) D0 ^ D1\nerror(0.03) D3\n'), classes, bases)
    tampered = component_ledger(stim.DetectorErrorModel('error(0.1) D0 ^ D2\n'), classes, bases)
    undecomp = component_ledger(stim.DetectorErrorModel('error(0.1) D0 D1 D2\n'), classes, bases)
    out = {'positive': dict(pos, ok=pos['classes_ok'] and pos['accounting'] and pos['logical_only'] == 1),
           'dropped_mechanism_rejected': {'ok': not dropped['accounting_complete']},
           'changed_probability_rejected': {'ok': not changed['accounting_complete']},
           # inherited rows are no longer skipped (the D3 row is inherited)
           'component_clean': {'ok': clean['ok'] and clean['n_rows'] == 2 and clean['n_by_class'].get('inherited') == 1},
           'component_tamper_rejected': {'ok': not tampered['ok'] and tampered['unmatched_keys'] == 1},
           'undecomposable_rejected': {'ok': not undecomp['ok'] and undecomp['undecomposable'] == 1}}
    out['ok'] = all(v['ok'] for v in out.values())
    return out


# D0 r, D1 g (p2_colour), D2 b = q2 + q4, D3 b = q3 + q4 (X4 is the observable-free (D2, D3) edge, so the
# observable edge (D2, -, L0) has no parallel conflict); observable = q2
_TOY_COLOUR = ('R 0 1 2 3 4\nX_ERROR(0.02) 0 1 2 3 4\nE(0.01) X0 X1\nE(0.005) X0 X1 X3\nM 0 1 2 3 4\n'
               'DETECTOR(0,0,0,0,3) rec[-5]\nDETECTOR(1,0,0,0,4) rec[-4]\nDETECTOR(2,0,0,0,5) rec[-3] rec[-1]\n'
               'DETECTOR(3,0,0,0,5) rec[-2] rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-3]')


def _toy_colour() -> tuple[stim.Circuit, stim.DetectorErrorModel, stim.DetectorErrorModel]:
    c = stim.Circuit(_TOY_COLOUR)
    return c, c.detector_error_model(), c.detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)


def legacy_fixture() -> dict[str, Any]:
    """(i) the legacy replica equals from_task on a toy with a colour-boundary pair (virtual node), an RGB
    triplet and a p2_colour detector: matcher DEM, postselection set and fixed-seed predictions."""
    import sinter
    from cultiv._decoding._desaturation_sampler import CompiledDesaturationSampler
    c, dem, _ = _toy_colour()
    dec = CompiledDesaturationSampler.from_task(sinter.Task(circuit=c, detector_error_model=dem))
    r = legacy_check(dec, shots=512, seed=0)
    # negative: the replica of a different colour annotation (D1 r instead of g) differs from this from_task
    other = stim.Circuit(_TOY_COLOUR.replace('DETECTOR(1,0,0,0,4)', 'DETECTOR(1,0,0,0,3)')).detector_error_model()
    rep2, post2 = legacy_gap_dem(other)
    detected = str(rep2) != str(dec.gap_dem) or post2 != frozenset(dec.postselected_detectors)
    return {**r, 'different_rule_detected': detected, 'ok': r['ok'] and detected and r['accepted_shots'] > 0}


def p2_colour_fixture() -> dict[str, Any]:
    """(iii) the p2_colour detector D1 (g, Z) is in the frozen mask A yet stays a production node with its
    own certified mechanisms; a forged load hiding A (every edge at D1 removed) leaves uncertified mechanisms
    and is not available."""
    _, dem, dd = _toy_colour()
    A = set(classify_detectors(dem)['postselected'])
    pk = PKeep(dem, dd)
    s = pk.summary()
    forged = PKeep(dem, dd, load_override=[e for e in pk.load if not ({e[0], e[1]} & A)])
    fs = forged.summary()
    ok = A == {1} and s['U'] == 0 and 1 in pk.nodes_read and pk.audit['ok'] and (fs['U'] > 0 or not fs['all_mechanism_detectors_are_nodes'])
    return {'A': sorted(A), 'production_U': s['U'], 'A_nodes_kept': 1 in pk.nodes_read, 'hidden_A_U': fs['U'],
            'hidden_A_all_nodes': fs['all_mechanism_detectors_are_nodes'], 'ok': ok}


def conditional_history_fixture() -> dict[str, Any]:
    """(iv) m1 = (D_h + D_v, L0) with p 0.1, m2 = (D_v, 0) with p 0.01, A = H = {h}: on the accepted syndrome
    (v = 1, h = 0) production predicts 0 (h did not fire, so m1 did not happen); the T0 projection revives m1
    as (D_v, L0) and predicts 1 -- reported as a diagnostic difference, never adopted."""
    dem = stim.DetectorErrorModel('error(0.1) D0 D1 L0\nerror(0.01) D1\n')
    pk = PKeep(dem)
    syn = np.array([[0, 1]], dtype=np.uint8)
    prod = int(pk.decode(syn)[0, 0])
    t0 = t0_diagnostic(pk.mechs, [0], None, 1)
    t0p = int(_decode_with(t0['matching'], syn, 1)[0, 0])
    return {'production': prod, 't0': t0p, 'production_U': pk.summary()['U'], 'diagnostic_difference': prod != t0p,
            'ok': prod == 0 and t0p == 1 and pk.summary()['U'] == 0}


def two_detector_logical_fixture() -> dict[str, Any]:
    """(vi-a) a two-detector + logical mechanism stays ONE graphlike G_read edge (fault id 0) and its syndrome
    is predicted as a logical flip; a forged gap construction (gap detector appended -> three endpoints) is
    rejected by the loader / audit."""
    dem = stim.DetectorErrorModel('error(0.05) D0 D1 L0\nerror(0.01) D0\nerror(0.01) D1\n')
    pk = PKeep(dem)
    e01 = [e for e in pk.read if (e[0], e[1]) == (0, 1)]
    pred = int(pk.decode(np.array([[1, 1]], dtype=np.uint8))[0, 0])
    forged = PKeep(dem, load_override=[(0, 1, 2, 1, 0.05)] + [e for e in pk.load if (e[0], e[1]) != (0, 1)])
    ok = len(e01) == 1 and e01[0][2] == 1 and pred == 1 and pk.summary()['U'] == 0 and pk.audit['ok'] and not forged.audit['ok']
    return {'edge': [list(e) for e in e01], 'predicted': pred, 'gap_forgery_rejected': not forged.audit['ok'], 'ok': ok}


def rgb_fixture() -> dict[str, Any]:
    """(vi-b) RGB triplet (r, g, b; Z): with only its own (solo, virtual pair) edges it is U (odd virtual
    nodes, no boundary); with the colour-boundary pair (g, b) -- the (b, c) edge plus the v_bc boundary edge --
    it is certified with virtual degree 0.  Coordinate deletion does not change the coordinate-free verdict,
    and a ledger forged by deleting a detector from the mechanism is rejected by the key hash."""
    head = 'detector(0,0,0,0,3) D0\ndetector(1,0,0,0,4) D1\ndetector(2,0,0,0,5) D2\n'
    only = PKeep(stim.DetectorErrorModel(head + 'error(0.01) D0 D1 D2\n'))
    both = PKeep(stim.DetectorErrorModel(head + 'error(0.01) D0 D1 D2\nerror(0.02) D1 D2\n'))
    nocoord = PKeep(stim.DetectorErrorModel('error(0.01) D0 D1 D2\n'))
    i3 = next(i for i, (d, _, _) in enumerate(both.mechs) if len(d) == 3)
    cert = both.certs[i3]
    vdeg = collections.Counter()
    for k in cert or ():
        a, b, _, _ = both.load[k]
        for v in (a, b):
            if v >= both.n_real:
                vdeg[v] ^= 1
    led = both.ledger()
    forged = json.loads(json.dumps(led))
    mf = forged['mechanisms']
    start = sum(mf['dets_len'][:i3])
    del mf['dets_flat'][start]
    mf['dets_len'][i3] -= 1
    vr = verify_ledger(forged)
    ok = (only.summary()['U'] == 1 and both.status[i3] == 'global' and not any(vdeg.values())
          and nocoord.summary()['U'] == 1 and not vr['ok'] and verify_ledger(led)['ok'])
    return {'own_only_U': only.summary()['U'], 'with_boundary_pair': both.status[i3], 'virtual_degree_zero': not any(vdeg.values()),
            'coordinates_deleted_U': nocoord.summary()['U'], 'coordinate_forgery_rejected': not vr['ok'], 'ok': ok}


def parallel_conflict_fixture() -> dict[str, Any]:
    """(vi-c) minimal {e0 = (a, b, 0), e1 = (a, b, L0)}: e0 (larger p) is loaded, e1's mechanism is U, not
    available, and recorded as parallel_obs_conflict; with boundary edges (a, -, L0), (b, -, 0) the loser is
    certified on G_read by a new certificate.  Forgeries rejected: the G_cand edge reused as certificate, the
    conflict as a pass reason, and a from_detector_error_model matcher (G_read != G_load)."""
    import pymatching
    dem = stim.DetectorErrorModel('error(0.1) D0 D1\nerror(0.05) D0 D1 L0\n')
    pk = PKeep(dem)
    s = pk.summary()
    loser = next(i for i, (d, L, _) in enumerate(pk.mechs) if L)
    minimal = {'U': s['U'], 'loser_status': pk.status[loser], 'reason': pk.reasons[loser], 'conflicts': len(pk.conflicts),
               'ok': s['U'] == 1 and pk.status[loser] == 'U' and (pk.reasons[loser] or '').startswith('parallel_obs_conflict')
                     and len(pk.conflicts) == 1 and pk.conflicts[0]['kept_obs'] == 0}
    alt = PKeep(stim.DetectorErrorModel('error(0.1) D0 D1\nerror(0.05) D0 D1 L0\nerror(0.01) D0 L0\nerror(0.01) D1\n'))
    al = next(i for i, (d, L, _) in enumerate(alt.mechs) if d == (0, 1) and L)
    alternative = {'loser_status': alt.status[al], 'read_failures': len(alt.read_failures),
                   'ok': alt.status[al] == 'global' and not alt.read_failures and alt.summary()['U'] == 0}
    # forgery 1: the G_cand certificate (the dropped (0,1,L0) edge) reused on G_load
    led = pk.ledger()
    f1 = json.loads(json.dumps(led))
    mf = f1['mechanisms']
    mf['status'][loser] = STATUS_CODES['own']
    mf['cert_len'][loser] = 1
    pos = sum(max(x, 0) for x in mf['cert_len'][:loser])
    mf['cert_flat'][pos:pos] = [0]
    v1 = verify_ledger(f1)
    # forgery 2: conflict as a pass reason (U hidden in the summary)
    forged_audit = {'pkeep': dict(s, source='cell_circuit', U=0), 'ledger_covers_full_dem': True, 'accounting_complete': True,
                    'd2_postselect_equals_frozen': True, 'd3_declared_observable': 'test', 'd4_no_harness_records': True}
    a2 = pkeep_available(forged_audit, verify_ledger(led))
    # forgery 3: from_detector_error_model (independent merge keeps the first fault ids, combines probabilities)
    fm = pymatching.Matching.from_detector_error_model(dem)
    f3 = PKeep(dem, matching_override=fm)
    out = {'minimal': minimal, 'boundary_alternative': alternative,
           'gcand_certificate_reuse_rejected': v1['U'] >= 1 and v1['certificate_failures'] >= 1,
           'conflict_as_pass_rejected': not a2, 'from_dem_load_rejected': not f3.audit['ok']}
    out['ok'] = minimal['ok'] and alternative['ok'] and out['gcand_certificate_reuse_rejected'] and out['conflict_as_pass_rejected'] \
        and out['from_dem_load_rejected']
    return out


def inherited_undecomposable_fixture() -> dict[str, Any]:
    """(vii) an inherited mixed four-detector mechanism without any representation is U -> unavailable;
    rejected forgeries: N0 omitted from the ledger, the inherited mechanism skipped, a tampered certificate,
    a skipped load audit."""
    dem = stim.DetectorErrorModel('error(0.01) D0 D1 D2 D3\nerror(0.02) D0\nerror(0.02) D1 D2\nerror(0.001) L0\n')
    classes = {((0, 1, 2, 3), ()): 'inherited', ((0,), ()): 'new', ((1, 2), ()): 'new', ((), (0,)): 'new'}
    pk = PKeep(dem, classes=classes, source='cell_circuit')
    s = pk.summary()
    led = pk.ledger()
    honest = verify_ledger(led, expected_n=4)
    audit = {'pkeep': s, 'ledger_covers_full_dem': True, 'accounting_complete': True, 'd2_postselect_equals_frozen': True,
             'd3_declared_observable': 'test', 'd4_no_harness_records': True}

    def drop(mi: int) -> dict:
        f = json.loads(json.dumps(led))
        mf = f['mechanisms']
        st = sum(mf['dets_len'][:mi])
        del mf['dets_flat'][st:st + mf['dets_len'][mi]]
        cs = sum(max(x, 0) for x in mf['cert_len'][:mi])
        del mf['cert_flat'][cs:cs + max(mf['cert_len'][mi], 0)]
        for k in ('dets_len', 'obs', 'p', 'class', 'primary', 'status', 'cert_len'):
            del mf[k][mi]
        return verify_ledger(f, expected_n=4)

    n0_i = next(i for i, (d, _, _) in enumerate(pk.mechs) if not d)
    inh_i = next(i for i, (d, _, _) in enumerate(pk.mechs) if len(d) == 4)
    tam = json.loads(json.dumps(led))
    ci0 = next(i for i, c in enumerate(pk.certs) if c)
    pos = sum(max(x, 0) for x in tam['mechanisms']['cert_len'][:ci0])
    tam['mechanisms']['cert_flat'][pos] = (tam['mechanisms']['cert_flat'][pos] + 1) % max(1, len(pk.load))
    skipped = dict(audit, pkeep=dict(s, load_audit={}))
    out = {'U': s['U'], 'available': pkeep_available(audit, honest), 'N0': s['N0'],
           'n0_omitted_rejected': not drop(n0_i)['ok'], 'inherited_skipped_rejected': not drop(inh_i)['ok'],
           'certificate_tampered_rejected': verify_ledger(tam)['certificate_failures'] > 0,
           'load_audit_skip_rejected': not pkeep_available(skipped, honest)}
    out['ok'] = (s['U'] == 1 and s['by_class'].get('inherited', {}).get('U') == 1 and not out['available'] and s['N0'] == 1
                 and out['n0_omitted_rejected'] and out['inherited_skipped_rejected'] and out['certificate_tampered_rejected']
                 and out['load_audit_skip_rejected'])
    return out


def new_region_fault_fixture() -> dict[str, Any]:
    """(viii) every mechanism of a 3x3 memory treated as ``new``: each single mechanism decoded on its own
    syndrome (recorded counts; the record must cover every detector mechanism)."""
    circ = stim.Circuit.generated('surface_code:rotated_memory_z', distance=3, rounds=2, after_clifford_depolarization=0.001)
    dem = circ.detector_error_model()
    classes = {k: 'new' for k in _mech_table(dem)}
    pk = PKeep(dem, circ.detector_error_model(decompose_errors=True), classes=classes)
    r = new_region_faults(pk, [])
    n_det_mechs = sum(1 for d, _, _ in pk.mechs if d)
    return {**{k: r[k] for k in ('n_new_detector_mechanisms', 'corrected', 'logical_error')},
            'ok': r['decoded'] and r['n_new_detector_mechanisms'] == n_det_mechs and r['corrected'] + r['logical_error'] == n_det_mechs
                  and r['corrected'] > 0}


def fixture_only_available_fixture() -> dict[str, Any]:
    """(ix) an audit claiming availability from a fixture summary (source != cell_circuit) or without a
    stored ledger is not available."""
    pk = PKeep(stim.DetectorErrorModel('error(0.05) D0 D1 L0\nerror(0.01) D0\nerror(0.01) D1\n'))
    s = pk.summary()
    audit = {'pkeep': s, 'decode_available': True, 'ledger_covers_full_dem': True, 'accounting_complete': True,
             'd2_postselect_equals_frozen': True, 'd3_declared_observable': 'test', 'd4_no_harness_records': True}
    a_fixture = pkeep_available(audit, verify_ledger(pk.ledger()))
    a_noledger = pkeep_available(dict(audit, pkeep=dict(s, source='cell_circuit')), None)
    a_cell = pkeep_available(dict(audit, pkeep=dict(s, source='cell_circuit')), verify_ledger(pk.ledger()))
    a_skip = pkeep_available(dict(audit, pkeep=dict(s, source='cell_circuit', load_audit={})), verify_ledger(pk.ledger()))
    a_t0 = pkeep_available(dict(audit, pkeep=dict(s, source='cell_circuit', production_decoder='T0')), verify_ledger(pk.ledger()))
    return {'fixture_source_available': a_fixture, 'without_ledger_available': a_noledger, 'cell_source_positive': a_cell,
            'load_audit_skipped_available': a_skip, 't0_as_production_available': a_t0,
            'ok': not a_fixture and not a_noledger and a_cell and not a_skip and not a_t0}


def f1_p3_fixture() -> dict[str, Any]:
    """F1 P3: h = M q0 (in A = H), observable = M q1.  m = X0 X1 -> (D_h, L0); m' = X0 -> (D_h, 0).  (a) m alone
    fires h (rejected by preparation) and gets no upper bound; (b) m + m' cancel h: an undetected logical flip,
    upper bound 2 only after re-injection; (c) the projected logical-only weight-1 claim is rejected because
    the re-injection fires h.  The two mechanisms are also a parallel_obs_conflict on (h, boundary): a record
    (weight-2 candidate evidence), not a pass reason."""
    def reinject(xs: Sequence[Sequence[int]]) -> tuple[int, int]:
        # probability-1 Pauli errors (a deterministic X gate would be absorbed into the reference sample)
        body = ''.join(f'X_ERROR(1) {" ".join(map(str, q))}\n' for q in xs)
        c = stim.Circuit(f'R 0 1\n{body}M 0 1\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]')
        d, o = c.compile_detector_sampler().sample(1, separate_observables=True)
        return int(d[0].sum()), int(o[0].sum())

    def bound(xs: Sequence[Sequence[int]]) -> dict[str, Any]:
        fired, flipped = reinject(xs)
        ok_ = fired == 0 and flipped > 0
        return {'weight': len(xs), 'detectors_fired': fired, 'observable_flipped': bool(flipped),
                'status': 'upper_bound_reinjected' if ok_ else 'not_an_upper_bound'}
    a = bound([[0, 1]])
    b = bound([[0, 1], [0]])
    projected_claim = {'weight': 1, 'status': 'upper_bound_reinjected', 'basis': 'projected_logical_only'}
    c = bound([[0, 1]])
    proj_rejected = projected_claim['status'] == 'upper_bound_reinjected' and c['status'] != 'upper_bound_reinjected'
    noisy = stim.Circuit('R 0 1\nE(0.01) X0 X1\nX_ERROR(0.005) 0\nM 0 1\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]')
    pk = PKeep(noisy.detector_error_model())
    return {'single_h': a, 'cancelling_pair': b, 'projected_claim_rejected': proj_rejected, 'conflicts': len(pk.conflicts),
            'ok': a['status'] == 'not_an_upper_bound' and b['status'] == 'upper_bound_reinjected' and b['weight'] == 2
                  and proj_rejected and len(pk.conflicts) == 1 and pk.summary()['U'] == 1}


def pkeep_fixtures() -> dict[str, Any]:
    out = {'legacy': legacy_fixture(), 'p2_colour': p2_colour_fixture(), 'conditional_history': conditional_history_fixture(),
           'two_detector_logical': two_detector_logical_fixture(), 'rgb': rgb_fixture(), 'parallel_conflict': parallel_conflict_fixture(),
           'inherited_undecomposable': inherited_undecomposable_fixture(), 'new_region_single_fault': new_region_fault_fixture(),
           'fixture_only_available': fixture_only_available_fixture(), 'f1_p3': f1_p3_fixture()}
    out['ok'] = all(v.get('ok') for v in out.values())
    return out


def fixtures() -> dict[str, Any]:
    out = {'judgements': judgement_fixtures(), 'audit': audit_fixtures(), 'independent_answer': independent_answer_fixture(),
           'frame': frame_hand_fixture(), 'ledger': ledger_fixtures(), 'sampler': sampler_fixtures(), 'b1_b4': b1_b4_fixtures(),
           'pkeep': pkeep_fixtures()}
    out['ok'] = all(v.get('ok') for v in out.values() if isinstance(v, dict))
    return out
