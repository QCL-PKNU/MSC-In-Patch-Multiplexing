"""Stage-1 verification tools: logical preservation, validity, transition protection and
no-transfer diagnostics (plan-09 R4–R7; candidate-circuit validation only).

Nothing here certifies no-transfer.  ``transfer_cert`` is ``unresolved_followup`` for every path
by the user's scope decision ("후보 회로 검증부터 진행, 비운반 인증은 후속 해결").  Pa, Pb, OPP
and membership are recorded diagnostics; CE1/CE2 show that they do not exclude transfer.

Channels (ideal)
----------------
Stages as in Stage 0 (``ci.stage_m`` / ``ci.stage_r``): MPP of CSS Pauli products (single-qubit
measurements are weight-1 products) and fresh single-qubit resets.  Every Stage-1 candidate
channel is CSS, so ``CssState`` tracks the X and Z sectors separately with GF(2) bit masks; signs
are carried only by measurement records (resets prepare +1 eigenstates, products of commuting
same-type Paulis have no phase).

Choi harness (R6, R4)
---------------------
A noiseless reference qubit ``R`` and noiseless MPPs prepare the input: every input tile
(``p_s``), ``r_x = X_R X_in`` and ``r_z = Z_R Z_in``.  The body follows (rounds, stages, rounds),
then ``r_x' = X_R X_out`` and ``r_z' = Z_R Z_out``.  The tracker starts from the empty group; the
two reference generators are protected (never chosen as a pivot while a syndrome generator
anticommutes), so a detector never contains ``r_x``/``r_z``; the final reference measurements
give the observables ``O_X`` (obs 0) and ``O_Z`` (obs 1).  Initial ``|0...0>`` determinism inside
the preparation is a property of the harness and creates no detector.  Conditional rank check:
``M_B - #random_B = rank`` of the body projection of ``[D; O_X; O_Z]``, ``rank(D) = |D|`` and
``rank([D; O]) = rank(D) + 2`` (``#random_B`` from ``stim.TableauSimulator`` peeks after the
preparation, independent of the tracker); a lost logical takes the information-loss branch.

Error model M2 (R6)
-------------------
Ideal measurements; one X_ERROR(p) and one Z_ERROR(p) mechanism per active qubit in every slice:
after the preparation, between consecutive rounds and directly after every reset stage (before
the next measurement).  No slice touches the reference qubit and none follows the last round.
``d_win(obs)`` = minimum number of mechanisms flipping the observable without a detector: exact
only when the DEM is graphlike (every error has <= 2 detectors); then stim
``shortest_graphlike_error`` == own BFS (shortest odd cycle) and the witness is re-injected
into the noiseless circuit as probability-1 errors (detector sampler: no detector fires, the
observable flips).  A non-graphlike DEM only gives a verified upper bound.  This is not a
circuit-level fault distance.  Detector bases are chosen local by tracker heuristics (any choice spans
the same detector space; d_win does not depend on it, graphlike-ness can).

Tool observation: stim 1.14.0 ``Circuit.flow_generators()`` returns wrong record indices for fused
multi-product MPP instructions; every circuit handed to the independent solver therefore has one
measurement per instruction followed by a TICK (``ideal_circuit``; ``_packed_realisation.split_measurements``).
"""

from __future__ import annotations

import itertools
import json
from typing import Any, Iterable, Sequence

import stim

from cultiv._construction import _common_interface as ci

REF = ('R',)                      # reference qubit key (noiseless)
NOISE_P = 1e-3
ROUNDS = {'start': 2, 'mid': 2, 'end': 2}
TRANSFER_CERT = 'unresolved_followup'
EXHAUSTIVE_MAX_QUBITS = 8
EXHAUSTIVE_MAX_MECHANISMS = 20
RANK_SEEDS = (0, 1)
WITNESS_SEED = 0


class ToolMismatch(RuntimeError):
    """Two independent tools disagree (never a scientific outcome)."""


def _bits(v: int) -> list[int]:
    return ci._bits(v)


def _odd(x: int) -> bool:
    return x.bit_count() & 1 == 1


# ── CSS tracker ───────────────────────────────────────────────────────────

class CssState:
    """Ideal CSS stabilizer tracker; generator values are parities of record sets (int bitmasks)."""

    def __init__(self, qubits: Iterable[Any], protected: Iterable[Any] = ()):
        self.qubits = list(qubits)
        self.idx = {q: i for i, q in enumerate(self.qubits)}
        if len(self.idx) != len(self.qubits):
            raise ci.ToolError('duplicate qubit keys')
        self.protected = 0
        for q in protected:
            self.protected |= 1 << self.idx[q]
        self.gens: dict[str, dict[int, list[int]]] = {'X': {}, 'Z': {}}
        self._ech: dict[str, dict[int, list[int]] | None] = {'X': {}, 'Z': {}}
        self._next = 0
        self.n_rec = 0
        self.lost: list[dict[str, Any]] = []
        self.keep: set[int] = set()       # masks of the current declared code tiles (replacement hint only)

    # masks
    def mask(self, qs: Iterable[Any]) -> int:
        m = 0
        for q in qs:
            m |= 1 << self.idx[q]
        return m

    def pmask(self, p: tuple) -> tuple[str, int]:
        b = ci.p_basis(p)
        if b not in ('X', 'Z'):
            raise ci.ToolError(f'non-CSS operator {p}')
        return b, self.mask(q for q, _ in p)

    # echelon (lazy; combos over generator ids)
    def _echelon(self, b: str) -> dict[int, list[int]]:
        e = self._ech[b]
        if e is None:
            e = {}
            for gid, row in self.gens[b].items():
                self._ech_add(e, row[0], 1 << gid)
            self._ech[b] = e
        return e

    @staticmethod
    def _ech_add(e: dict[int, list[int]], m: int, combo: int) -> None:
        while m:
            p = m.bit_length() - 1
            row = e.get(p)
            if row is None:
                e[p] = [m, combo]
                return
            m ^= row[0]
            combo ^= row[1]

    def _reduce(self, b: str, m: int) -> tuple[int, int]:
        e = self._echelon(b)
        combo = 0
        while m:
            row = e.get(m.bit_length() - 1)
            if row is None:
                return m, combo
            m ^= row[0]
            combo ^= row[1]
        return 0, combo

    def _add_gen(self, b: str, m: int, recs: int, tile: bool = True) -> int:
        """Generator row = [mask, records, tile flag] (tile: the mask is a measured operator, unmodified)."""
        gid = self._next
        self._next += 1
        self.gens[b][gid] = [m, recs, tile]
        if self._ech[b] is not None:
            self._ech_add(self._ech[b], m, 1 << gid)
        return gid

    def _eliminate(self, b: str, m: int) -> str | None:
        """Make every generator of the other sector commute with the b-type operator m."""
        other = 'Z' if b == 'X' else 'X'
        g = self.gens[other]
        anti = [k for k, row in g.items() if _odd(row[0] & m)]
        if not anti:
            return None
        plain = [k for k in anti if not g[k][0] & self.protected]
        # locality heuristics (any choice is exact): prefer a measured-tile generator as the pivot
        # (one fewer tile generator becomes a product), then the lightest one
        piv = min(plain, key=lambda k: (not g[k][2], g[k][0].bit_count(), g[k][1].bit_count(), k)) \
            if plain else anti[0]
        pm, pr, _ = g[piv]
        for k in anti:
            if k != piv:
                g[k][0] ^= pm
                g[k][1] ^= pr
                g[k][2] = False
        del g[piv]
        self._ech[other] = None
        return 'logical' if not plain else 'random'

    def relation(self, b: str, m: int) -> tuple[int, int] | None:
        """(records, combo) if the b-type operator m is in the current group, else None."""
        if any(_odd(row[0] & m) for row in self.gens['Z' if b == 'X' else 'X'].values()):
            return None
        r, combo = self._reduce(b, m)
        if r:
            return None
        recs = 0
        for gid in _bits(combo):
            recs ^= self.gens[b][gid][1]
        return recs, combo

    def measure(self, p: tuple) -> dict[str, Any]:
        b, m = self.pmask(p)
        j = self.n_rec
        self.n_rec += 1
        kind = self._eliminate(b, m)
        if kind is not None:
            if kind == 'logical':
                self.lost.append({'record': j, 'cause': 'protected generator measured'})
            self._add_gen(b, m, 1 << j)
            return {'record': j, 'kind': 'random' if kind == 'random' else 'logical_measurement'}
        r, combo = self._reduce(b, m)
        if r:
            self._add_gen(b, m, 1 << j)
            return {'record': j, 'kind': 'random_independent'}
        recs = 0
        ids = _bits(combo)
        for gid in ids:
            recs ^= self.gens[b][gid][1]
        prot = any(self.gens[b][gid][0] & self.protected for gid in ids)
        if not prot:
            # the latest record replaces one generator of the combination (same span)
            if len(ids) == 1:
                self.gens[b][ids[0]][1] = 1 << j
                self.gens[b][ids[0]][2] = True
            else:
                # replace a product (non-tile) generator first, then a tile that is not in the current
                # declared code, the heaviest one; keeps detectors local (any choice spans the same group)
                g = self.gens[b]
                k = max(ids, key=lambda i: (not g[i][2], g[i][0] not in self.keep, g[i][1].bit_count(), -i))
                g[k] = [m, 1 << j, True]
                e = self._ech[b]
                if e is not None:
                    fix = combo ^ (1 << k)
                    for row in e.values():
                        if (row[1] >> k) & 1:
                            row[1] ^= fix
        return {'record': j, 'kind': 'deterministic', 'relation': recs, 'protected': prot}

    def single_measure(self, q: Any, b: str) -> dict[str, Any]:
        info = self.measure(ci.pauli([(q, b)]))
        bit = 1 << self.idx[q]
        g = self.gens[b]
        single = next((k for k, row in g.items() if row[0] == bit), None)
        if single is not None:
            sm, sr, _ = g[single]
            e = self._ech[b]
            for k, row in g.items():
                if k != single and row[0] & bit:
                    row[0] ^= sm
                    row[1] ^= sr
                    row[2] = False
                    if e is not None:
                        for erow in e.values():
                            if (erow[1] >> k) & 1:
                                erow[1] ^= 1 << single
        return info

    def reset(self, q: Any, b: str) -> None:
        bit = 1 << self.idx[q]
        kind = self._eliminate(b, bit)
        if kind == 'logical':
            self.lost.append({'reset': q, 'cause': 'protected generator anticommutes with a reset'})
        g = self.gens[b]
        with_q = [k for k, row in g.items() if row[0] & bit]
        if with_q:
            plain = [k for k in with_q if not g[k][0] & self.protected]
            piv = min(plain, key=lambda k: (not g[k][2], g[k][0].bit_count(), g[k][1].bit_count(), k)) \
                if plain else with_q[0]
            if not plain:
                self.lost.append({'reset': q, 'cause': 'protected generator supported on a reset qubit'})
            pm, pr, _ = g[piv]
            for k in with_q:
                if k != piv:
                    g[k][0] ^= pm
                    g[k][1] ^= pr
                    g[k][2] = False
            del g[piv]
            self._ech[b] = None
        self._add_gen(b, bit, 0, tile=False)

    def copy(self) -> 'CssState':
        out = CssState.__new__(CssState)
        out.qubits, out.idx, out.protected = self.qubits, self.idx, self.protected
        out.gens = {b: {k: list(v) for k, v in g.items()} for b, g in self.gens.items()}
        out._ech = {'X': None, 'Z': None}
        out._next, out.n_rec = self._next, self.n_rec
        out.lost = list(self.lost)
        out.keep = set(self.keep)
        return out

    def run_stage(self, stg: dict[str, Any]) -> list[dict[str, Any]]:
        out = []
        if stg['type'] == 'R':
            for q, b in stg['resets']:
                self.reset(q, b)
        elif stg['type'] == 'M':
            for p in stg['paulis']:
                if len(p) == 1:
                    out.append(self.single_measure(p[0][0], p[0][1]))
                else:
                    out.append(self.measure(p))
        else:
            raise ci.ToolError('U stage in a CSS channel')
        return out

    def protected_alive(self) -> int:
        return sum(1 for b in 'XZ' for row in self.gens[b].values() if row[0] & self.protected)

    def code_rank(self, active: Iterable[Any]) -> int:
        am = self.mask(active)
        n = 0
        for b in 'XZ':
            for row in self.gens[b].values():
                gm = row[0]
                if gm & self.protected:
                    continue
                if gm & ~am:
                    continue
                n += 1
        return n

    def in_group(self, p: tuple) -> bool:
        b, m = self.pmask(p)
        return self.relation(b, m) is not None


# ── stim helpers ──────────────────────────────────────────────────────────

class Space:
    def __init__(self, qubits: Iterable[Any]):
        self.qubits = list(qubits)
        self.idx = {q: i for i, q in enumerate(self.qubits)}
        self.n = len(self.qubits)

    def targets(self, p: tuple) -> list:
        out = []
        for k, (q, b) in enumerate(p):
            if k:
                out.append(stim.target_combiner())
            out.append({'X': stim.target_x, 'Y': stim.target_y, 'Z': stim.target_z}[b](self.idx[q]))
        return out

    def ps(self, p: tuple) -> stim.PauliString:
        out = stim.PauliString(self.n)
        for q, b in p:
            out[self.idx[q]] = b
        return out

    def coords(self, q: Any) -> list[float]:
        if q == REF:
            return [-9.0, -9.0]
        return [float(x) for x in q] if isinstance(q, tuple) else [float(q), 0.0]


def _qubit_order(*groups: Iterable[Any]) -> list[Any]:
    seen: set = set()
    out = []
    for g in groups:
        for q in g:
            if q not in seen:
                seen.add(q)
                out.append(q)
    rest = [q for q in out if q != REF]
    rest.sort(key=lambda q: (str(type(q)), q))
    return rest + ([REF] if REF in seen else [])


def stage_qubits(stages: Sequence[dict[str, Any]]) -> set:
    out: set = set()
    for st in stages:
        out |= ci.stage_support(st)
    return out


# ── windows (R6) ──────────────────────────────────────────────────────────

def ref_pauli(b: str, logical: tuple) -> tuple:
    """X_R X_L / Z_R Z_L (reference factor first; not sorted, keys may not be comparable)."""
    if ci.p_basis(logical) != b:
        raise ci.ToolError(f'logical is not pure {b}')
    return ((REF, b),) + tuple((q, b) for q, _ in logical)


def _tile_paulis(code: ci.Code) -> list[tuple]:
    """Tile products of a code ordered Z first then X (deterministic)."""
    ts = [t.pauli for t in code.tiles]
    return sorted(ts, key=lambda p: (ci.p_basis(p) != 'Z', p))


def build_window(c0: ci.Code, steps: Sequence[dict[str, Any]], *, noise: float | None = NOISE_P,
                 rounds: dict[str, int] | None = None, harness: bool = True,
                 inject: dict[int, tuple] | None = None, noise_slices: Iterable[int] | None = None,
                 out_logicals: tuple[tuple, tuple] | None = None) -> dict[str, Any]:
    """Protection window: [prep] S [c0 rounds] S ... [step stages (S after R)] [rounds] ... [final].

    steps: [{'label', 'stages', 'code'}] where 'code' is the declared code after the step (its
    tiles are measured ``rounds['mid']`` times; the last step's code ``rounds['end']`` times).
    inject: slice index -> Pauli applied instead of/in addition to noise (noiseless tests).
    noise_slices: restrict noise to these slice indices (d_slice); None = every slice.
    """
    rounds = dict(ROUNDS if rounds is None else rounds)
    codes = [c0] + [s['code'] for s in steps]
    qs = set(c0.data)
    for s in steps:
        qs |= stage_qubits(s['stages']) | set(s['code'].data)
    order = _qubit_order(qs, [REF] if harness else [])
    sp = Space(order)
    st = CssState(order, protected=[REF] if harness else [])
    circ = stim.Circuit()
    for q in order:
        circ.append('QUBIT_COORDS', [sp.idx[q]], sp.coords(q))
    recmeta: list[dict[str, Any]] = []
    detectors: list[dict[str, Any]] = []
    observables: dict[int, int] = {}
    slices: list[dict[str, Any]] = []
    active = set(c0.data)
    prep_end = 0
    lost_before = 0
    noise_set = None if noise_slices is None else set(noise_slices)

    def meas(p: tuple, label: str, phase: str) -> dict[str, Any]:
        circ.append('MPP', sp.targets(p))
        info = st.measure(p)
        recmeta.append({'label': label, 'phase': phase, 'pauli': p, 'kind': info['kind']})
        if info['kind'] == 'deterministic' and phase == 'body' and not info['protected']:
            recs = info['relation'] ^ (1 << info['record'])
            circ.append('DETECTOR', [stim.target_rec(r - st.n_rec) for r in _bits(recs)], [len(detectors)])
            detectors.append({'records': recs, 'label': label})
        return info

    def single(q: Any, b: str, label: str) -> None:
        circ.append({'X': 'MX', 'Z': 'M'}[b], [sp.idx[q]])
        info = st.single_measure(q, b)
        recmeta.append({'label': label, 'phase': 'body', 'pauli': ci.pauli([(q, b)]), 'kind': info['kind']})
        if info['kind'] == 'deterministic' and not info['protected']:
            recs = info['relation'] ^ (1 << info['record'])
            circ.append('DETECTOR', [stim.target_rec(r - st.n_rec) for r in _bits(recs)], [len(detectors)])
            detectors.append({'records': recs, 'label': label})
        active.discard(q)

    def slice_(why: str) -> None:
        k = len(slices)
        act = sorted(active, key=lambda q: sp.idx[q])
        slices.append({'index': k, 'why': why, 'n_active': len(act)})
        if noise is not None and (noise_set is None or k in noise_set) and act:
            circ.append('X_ERROR', [sp.idx[q] for q in act], noise)
            circ.append('Z_ERROR', [sp.idx[q] for q in act], noise)
        if inject and k in inject:
            for q, b in inject[k]:
                circ.append(f'{b}_ERROR', [sp.idx[q]], 1.0)
        circ.append('TICK')

    def rounds_of(code: ci.Code, n: int, tag: str, last_slice: bool) -> None:
        tiles = _tile_paulis(code)
        for r in range(n):
            for i, p in enumerate(tiles):
                meas(p, f'{tag}:r{r}:{i}', 'body')
            if r < n - 1 or last_slice:
                slice_(f'after {tag} round {r}')

    # preparation (noiseless)
    for i, p in enumerate(_tile_paulis(c0)):
        meas(p, f'prep:{i}', 'prep')
    rx = rz = None
    if harness:
        rx = meas(ref_pauli('X', c0.logical_x), 'prep:r_x', 'prep')['record']
        rz = meas(ref_pauli('Z', c0.logical_z), 'prep:r_z', 'prep')['record']
    prep_end = st.n_rec
    slice_('after preparation')
    rounds_of(c0, rounds['start'], 'start', True)
    step_rows = []
    st.keep = {st.pmask(t.pauli)[1] for t in c0.tiles}
    for si, s in enumerate(steps):
        last = si == len(steps) - 1
        st.keep = {st.pmask(t.pauli)[1] for t in s['code'].tiles}
        row = {'label': s.get('label', f'step{si}'), 'stages': [], 'first_record': st.n_rec}
        for ti, stg in enumerate(s['stages']):
            if stg['type'] == 'R':
                for q, b in stg['resets']:
                    circ.append({'X': 'RX', 'Z': 'R'}[b], [sp.idx[q]])
                    st.reset(q, b)
                    active.add(q)
                slice_(f'after reset stage {si}.{ti}')
            elif stg['type'] == 'M':
                for j, p in enumerate(stg['paulis']):
                    if len(p) == 1:
                        single(p[0][0], p[0][1], f's{si}.{ti}:{j}')
                    else:
                        meas(p, f's{si}.{ti}:{j}', 'body')
            else:
                raise ci.ToolError(f'stage type {stg["type"]} not supported by the CSS window')
            row['stages'].append(stg['type'])
        code = s['code']
        n = rounds['end'] if last else rounds['mid']
        rounds_of(code, n, f'step{si}', not last)
        row['k'] = len(active) - st.code_rank(active)
        row['n_active'] = len(active)
        row['protected_alive'] = st.protected_alive()
        step_rows.append(row)
    if not steps:
        rounds_of(c0, rounds['end'], 'end', False)
    end_code = codes[-1]
    lx_out, lz_out = out_logicals if out_logicals is not None else (end_code.logical_x, end_code.logical_z)
    final = {}
    if harness:
        for obs, (lbl, b, lp, r0) in enumerate((('r_x_out', 'X', lx_out, rx), ('r_z_out', 'Z', lz_out, rz))):
            p = ref_pauli(b, lp)
            info = meas(p, f'final:{lbl}', 'final')
            if info['kind'] == 'deterministic':
                recs = info['relation'] ^ (1 << info['record'])
                circ.append('OBSERVABLE_INCLUDE', [stim.target_rec(r - st.n_rec) for r in _bits(recs)], obs)
                observables[obs] = recs
                final[lbl] = {'deterministic': True, 'records': recs}
            else:
                final[lbl] = {'deterministic': False, 'kind': info['kind']}
    return {'circuit': circ, 'space': sp, 'detectors': detectors, 'observables': observables, 'final': final,
            'recmeta': recmeta, 'prep_end': prep_end, 'n_records': st.n_rec, 'slices': slices,
            'steps': step_rows, 'lost': st.lost, 'r_x': rx, 'r_z': rz, 'harness': harness,
            'information_loss': harness and len(observables) < 2}


def detectors_with_reference(built: dict[str, Any]) -> int:
    ref = 0
    for r in (built['r_x'], built['r_z']):
        if r is not None:
            ref |= 1 << r
    return sum(1 for d in built['detectors'] if d['records'] & ref)


# ── DEM distances ─────────────────────────────────────────────────────────

def _dem_errors(dem: stim.DetectorErrorModel) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    out = []
    for inst in dem.flattened():
        if inst.type != 'error':
            continue
        dets, obs = [], []
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets.append(t.val)
            elif t.is_logical_observable_id():
                obs.append(t.val)
        out.append((tuple(dets), tuple(obs)))
    return out


def bfs_distance(errors: Sequence[tuple[tuple[int, ...], tuple[int, ...]]], n_det: int,
                 obs: int, *, all_starts: bool = True) -> tuple[int | None, list[int] | None]:
    """Shortest odd-parity closed walk over the graphlike errors: (weight, error indices).

    ``all_starts=False`` only searches walks through the boundary node (an upper bound that is
    exact whenever a minimum logical error touches the boundary)."""
    bnd = n_det
    adj: list[list[tuple[int, int, int]]] = [[] for _ in range(n_det + 1)]
    best: tuple[int, list[int]] | None = None
    for k, (dets, ob) in enumerate(errors):
        if len(dets) > 2:
            continue
        par = 1 if obs in ob else 0
        if not dets:
            if par:
                return 1, [k]
            continue
        a, b = (list(dets) + [bnd])[:2]
        adj[a].append((b, k, par))
        if a != b:
            adj[b].append((a, k, par))
    starts = [bnd] + ([s for s in range(n_det) if adj[s]] if all_starts else [])
    for s in starts:
        if best is not None and best[0] <= 2:
            break
        dist = {(s, 0): 0}
        parent: dict[tuple[int, int], tuple[tuple[int, int], int]] = {}
        frontier = [(s, 0)]
        hit = None
        level = 0
        while frontier and hit is None:
            level += 1
            if best is not None and level >= best[0]:
                break
            nxt = []
            for node in frontier:
                for w, k, par in adj[node[0]]:
                    stt = (w, node[1] ^ par)
                    if stt in dist:
                        continue
                    dist[stt] = level
                    parent[stt] = (node, k)
                    if stt == (s, 1):
                        hit = stt
                        break
                    nxt.append(stt)
                if hit is not None:
                    break
            frontier = nxt
        if hit is not None:
            ks = []
            stt = hit
            while stt != (s, 0):
                stt, k = parent[stt]
                ks.append(k)
            # cancel repeated edges (an odd closed walk contains an odd cycle of at most its length)
            par: dict[int, int] = {}
            for k in ks:
                par[k] = par.get(k, 0) ^ 1
            ks = sorted(k for k, v in par.items() if v)
            if best is None or len(ks) < best[0]:
                best = (len(ks), ks)
    return (best[0], best[1]) if best else (None, None)


def _filter_dem(dem: stim.DetectorErrorModel, obs: int) -> stim.DetectorErrorModel:
    out = stim.DetectorErrorModel()
    for inst in dem.flattened():
        if inst.type == 'error':
            ts = [t for t in inst.targets_copy() if not t.is_logical_observable_id() or t.val == obs]
            if ts:
                out.append('error', inst.args_copy(), ts)
        elif inst.type in ('detector', 'logical_observable'):
            out.append(inst)
    return out


def window_distances(built: dict[str, Any], *, verify: bool = True) -> dict[str, Any]:
    """Per observable: stim shortest graphlike error, own BFS, graphlike flag, witness check."""
    circ: stim.Circuit = built['circuit']
    dem = circ.detector_error_model(decompose_errors=False, allow_gauge_detectors=False)
    errors = _dem_errors(dem)
    n_det = dem.num_detectors
    graphlike = all(len(d) <= 2 for d, _ in errors)
    out: dict[str, Any] = {'n_detectors': n_det, 'n_errors': len(errors), 'graphlike': graphlike,
                           'max_detectors_per_error': max((len(d) for d, _ in errors), default=0)}
    for obs, name in ((0, 'X'), (1, 'Z')):
        if obs not in built['observables']:
            out[name] = {'status': 'information_loss', 'value': None}
            continue
        f = _filter_dem(dem, obs)
        try:
            sg = len(f.shortest_graphlike_error())
        except ValueError:
            sg = None
        bw, bks = bfs_distance(errors, n_det, obs, all_starts=False)
        row: dict[str, Any] = {'stim_graphlike': sg, 'bfs_boundary': bw}
        if bw is None or sg is None or sg < bw:
            bw, bks = bfs_distance(errors, n_det, obs, all_starts=True)
            row['bfs_all_starts'] = bw
        row['bfs'] = bw
        if sg != bw:
            raise ToolMismatch(f'obs {name}: stim shortest graphlike {sg} != BFS {bw}')
        if bw is None:
            row.update(status='no_undetectable_logical_found', value=None)
        else:
            row['status'] = 'exact' if graphlike else 'upper_bound_only'
            row['value'] = bw
            if not graphlike:
                row['reason'] = 'non_graphlike'
            if verify:
                wit = witness_paulis(built, dem, [errors[k] for k in bks], obs)
                row['witness'] = wit['paulis']
                row['witness_verified'] = wit['verified']
                if not wit['verified']:
                    raise ToolMismatch(f'obs {name}: witness failed re-injection: {wit}')
        out[name] = row
    return out


def witness_paulis(built: dict[str, Any], dem: stim.DetectorErrorModel,
                   errs: Sequence[tuple[tuple[int, ...], tuple[int, ...]]], obs: int) -> dict[str, Any]:
    """Map DEM errors to physical mechanisms and re-inject them into the noiseless window."""
    filt = stim.DetectorErrorModel()
    for dets, ob in errs:
        filt.append('error', [0.001], [stim.target_relative_detector_id(d) for d in dets]
                    + [stim.target_logical_observable_id(o) for o in ob])
    explained = built['circuit'].explain_detector_error_model_errors(dem_filter=filt,
                                                                      reduce_to_one_representative_error=True)
    sp: Space = built['space']
    inject: dict[int, list] = {}
    paulis = []
    for e in explained:
        loc = e.circuit_error_locations[0]
        k = loc.tick_offset
        for t in loc.flipped_pauli_product:
            gt = t.gate_target
            b = 'X' if gt.is_x_target else ('Z' if gt.is_z_target else 'Y')
            q = sp.qubits[gt.value]
            inject.setdefault(k, []).append((q, b))
            paulis.append([k, list(q) if isinstance(q, tuple) else q, b])
    ok = verify_injection(built, inject, obs)
    return {'paulis': paulis, 'verified': ok, 'weight': len(paulis)}


def verify_injection(built: dict[str, Any], inject: dict[int, list], obs: int) -> bool:
    """Noiseless replay with the Paulis inserted (probability-1 errors, so the detector sampler's
    noiseless reference excludes them) before the given slice TICK: no detector fires, obs flips."""
    return injection_response(built, inject) == ([], {obs})


def injection_response(built: dict[str, Any], inject: dict[int, list]) -> tuple[list[int], set[int]]:
    circ: stim.Circuit = built['circuit']
    clean = stim.Circuit()
    tick = 0
    for inst in circ.flattened():
        if inst.name in ('X_ERROR', 'Z_ERROR', 'Y_ERROR', 'DEPOLARIZE1'):
            continue
        if inst.name == 'TICK':
            for q, b in inject.get(tick, []):
                clean.append(f'{b}_ERROR', [built['space'].idx[q]], 1.0)
            tick += 1
        clean.append(inst)
    dets, obsv = clean.compile_detector_sampler(seed=WITNESS_SEED).sample(2, separate_observables=True)
    if (dets[0] != dets[1]).any() or (obsv[0] != obsv[1]).any():
        raise ToolMismatch('probability-1 injection gave different samples')
    return [int(i) for i in dets[0].nonzero()[0]], {int(i) for i in obsv[0].nonzero()[0]}


def tableau_parities(built: dict[str, Any], seeds: Iterable[int] = RANK_SEEDS) -> dict[str, Any]:
    """Actual record parities of every detector / observable in noiseless TableauSimulator runs
    (all must be 0: CSS signs are carried by records only)."""
    circ: stim.Circuit = built['circuit'].without_noise()
    bad_d, bad_o = 0, 0
    for seed in seeds:
        sim = stim.TableauSimulator(seed=seed)
        sim.do_circuit(circ)
        rec = sim.current_measurement_record()
        for d in built['detectors']:
            if sum(rec[r] for r in _bits(d['records'])) % 2:
                bad_d += 1
        for v in built['observables'].values():
            if sum(rec[r] for r in _bits(v)) % 2:
                bad_o += 1
    return {'seeds': list(seeds), 'nonzero_detector_parities': bad_d, 'nonzero_observable_parities': bad_o,
            'ok': bad_d == 0 and bad_o == 0}


# ── conditional rank check (independent of the tracker) ──────────────────

def rank_check(built: dict[str, Any], seed: int = RANK_SEEDS[0]) -> dict[str, Any]:
    """M_B - #random_B == rank of the body projection of [D; O] (TableauSimulator peeks)."""
    circ: stim.Circuit = built['circuit'].without_noise()
    sim = stim.TableauSimulator(seed=seed)
    sp: Space = built['space']
    sim.set_num_qubits(sp.n)
    rec = 0
    prep_end = built['prep_end']
    n_body = 0
    n_random = 0
    for inst in circ.flattened():
        name = inst.name
        if name in ('QUBIT_COORDS', 'DETECTOR', 'OBSERVABLE_INCLUDE', 'TICK'):
            continue
        if name in ('MPP', 'M', 'MX'):
            if name == 'MPP':
                groups = _mpp_groups(inst)
            else:
                b = 'Z' if name == 'M' else 'X'
                groups = [[(t.value, b)] for t in inst.targets_copy()]
            for g in groups:
                ps = stim.PauliString(sp.n)
                for qi, b in g:
                    ps[qi] = b
                if rec >= prep_end:
                    n_body += 1
                    if sim.peek_observable_expectation(ps) == 0:
                        n_random += 1
                sim.measure_observable(ps)
                rec += 1
            continue
        sim.do(inst)
    body_mask = ((1 << built['n_records']) - 1) ^ ((1 << prep_end) - 1)
    dvecs = [d['records'] for d in built['detectors']]
    ovecs = [built['observables'][k] for k in sorted(built['observables'])]
    r_d = ci.gf2_rank(dvecs)
    r_all = ci.gf2_rank(dvecs + ovecs)
    r_body = ci.gf2_rank([v & body_mask for v in dvecs + ovecs])
    n_obs = len(ovecs)
    return {'M_B': n_body, 'random_B': n_random, 'rank_body_projection': r_body, 'n_detectors': len(dvecs),
            'rank_D': r_d, 'rank_D_O': r_all, 'n_observables': n_obs,
            'equation_holds': n_body - n_random == r_body,
            'detectors_independent': r_d == len(dvecs),
            'observables_independent': r_all == r_d + n_obs,
            'information_loss_branch': n_obs < 2}


def _mpp_groups(inst: stim.CircuitInstruction) -> list[list[tuple[int, str]]]:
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


# ── exhaustive oracle (small windows) ────────────────────────────────────

def exhaustive_distance(built: dict[str, Any], obs: int) -> int | None:
    """Minimum number of DEM mechanisms (each a distinct circuit mechanism) flipping obs, no detector."""
    circ: stim.Circuit = built['circuit']
    dem = circ.detector_error_model(decompose_errors=False, allow_gauge_detectors=False)
    errors = _dem_errors(dem)
    if len(errors) > EXHAUSTIVE_MAX_MECHANISMS or built['space'].n - (1 if built['harness'] else 0) > EXHAUSTIVE_MAX_QUBITS:
        raise ValueError('window too large for the exhaustive oracle')
    vec = []
    for dets, ob in errors:
        v = 0
        for d in dets:
            v ^= 1 << d
        vec.append((v, 1 if obs in ob else 0))
    best = None
    for w in range(1, len(vec) + 1):
        for comb in itertools.combinations(range(len(vec)), w):
            s, o = 0, 0
            for k in comb:
                s ^= vec[k][0]
                o ^= vec[k][1]
            if s == 0 and o:
                best = w
                break
        if best is not None:
            break
    return best


# ── ideal channel and logical flows (R4) ─────────────────────────────────

def ideal_circuit(c0: ci.Code, stages: Sequence[dict[str, Any]], qubits: Iterable[Any]) -> tuple[stim.Circuit, Space]:
    """Input tiles (records 0..m0-1) then the actual stages; no noise, no harness.

    Every measurement is its own instruction followed by a TICK: stim 1.14.0's
    ``flow_generators()`` returns wrong record indices for fused multi-product MPP instructions
    (observed on a 3x3 code: ``1 -> rec[1] xor rec[13]`` which ``has_flow`` rejects); with the
    TICK separation every generator passes ``has_flow`` (exploration record, plan-09 step 1)."""
    sp = Space(_qubit_order(qubits))
    c = stim.Circuit()
    for q in sp.qubits:
        c.append('QUBIT_COORDS', [sp.idx[q]], sp.coords(q))
    for p in _tile_paulis(c0):
        c.append('MPP', sp.targets(p))
        c.append('TICK')
    for stg in stages:
        if stg['type'] == 'R':
            for q, b in stg['resets']:
                c.append({'X': 'RX', 'Z': 'R'}[b], [sp.idx[q]])
            c.append('TICK')
        elif stg['type'] == 'M':
            for p in stg['paulis']:
                if len(p) == 1:
                    c.append({'X': 'MX', 'Z': 'M'}[p[0][1]], [sp.idx[p[0][0]]])
                else:
                    c.append('MPP', sp.targets(p))
                c.append('TICK')
        else:
            raise ci.ToolError('U stage in a CSS channel')
    return c, sp


def flow_generator_selfcheck(circ: stim.Circuit) -> int:
    """Number of ``flow_generators()`` entries that ``has_flow`` rejects (must be 0 before solving)."""
    return sum(1 for g in circ.flow_generators() if not circ.has_flow(g, unsigned=True))


def tracked_logicals(c0: ci.Code, stages: Sequence[dict[str, Any]], extra_qubits: Iterable[Any] = (),
                     monitored: ci.Code | None = None) -> tuple | None:
    """Images of c0's logicals after the ideal stages (reference generators of a Choi run, R removed).

    Used only to give an intermediate code (e.g. W_grown) valid logical representatives; every
    final P* readout uses the declared P* logicals.  With ``monitored`` the representative is
    multiplied by current generators so that it avoids qubits no declared opposite-type tile
    monitors (otherwise the end-of-segment readout would expose unmonitored qubits)."""
    qs = set(c0.data) | stage_qubits(stages) | set(extra_qubits)
    order = _qubit_order(qs, [REF])
    st = CssState(order, protected=[REF])
    for p in _tile_paulis(c0):
        st.measure(p)
    st.measure(ref_pauli('X', c0.logical_x))
    st.measure(ref_pauli('Z', c0.logical_z))
    for stg in stages:
        if stg['type'] == 'R':
            for q, b in stg['resets']:
                st.reset(q, b)
        else:
            for p in stg['paulis']:
                if len(p) == 1:
                    st.single_measure(p[0][0], p[0][1])
                else:
                    st.measure(p)
    if st.lost:
        return None
    rbit = st.protected
    out = {}
    for b in 'XZ':
        gs = [row[0] for row in st.gens[b].values() if row[0] & rbit]
        if len(gs) != 1:
            return None
        m = gs[0] & ~rbit
        if monitored is not None:
            # move the representative off qubits that no declared opposite-type tile monitors
            opp = 'Z' if b == 'X' else 'X'
            mon = st.mask(q for t in monitored.tiles if t.basis == opp for q in t.support)
            bad = (st.mask(monitored.data) | m) & ~mon
            m = _avoid(st, b, m, bad)
            if m is None:
                return None
        out[b] = ci.pauli((order[i], b) for i in _bits(m))
    return out['X'], out['Z']


def _avoid(st: CssState, b: str, m: int, bad: int) -> int | None:
    """m times a product of current (non-reference) b-type generators with no support on ``bad``."""
    rows = [row[0] for row in st.gens[b].values() if not row[0] & st.protected]
    # solve: (m ^ sum_k c_k rows_k) & bad == 0 over GF(2), columns = bad bits
    cols = _bits(bad)
    if not cols:
        return m
    basis: dict[int, tuple[int, int]] = {}
    for k, r in enumerate(rows):
        v = 0
        for j, c in enumerate(cols):
            if (r >> c) & 1:
                v |= 1 << j
        comb = 1 << k
        while v:
            p = v.bit_length() - 1
            if p not in basis:
                basis[p] = (v, comb)
                break
            v ^= basis[p][0]
            comb ^= basis[p][1]
    t = 0
    for j, c in enumerate(cols):
        if (m >> c) & 1:
            t |= 1 << j
    comb = 0
    while t:
        p = t.bit_length() - 1
        if p not in basis:
            return None
        t ^= basis[p][0]
        comb ^= basis[p][1]
    for k in _bits(comb):
        m ^= rows[k]
    return m


def _y(sp: Space, lx: tuple, lz: tuple) -> stim.PauliString:
    return (sp.ps(lx) * sp.ps(lz)) * 1j


def logical_flows(c0: ci.Code, stages: Sequence[dict[str, Any]], c_out: ci.Code) -> dict[str, Any]:
    """Tracker frames (Choi harness, no rounds) vs gen solve (flow generators) vs signed has_flow."""
    built = build_window(c0, [{'label': 'channel', 'stages': list(stages), 'code': c_out}], noise=None,
                         rounds={'start': 0, 'mid': 0, 'end': 0}, harness=True)
    qubits = set(c0.data) | set(c_out.data) | stage_qubits(stages)
    circ, sp = ideal_circuit(c0, stages, qubits)
    m0 = len(c0.tiles)
    out: dict[str, Any] = {'information_loss': built['information_loss'], 'lost': built['lost'],
                           'n_records': circ.num_measurements}
    if built['information_loss']:
        out['logical_map'] = None
        return out

    def harness_to_ideal(recs: int, drop: Iterable[int]) -> list[int]:
        res = []
        for r in _bits(recs):
            if r in drop:
                continue
            res.append(r if r < m0 else r - 2)
        return sorted(res)

    nr = built['n_records']
    frames = {}
    for name, obs, r0 in (('X', 0, built['r_x']), ('Z', 1, built['r_z'])):
        recs = built['observables'][obs]
        frames[name] = harness_to_ideal(recs, {r0, nr - 2 + obs})
    # detector span of the ideal circuit (tracker run without harness)
    plain = build_window(c0, [{'label': 'channel', 'stages': list(stages), 'code': c_out}], noise=None,
                         rounds={'start': 0, 'mid': 0, 'end': 0}, harness=False)
    span = ci.GF2Basis()
    for d in plain['detectors']:
        span.add(d['records'], 0)
    flows = {}
    pairs = {'X': (c0.logical_x, c_out.logical_x), 'Z': (c0.logical_z, c_out.logical_z)}
    for name in ('X', 'Z'):
        li, lo = pairs[name]
        inp, outp = sp.ps(li), sp.ps(lo)
        f = frames[name]
        row = {'frame': f,
               'has_flow': bool(circ.has_flow(stim.Flow(input=inp, output=outp, measurements=f), unsigned=False)),
               'has_flow_sign_flipped': bool(circ.has_flow(stim.Flow(input=inp, output=-outp, measurements=f),
                                                           unsigned=False))}
        solved = solve_flow(circ, sp, li, lo)
        row['solve_flow_size'] = None if solved is None else len(solved)
        if solved is None:
            row['solve_equivalent'] = False
        else:
            diff = 0
            for r in set(f) ^ set(solved):
                diff ^= 1 << r
            row['solve_equivalent'] = span.reduce(diff)[0] == 0
            row['solve_has_flow_signed'] = bool(circ.has_flow(
                stim.Flow(input=inp, output=outp, measurements=solved), unsigned=False))
        flows[name] = row
    yi = _y(sp, c0.logical_x, c0.logical_z)
    yo = _y(sp, c_out.logical_x, c_out.logical_z)
    if yi.sign == -1:
        yi, yo = -yi, -yo
    fy = sorted(set(frames['X']) ^ set(frames['Z']))
    flows['Y'] = {'frame': fy,
                  'has_flow': bool(circ.has_flow(stim.Flow(input=yi, output=yo, measurements=fy), unsigned=False)),
                  'has_flow_sign_flipped': bool(circ.has_flow(stim.Flow(input=yi, output=-yo, measurements=fy),
                                                              unsigned=False))}
    out['flows'] = flows
    ok = all(flows[k]['has_flow'] and not flows[k]['has_flow_sign_flipped'] for k in 'XYZ') and all(
        flows[k]['solve_equivalent'] and flows[k].get('solve_has_flow_signed') for k in 'XZ')
    out['logical_map'] = {'X': 'X', 'Z': 'Z', 'Y': 'Y'} if ok else None
    out['three_way_agree'] = ok
    out['ideal_circuit_sha256'] = ci._sha(str(circ))
    out['frame_uses_records'] = bool(frames['X'] or frames['Z'])
    return out


def _ps_bits(ps: stim.PauliString, n: int) -> int:
    xs, zs = ps.to_numpy()
    v = 0
    for i in range(len(xs)):
        if xs[i]:
            v |= 1 << i
        if zs[i]:
            v |= 1 << (i + n)
    return v


def solve_flow(circ: stim.Circuit, sp: Space, inp: tuple, outp: tuple) -> list[int] | None:
    """Independent solver (no tracker): GF(2) elimination over ``stim.Circuit.flow_generators()``.

    Finds a product of generator flows equal to ``inp -> outp`` up to sign and returns the XOR of
    their measurement sets (the sign is checked separately with signed ``has_flow``)."""
    n = sp.n
    nm = circ.num_measurements
    target = _ps_bits(sp.ps(inp), n) | (_ps_bits(sp.ps(outp), n) << (2 * n))
    basis: dict[int, tuple[int, int]] = {}
    for f in circ.flow_generators():
        i, o = f.input_copy(), f.output_copy()
        v = 0
        if len(i):
            v |= _ps_bits(i, n)
        if len(o):
            v |= _ps_bits(o, n) << (2 * n)
        ms = 0
        for m in f.measurements_copy():
            ms ^= 1 << (m if m >= 0 else nm + m)
        while v:
            p = v.bit_length() - 1
            row = basis.get(p)
            if row is None:
                basis[p] = (v, ms)
                break
            v ^= row[0]
            ms ^= row[1]
    v, ms = target, 0
    while v:
        row = basis.get(v.bit_length() - 1)
        if row is None:
            return None
        v ^= row[0]
        ms ^= row[1]
    return _bits(ms)


# ── no-transfer diagnostics (R7; recorded only, never a certificate) ──────
#
# Q_0 = data of the declared input code (Escape-end W_c for real paths), T_R = reset targets,
# T_M1 = targets of single-qubit measurements, K = Q_0 \ (T_R ∪ T_M1), F = T_R \ T_M1, K_int = K
# minus every qubit of a W_c tile that touches a non-F_S operation (reset, single measurement or a
# measurement that was not in the propagated group).  Pa: G = Q_0 \ K is in category (c) (for
# fixtures: no category check), G is erasure-correctable in C_0 (GF(2): no Pauli on G in the
# normalizer flips a designated logical) and no multi-qubit U.  OPP(L): exists O_L = L_K ⊗ F_L with
# L_K in L_in·S_0 supported on K, F_L a product of reset Paulis on F, O_L commuting with every
# later measurement (time-aware: an F factor exists only after its last reset) and O_L in the
# L_out class.  It proves only that this product's eigenvalue equals the input logical value
# without records; it claims nothing about L_K alone, the location of information, transfer or
# re-encoding (CE1/CE2 pass OPP and Pa while the logical becomes recoverable elsewhere).

OPP_PROVES = 'the eigenvalue of the product O_L = L_K ⊗ F_L equals the input logical value without measurement records'
OPP_DOES_NOT_CLAIM = ('the value of L_K alone', 'the location of the information', 'no-transfer',
                      'absence of re-encoding')
MULTI_QUBIT_U = 'multi_qubit_U'


def derive_sets(q0: Iterable[Any], stages: Sequence[dict[str, Any]]) -> dict[str, Any]:
    q0 = set(q0)
    t_r, t_m1, multi = set(), set(), False
    for st in stages:
        if st['type'] == 'R':
            t_r |= {q for q, _ in st['resets']}
        elif st['type'] == 'M':
            t_m1 |= {p[0][0] for p in st['paulis'] if len(p) == 1}
        elif st['type'] == 'U':
            multi |= any(stim.gate_data(g).is_two_qubit_gate for g, _ in st['gates'])
    k = q0 - t_r - t_m1
    f = t_r - t_m1
    return {'Q0': q0, 'T_R': t_r, 'T_M1': t_m1, 'K': k, 'F': f, 'multi_qubit_U': multi}


def _symp(n: int, p: tuple, idx: dict) -> int:
    v = 0
    for q, b in p:
        i = idx[q]
        if b in 'XY':
            v |= 1 << i
        if b in 'YZ':
            v |= 1 << (i + n)
    return v


def _anti(n: int, a: int, b: int) -> int:
    m = (1 << n) - 1
    return (((a & m) & (b >> n)) ^ ((a >> n) & (b & m))).bit_count() & 1


class _Gf2System:
    """Rows (var bits, constant) with combination tracking; solve or give an infeasibility certificate."""

    def __init__(self, n_vars: int):
        self.n = n_vars
        self.rows: list[tuple[int, int]] = []

    def add(self, bits: int, const: int) -> None:
        self.rows.append((bits, const & 1))

    def solve(self) -> dict[str, Any]:
        piv: dict[int, tuple[int, int, int]] = {}
        for k, (bits, const) in enumerate(self.rows):
            comb = 1 << k
            while bits:
                p = bits.bit_length() - 1
                if p not in piv:
                    piv[p] = (bits, const, comb)
                    break
                b2, c2, k2 = piv[p]
                bits ^= b2
                const ^= c2
                comb ^= k2
            if not bits and const:
                return {'feasible': False, 'certificate_rows': _bits(comb)}
        sol = 0
        for p in sorted(piv):
            bits, const, _ = piv[p]
            rest = bits & ~(1 << p)
            val = const ^ ((rest & sol).bit_count() & 1)
            if val:
                sol |= 1 << p
        return {'feasible': True, 'solution': sol}

    def check_certificate(self, rows: Sequence[int]) -> bool:
        b, c = 0, 0
        for k in rows:
            b ^= self.rows[k][0]
            c ^= self.rows[k][1]
        return b == 0 and c == 1

    def check_solution(self, sol: int) -> bool:
        return all(((bits & sol).bit_count() & 1) == const for bits, const in self.rows)


def _pull_back(stages: Sequence[dict[str, Any]], sp: Space) -> tuple[stim.Circuit, list[tuple[int, Any]]]:
    """Unitary prefix check: every U stage must precede every M stage (fixtures); returns U and events."""
    u = stim.Circuit()
    events = []           # (time, ('R', q, b) | ('M', pauli))
    seen_m = False
    for t, st in enumerate(stages):
        if st['type'] == 'U':
            if seen_m:
                raise ci.ToolError('OPP (general): a unitary after a measurement is not supported')
            for g, qs in st['gates']:
                u.append(g, [sp.idx[q] for q in qs])
        elif st['type'] == 'R':
            for q, b in st['resets']:
                events.append((t, ('R', q, b)))
        else:
            seen_m = True
            for p in st['paulis']:
                events.append((t, ('M', p)))
    return u, events


def opp_general(c0: ci.Code, stages: Sequence[dict[str, Any]], c_out: ci.Code,
                extra_qubits: Iterable[Any] = ()) -> dict[str, Any]:
    """Symplectic GF(2) OPP (small fixtures; unitaries allowed before the first measurement).

    Measurements and the output code are pulled back through U to the input frame; resets precede U
    only if they come first (their factor is then conjugated by U in the output)."""
    sets = derive_sets(c0.data, stages)
    qs = set(c0.data) | set(c_out.data) | stage_qubits(stages) | set(extra_qubits)
    sp = Space(_qubit_order(qs))
    n = sp.n
    u, events = _pull_back(stages, sp)
    uinv = u.inverse()

    def back(p: tuple) -> int:
        ps = sp.ps(p)
        ps = ps.after(uinv) if len(u) else ps
        v = _ps_bits(ps, n)
        return v

    reset_last = {}
    for t, ev in events:
        if ev[0] == 'R':
            reset_last[ev[1]] = (t, ev[2])
    f_vars = sorted((q for q in sets['F'] if q in reset_last), key=lambda q: sp.idx[q])
    s0 = [t.pauli for t in c0.tiles]
    sout = [t.pauli for t in c_out.tiles]
    out: dict[str, Any] = {'Q0': sorted(sets['Q0'], key=str), 'K': sorted(sets['K'], key=str),
                           'F': sorted(sets['F'], key=str), 'T_R': sorted(sets['T_R'], key=str),
                           'T_M1': sorted(sets['T_M1'], key=str), 'proves': OPP_PROVES,
                           'does_not_claim': list(OPP_DOES_NOT_CLAIM), 'method': 'symplectic_gf2'}
    circ = stim.Circuit()
    for q in sp.qubits:
        circ.append('QUBIT_COORDS', [sp.idx[q]], sp.coords(q))
    for st in stages:
        if st['type'] == 'R':
            for q, b in st['resets']:
                circ.append({'X': 'RX', 'Y': 'RY', 'Z': 'R'}[b], [sp.idx[q]])
        elif st['type'] == 'U':
            for g, qq in st['gates']:
                circ.append(g, [sp.idx[q] for q in qq])
        else:
            for p in st['paulis']:
                circ.append('MPP', sp.targets(p))
                circ.append('TICK')
    res = {}
    for name, l_in, l_out in (('X', c0.logical_x, c_out.logical_x), ('Z', c0.logical_z, c_out.logical_z)):
        nv = len(s0) + len(f_vars) + len(sout)
        sysm = _Gf2System(nv)
        a0, b0, g0 = 0, len(s0), len(s0) + len(f_vars)
        sv = [_symp(n, p, sp.idx) for p in s0]
        fv = [_symp(n, ((q, reset_last[q][1]),), sp.idx) for q in f_vars]
        ov = [back(p) for p in sout]
        lin = _symp(n, l_in, sp.idx)
        lout = back(l_out)
        # output class: L_in + sum a s + sum b e + L_out + sum g t = 0 (all 2n coordinates)
        for bit in range(2 * n):
            row = 0
            for i, v in enumerate(sv):
                if (v >> bit) & 1:
                    row |= 1 << (a0 + i)
            for i, v in enumerate(fv):
                if (v >> bit) & 1:
                    row |= 1 << (b0 + i)
            for i, v in enumerate(ov):
                if (v >> bit) & 1:
                    row |= 1 << (g0 + i)
            const = ((lin >> bit) & 1) ^ ((lout >> bit) & 1)
            if row or const:
                sysm.add(row, const)
        # support of L_K on K
        for q in sets['Q0'] - sets['K']:
            i = sp.idx[q]
            for bit in (i, i + n):
                row = 0
                for k, v in enumerate(sv):
                    if (v >> bit) & 1:
                        row |= 1 << (a0 + k)
                sysm.add(row, (lin >> bit) & 1)
        # commutation with every measurement (time-aware F factors)
        for t, ev in events:
            if ev[0] != 'M':
                continue
            mv = back(ev[1])
            row = 0
            for k, v in enumerate(sv):
                if _anti(n, v, mv):
                    row |= 1 << (a0 + k)
            for k, q in enumerate(f_vars):
                if reset_last[q][0] < t and _anti(n, fv[k], mv):
                    row |= 1 << (b0 + k)
            sysm.add(row, _anti(n, lin, mv))
        r = sysm.solve()
        row_out: dict[str, Any] = {'feasible': r['feasible']}
        if r['feasible']:
            sol = r['solution']
            if not sysm.check_solution(sol):
                raise ToolMismatch('OPP solution fails its own system')
            lk = stim.PauliString(n)
            lk *= sp.ps(l_in)
            for k, p in enumerate(s0):
                if (sol >> (a0 + k)) & 1:
                    lk *= sp.ps(p)
            o = lk.copy()
            for k, q in enumerate(f_vars):
                if (sol >> (b0 + k)) & 1:
                    o *= sp.ps(((q, reset_last[q][1]),))
            o_final = o.after(u) if len(u) else o
            lk_p, lk_sign = sp_pauli(sp, lk)
            o_p, _ = sp_pauli(sp, o_final)
            fl = bool(circ.has_flow(stim.Flow(input=lk, output=o_final, measurements=[]), unsigned=False))
            row_out.update(L_K=[[*ci.qj(q), b] for q, b in lk_p], O_L=[[*ci.qj(q), b] for q, b in o_p],
                           F_L=[[*ci.qj(q), reset_last[q][1]] for k, q in enumerate(f_vars) if (sol >> (b0 + k)) & 1],
                           has_flow_empty_measurements=fl)
            if not fl:
                raise ToolMismatch(f'OPP {name}: GF(2) solution fails has_flow(L_K -> O_L, [])')
            lk_alone = all(not _anti(n, _ps_bits(lk, n), back(ev[1])) for t, ev in events if ev[0] == 'M')
            row_out['L_K_alone_commutes_with_every_measurement'] = lk_alone
        else:
            ok = sysm.check_certificate(r['certificate_rows'])
            row_out.update(infeasibility_certificate_rows=len(r['certificate_rows']), certificate_verified=ok)
            if not ok:
                raise ToolMismatch(f'OPP {name}: infeasibility certificate does not re-verify')
        res[name] = row_out
    out['logicals'] = res
    out['opp'] = all(res[k]['feasible'] for k in 'XZ')
    return out


def sp_pauli(sp: Space, ps: stim.PauliString) -> tuple[tuple, int]:
    items = []
    for i in range(len(ps)):
        k = ps[i]
        if k:
            items.append((sp.qubits[i], '_XYZ'[k]))
    return tuple(items), ps.sign


def opp_css_fast(c0: ci.Code, stages: Sequence[dict[str, Any]], c_out: ci.Code, sets: dict[str, Any] | None = None,
                 sp: Space | None = None) -> dict[str, Any]:
    """CSS OPP for real paths (no U): the X- and Z-type problems separate exactly (a mixed O_L splits
    into a pure X and a pure Z part whose conditions are independent; the identity part is trivial)."""
    sets = sets or derive_sets(c0.data, stages)
    if sets['multi_qubit_U']:
        raise ci.ToolError('U stage in a CSS path')
    if sp is None:
        qs = set(c0.data) | set(c_out.data) | stage_qubits(stages)
        sp = Space(_qubit_order(qs))
    idx = sp.idx
    reset_last: dict[Any, tuple[int, str]] = {}
    meas: list[tuple[int, str, int]] = []
    t = 0
    for st in stages:
        if st['type'] == 'R':
            for q, b in st['resets']:
                reset_last[q] = (t, b)
                t += 1
        else:
            for p in st['paulis']:
                b = ci.p_basis(p)
                m = 0
                for q, _ in p:
                    m |= 1 << idx[q]
                meas.append((t, b, m))
                t += 1
    out: dict[str, Any] = {'proves': OPP_PROVES, 'method': 'css_gf2'}
    for name, l_in, l_out in (('X', c0.logical_x, c_out.logical_x), ('Z', c0.logical_z, c_out.logical_z)):
        opp_b = 'Z' if name == 'X' else 'X'
        s0 = [tl.support for tl in c0.tiles if tl.basis == name]
        sout = [tl.support for tl in c_out.tiles if tl.basis == name]
        f_vars = sorted((q for q in sets['F'] if q in reset_last and reset_last[q][1] == name), key=lambda q: idx[q])
        a0, b0, g0 = 0, len(s0), len(s0) + len(f_vars)
        sysm = _Gf2System(g0 + len(sout))
        per_q: dict[int, int] = {}
        for k, sup in enumerate(s0):
            for q in sup:
                per_q[idx[q]] = per_q.get(idx[q], 0) | (1 << (a0 + k))
        per_q_out: dict[int, int] = {}
        for k, sup in enumerate(sout):
            for q in sup:
                per_q_out[idx[q]] = per_q_out.get(idx[q], 0) | (1 << (g0 + k))
        fbit = {idx[q]: 1 << (b0 + k) for k, q in enumerate(f_vars)}
        lin = 0
        for q, _ in l_in:
            lin |= 1 << idx[q]
        lout = 0
        for q, _ in l_out:
            lout |= 1 << idx[q]
        for i in range(sp.n):
            row = per_q.get(i, 0) | fbit.get(i, 0) | per_q_out.get(i, 0)
            const = ((lin >> i) & 1) ^ ((lout >> i) & 1)
            if row or const:
                sysm.add(row, const)
        for q in sets['Q0'] - sets['K']:
            i = idx[q]
            sysm.add(per_q.get(i, 0), (lin >> i) & 1)
        seen: set = set()
        for t_m, b, m in meas:
            if b != opp_b:
                continue
            row = 0
            mm = m
            while mm:
                low = mm & -mm
                i = low.bit_length() - 1
                row ^= per_q.get(i, 0)
                fb = fbit.get(i)
                if fb is not None and reset_last[sp.qubits[i]][0] < t_m:
                    row ^= fb
                mm ^= low
            key = (row, (m & lin).bit_count() & 1)
            if key in seen:
                continue
            seen.add(key)
            sysm.add(*key)
        r = sysm.solve()
        row_out: dict[str, Any] = {'feasible': r['feasible'], 'n_rows': len(sysm.rows), 'n_vars': sysm.n}
        if r['feasible']:
            sol = r['solution']
            if not sysm.check_solution(sol):
                raise ToolMismatch('OPP (CSS) solution fails its own system')
            lk = lin
            for k, sup in enumerate(s0):
                if (sol >> (a0 + k)) & 1:
                    for q in sup:
                        lk ^= 1 << idx[q]
            fl = [q for k, q in enumerate(f_vars) if (sol >> (b0 + k)) & 1]
            o = lk
            for q in fl:
                o ^= 1 << idx[q]
            row_out['alpha'] = [k for k in range(len(s0)) if (sol >> (a0 + k)) & 1]
            row_out['L_K'] = sorted([list(ci.qj(sp.qubits[i])) for i in _bits(lk)])
            row_out['F_L'] = sorted([list(ci.qj(q)) for q in fl])
            row_out['O_L_weight'] = o.bit_count()
            row_out['L_K_alone_commutes_with_every_measurement'] = all(
                (lk & m).bit_count() % 2 == 0 for _, b, m in meas if b == opp_b)
            row_out['_lk'], row_out['_o'] = lk, o
        else:
            ok = sysm.check_certificate(r['certificate_rows'])
            row_out.update(infeasibility_certificate_rows=len(r['certificate_rows']), certificate_verified=ok,
                           certificate_row_indices=list(r['certificate_rows']))
            if not ok:
                raise ToolMismatch(f'OPP {name}: infeasibility certificate does not re-verify')
        out[name] = row_out
    out['opp'] = out['X']['feasible'] and out['Z']['feasible']
    return out


def opp_flow_check(c0: ci.Code, stages: Sequence[dict[str, Any]], c_out: ci.Code, res: dict[str, Any]) -> bool:
    """Independent stim check of a fast-CSS OPP solution: has_flow(L_K -> O_L, measurements=[])."""
    qs = set(c0.data) | set(c_out.data) | stage_qubits(stages)
    circ, sp = ideal_circuit(ci.Code('empty', c0.data, (), c0.logical_x, c0.logical_z), stages, qs)
    ok = True
    for name in 'XZ':
        r = res[name]
        if not r['feasible']:
            continue
        lk, o = stim.PauliString(sp.n), stim.PauliString(sp.n)
        for i in _bits(r['_lk']):
            lk[i] = name
        for i in _bits(r['_o']):
            o[i] = name
        ok &= bool(circ.has_flow(stim.Flow(input=lk, output=o, measurements=[]), unsigned=False))
    return ok


def opp_path_evidence(c0: ci.Code, stages: Sequence[dict[str, Any]], c_out: ci.Code,
                      sets: dict[str, Any] | None = None) -> dict[str, Any]:
    """Per-path R7 evidence (plan-12): sets as coordinate lists, per logical either (L_K, F_L, O_L, alpha)
    with signed has_flow(L_K -> O_L, []) and the sign-flipped rejection, or the certificate row indices
    (rows summing to 1 = 0).  Diagnostic only; transfer_cert stays unresolved_followup."""
    sets = sets or derive_sets(c0.data, stages)
    res = opp_css_fast(c0, stages, c_out, sets=sets)
    qs = set(c0.data) | set(c_out.data) | stage_qubits(stages)
    circ, sp = ideal_circuit(ci.Code('empty', c0.data, (), c0.logical_x, c0.logical_z), stages, qs)
    reset_basis: dict[Any, str] = {}
    for st in stages:
        if st['type'] == 'R':
            for q, b in st['resets']:
                reset_basis[q] = b
    srt = lambda xs: sorted(list(ci.qj(q)) for q in xs)
    out: dict[str, Any] = {'sets': {k: srt(sets[k]) for k in ('Q0', 'T_R', 'T_M1', 'K', 'F')},
                           'F_reset_basis': {json_q(q): reset_basis[q] for q in sets['F'] if q in reset_basis},
                           'transfer_cert': TRANSFER_CERT}
    for name in 'XZ':
        r = res[name]
        row: dict[str, Any] = {'feasible': r['feasible']}
        if r['feasible']:
            lk, o = stim.PauliString(sp.n), stim.PauliString(sp.n)
            for i in _bits(r['_lk']):
                lk[i] = name
            for i in _bits(r['_o']):
                o[i] = name
            row.update(L_K=r['L_K'], F_L=r['F_L'], O_L=srt(sp.qubits[i] for i in _bits(r['_o'])), alpha=r['alpha'],
                       O_L_sign=1, has_flow_signed=bool(circ.has_flow(stim.Flow(input=lk, output=o, measurements=[]),
                                                                       unsigned=False)),
                       sign_flipped_rejected=not circ.has_flow(stim.Flow(input=lk, output=-o, measurements=[]),
                                                               unsigned=False))
        else:
            row.update(certificate_row_indices=r['certificate_row_indices'], certificate_verified=r['certificate_verified'],
                       n_rows=r['n_rows'])
        out[name] = row
    out['opp'] = res['opp']
    return out


def json_q(q: Any) -> str:
    return ','.join(str(x) for x in ci.qj(q)) if isinstance(q, tuple) else str(q)


def verify_opp_evidence(c0: ci.Code, ev: dict[str, Any], *, stages: Sequence[dict[str, Any]] | None = None,
                        c_out: ci.Code | None = None) -> list[str]:
    """Algebraic re-check of stored OPP evidence (always), plus the circuit and the GF(2) system when
    ``stages`` is given: set membership, O_L = L_K ⊗ F_L, L_K = L_in · prod(alpha tiles), F_L bases,
    sign/flow fields, certificate rows."""
    probs = []
    key = lambda xs: {tuple(x) if isinstance(x, list) else x for x in xs}
    sets = {k: key(v) for k, v in ev['sets'].items()}
    for name in 'XZ':
        r = ev[name]
        if r['feasible']:
            lk, fl, o = key(r['L_K']), key(r['F_L']), key(r['O_L'])
            if not lk <= sets['K']:
                probs.append(f'{name}: L_K outside K')
            if not fl <= sets['F']:
                probs.append(f'{name}: F_L outside F')
            if any(ev['F_reset_basis'].get(','.join(map(str, q))) != name for q in fl):
                probs.append(f'{name}: F_L Pauli differs from the reset basis')
            if o != lk ^ fl:
                probs.append(f'{name}: O_L != L_K ⊗ F_L')
            tiles = [t for t in c0.tiles if t.basis == name]
            l_in = c0.logical_x if name == 'X' else c0.logical_z
            acc = {tuple(ci.qj(q)) for q, _ in l_in}
            for k in r['alpha']:
                acc ^= {tuple(ci.qj(q)) for q in tiles[k].support}
            if acc != lk:
                probs.append(f'{name}: L_K != L_in * prod(alpha tiles)')
            if r['O_L_sign'] != 1 or not r['has_flow_signed'] or not r['sign_flipped_rejected']:
                probs.append(f'{name}: O_L sign / signed flow fields')
        elif not r.get('certificate_row_indices') or not r.get('certificate_verified'):
            probs.append(f'{name}: infeasible without certificate rows')
    if stages is not None and c_out is not None and not probs:
        # the GF(2) system, its solution / certificate rows and the signed has_flow(L_K -> O_L, []) checks
        # are recomputed on the actual S_cand; every stored field must equal the recomputation
        fresh = json.loads(json.dumps(opp_path_evidence(c0, stages, c_out), sort_keys=True))
        for name in 'XZ':
            a, b = fresh[name], ev[name]
            if a['feasible'] != b['feasible']:
                probs.append(f'{name}: feasibility differs on recompute')
            elif not a['feasible'] and a['certificate_row_indices'] != b['certificate_row_indices']:
                probs.append(f'{name}: certificate rows differ on recompute')
            elif a['feasible'] and (a['L_K'] != b['L_K'] or a['F_L'] != b['F_L']):
                probs.append(f'{name}: L_K/F_L differ on recompute')
            elif json.loads(json.dumps(b, sort_keys=True)) != a:
                probs.append(f'{name}: stored evidence fields differ from the recomputation')
        if fresh['sets'] != ev['sets']:
            probs.append('sets differ on recompute')
        if fresh['F_reset_basis'] != ev.get('F_reset_basis') or fresh['opp'] != ev.get('opp'):
            probs.append('F reset bases / opp flag differ on recompute')
    return probs


def erasure_correctable(code: ci.Code, g: Iterable[Any]) -> dict[str, Any]:
    """G is erasure-correctable for the designated logical: no Pauli supported on G that commutes
    with every tile and anticommutes with X_L or Z_L (general symplectic GF(2) over G)."""
    g = sorted(set(g), key=str)
    if not g:
        return {'correctable': True, 'size': 0}
    gi = {q: i for i, q in enumerate(g)}
    m = len(g)
    # variable bits: x_q (i) and z_q (m + i)
    def row_for(p: tuple) -> int:
        r = 0
        for q, b in p:
            if q not in gi:
                continue
            i = gi[q]
            # <P, p> = sum x_q [p has Z at q] + z_q [p has X at q]
            if b in 'YZ':
                r ^= 1 << i
            if b in 'XY':
                r ^= 1 << (m + i)
        return r
    out: dict[str, Any] = {'size': m}
    for name, other in (('anticommutes_X_L', code.logical_x), ('anticommutes_Z_L', code.logical_z)):
        sysm = _Gf2System(2 * m)
        for t in code.tiles:
            r = row_for(t.pauli)
            if r:
                sysm.add(r, 0)
        sysm.add(row_for(other), 1)
        out[name] = sysm.solve()['feasible']
    out['correctable'] = not (out['anticommutes_X_L'] or out['anticommutes_Z_L'])
    return out


def pa(c0: ci.Code, stages: Sequence[dict[str, Any]], category_c: Iterable[Any] | None) -> dict[str, Any]:
    sets = derive_sets(c0.data, stages)
    g = sets['Q0'] - sets['K']
    corr = erasure_correctable(c0, g)
    in_c = None if category_c is None else g <= set(category_c)
    ok = corr['correctable'] and not sets['multi_qubit_U'] and (in_c is None or in_c)
    return {'G': sorted(g, key=str), 'G_in_category_c': in_c, 'erasure_correctable': corr['correctable'],
            'multi_qubit_U': sets['multi_qubit_U'], 'pa': ok}


# ── R7 fixtures (consistent derivation rule; expectations fixed before implementation) ─────

def _C(name: str, data, tiles, lx, lz) -> ci.Code:
    return ci.Code(name, tuple(sorted(set(data), key=str)), tuple(ci.Tile(ci.pauli(t)) for t in tiles),
                   ci.pauli(lx), ci.pauli(lz))


def r7_fixture_channels() -> dict[str, dict[str, Any]]:
    """Fixtures with hand-derived expectations (Q0/K/F, OPP, Pa).  None is expected to be 'rejected'
    by the diagnostics as a whole; CE1/CE2 pass OPP and Pa although the logical is recoverable
    elsewhere (the limits these diagnostics cannot exclude)."""
    fx: dict[str, dict[str, Any]] = {}
    one = _C('1q', [0], [], [(0, 'X')], [(0, 'Z')])
    fx['CE1_reviewer_F1'] = {
        'c0': one,
        'stages': [ci.stage_r([(1, 'Z')]), ci.stage_r([(2, 'X')]),
                   ci.stage_m([ci.pauli([(0, 'X'), (1, 'X'), (2, 'X')])]),
                   ci.stage_m([ci.pauli([(0, 'Z'), (1, 'Z'), (2, 'Z')])])],
        'c_out': _C('CE1-out', [0, 1, 2], [[(0, 'X'), (1, 'X')], [(0, 'Z'), (1, 'Z'), (2, 'Z')]],
                    [(1, 'X'), (2, 'X')], [(2, 'Z')]),
        'expect': {'K': [0], 'F': [1, 2], 'opp': True, 'pa': True},
        'note': 'final group <X0X1, Z0Z1Z2>; X_out ~ X1X2 and Z_out ~ Z2 live on {1,2}: OPP and Pa pass anyway'}
    bell = _C('bell-resource', [0, 1, 2], [[(1, 'X'), (2, 'X')], [(1, 'Z'), (2, 'Z')]], [(0, 'X')], [(0, 'Z')])
    s2 = _C('codex-S2', [0, 1, 2], [[(0, 'X'), (1, 'X')], [(0, 'Z'), (1, 'Z')]], [(2, 'X')], [(2, 'Z')])
    tel = [ci.stage_m([ci.pauli([(0, 'X'), (1, 'X')])]), ci.stage_m([ci.pauli([(0, 'Z'), (1, 'Z')])])]
    fx['CE2_reviewer_F2_fixed_data_teleport'] = {
        'c0': bell, 'stages': tel, 'c_out': s2,
        'expect': {'K': [0, 1, 2], 'F': [], 'opp': True, 'pa': True},
        'note': 'Stage-0 fixture unchanged; O_X = X0X1X2, O_Z = Z0Z1Z2; the plan-08 claim K={0} is withdrawn'}
    relabel = _C('codex-relabelled-input', [0, 1, 2], [[(1, 'X'), (2, 'X')], [(1, 'Z'), (2, 'Z')]],
                 [(0, 'X')], [(0, 'Z')])
    fx['tile_declared_teleport_variant'] = {
        'c0': relabel, 'stages': tel, 'c_out': s2,
        'expect': {'K': [0, 1, 2], 'F': [], 'opp': True, 'pa': True}}
    fx['reviewer_4qubit'] = {
        'c0': one,
        'stages': [ci.stage_r([(1, 'X'), (2, 'X'), (3, 'X')]), ci.stage_m([ci.pauli([(1, 'Z'), (2, 'Z')])]),
                   ci.stage_m([ci.pauli([(0, 'X'), (1, 'X')])]),
                   ci.stage_m([ci.pauli([(0, 'Z'), (1, 'Z'), (3, 'Z')])])],
        'c_out': _C('rev4-out', [0, 1, 2, 3], [[(0, 'X'), (1, 'X')], [(1, 'X'), (2, 'X'), (3, 'X')],
                                                [(0, 'Z'), (1, 'Z'), (3, 'Z')]],
                    [(2, 'X')], [(2, 'Z'), (3, 'Z')]),
        'expect': {'K': [0], 'F': [1, 2, 3], 'opp': False, 'opp_X': True, 'opp_Z': False, 'pa': True}}
    fx['entanglement_swapping'] = {
        'c0': one,
        'stages': [ci.stage_r([(1, 'X'), (2, 'X')]), ci.stage_m([ci.pauli([(1, 'Z'), (2, 'Z')])]),
                   ci.stage_m([ci.pauli([(0, 'X'), (1, 'X')])]), ci.stage_m([ci.pauli([(0, 'Z'), (1, 'Z')])]),
                   ci.stage_m([ci.pauli([(0, 'X')]), ci.pauli([(1, 'X')])])],
        'c_out': _C('swap-out', [2], [], [(2, 'X')], [(2, 'Z')]),
        'expect': {'K': [], 'F': [2], 'opp': False, 'pa': False}}
    fx['collar_merge_split'] = {
        'c0': one,
        'stages': [ci.stage_r([(1, 'X')]), ci.stage_m([ci.pauli([(0, 'Z'), (1, 'Z')])]),
                   ci.stage_m([ci.pauli([(1, 'X')])])],
        'c_out': _C('collar-out', [0], [], [(0, 'X')], [(0, 'Z')]),
        'expect': {'K': [0], 'F': [], 'opp': False, 'opp_X': False, 'opp_Z': True, 'pa': True}}
    fx['in_channel_resource_teleport'] = {
        'c0': one,
        'stages': [ci.stage_r([(1, 'Z'), (2, 'Z')]), ci.stage_m([ci.pauli([(1, 'X'), (2, 'X')])]),
                   ci.stage_m([ci.pauli([(1, 'Z'), (2, 'Z')])]), ci.stage_m([ci.pauli([(0, 'X'), (1, 'X')])]),
                   ci.stage_m([ci.pauli([(0, 'Z'), (1, 'Z')])])],
        'c_out': _C('ict-out', [0, 1, 2], [[(0, 'X'), (1, 'X')], [(0, 'Z'), (1, 'Z')]], [(2, 'X')], [(2, 'Z')]),
        'expect': {'K': [0], 'F': [1, 2], 'opp': False, 'opp_X': False, 'opp_Z': True, 'pa': True}}
    std = ci.typed_code(3, 3, 'A', 'standard')
    grown = ci.rect_code(0, 3, 0, 2, 'A', 'standard', name='3x4 grown')
    final = ci.rect_code(1, 3, 0, 2, 'A', 'standard', name='shifted 3x3')
    col3 = [(3, v) for v in range(3)]
    col0 = [(0, v) for v in range(3)]
    fx['grow_then_shrink_move'] = {
        'c0': std,
        'stages': [ci.stage_r([(q, 'Z') for q in col3]), ci.stage_m([t.pauli for t in grown.tiles]),
                   ci.stage_m([ci.pauli([(q, 'Z')]) for q in col0]), ci.stage_m([t.pauli for t in final.tiles])],
        'c_out': final,
        'expect': {'K': [(1, v) for v in range(3)] + [(2, v) for v in range(3)], 'F': col3,
                   'opp': False, 'opp_X': True, 'opp_Z': False, 'pa': False}}
    gamma_meas = dict(fx['grow_then_shrink_move'])
    fx['gamma_measurement_one_slot_move'] = dict(gamma_meas, note='gamma (one-slot move), measurement form; negative control only')
    sw_in = _C('swap-in', [0, 1], [[(1, 'Z')]], [(0, 'X')], [(0, 'Z')])
    sw_out = _C('swap-out', [0, 1], [[(0, 'Z')]], [(1, 'X')], [(1, 'Z')])
    fx['swap'] = {'c0': sw_in, 'stages': [ci.stage_u([('SWAP', [0, 1])])], 'c_out': sw_out,
                  'expect': {'K': [0, 1], 'F': [], 'opp': True, 'pa': False}}
    bp_in = _C('bellprep-in', [0], [], [(0, 'X')], [(0, 'Z')])
    bp_out = _C('bellprep-out', [0, 1, 2], [[(0, 'X'), (1, 'X')], [(0, 'Z'), (1, 'Z')]], [(2, 'X')], [(2, 'Z')])
    fx['bell_prep_cx_teleport'] = {
        'c0': bp_in,
        'stages': [ci.stage_r([(1, 'Z'), (2, 'Z')]), ci.stage_u([('H', [1])]), ci.stage_u([('CX', [1, 2])]),
                   ci.stage_m([ci.pauli([(0, 'X'), (1, 'X')])]), ci.stage_m([ci.pauli([(0, 'Z'), (1, 'Z')])])],
        'c_out': bp_out,
        'expect': {'K': [0], 'F': [1, 2], 'opp': True, 'pa': False}}
    g_in = ci.typed_code(2, 2, 'A', 'standard')
    g_out = ci.rect_code(1, 2, 0, 1, 'A', 'standard', name='shifted 2x2')
    fx['gamma_swap_one_slot_move'] = {
        'c0': g_in,
        'stages': [ci.stage_r([((2, 0), 'Z'), ((2, 1), 'Z')]),
                   ci.stage_u([('SWAP', [(1, 0), (2, 0)]), ('SWAP', [(1, 1), (2, 1)])]),
                   ci.stage_u([('SWAP', [(0, 0), (1, 0)]), ('SWAP', [(0, 1), (1, 1)])])],
        'c_out': g_out,
        'expect': {'K': [(0, 0), (0, 1), (1, 0), (1, 1)], 'F': [(2, 0), (2, 1)], 'opp': True, 'pa': False},
        'note': 'gamma (one-slot move) SWAP form on a 2x2 instance; negative control only'}
    down = ci.rect_code(0, 2, -1, 2, 'A', 'standard', name='3x3 grown down')
    fx['product_only_growth_down'] = {
        'c0': std,
        'stages': [ci.stage_r([((u, -1), 'X') for u in range(3)]),
                   ci.stage_m([t.pauli for t in down.tiles if t.pauli not in std.tile_paulis])],
        'c_out': down,
        'expect': {'K': list(std.data), 'F': [(u, -1) for u in range(3)], 'opp': True, 'pa': True},
        'product_pair': {'L_K': ci.pauli(((0, v), 'X') for v in range(3)), 'F_L': ci.pauli([((0, -1), 'X')]),
                         'anticommuting_measurement': ci.pauli([((0, -1), 'Z'), ((0, 0), 'Z')])},
        'note': 'the measured Z slot Z(0,-1)Z(0,0) overlaps L_K = X col 0 and F_L = X(0,-1) once each: '
                'only the product O_L is preserved; the checker claims nothing about L_K alone'}
    fx['growth_3x3_to_3x4'] = {
        'c0': std, 'stages': [ci.stage_r([(q, 'Z') for q in col3]),
                              ci.stage_m([t.pauli for t in grown.tiles if t.pauli not in std.tile_paulis])],
        'c_out': grown,
        'expect': {'K': list(std.data), 'F': col3, 'opp': True, 'pa': True}}
    right = ci.Code('3x3 right-column X_L', std.data, std.tiles, ci.pauli(((2, v), 'X') for v in range(3)),
                    std.logical_z)
    fx['representative_change_3x3'] = {
        'c0': std, 'stages': [ci.stage_m([t.pauli for t in std.tiles])], 'c_out': right,
        'expect': {'K': list(std.data), 'F': [], 'opp': True, 'pa': True}}
    return fx


def analyse_r7_fixture(name: str, fx: dict[str, Any]) -> dict[str, Any]:
    c0, stages, c_out = fx['c0'], fx['stages'], fx['c_out']
    gen = opp_general(c0, stages, c_out)
    has_u = any(st['type'] == 'U' for st in stages)
    rec: dict[str, Any] = {'fixture': name, 'stages': [ci.stage_json(s) for s in stages],
                           'input_code': ci.code_json(c0), 'output_code': ci.code_json(c_out),
                           'Q0': [ci.qj(q) for q in sorted(c0.data, key=str)], 'K': [ci.qj(q) for q in gen['K']],
                           'F': [ci.qj(q) for q in gen['F']], 'T_R': [ci.qj(q) for q in gen['T_R']],
                           'T_M1': [ci.qj(q) for q in gen['T_M1']], 'opp_general': gen,
                           'opp': gen['opp'], 'opp_X': gen['logicals']['X']['feasible'],
                           'opp_Z': gen['logicals']['Z']['feasible'],
                           'pa': pa(c0, stages, None), 'membership': 'none',
                           'transfer_cert': TRANSFER_CERT, 'note': fx.get('note')}
    if not has_u:
        fast = opp_css_fast(c0, stages, c_out)
        rec['opp_css_fast'] = {k: ({kk: vv for kk, vv in v.items() if not kk.startswith('_')}
                                   if isinstance(v, dict) else v) for k, v in fast.items()}
        rec['opp_css_matches_general'] = (fast['X']['feasible'] == rec['opp_X']
                                          and fast['Z']['feasible'] == rec['opp_Z'])
        rec['opp_css_has_flow'] = opp_flow_check(c0, stages, c_out, fast)
        rec['L_K_alone_X'] = fast['X'].get('L_K_alone_commutes_with_every_measurement')
    exp = fx['expect']
    pp_ok = True
    if 'product_pair' in fx:
        pp = fx['product_pair']
        qs = set(c0.data) | set(c_out.data) | stage_qubits(stages)
        circ, sp = ideal_circuit(ci.Code('empty', c0.data, (), c0.logical_x, c0.logical_z), stages, qs)
        lk = sp.ps(pp['L_K'])
        o = lk * sp.ps(pp['F_L'])
        m_ps = sp.ps(pp['anticommuting_measurement'])
        measured = any(p == pp['anticommuting_measurement'] for st in stages if st['type'] == 'M' for p in st['paulis'])
        rec['product_pair'] = {
            'L_K': ci.pj(pp['L_K']), 'F_L': ci.pj(pp['F_L']),
            'product_flow_holds': bool(circ.has_flow(stim.Flow(input=lk, output=o, measurements=[]), unsigned=False)),
            'measurement_in_channel': measured,
            'L_K_anticommutes_with_it': not lk.commutes(m_ps), 'F_L_anticommutes_with_it': not sp.ps(pp['F_L']).commutes(m_ps),
            'O_L_commutes_with_it': o.commutes(m_ps),
            'record_claims_L_K_alone': 'the value of L_K alone' not in OPP_DOES_NOT_CLAIM}
        r = rec['product_pair']
        pp_ok = (r['product_flow_holds'] and r['measurement_in_channel'] and r['L_K_anticommutes_with_it']
                 and r['F_L_anticommutes_with_it'] and r['O_L_commutes_with_it'] and not r['record_claims_L_K_alone'])
    got = {'K': sorted(map(str, gen['K'])), 'F': sorted(map(str, gen['F'])), 'opp': rec['opp'], 'pa': rec['pa']['pa']}
    want = {'K': sorted(map(str, exp['K'])), 'F': sorted(map(str, exp['F'])), 'opp': exp['opp'], 'pa': exp['pa']}
    ok = got == want and pp_ok
    for k in ('opp_X', 'opp_Z'):
        if k in exp:
            ok = ok and rec.get(k) == exp[k]
    if not has_u:
        ok = ok and rec['opp_css_matches_general'] and rec['opp_css_has_flow']
    rec['expected'] = {k: (v if not isinstance(v, list) else [ci.qj(q) for q in v]) for k, v in exp.items()}
    rec['matches_expectation'] = ok
    return rec


def r7_fixtures() -> dict[str, Any]:
    rows = {name: analyse_r7_fixture(name, fx) for name, fx in r7_fixture_channels().items()}
    return {'fixtures': rows, 'all_match': all(r['matches_expectation'] for r in rows.values()),
            'transfer_cert': TRANSFER_CERT,
            'statement': 'OPP/Pa/Pb/membership are diagnostics; CE1 and CE2 pass OPP and Pa although the '
                         'logical is recoverable elsewhere, so they do not certify no-transfer'}


# ══ plan-12: one candidate operation list S_cand for every check ═══════════
#
# S_cand = every step's R/M stages followed by explicit M stages of the step code's tile rounds
# (r_mid = 2, last step r_end = 2).  Every window is [noiseless harness preparation] + S_cand +
# [terminal harness MPPs X_R X_out then Z_R Z_out]; nothing else is measured.  At tau_B (after the
# last S_cand operation, before the terminal MPPs) the correlation matrix C (rows X_R, Z_R; columns
# X_out, Y_out, Z_out) and the reference entropy S(R) are computed without collapse by m1 (tracker
# membership), m2 (TableauSimulator peeks, 2 seeds) and m3 (signed flows L_in -> Q_out with the
# independent solver; absent flows carry a verified dual certificate: coordinates whose sum gives
# 1 = 0).  Terminal relations are D (body detectors), O_present (terminal b with C[b][b] = 1) and
# T_rel (terminal measurements made deterministic only by the earlier terminal measurement; never
# emitted).  G_tool (i)-(vii) must hold before a window is used for any classification or pruning.

R_MID = 2
R_END = 2
CLASSES = ('identity', 'information_loss', 'non_identity_unitary', 'output_mismatch')
Q_COLS = ('X', 'Y', 'Z')


def scand_from_steps(steps: Sequence[dict[str, Any]], *, r_mid: int = R_MID, r_end: int = R_END) -> list[dict[str, Any]]:
    """Every stage carries 'code' = its step's declared code (tracker locality hint only, not hashed)."""
    out: list[dict[str, Any]] = []
    for i, s in enumerate(steps):
        out.extend(dict(st, code=s['code']) for st in s['stages'])
        n = r_end if i == len(steps) - 1 else r_mid
        for r in range(n):
            st = ci.stage_m(_tile_paulis(s['code']))
            st['round'] = r                   # round index within the step (segment lists concatenate)
            st['code'] = s['code']
            out.append(st)
    return out


def schedule_meta(stages: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Hash and measurement count of an operation list (R3: every consumer reports this)."""
    sig = [dict(ci.stage_json(s), round=s.get('round')) for s in stages]
    n = sum(len(s['paulis']) for s in stages if s['type'] == 'M')
    return {'sha256': ci._sha(str(sig)), 'n_meas': n}


def _restricted_rank(masks: Sequence[int], inside: int) -> tuple[int, list[int]]:
    """Rank and a basis of the span of ``masks`` restricted to elements supported inside ``inside``."""
    outside = ~inside
    piv: dict[int, int] = {}
    inner: list[int] = []
    for m in masks:
        v = m
        while v & outside:
            p = (v & outside).bit_length() - 1
            if p not in piv:
                piv[p] = v
                v = 0
                break
            v ^= piv[p]
        if v:
            inner.append(v)
    b = ci.GF2Basis()
    basis = []
    for v in inner:
        r, _ = b.reduce(v)
        if r:
            b.add(v, 0)
            basis.append(v)
    return len(b), basis


def css_member(st: CssState, xmask: int, zmask: int) -> bool:
    ok = True
    if xmask:
        ok = ok and st.relation('X', xmask) is not None
    if zmask:
        ok = ok and st.relation('Z', zmask) is not None
    return ok


def classify_map(c: dict[str, list[str]], s_r: int) -> dict[str, Any]:
    if s_r == 0:
        return {'classification': 'information_loss',
                'classical_correlation': [a for a in 'XZ' if c[a]]}
    if c['X'] == ['X'] and c['Z'] == ['Z']:
        return {'classification': 'identity'}
    if len(c['X']) == 1 and len(c['Z']) == 1 and c['X'][0] != c['Z'][0]:
        return {'classification': 'non_identity_unitary'}
    return {'classification': 'output_mismatch'}


def run_window(c0: ci.Code, stages: Sequence[dict[str, Any]], c_out: ci.Code, *, noise: float | None = NOISE_P,
               noise_slices: Iterable[int] | None = None, inject: dict[int, list] | None = None,
               variant: str | None = None) -> dict[str, Any]:
    """CSS S_cand window (plan-12 R4-R6).  variant (negative controls only): 'drop_detector',
    'drop_obs_x', 'dup_detector', 'drop_prep_mpp', 'dependent_observable'."""
    qs = set(c0.data) | stage_qubits(stages) | set(c_out.data)
    order = _qubit_order(qs, [REF])
    sp = Space(order)
    st = CssState(order, protected=[REF])
    circ = stim.Circuit()
    for q in order:
        circ.append('QUBIT_COORDS', [sp.idx[q]], sp.coords(q))
    detectors: list[int] = []
    prep: list[tuple[tuple, int]] = []
    slices: list[dict[str, Any]] = []
    active = set(c0.data)
    noise_set = None if noise_slices is None else set(noise_slices)
    k_steps: list[int] = []
    dropped = {'det': False}

    def emit_det(recs: int) -> None:
        if variant == 'drop_detector' and not dropped['det']:
            dropped['det'] = True
            return
        circ.append('DETECTOR', [stim.target_rec(r - st.n_rec) for r in _bits(recs)], [len(detectors)])
        detectors.append(recs)
        if variant == 'dup_detector' and not dropped['det']:
            dropped['det'] = True
            circ.append('DETECTOR', [stim.target_rec(r - st.n_rec) for r in _bits(recs)], [len(detectors)])
            detectors.append(recs)

    def meas(p: tuple, body: bool) -> dict[str, Any]:
        if len(p) == 1 and body:
            circ.append({'X': 'MX', 'Z': 'M'}[p[0][1]], [sp.idx[p[0][0]]])
            info = st.single_measure(p[0][0], p[0][1])
            active.discard(p[0][0])
        else:
            circ.append('MPP', sp.targets(p))
            info = st.measure(p)
        if body and info['kind'] == 'deterministic' and not info['protected']:
            emit_det(info['relation'] ^ (1 << info['record']))
        return info

    def slice_(why: str) -> None:
        k = len(slices)
        act = sorted(active, key=lambda q: sp.idx[q])
        slices.append({'index': k, 'why': why, 'n_active': len(act)})
        if noise is not None and (noise_set is None or k in noise_set) and act:
            circ.append('X_ERROR', [sp.idx[q] for q in act], noise)
            circ.append('Z_ERROR', [sp.idx[q] for q in act], noise)
        if inject and k in inject:
            for q, b in inject[k]:
                circ.append(f'{b}_ERROR', [sp.idx[q]], 1.0)
        circ.append('TICK')

    # preparation (noiseless): input tiles, X_R X_in, Z_R Z_in
    prep_ops = _tile_paulis(c0) + [ref_pauli('X', c0.logical_x), ref_pauli('Z', c0.logical_z)]
    for i, p in enumerate(prep_ops):
        if variant == 'drop_prep_mpp' and i == 0:
            continue                           # omitted from circuit and tracker; (iv) compares to prep_ops
        info = meas(p, False)
        prep.append((p, info['record']))
    prep_end = st.n_rec
    expected = [st.pmask(p) for p in prep_ops]
    rank_exp = sum(ci.gf2_rank(m for b, m in expected if b == x) for x in 'XZ')
    n_gens = sum(len(st.gens[b]) for b in 'XZ')
    prep_tracker_ok = n_gens == rank_exp and all(st.relation(b, m) is not None for b, m in expected)
    prep_circuit = circ.copy()
    slice_('after preparation')
    # body = S_cand
    last = len(stages) - 1
    st.keep = {st.pmask(t.pauli)[1] for t in c0.tiles}
    for i, stg in enumerate(stages):
        if stg.get('code') is not None:
            st.keep = {st.pmask(t.pauli)[1] for t in stg['code'].tiles}
        if stg['type'] == 'R':
            for q, b in stg['resets']:
                circ.append({'X': 'RX', 'Z': 'R'}[b], [sp.idx[q]])
                st.reset(q, b)
                active.add(q)
            slice_(f'after reset stage {i}')
        elif stg['type'] == 'M':
            for p in stg['paulis']:
                meas(p, True)
            if stg.get('round') is not None:
                nxt = stages[i + 1] if i < last else None
                if nxt is None or nxt.get('round') is None or nxt['round'] <= stg['round']:
                    k_steps.append(len(active) - st.code_rank(active))
                if i < last:
                    slice_(f'after round {stg["round"]}')
        else:
            raise ci.ToolError('U stage in a CSS window')
    n_tau = st.n_rec
    tau_circuit = circ.copy()
    # tau_B: C (m1), S(R) (m1), terminal group (R5)
    rb = 1 << st.idx[REF]
    lx = st.pmask(c_out.logical_x)[1]
    lz = st.pmask(c_out.logical_z)[1]
    cm1 = {'X': [], 'Z': []}
    ops = {('X', 'X'): (rb | lx, 0), ('X', 'Y'): (rb | lx, lz), ('X', 'Z'): (rb, lz),
           ('Z', 'X'): (lx, rb), ('Z', 'Y'): (lx, rb | lz), ('Z', 'Z'): (0, rb | lz)}
    for (a, q), (xm, zm) in ops.items():
        if css_member(st, xm, zm):
            cm1[a].append(q)
    sr1 = 0 if (css_member(st, rb, 0) or css_member(st, 0, rb) or css_member(st, rb, rb)) else 1
    term = terminal_group(st, c_out)
    # terminal measurements
    observables: dict[int, int] = {}
    t_rel: list[dict[str, Any]] = []
    terminal = []
    for obs, b in enumerate('XZ'):
        lp = c_out.logical_x if b == 'X' else c_out.logical_z
        info = meas(ref_pauli(b, lp), False)
        row = {'basis': b, 'record': info['record'], 'kind': info['kind']}
        if info['kind'] == 'deterministic':
            recs = info['relation'] ^ (1 << info['record'])
            if b in cm1[b]:
                row['class'] = 'O_present'
                if variant == 'dependent_observable' and obs == 1:
                    recs = observables.get(0, recs)     # O_Z := O_X (dependent observable)
                if not (variant == 'drop_obs_x' and b == 'X'):
                    circ.append('OBSERVABLE_INCLUDE', [stim.target_rec(r - st.n_rec) for r in _bits(recs)], obs)
                    observables[obs] = recs
            else:
                row['class'] = 'T_rel'
                t_rel.append({'records': recs, 'predicted_parity': 0})
        else:
            row['class'] = 'random'
        terminal.append(row)
    return {'kind': 'css', 'circuit': circ, 'space': sp, 'detectors': [{'records': d} for d in detectors],
            'observables': observables, 't_rel': t_rel, 'terminal': terminal, 'prep': prep, 'prep_end': prep_end,
            'prep_tracker_ok': prep_tracker_ok, 'prep_circuit': prep_circuit, 'tau_circuit': tau_circuit,
            'n_tau': n_tau, 'n_records': st.n_rec, 'slices': slices, 'k_steps': k_steps, 'C_m1': cm1, 'SR_m1': sr1,
            'terminal_group': term, 'lost': st.lost, 'harness': True, 'r_x': prep[-2][1], 'r_z': prep[-1][1],
            'c0': c0, 'stages': list(stages), 'c_out': c_out, 'ref': REF, 'schedule': schedule_meta(stages),
            'information_loss': len(observables) < 2}


def terminal_group(st: CssState, c_out: ci.Code) -> dict[str, Any]:
    """R5 at tau_B: S_T restricted to data(P*) vs the P* tile group (signs ignored)."""
    inside = st.mask(c_out.data)
    missing = [p for p in _tile_paulis(c_out) if not st.in_group(p)]
    out: dict[str, Any] = {'missing': [ci.pj(p) for p in missing]}
    ranks = {}
    extra = []
    for b in 'XZ':
        masks = [row[0] for row in st.gens[b].values() if not row[0] & st.protected]
        r_t, basis = _restricted_rank(masks, inside)
        pmasks = [st.pmask(t.pauli)[1] for t in c_out.tiles if t.basis == b]
        r_p = ci.gf2_rank(pmasks)
        r_u = ci.gf2_rank(list(basis) + pmasks)
        pb = ci.GF2Basis()
        for m in pmasks:
            pb.add(m, 0)
        for v in basis:
            if pb.reduce(v)[0] and len(extra) < 6:
                extra.append([[*ci.qj(st.qubits[i]), b] for i in _bits(v)])
        ranks[b] = {'S_T_data': r_t, 'P': r_p, 'intersection': r_t + r_p - r_u}
    out['ranks'] = ranks
    out['extra'] = extra
    out['rank_S_T_data'] = sum(v['S_T_data'] for v in ranks.values())
    out['rank_P'] = sum(v['P'] for v in ranks.values())
    out['rank_intersection'] = sum(v['intersection'] for v in ranks.values())
    out['equal'] = not missing and out['rank_S_T_data'] == out['rank_P'] == out['rank_intersection']
    return out


# ── generic window for fixtures with unitary stages (m1 via _common_interface.Tracker) ─────

def _rel_mask(rel: dict[str, Any]) -> int:
    """Record mask of a ci.Tracker relation (reset factors are +1 eigenvalues and drop out)."""
    m = 0
    for r in rel['records']:
        if isinstance(r, int):
            m ^= 1 << r
    return m


def _ref_key(c0: ci.Code) -> Any:
    k = c0.data[0]
    return -1 if not isinstance(k, tuple) else (-99, -99)


def run_window_generic(c0: ci.Code, stages: Sequence[dict[str, Any]], c_out: ci.Code, *,
                       noise: float | None = NOISE_P) -> dict[str, Any]:
    ref = _ref_key(c0)
    rp = lambda b, lp: ((ref, b),) + tuple((q, b) for q, _ in lp)
    qs = set(c0.data) | stage_qubits(stages) | set(c_out.data) | {ref}
    prep_ops = _tile_paulis(c0) + [rp('X', c0.logical_x), rp('Z', c0.logical_z)]
    tr = ci.Tracker(qs, prep_ops, {})
    sp = tr.sp
    circ = stim.Circuit()
    for q, i in sp.idx.items():
        circ.append('QUBIT_COORDS', [i], sp.coords(q))
    for p in prep_ops:
        circ.append('MPP', sp.mpp_targets(p))
    prep = [(p, i) for i, p in enumerate(prep_ops)]
    prep_end = tr.n_meas
    prep_circuit = circ.copy()
    expected = [sp.ps(p) for p in prep_ops]
    prep_tracker_ok = len(tr.gens) == len(prep_ops) and all(tr.relation(p) is not None for p in expected)
    active = set(c0.data)
    slices = []

    def slice_(why):
        act = sorted(active, key=lambda q: sp.idx[q])
        slices.append({'index': len(slices), 'why': why, 'n_active': len(act)})
        if noise is not None and act:
            circ.append('X_ERROR', [sp.idx[q] for q in act], noise)
            circ.append('Z_ERROR', [sp.idx[q] for q in act], noise)
        circ.append('TICK')

    detectors = []
    slice_('after preparation')
    for s, stg in enumerate(stages):
        if stg['type'] == 'R':
            for q, b in stg['resets']:
                circ.append({'X': 'RX', 'Y': 'RY', 'Z': 'R'}[b], [sp.idx[q]])
                tr.reset(q, b, s)
                active.add(q)
            slice_(f'after reset stage {s}')
        elif stg['type'] == 'U':
            for g, qq in stg['gates']:
                circ.append(g, [sp.idx[q] for q in qq])
            tr.unitary(stg['gates'], s)
        else:
            for j, p in enumerate(stg['paulis']):
                circ.append('MPP', sp.mpp_targets(p))
                info = tr.measure(p, s, j)
                rel = info.get('relation')
                if info['kind'] == 'deterministic':
                    recs = _rel_mask(rel) ^ (1 << info['record'])
                    n_now = tr.n_meas
                    circ.append('DETECTOR', [stim.target_rec(r - n_now) for r in _bits(recs)], [len(detectors)])
                    detectors.append({'records': recs, 'predicted_parity': 0 if rel['sign'] == 1 else 1})
    n_tau = tr.n_meas
    tau_circuit = circ.copy()
    cm1 = {'X': [], 'Z': []}
    lx, lz = sp.ps(c_out.logical_x), sp.ps(c_out.logical_z)
    ly = (lx * lz) * 1j
    for a in 'XZ':
        ra = stim.PauliString(sp.n)
        ra[sp.idx[ref]] = a
        for qn, qp in (('X', lx), ('Y', ly), ('Z', lz)):
            if tr.relation(ra * qp) is not None:
                cm1[a].append(qn)
    sr1 = 1
    for a in 'XYZ':
        ra = stim.PauliString(sp.n)
        ra[sp.idx[ref]] = a
        if tr.relation(ra) is not None:
            sr1 = 0
    observables, obs_parity, t_rel, terminal = {}, {}, [], []
    for obs, b in enumerate('XZ'):
        lp = c_out.logical_x if b == 'X' else c_out.logical_z
        p = rp(b, lp)
        circ.append('MPP', sp.mpp_targets(p))
        info = tr.measure(p, len(stages), obs)
        row = {'basis': b, 'record': info['record'], 'kind': info['kind']}
        rel = info.get('relation')
        if info['kind'] == 'deterministic':
            recs = _rel_mask(rel) ^ (1 << info['record'])
            par = 0 if rel['sign'] == 1 else 1
            if b in cm1[b]:
                row['class'] = 'O_present'
                circ.append('OBSERVABLE_INCLUDE', [stim.target_rec(r - tr.n_meas) for r in _bits(recs)], obs)
                observables[obs] = recs
                obs_parity[obs] = par
            else:
                row['class'] = 'T_rel'
                t_rel.append({'records': recs, 'predicted_parity': par})
        else:
            row['class'] = 'random'
        terminal.append(row)
    return {'kind': 'generic', 'circuit': circ, 'space': sp, 'detectors': detectors, 'observables': observables,
            'observable_parity': obs_parity, 't_rel': t_rel, 'terminal': terminal, 'prep': prep, 'prep_end': prep_end, 'prep_tracker_ok': prep_tracker_ok,
            'prep_circuit': prep_circuit, 'tau_circuit': tau_circuit, 'n_tau': n_tau, 'n_records': tr.n_meas,
            'slices': slices, 'k_steps': [], 'C_m1': cm1, 'SR_m1': sr1, 'terminal_group': None, 'lost': tr.lost,
            'harness': True, 'r_x': prep[-2][1], 'r_z': prep[-1][1], 'c0': c0, 'stages': list(stages),
            'c_out': c_out, 'ref': ref, 'schedule': schedule_meta(stages),
            'information_loss': len(observables) < 2}


# ── m3: signed flow existence with dual certificates ─────────────────────

def flow_basis(circ: stim.Circuit, n: int) -> dict[str, Any]:
    """Fully reduced (RREF) basis of ``flow_generators()`` as 4n-bit vectors (in X|in Z|out X|out Z)."""
    nm = circ.num_measurements
    gens = []
    piv: dict[int, list[int]] = {}
    for f in circ.flow_generators():
        i, o = f.input_copy(), f.output_copy()
        v = 0
        if len(i):
            v |= _ps_bits(i, n)
        if len(o):
            v |= _ps_bits(o, n) << (2 * n)
        ms = 0
        for m in f.measurements_copy():
            ms ^= 1 << (m if m >= 0 else nm + m)
        gens.append(v)
        w, msw = v, ms
        while w:
            p = w.bit_length() - 1
            if p not in piv:
                piv[p] = [w, msw]
                break
            w ^= piv[p][0]
            msw ^= piv[p][1]
    order = sorted(piv)
    for k_i, pk in enumerate(order):
        rk = piv[pk]
        for pj in order[k_i + 1:]:
            rj = piv[pj]
            if (rj[0] >> pk) & 1:
                rj[0] ^= rk[0]
                rj[1] ^= rk[1]
    return {'pivots': piv, 'generators': gens, 'n': n}


def flow_exists(fb: dict[str, Any], circ: stim.Circuit, inp: stim.PauliString, out: stim.PauliString) -> dict[str, Any]:
    n = fb['n']
    t = _ps_bits(inp, n) | (_ps_bits(out, n) << (2 * n))
    piv = fb['pivots']
    r, ms = t, 0
    for p, row in piv.items():
        if (t >> p) & 1:
            r ^= row[0]
            ms ^= row[1]
    if r:
        p = r.bit_length() - 1
        y = 1 << p
        for pk, row in piv.items():
            if (row[0] >> p) & 1:
                y |= 1 << pk
        ok = ((y & t).bit_count() & 1) == 1 and all(((y & g).bit_count() & 1) == 0 for g in fb['generators'])
        return {'exists': False, 'certificate': _bits(y), 'certificate_verified': ok}
    rec = _bits(ms)
    if circ.has_flow(stim.Flow(input=inp, output=out, measurements=rec), unsigned=False):
        sign = 1
    elif circ.has_flow(stim.Flow(input=inp, output=-out, measurements=rec), unsigned=False):
        sign = -1
    else:
        return {'exists': None, 'error': 'solver flow fails signed has_flow for both signs'}
    return {'exists': True, 'sign': sign, 'measurements': rec}


def flow_generator_vectors(circ: stim.Circuit, n: int) -> list[int]:
    """``flow_generators()`` as 4n-bit vectors (in X|in Z|out X|out Z), measurements dropped."""
    out = []
    for f in circ.flow_generators():
        i, o = f.input_copy(), f.output_copy()
        v = 0
        if len(i):
            v |= _ps_bits(i, n)
        if len(o):
            v |= _ps_bits(o, n) << (2 * n)
        out.append(v)
    return out


def certificate_holds(gens: Sequence[int], n: int, inp: stim.PauliString, out: stim.PauliString,
                      cert_coords: Sequence[int]) -> bool:
    """The coordinates sum to 0 on every flow generator vector and to 1 on the target flow."""
    y = 0
    for c in cert_coords:
        y |= 1 << c
    t = _ps_bits(inp, n) | (_ps_bits(out, n) << (2 * n))
    return ((y & t).bit_count() & 1) == 1 and all(((y & v).bit_count() & 1) == 0 for v in gens)


def verify_flow_certificate(circ: stim.Circuit, n: int, inp: stim.PauliString, out: stim.PauliString,
                            cert_coords: Sequence[int]) -> bool:
    """Independent re-check: the coordinates sum to 0 on every flow generator and to 1 on the target."""
    return certificate_holds(flow_generator_vectors(circ, n), n, inp, out, cert_coords)


def verify_m3_evidence(built: dict[str, Any], evidence: Any) -> list[str]:
    """Independent re-check of stored m3 evidence against the actual ideal circuit of the window
    (input tiles as records, then S_cand): every absent flow's certificate rows annihilate every
    ``flow_generators()`` vector and hit the target; every present flow holds with its stored sign and
    records (signed ``has_flow``) and fails with the opposite sign."""
    if not isinstance(evidence, dict):
        return ['m3 evidence missing']
    circ = m3_circuit(built)
    n = built['space'].n
    gens = None
    probs = []
    for a in 'XZ':
        li = _logical_ps(built, built['c0'], a)
        for q in Q_COLS:
            k = f'{a}->{q}'
            ev = evidence.get(k)
            if not isinstance(ev, dict):
                probs.append(f'm3 {k}: evidence missing')
                continue
            lo = _logical_ps(built, built['c_out'], q)
            if ev.get('exists') is False:
                if gens is None:
                    gens = flow_generator_vectors(circ, n)
                coords = ev.get('certificate')
                if not coords or not all(isinstance(x, int) and 0 <= x < 4 * n for x in coords) \
                        or not certificate_holds(gens, n, li, lo, coords):
                    probs.append(f'm3 {k}: certificate rows do not verify against the flow generators')
            elif ev.get('exists') is True:
                rec, s = ev.get('measurements'), ev.get('sign')
                nm = circ.num_measurements
                if s not in (1, -1) or not isinstance(rec, list) or not all(isinstance(x, int) and 0 <= x < nm for x in rec):
                    probs.append(f'm3 {k}: present flow without a valid sign / record list')
                    continue
                out = lo if s == 1 else -lo
                if not circ.has_flow(stim.Flow(input=li, output=out, measurements=rec), unsigned=False) or \
                        circ.has_flow(stim.Flow(input=li, output=-out, measurements=rec), unsigned=False):
                    probs.append(f'm3 {k}: stored signed flow does not hold')
            else:
                probs.append(f'm3 {k}: existence undetermined')
    return probs


def _logical_ps(built: dict[str, Any], code: ci.Code, which: str) -> stim.PauliString:
    sp: Space | ci.Space = built['space']
    x, z = sp.ps(code.logical_x), sp.ps(code.logical_z)
    if which == 'X':
        return x
    if which == 'Z':
        return z
    y = (x * z) * 1j
    return y if y.sign in (1, -1) else -y


def m3_circuit(built: dict[str, Any]) -> stim.Circuit:
    """The ideal m3 circuit of a window: input tiles as noiseless records, then S_cand (one measurement
    per instruction plus TICK)."""
    c0, stages = built['c0'], built['stages']
    sp = built['space']
    tg = sp.targets if isinstance(sp, Space) else sp.mpp_targets
    circ = stim.Circuit()
    circ.append('I', [sp.n - 1])
    for p in _tile_paulis(c0):
        circ.append('MPP', tg(p))
        circ.append('TICK')
    for stg in stages:
        if stg['type'] == 'R':
            for q, b in stg['resets']:
                circ.append({'X': 'RX', 'Y': 'RY', 'Z': 'R'}[b], [sp.idx[q]])
            circ.append('TICK')
        elif stg['type'] == 'U':
            for g, qq in stg['gates']:
                circ.append(g, [sp.idx[q] for q in qq])
            circ.append('TICK')
        else:
            for p in stg['paulis']:
                circ.append('MPP', tg(p))
                circ.append('TICK')
    return circ


def m3_matrix(built: dict[str, Any]) -> dict[str, Any]:
    """C by signed flows on the ideal circuit (input tiles as records, then S_cand)."""
    c0, c_out = built['c0'], built['c_out']
    n = built['space'].n
    circ = m3_circuit(built)
    fb = flow_basis(circ, n)
    cm3 = {'X': [], 'Z': []}
    evidence = {}
    for a in 'XZ':
        li = _logical_ps(built, c0, a)
        for q in Q_COLS:
            lo = _logical_ps(built, c_out, q)
            r = flow_exists(fb, circ, li, lo)
            evidence[f'{a}->{q}'] = r
            if r.get('exists'):
                cm3[a].append(q)
    bad = [k for k, v in evidence.items() if v.get('exists') is None
           or (v.get('exists') is False and not v.get('certificate_verified'))]
    return {'C_m3': cm3, 'evidence': evidence, 'problems': bad, 'circuit': circ}


def _peek_matrix(built: dict[str, Any], seed: int) -> tuple[dict[str, list[str]], int, list[tuple[tuple, int, int]]]:
    sp = built['space']
    sim = stim.TableauSimulator(seed=seed)
    sim.set_num_qubits(sp.n)
    sim.do_circuit(built['tau_circuit'].without_noise())
    ref = built['ref']
    cm2 = {'X': [], 'Z': []}
    for a in 'XZ':
        ra = stim.PauliString(sp.n)
        ra[sp.idx[ref]] = a
        for q in Q_COLS:
            if sim.peek_observable_expectation(ra * _logical_ps(built, built['c_out'], q)) != 0:
                cm2[a].append(q)
    sr = 1
    for a in 'XYZ':
        ra = stim.PauliString(sp.n)
        ra[sp.idx[ref]] = a
        if sim.peek_observable_expectation(ra) != 0:
            sr = 0
    return cm2, sr, []


def gate_tool(built: dict[str, Any], *, seeds: Sequence[int] = RANK_SEEDS, with_m3: bool = True) -> dict[str, Any]:
    """G_tool (i)-(vii) of plan-12 R6.  Any failure makes the window a tool_failure."""
    circ: stim.Circuit = built['circuit'].without_noise()
    sp = built['space']
    prep_end = built['prep_end']
    out: dict[str, Any] = {}
    # (i)-(iii) conditional record-space rank (body + terminal), TableauSimulator peeks
    sim = stim.TableauSimulator(seed=seeds[0])
    sim.set_num_qubits(sp.n)
    rec = 0
    n_body = n_random = 0
    for inst in circ.flattened():
        name = inst.name
        if name in ('QUBIT_COORDS', 'DETECTOR', 'OBSERVABLE_INCLUDE', 'TICK'):
            continue
        if name in ('MPP', 'M', 'MX'):
            groups = _mpp_groups(inst) if name == 'MPP' else [[(t.value, 'Z' if name == 'M' else 'X')]
                                                                for t in inst.targets_copy()]
            for g in groups:
                ps = stim.PauliString(sp.n)
                for qi, b in g:
                    ps[qi] = b
                if rec >= prep_end:
                    n_body += 1
                    if sim.peek_observable_expectation(ps) == 0:
                        n_random += 1
                sim.measure_observable(ps)
                rec += 1
            continue
        sim.do(inst)
    body_mask = ((1 << built['n_records']) - 1) ^ ((1 << prep_end) - 1)
    dv = [d['records'] for d in built['detectors']]
    ov = [built['observables'][k] for k in sorted(built['observables'])]
    tv = [t['records'] for t in built['t_rel']]
    allv = dv + ov + tv
    r_body = ci.gf2_rank([v & body_mask for v in allv])
    out['i_rank_equation'] = {'M_B': n_body, 'random_B': n_random, 'rank_body': r_body,
                              'D': len(dv), 'O_present': len(ov), 'T_rel': len(tv), 'ok': n_body - n_random == r_body}
    out['ii_detectors_independent'] = ci.gf2_rank(dv) == len(dv)
    out['iii_all_independent'] = ci.gf2_rank(allv) == len(allv)
    # (iv) preparation consistency: tracker group and tableau signs of every prep operator
    sign_ok = True
    for s in seeds:
        sm = stim.TableauSimulator(seed=s)
        sm.set_num_qubits(sp.n)
        sm.do_circuit(built['prep_circuit'])
        recs = sm.current_measurement_record()
        for p, r in built['prep']:
            if r >= len(recs) or sm.peek_observable_expectation(sp.ps(p)) != (-1 if recs[r] else 1):
                sign_ok = False
    out['iv_preparation'] = {'tracker_group': built['prep_tracker_ok'], 'tableau_signs': sign_ok,
                             'ok': built['prep_tracker_ok'] and sign_ok}
    # (v) noiseless parities (TableauSimulator seeds + reference sample)
    par_ok = True
    samples = []
    for s in seeds:
        sm = stim.TableauSimulator(seed=s)
        sm.set_num_qubits(sp.n)
        sm.do_circuit(circ)
        samples.append(sm.current_measurement_record())
    samples.append(list(circ.reference_sample()))
    for recs in samples:
        for d in built['detectors']:
            if sum(recs[r] for r in _bits(d['records'])) % 2 != d.get('predicted_parity', 0):
                par_ok = False
        for k, v in built['observables'].items():
            if sum(recs[r] for r in _bits(v)) % 2 != built.get('observable_parity', {}).get(k, 0):
                par_ok = False
        for t in built['t_rel']:
            if sum(recs[r] for r in _bits(t['records'])) % 2 != t['predicted_parity']:
                par_ok = False
    out['v_noiseless_parities'] = par_ok
    # (vi) C by m1/m2/m3 and S(R) by m1/m2
    cm1, sr1 = built['C_m1'], built['SR_m1']
    m2 = [_peek_matrix(built, s) for s in seeds]
    cm2, sr2 = m2[0][0], m2[0][1]
    m2_stable = all(x[0] == cm2 and x[1] == sr2 for x in m2)
    vi = {'C_m1': cm1, 'C_m2': cm2, 'S_R_m1': sr1, 'S_R_m2': sr2, 'm2_seed_stable': m2_stable}
    if with_m3:
        m3 = m3_matrix(built)
        vi['C_m3'] = m3['C_m3']
        vi['m3_evidence'] = {k: {kk: vv for kk, vv in v.items()} for k, v in m3['evidence'].items()}
        vi['m3_problems'] = m3['problems']
        vi['ok'] = (cm1 == cm2 == m3['C_m3'] and sr1 == sr2 and m2_stable and not m3['problems'])
    else:
        vi['ok'] = cm1 == cm2 and sr1 == sr2 and m2_stable
    out['vi_C_S_R'] = vi
    # (vii) first terminal determinism and the O_present basis set
    first = built['terminal'][0]
    o_basis = sorted({'XZ'[k] for k in built['observables']})
    want = sorted(b for b in 'XZ' if b in cm1[b])
    out['vii_terminal'] = {'first_deterministic': first['kind'] == 'deterministic', 'C_XX': 'X' in cm1['X'],
                           'O_present_bases': o_basis, 'expected_bases': want,
                           'ok': (first['kind'] == 'deterministic') == ('X' in cm1['X']) and o_basis == want}
    reasons = [k for k in ('i_rank_equation', 'iv_preparation', 'vi_C_S_R', 'vii_terminal') if not out[k]['ok']]
    reasons += [k for k in ('ii_detectors_independent', 'iii_all_independent', 'v_noiseless_parities') if not out[k]]
    out['ok'] = not reasons
    out['failed'] = reasons
    return out


def analyse_window(built: dict[str, Any], b: dict[str, int] | None, *, verify: bool = True,
                   with_m3: bool = True) -> dict[str, Any]:
    """G_tool -> G_lp -> G_obs -> d_win; returns the JSON evidence record of one window."""
    rec: dict[str, Any] = {'schedule': built['schedule'], 'k_steps': built['k_steps'],
                           'terminal': [{k: v for k, v in t.items()} for t in built['terminal']],
                           'n_detectors': len(built['detectors']), 'n_T_rel': len(built['t_rel']),
                           'terminal_group': built['terminal_group']}
    try:
        g = gate_tool(built, with_m3=with_m3)
    except (ValueError, ci.ToolError, ToolMismatch) as ex:
        rec.update(G_tool={'ok': False, 'failed': ['exception'], 'reason': str(ex)[:300]}, status='tool_failure')
        return rec
    rec['G_tool'] = g
    if not g['ok']:
        rec['status'] = 'tool_failure'
        return rec
    cls = classify_map(built['C_m1'], built['SR_m1'])
    rec['C'] = built['C_m1']
    rec['S_R'] = built['SR_m1']
    rec.update(cls)
    rec['G_lp'] = cls['classification'] == 'identity'
    if not rec['G_lp']:
        rec['status'] = 'fail_R4'
        rec['d_win'] = {o: {'status': f'not_applicable:{cls["classification"]}'} for o in 'XZ'}
        return rec
    rec['G_obs'] = len(built['observables']) == 2 and g['iii_all_independent']
    if not rec['G_obs']:
        rec['status'] = 'tool_failure'
        rec['reason'] = 'G_obs: an identity window without two independent observables'
        return rec
    needs = {'X': b['Z'], 'Z': b['X']} if b is not None else None
    try:
        dist = window_distances(built, verify=verify)
        # a value below the baseline is failure evidence only with a re-injected witness
        if not verify and needs and any(dist[o].get('value') is not None and dist[o]['value'] < needs[o] for o in 'XZ'):
            dist = window_distances(built, verify=True)
    except (ToolMismatch, ValueError) as ex:
        rec.update(status='tool_failure', reason=str(ex)[:300])
        return rec
    rec['window'] = {k: dist[k] for k in ('n_detectors', 'n_errors', 'graphlike', 'max_detectors_per_error')}
    rec['d_win'] = {o: {k: v for k, v in dist[o].items()} for o in 'XZ'}
    if needs is not None:
        vals = {o: dist[o].get('value') for o in 'XZ'}
        below = [o for o in 'XZ' if vals[o] is not None and vals[o] < needs[o]
                 and (dist[o].get('status') == 'exact' or dist[o].get('witness_verified'))]
        if below:
            rec['protection'] = 'degraded'
            rec['below_baseline'] = below
        elif all(dist[o].get('status') == 'exact' and vals[o] is not None and vals[o] >= needs[o] for o in 'XZ'):
            rec['protection'] = 'protected'
        else:
            rec['protection'] = 'not_determined'
        rec['margin'] = (min(vals[o] - needs[o] for o in 'XZ') if all(v is not None for v in vals.values()) else None)
    rec['status'] = 'ok'
    return rec


def _sym(ps: stim.PauliString, n: int) -> int:
    return _ps_bits(ps, n)


def _qmask(n: int, qs: Iterable[int]) -> int:
    m = 0
    for q in qs:
        m |= (1 << q) | (1 << (q + n))
    return m


def _restrict(vecs: Sequence[int], inside: int) -> list[int]:
    """Basis of the subgroup of span(vecs) supported inside ``inside`` (symplectic bit vectors)."""
    rank, basis = _restricted_rank(vecs, inside)
    return basis


def _sym_items(v: int, n: int) -> list[tuple[int, str]]:
    out = []
    for i in range(n):
        x, z = (v >> i) & 1, (v >> (i + n)) & 1
        if x or z:
            out.append((i, 'Y' if x and z else ('X' if x else 'Z')))
    return out


def output_extraction(circuit: stim.Circuit, n: int, q0: Sequence[int], r: int, tiles: Sequence[stim.PauliString],
                      lx: stim.PauliString, lz: stim.PauliString, *, seeds: Sequence[int] = RANK_SEEDS,
                      names: Sequence[Any] | None = None) -> dict[str, Any]:
    """Actual output of a noiseless circuit (harness + body) on Q0 with the reference qubit r (plan-12 R2):
    (a) S_act = stabilizers supported on Q0, rank, k_act; (b) the actual logical pair (operators L with
    X_R L / Z_R L in S); (c) S_tile vs S_act and the extra generators; (d) S(Q0), S(Q0+R) and the qubits
    outside Q0+R carrying the cross terms; (e) validity of the designated pair; seed independence."""
    groups = []
    for s in seeds:
        sim = stim.TableauSimulator(seed=s)
        sim.set_num_qubits(n)
        sim.do_circuit(circuit.without_noise())
        groups.append([_sym(p, n) for p in sim.canonical_stabilizers()])
    rank_all = ci.gf2_rank(groups[0])
    seed_independent = all(ci.gf2_rank(groups[0] + g) == rank_all == ci.gf2_rank(g) for g in groups[1:])
    S = groups[0]
    q0 = list(q0)
    in_q0 = _qmask(n, q0)
    in_q0r = in_q0 | _qmask(n, [r])
    s_q0 = _restrict(S, in_q0)
    s_q0r = _restrict(S, in_q0r)
    k_act = len(q0) - len(s_q0)
    tile_v = [_sym(t, n) for t in tiles]
    b_q0 = ci.GF2Basis()
    for v in s_q0:
        b_q0.add(v, 0)
    tiles_in = [b_q0.reduce(v)[0] == 0 for v in tile_v]
    b_tile = ci.GF2Basis()
    for v in tile_v:
        b_tile.add(v, 0)
    k_tile = len(q0) - len(b_tile)
    extra = []
    for v in s_q0:
        if b_tile.reduce(v)[0]:
            b_tile.add(v, 0)
            extra.append(v)
    rx, rz = 1 << r, 1 << (r + n)
    rmask = rx | rz
    actual = {}
    for name, want in (('X', rx), ('Z', rz)):
        cand = None
        for v in s_q0r:
            if v & rmask == want:
                cand = v
                break
        if cand is None:
            # combine two R-carrying generators if needed
            for a, b in itertools.combinations(s_q0r, 2):
                if (a ^ b) & rmask == want:
                    cand = a ^ b
                    break
        actual[name] = None if cand is None else cand & ~rmask
    vx, vz = _sym(lx, n), _sym(lz, n)
    bq0r = ci.GF2Basis()
    for v in s_q0r:
        bq0r.add(v, 0)
    designated = {'X_R_X_in_S': bq0r.reduce(vx | rx)[0] == 0, 'Z_R_Z_in_S': bq0r.reduce(vz | rz)[0] == 0}
    sym_comm = lambda a, b: ((((a & ((1 << n) - 1)) & (b >> n)) ^ ((a >> n) & (b & ((1 << n) - 1)))).bit_count() & 1) == 0
    designated['commute_with_S_act'] = all(sym_comm(vx, v) and sym_comm(vz, v) for v in s_q0)
    designated['valid'] = all(designated.values())
    s_entropy_q0 = len(q0) - len(s_q0)
    s_entropy_q0r = len(q0) + 1 - len(s_q0r)
    outside_cross: set = set()
    if s_entropy_q0r:
        # qubits outside Q0+R in the cross generators (after reduction by the outside-only subgroup)
        out_mask = ((1 << (2 * n)) - 1) & ~in_q0r
        s_out = _restrict(S, out_mask)
        bo = ci.GF2Basis()
        for v in s_out:
            bo.add(v, 0)
        bq = ci.GF2Basis()
        for v in s_q0r:
            bq.add(v, 0)
        for v in S:
            if bq.reduce(v & in_q0r)[0] and v & out_mask:
                w = bo.reduce(v & out_mask)[0]
                for i in range(n):
                    if (w >> i) & 1 or (w >> (i + n)) & 1:
                        outside_cross.add(i)
    nm = (lambda i: ci.qj(names[i]) if names is not None else i)
    pj = (lambda v: None if v is None else [[nm(i), b] for i, b in _sym_items(v, n)])
    return {'n_qubits': n, 'Q0': len(q0), 'rank_S': rank_all, 'seed_independent': seed_independent,
            'a': {'rank_S_act': len(s_q0), 'k_act': k_act},
            'b': {'actual_X': pj(actual['X']), 'actual_Z': pj(actual['Z']),
                  'actual_X_weight': None if actual['X'] is None else len(_sym_items(actual['X'], n)),
                  'actual_Z_weight': None if actual['Z'] is None else len(_sym_items(actual['Z'], n))},
            'c': {'k_tile': k_tile, 'n_tiles': len(tiles), 'tiles_in_S_act': sum(tiles_in),
                  'S_tile_subset_S_act': all(tiles_in), 'n_extra_generators': len(extra),
                  'extra_generators': [pj(v) for v in extra]},
            'd': {'S_Q0': s_entropy_q0, 'S_Q0_R': s_entropy_q0r,
                  'entangled_outside_qubits': [nm(i) for i in sorted(outside_cross)]},
            'e': designated,
            'S_act_equals_S_tile': all(tiles_in) and not extra,
            '_extra': extra}


def slice_diagnostics(c0: ci.Code, stages: Sequence[dict[str, Any]], c_out: ci.Code) -> list[dict[str, Any]]:
    """d per noise slice (DEM restricted to one slice; recorded only, never a criterion)."""
    base = run_window(c0, stages, c_out, noise=None)
    out = []
    for k, s in enumerate(base['slices']):
        bw = run_window(c0, stages, c_out, noise_slices={k})
        try:
            d = window_distances(bw, verify=False)
            out.append({'slice': k, 'why': s['why'],
                        **{o: (d[o].get('status'), d[o].get('value')) for o in 'XZ'}})
        except (ToolMismatch, ValueError) as ex:
            out.append({'slice': k, 'why': s['why'], 'error': str(ex)[:200]})
    return out
