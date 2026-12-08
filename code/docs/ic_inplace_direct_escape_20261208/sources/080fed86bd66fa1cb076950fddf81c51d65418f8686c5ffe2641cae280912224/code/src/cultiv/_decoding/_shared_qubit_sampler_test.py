"""Structural regression tests for SharedQubitCultivationSampler (connected
IC→escape construction, 2026-10-26).

Scope (deterministic, no statistical experiments):
  * R1/R11  injection table: execution path (merged IC prefix → loser reset →
            winner suffix) vs an independent, continuously compiled reference
            circuit (IC chunks T_c + escape chunks L_c + shift_c).  Covers
            IC-internal back-propagated logical errors, logical errors at the
            IC/escape boundary, single Paulis near the boundary, growth and
            first-round errors; decoder verdicts for the logical cases.
  * R2      connected circuit == independent reference; prefix/suffix
            observable and record-reference correspondence with N_c.
  * R3      loser reset / winner preservation / re-initialisation basis.
  * R4      winner-corner placement (gate support), expanded allocation,
            IC-only circuit preserved, X-basis probe, prefix ≡ IC-only minus
            end boundary.
  * R5      split TICK, schedule and idle-noise accounting.
  * R6      executed-stream DEM projected onto corner c == N_c DEM.
  * R7      public sample() with controlled inputs and deterministic
            X_ERROR(1)/Y_ERROR(1)/Z_ERROR(1) injections (a)–(e).
  * R10     14 integer metrics recorded to COLLAB_METRICS_FILE (shots=4, seed=0)
            and asserted to be exactly 0.

Detector identity = the measurements a detector references (physical
position, pauli, occurrence index) + coords[2:5].  In the merged 4-corner
stream the occurrence index is counted over the corner's own IC
measurements + the suffix only (``counted`` of ``_measurement_ids``): the
other corners' IC measurements, some of them at positions the winner's
escape reuses, are not part of the corner's single-corner circuit.  Spatial
coordinate annotations of MPP-boundary detectors are only reported because
gen labels them with a sort-order minimum qubit
(gen/_chunk/_chunk_interface.py:187) that is not equivariant under
reflection/rotation.

NOT covered: fault distance, E2E error/discard rates, cost accounting,
suffix TICK optimisation, early-abort IC scheduler.  The availability of the
extra positions on a packed logical-qubit plane is an unverified physical
assumption.  A fired IC→escape boundary detector is not attributed to the IC
or to the escape.

Tests marked "[old API]" only use attributes that exist at the baseline
commit (through a small adapter where needed) so that they fail there for
the real defect (not for AttributeError).
"""
import collections
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
import pytest
import stim

import cultiv
import gen
from cultiv._construction._color_code import make_color_code
from cultiv._construction._escape_stage import (
    make_color_code_to_big_matchable_code_escape_chunks,
    make_hybrid_color_surface_code,
    make_post_escape_matchable_code,
)
from cultiv._construction._integration import flow_to_extra_coords
from cultiv._construction._surface_code import make_surface_code
from cultiv._decoding._hardware_cultivation_sampler import (
    _get_detector_coords_from_circuit,
)
from cultiv._decoding._shared_qubit_sampler import (
    SharedQubitCultivationSampler,
)

DSURFACE = 15
R_END = 5
NOISE = 1e-3
N_CORNERS = 4
METRIC_SHOTS = 4   # per d: one batch_size=1 noisy IC run per corner (R3) / sample(4) rng seed (R7)
METRIC_SEED = 0

_ANNOTATIONS = frozenset({
    'QUBIT_COORDS', 'SHIFT_COORDS', 'TICK', 'DETECTOR', 'OBSERVABLE_INCLUDE'})
_NOISE_NAMES = frozenset({
    'DEPOLARIZE1', 'DEPOLARIZE2', 'X_ERROR', 'Y_ERROR', 'Z_ERROR',
    'PAULI_CHANNEL_1', 'PAULI_CHANNEL_2', 'E', 'ELSE_CORRELATED_ERROR',
    'HERALDED_ERASE', 'HERALDED_PAULI_CHANNEL_1'})
_RESET_NAMES = frozenset({'R', 'RX', 'RY', 'RZ', 'MR', 'MRX', 'MRY', 'MRZ'})
_RESET_BASIS = {'R': 'Z', 'RZ': 'Z', 'RX': 'X', 'RY': 'Y'}
_MEAS_BASIS = {'M': 'Z', 'MZ': 'Z', 'MR': 'Z', 'MRZ': 'Z', 'MX': 'X', 'MRX': 'X',
               'MY': 'Y', 'MRY': 'Y'}
_TIMES = ("T0'", 'T0', 'T1', 'T2', 'T3')

# ── Independent geometry specification ────────────────────────────────────
_TIPS = {0: 0j, 1: 28 + 0j, 2: 14 + 14j, 3: 14 - 14j}


def T(c: int, q: complex) -> complex:
    q = complex(q)
    if c == 0:
        return q
    if c == 1:
        return 28 - q.conjugate()
    if c == 2:
        return -1j * q + (14 + 14j)
    if c == 3:
        return 1j * q + (14 - 14j)
    raise ValueError(c)


def L(c: int, q: complex) -> complex:
    """Linear (rotation/mirror) part of T_c: local frame of corner c."""
    return T(c, q) - T(c, 0)


def shift(c: int) -> complex:
    return T(c, 0)


def canon(q: complex) -> complex:
    q = complex(q)
    return complex(round(q.real, 4) + 0.0, round(q.imag, 4) + 0.0)


def xy(q: complex) -> tuple[float, float]:
    q = canon(q)
    return (q.real, q.imag)


# Codex independent measurement (baseline 82f5ece): escape positions of
# corners 1-3 that are outside (standard e2e positions ∪ 4-corner IC).
EXPECTED_EXTRA = {
    3: {
        0: [],
        1: [(1, -2), (3, -4), (5, -6), (6, 7), (7, -8), (8, 9), (9, -10),
            (10, 11), (12, 13), (16, -13), (18, -11), (19, 10), (20, -9),
            (21, 8), (22, -7), (23, 6), (24, -5), (25, 4), (25, 5), (26, -3),
            (28, -1)],
        2: [(19, 10), (19, 11)],
        3: [(9, -11), (9, -10)],
    },
    5: {
        0: [],
        1: [(1, -2), (3, -4), (5, -6), (7, -8), (10, 11), (12, 13), (16, -13),
            (18, -11), (20, -9), (21, 8), (21, 9), (22, -7), (22, 8), (23, 7),
            (23, 8), (24, -5), (25, 6), (26, -3), (28, -1)],
        2: [(20, 11), (21, 8), (21, 9), (22, 8), (22, 9), (23, 7)],
        3: [(5, -7), (5, -6), (6, -9), (6, -8), (7, -9), (7, -8), (8, -11)],
    },
}
EXPECTED_EXTRA_UNION_SIZE = {3: 23, 5: 26}
EXPECTED_NUM_QUBITS = {3: (462, 485), 5: (484, 510)}
EXPECTED_EXTRA_DATA = {
    3: {0: set(), 1: {(25, 4)}, 2: set(), 3: set()},
    5: {0: set(), 1: {(21, 8), (23, 7)}, 2: {(21, 8), (21, 9)},
        3: {(7, -9), (7, -8)}},
}
# New escape data qubit (local frame) whose first use is RX.
NEW_DATA_PROBE = {3: 3 + 4j, 5: 5 + 7j}


# ── Helpers ───────────────────────────────────────────────────────────────

def _coords_of(instructions) -> dict[int, complex]:
    out: dict[int, complex] = {}
    for inst in instructions:
        if inst.name == 'QUBIT_COORDS':
            a = inst.gate_args_copy()
            for t in inst.targets_copy():
                out[t.qubit_value] = canon(complex(a[0], a[1]))
    return out


def _qubit_targets(inst) -> list[int]:
    if inst.name in _ANNOTATIONS:
        return []
    return [t.qubit_value for t in inst.targets_copy()
            if not t.is_combiner and not t.is_measurement_record_target
            and not t.is_sweep_bit_target]


def _gate_support(instructions, *, include_noise: bool = False) -> set[int]:
    s: set[int] = set()
    for inst in instructions:
        if not include_noise and inst.name in _NOISE_NAMES:
            continue
        s.update(_qubit_targets(inst))
    return s


def _is_two_qubit(name: str) -> bool:
    try:
        return stim.gate_data(name).is_two_qubit_gate
    except Exception:
        return False


def _is_1q_unitary(name: str) -> bool:
    try:
        g = stim.gate_data(name)
        return g.is_unitary and g.is_single_qubit_gate
    except Exception:
        return False


def _is_physical(inst) -> bool:
    return inst.name not in _ANNOTATIONS and inst.name not in _NOISE_NAMES


def _noiseless(instructions):
    """Drop noise channels AND the measurement-flip probability that the gen
    noise model attaches to measurements (e.g. ``M(0.001)``)."""
    out = []
    for inst in instructions:
        if inst.name in _NOISE_NAMES:
            continue
        if (inst.name in _MEAS_BASIS or inst.name == 'MPP') and inst.gate_args_copy():
            out.append(stim.CircuitInstruction(inst.name, inst.targets_copy(), []))
        else:
            out.append(inst)
    return out


def _count_meas(inst) -> int:
    if inst.name in _MEAS_BASIS:
        return len(inst.targets_copy())
    if inst.name == 'MPP':
        return len(inst.target_groups())
    if inst.name in ('MXX', 'MYY', 'MZZ', 'MPAD'):
        raise NotImplementedError(inst.name)
    return 0


def _measurement_ids(instructions, pos_of, *, with_occurrence=True, counted=None):
    """Transform-consistent identifier for every measurement of a circuit:
    ``(support, n)`` with support = sorted ((physical position, pauli), …) and
    n = occurrence index of that support.  Returns ``(ids, is_mpp)``.

    ``counted`` (optional set of measurement indices): measurements outside
    it belong to another corner of a merged stream; they get the unique id
    ``('other', index)`` and do not advance the occurrence counter, so the
    occurrence indices of the counted measurements equal those of the same
    corner's single-corner circuit (reused loser positions carry extra
    historical measurements in the merged stream)."""
    ids, is_mpp = [], []
    seen = collections.Counter()

    def add(support, mpp):
        k = len(ids)
        if counted is not None and k not in counted:
            ids.append(('other', k))
        elif with_occurrence:
            ids.append((support, seen[support]))
            seen[support] += 1
        else:
            ids.append((support,))
        is_mpp.append(mpp)

    for inst in instructions:
        name = inst.name
        if name in _MEAS_BASIS:
            for t in inst.targets_copy():
                add(((xy(pos_of[t.qubit_value]), _MEAS_BASIS[name]),), False)
        elif name == 'MPP':
            for group in inst.target_groups():
                add(tuple(sorted(
                    (xy(pos_of[t.qubit_value]),
                     'X' if t.is_x_target else 'Y' if t.is_y_target else 'Z')
                    for t in group)), True)
        elif name in ('MXX', 'MYY', 'MZZ', 'MPAD'):
            raise NotImplementedError(name)
    return ids, is_mpp


def _detector_keys(instructions, pos_of, *, with_occurrence=True, with_max_ref=False,
                   counted=None):
    """Annotation-independent detector identities, in detector order.

    key = (sorted referenced measurement identities, coords[2:5] padded).
    coords[5] (corner tag) and the spatial (x, y) annotation are excluded.
    Returns ``[(key, refs_mpp)]`` or, with ``with_max_ref``,
    ``[(key, refs_mpp, max_referenced_measurement_index)]``.
    ``counted``: see ``_measurement_ids``.
    """
    meas, is_mpp = _measurement_ids(instructions, pos_of, with_occurrence=with_occurrence,
                                    counted=counted)
    out = []
    n = 0
    for inst in instructions:
        name = inst.name
        if name in _MEAS_BASIS or name == 'MPP':
            n += _count_meas(inst)
        elif name == 'DETECTOR':
            refs, boundary, max_ref = [], False, -1
            for t in inst.targets_copy():
                assert t.is_measurement_record_target
                k = n + t.value
                refs.append(meas[k])
                boundary |= is_mpp[k]
                max_ref = max(max_ref, k)
            coords = list(inst.gate_args_copy()) + [0.0] * 5
            key = (tuple(sorted(refs)), tuple(round(x, 6) for x in coords[2:5]))
            out.append((key, boundary, max_ref) if with_max_ref else (key, boundary))
    assert n == len(meas)
    return out


def _observable_ids(instructions, pos_of):
    """[(index, sorted referenced measurement identities)] per OBSERVABLE_INCLUDE."""
    meas, _ = _measurement_ids(instructions, pos_of)
    out = []
    n = 0
    for inst in instructions:
        if inst.name in _MEAS_BASIS or inst.name == 'MPP':
            n += _count_meas(inst)
        elif inst.name == 'OBSERVABLE_INCLUDE':
            refs = tuple(sorted(meas[n + t.value] for t in inst.targets_copy()))
            out.append((int(round(inst.gate_args_copy()[0])), refs))
    return out


def _corner_meas_indices(instructions, pos_of, corner_positions) -> list[int]:
    """Indices (in measurement order) of the measurements whose qubits all lie
    in ``corner_positions`` — the measurements of one corner's IC inside a
    merged 4-corner stream (the four IC regions are disjoint)."""
    out, k = [], 0
    for inst in instructions:
        if inst.name in _MEAS_BASIS:
            for t in inst.targets_copy():
                if pos_of[t.qubit_value] in corner_positions:
                    out.append(k)
                k += 1
        elif inst.name == 'MPP':
            for group in inst.target_groups():
                if all(pos_of[t.qubit_value] in corner_positions for t in group):
                    out.append(k)
                k += 1
    return out


def _corner_counted(ic_insts, suffix_insts, pos_of, corner_positions) -> set[int]:
    """Measurement indices of ``ic_insts + suffix_insts`` that belong to the
    corner: its IC measurements plus every suffix measurement."""
    n_ic = sum(_count_meas(i) for i in ic_insts)
    n_suf = sum(_count_meas(i) for i in suffix_insts)
    return set(_corner_meas_indices(ic_insts, pos_of, corner_positions)) | set(range(n_ic, n_ic + n_suf))


def _det_coords(instructions):
    c = stim.Circuit()
    for inst in instructions:
        c.append(inst)
    return _get_detector_coords_from_circuit(c)


def _as_circuit(instructions) -> stim.Circuit:
    c = stim.Circuit()
    for inst in instructions:
        c.append(inst)
    return c


def _make_ic_chunks(d: int):
    f = (cultiv.make_inject_and_cultivate_chunks_d3 if d == 3
         else cultiv.make_inject_and_cultivate_chunks_d5)
    return f(style='unitary')


def _chunk_positions(chunks) -> set[complex]:
    out: set[complex] = set()
    for ch in chunks:
        if hasattr(ch, 'q2i'):
            out |= {canon(q) for q in ch.q2i}
        elif hasattr(ch, 'chunks'):
            out |= _chunk_positions(ch.chunks)
    return out


def _ic_measurement_count(chunks) -> int:
    def count(ch):
        if hasattr(ch, 'repetitions'):
            return sum(count(x) for x in ch.chunks) * ch.repetitions
        if hasattr(ch, 'circuit'):
            return ch.circuit.num_measurements
        return 0
    return chunks[0].mpp_init_chunk().circuit.num_measurements + sum(count(ch) for ch in chunks)


def _split_index(insts, n_meas: int) -> int:
    """Index of the TICK separating the IC prefix (exactly n_meas measurements,
    then only annotations/noise) from the first escape gate."""
    cum, k = 0, 0
    while cum < n_meas:
        cum += _count_meas(insts[k])
        k += 1
    assert cum == n_meas
    g = k
    while not _is_physical(insts[g]):
        g += 1
    t = g - 1
    while insts[t].name != 'TICK':
        assert not _is_physical(insts[t]), str(insts[t])
        t -= 1
    assert t >= k, (t, k)
    return t


def _tick_after(insts, start: int, n: int) -> int:
    """Index of the n-th TICK at or after index start."""
    seen = 0
    for k in range(start, len(insts)):
        if insts[k].name == 'TICK':
            seen += 1
            if seen == n:
                return k
    raise AssertionError('not enough TICKs')


def _blocks(insts):
    blocks, cur = [[]], []
    for inst in insts:
        if inst.name == 'TICK':
            blocks.append([])
        else:
            blocks[-1].append(inst)
    return blocks


def _gate_signature(insts, pos_of):
    """Per-TICK-block multiset of physical gate applications keyed by position
    (order-independent, frame-independent): 1q gates per target, 2q gates per
    ordered pair, MPP per sorted product."""
    out = []
    for block in _blocks(insts):
        sig = collections.Counter()
        for inst in block:
            if not _is_physical(inst):
                continue
            if inst.name == 'MPP':
                for group in inst.target_groups():
                    sig[('MPP', tuple(sorted(
                        (xy(pos_of[t.qubit_value]),
                         'X' if t.is_x_target else 'Y' if t.is_y_target else 'Z')
                        for t in group)))] += 1
            elif _is_two_qubit(inst.name):
                qs = _qubit_targets(inst)
                for a, b in zip(qs[::2], qs[1::2]):
                    sig[(inst.name, xy(pos_of[a]), xy(pos_of[b]))] += 1
            else:
                for q in _qubit_targets(inst):
                    sig[(inst.name, xy(pos_of[q]))] += 1
        out.append(sig)
    while out and not out[-1]:
        out.pop()
    return out


def _target_key(t, pos_of: dict[int, complex]):
    if t.is_combiner:
        return ('comb',)
    if t.is_measurement_record_target:
        return ('rec', t.value)
    if t.is_sweep_bit_target:
        return ('sweep', t.value)
    kind = ('x' if t.is_x_target else 'y' if t.is_y_target
            else 'z' if t.is_z_target else 'q')
    return (kind, xy(pos_of[t.qubit_value]), bool(t.is_inverted_result_target))


def _normalize(inst, pos_of, coord_shift: complex = 0, obs_map=None):
    """Frame-independent instruction key: positions instead of indices,
    DETECTOR/QUBIT_COORDS coordinates + coord_shift, DETECTOR args cut to 5
    (corner tag dropped), OBSERVABLE_INCLUDE index through obs_map."""
    args = list(inst.gate_args_copy())
    if inst.name in ('QUBIT_COORDS', 'DETECTOR'):
        while len(args) < 2:
            args.append(0.0)
        s = complex(coord_shift)
        args[0] = round(args[0] + s.real, 6)
        args[1] = round(args[1] + s.imag, 6)
        if inst.name == 'DETECTOR':
            args = (args + [0.0] * 5)[:5]
    if inst.name == 'OBSERVABLE_INCLUDE' and obs_map is not None:
        args = [float(obs_map(int(round(args[0]))))]
    return (inst.name, tuple(round(a, 12) for a in args),
            tuple(_target_key(t, pos_of) for t in inst.targets_copy()))


_E0_CACHE: dict[int, frozenset[complex]] = {}
_BASE_CACHE: dict[int, frozenset[complex]] = {}
_OPT_ESCAPE_TICKS: dict[tuple[int, int], int] = {}
_IC_POS_CACHE: dict[tuple[int, int], frozenset[complex]] = {}


def _corner_ic_positions(d: int, c: int) -> frozenset[complex]:
    """Physical positions of corner c's IC chunks (T_c of the d-colour IC)."""
    if (d, c) not in _IC_POS_CACHE:
        chunks = [ch.with_transformed_coords(lambda q, c=c: T(c, q)) for ch in _make_ic_chunks(d)]
        _IC_POS_CACHE[(d, c)] = frozenset(_chunk_positions(chunks))
    return _IC_POS_CACHE[(d, c)]


def _standard_escape_positions(d: int) -> frozenset[complex]:
    """E_0: QUBIT_COORDS of the standard (untransformed) escape circuit."""
    if d not in _E0_CACHE:
        chunks = make_color_code_to_big_matchable_code_escape_chunks(
            dcolor=d, dsurface=DSURFACE, basis='Y', r_growing=d, r_end=R_END,
            qubit_transform=None)
        circuit = gen.compile_chunks_into_circuit(
            chunks, add_mpp_boundaries=True,
            flow_to_extra_coords_func=flow_to_extra_coords)
        _E0_CACHE[d] = frozenset(_coords_of(circuit.flattened()).values())
    return _E0_CACHE[d]


def _optimized_standalone_escape_ticks(d: int, c: int) -> int:
    """TICK count of the previous (separately compiled, layer-optimised)
    standalone escape of corner c — for the schedule report only."""
    if (d, c) not in _OPT_ESCAPE_TICKS:
        chunks = make_color_code_to_big_matchable_code_escape_chunks(
            dcolor=d, dsurface=DSURFACE, basis='Y', r_growing=d, r_end=R_END,
            qubit_transform=lambda q, c=c: L(c, q))
        circuit = gen.compile_chunks_into_circuit(
            chunks, add_mpp_boundaries=True,
            flow_to_extra_coords_func=flow_to_extra_coords)
        lc = gen.LayerCircuit.from_stim_circuit(circuit)
        lc = lc.with_locally_optimized_layers()
        lc = lc.with_whole_layers_slid_as_to_merge_with_previous_layer_of_same_type(gen.ResetLayer)
        lc = lc.with_whole_layers_slid_as_early_as_possible_for_merge_with_same_layer(gen.InteractLayer)
        lc = lc.with_locally_optimized_layers()
        lc = lc.with_whole_measurement_layers_slid_earlier()
        _OPT_ESCAPE_TICKS[(d, c)] = lc.to_stim_circuit().num_ticks
    return _OPT_ESCAPE_TICKS[(d, c)]


def _independent_base_positions(d: int) -> frozenset[complex]:
    """Standard e2e positions ∪ 4-corner IC positions (existing API only)."""
    if d not in _BASE_CACHE:
        ref = cultiv.make_end2end_cultivation_circuit(
            dcolor=d, dsurface=DSURFACE, basis='Y', r_growing=d, r_end=R_END,
            inject_style='unitary', _skip_layer_optimization=True)
        base = set(_coords_of(ref.flattened()).values())
        for c in range(N_CORNERS):
            chunks = [ch.with_transformed_coords(lambda q, c=c: T(c, q))
                      for ch in _make_ic_chunks(d)]
            base |= _chunk_positions(chunks)
        _BASE_CACHE[d] = frozenset(base)
    return _BASE_CACHE[d]


def _report(section: str, data) -> None:
    """Append a report entry next to the controller metrics file (if any).

    pytest -q hides stdout of passing tests, so the numbers needed for the
    implementation report are also written to
    ``<metrics dir>/shared_qubit_sampler_report.json``.
    """
    path = os.environ.get('COLLAB_METRICS_FILE')
    if not path:
        return
    p = Path(path).with_name('shared_qubit_sampler_report.json')
    try:
        existing = json.loads(p.read_text())
    except (OSError, ValueError):
        existing = {}
    existing.setdefault(section, []).append(data)
    p.write_text(json.dumps(existing, indent=1, default=str) + '\n')


def _record_metrics(values: dict[str, float]) -> None:
    path = os.environ.get('COLLAB_METRICS_FILE')
    if not path:
        return
    p = Path(path)
    try:
        existing = json.loads(p.read_text())
        metrics = dict(existing.get('metrics', {}))
    except (OSError, ValueError):
        metrics = {}
    metrics.update(values)
    p.write_text(json.dumps(
        {'metrics': metrics, 'shots': METRIC_SHOTS, 'seed': METRIC_SEED},
        indent=2) + '\n')


# ── Fixtures ──────────────────────────────────────────────────────────────

@pytest.fixture(scope='module', params=[3, 5], ids=['d3', 'd5'])
def sampler(request):
    d = request.param
    t0 = time.monotonic()
    s = SharedQubitCultivationSampler(
        dcolor=d, dsurface=DSURFACE, basis='Y', r_growing=d, r_end=R_END,
        inject_style='unitary', noise_strength=NOISE)
    dt = time.monotonic() - t0
    print(f'\n[build] d={d} sampler built in {dt:.1f}s num_qubits={s.num_qubits}')
    _report('build', {'d': d, 'seconds': round(dt, 1), 'num_qubits': s.num_qubits})
    s._test_dcolor = d
    return s


@pytest.fixture(autouse=True)
def _timed(request):
    """Record the wall time of every test in the report (durations section)."""
    t0 = time.monotonic()
    yield
    _report('durations', {'test': request.node.name, 'seconds': round(time.monotonic() - t0, 2)})


# ── adapter: baseline attributes vs connected implementation ──────────────

def _api(sampler):
    new = hasattr(sampler, 'e2e_ic_instructions')
    return {
        'new': new,
        'ic_insts': sampler.e2e_ic_instructions if new else sampler.merged_cult_instructions,
        'ic_det': sampler.e2e_ic_det_per_corner if new else sampler.cult_det_per_corner,
        'n_ic': sampler.num_e2e_ic_detectors if new else sampler.num_ic_detectors,
        'obs_row': (lambda c: c) if new else (lambda c: 0),
    }


# ── independent reference circuit (IC chunks T_c + escape chunks L_c+shift) ─

class _Ref:
    def __init__(self, d, c):
        t0 = time.monotonic()
        ic_chunks = [ch.with_transformed_coords(lambda q, c=c: T(c, q))
                     for ch in _make_ic_chunks(d)]
        esc_chunks = make_color_code_to_big_matchable_code_escape_chunks(
            dcolor=d, dsurface=DSURFACE, basis='Y', r_growing=d, r_end=R_END,
            qubit_transform=lambda q, c=c: L(c, q))
        esc_chunks = [ch.with_transformed_coords(lambda q, c=c: q + shift(c))
                      for ch in esc_chunks]
        self.circuit = gen.compile_chunks_into_circuit(
            [*ic_chunks, *esc_chunks], add_mpp_boundaries=True,
            flow_to_extra_coords_func=flow_to_extra_coords)
        self.insts = self.circuit.flattened()
        self.pos = _coords_of(self.insts)
        self.q_of = {p: i for i, p in self.pos.items()}
        self.n_meas_ic = _ic_measurement_count(ic_chunks)
        self.split = _split_index(self.insts, self.n_meas_ic)
        self.n_ic_det = sum(1 for i in self.insts[:self.split + 1] if i.name == 'DETECTOR')
        self.seconds = time.monotonic() - t0


_REF_CACHE: dict[tuple[int, int], _Ref] = {}
_MINUS9_CASE: dict[tuple[int, int], str] = {}   # filled by the R11 test, used by R7(e)


def _reference(d: int, c: int) -> _Ref:
    if (d, c) not in _REF_CACHE:
        _REF_CACHE[(d, c)] = _Ref(d, c)
        _report('ref_build', {'d': d, 'corner': c,
                              'seconds': round(_REF_CACHE[(d, c)].seconds, 1),
                              'n_meas_ic': _REF_CACHE[(d, c)].n_meas_ic,
                              'detectors': _REF_CACHE[(d, c)].circuit.num_detectors})
    return _REF_CACHE[(d, c)]


# ── R11 injection table ───────────────────────────────────────────────────

def _case_table(d: int, c: int):
    cc = make_color_code(d)
    data = sorted(cc.data_set, key=gen.complex_key)
    tile_count = collections.Counter(q for tile in cc.tiles for q in tile.data_set)
    best = max(tile_count[q] for q in data)
    interior = min((q for q in data if tile_count[q] == best), key=gen.complex_key)
    boundary = max((q for q in data if q.imag == 0), key=lambda q: q.real)
    apex = 0j
    assert apex in cc.data_set
    P = lambda q: canon(T(c, q))
    XL = {P(q): 'X' for q in data}
    cases = [
        ('A1', "T0'", {P(apex): 'Z'}),
        ('A2', 'T0', 'P_t'),
        ('B0', 'T1', {}),
        ('B1', 'T1', XL),
        ('B2', 'T1', {P(apex): 'X'}),
        ('B3', 'T1', {P(apex): 'Z'}),
        ('B4', 'T1', {P(interior): 'X'}),
        ('B5', 'T1', {P(interior): 'Z'}),
        ('B6', 'T1', {P(boundary): 'X'}),
        ('B7', 'T1', {P(boundary): 'Z'}),
        ('C1', 'T2', {P(NEW_DATA_PROBE[d]): 'Z'}),
        ('C2', 'T3', {P(apex): 'X'}),
    ]
    info = {'apex': xy(P(apex)), 'interior': xy(P(interior)), 'boundary': xy(P(boundary)),
            'new_data': xy(P(NEW_DATA_PROBE[d])), 'x_l_weight': len(XL)}
    return cases, XL, info


def _last_two_qubit_gate(insts, end: int, allowed: set[int] | None) -> int:
    """Last two-qubit gate instruction at or before ``end`` touching ``allowed``.

    In a noisy merged stream the gen noise model fuses the four corners'
    gates of one moment into a single instruction, so membership is tested
    by intersection, not inclusion."""
    for k in range(end, -1, -1):
        inst = insts[k]
        if _is_two_qubit(inst.name):
            qs = _qubit_targets(inst)
            if allowed is None or set(qs) & allowed:
                return k
    raise AssertionError('no two-qubit gate')


def _back_propagated(insts, start: int, end: int, allowed, x_l_qubits, n_qubits):
    """P_t = X_L.before(single-qubit unitaries of the corner in
    insts[start+1 .. end]); also returns the names of non-unitary gates in
    that range acting on supp(P_t) (must be empty)."""
    unitaries = stim.Circuit()
    others = []
    for k in range(start + 1, end + 1):
        inst = insts[k]
        if not _is_physical(inst):
            continue
        qs = _qubit_targets(inst)
        if allowed is not None:
            qs = [q for q in qs if q in allowed]
            if not qs:
                continue
        if _is_1q_unitary(inst.name):
            unitaries.append(inst.name, qs)
        else:
            others.append((inst.name, qs))
    ps = stim.PauliString(n_qubits)
    for q in x_l_qubits:
        ps[q] = 'X'
    pt = ps.before(unitaries)
    out = {i: '_XYZ'[pt[i]] for i in pt.pauli_indices()}
    overlaps = sorted({name for name, qs in others if set(qs) & set(out)})
    return out, len(unitaries), overlaps


def _inject(sim, n_qubits, batch, events):
    for pauli in 'XYZ':
        mask = np.zeros((n_qubits, batch), dtype=np.bool_)
        for shot, pm in events:
            for q, p in pm.items():
                if p == pauli:
                    mask[q, shot] = True
        if mask.any():
            sim.broadcast_pauli_errors(pauli=pauli, mask=mask)


def _run_stream(insts, n_qubits, batch, events, *, stop_after=None):
    sim = stim.FlipSimulator(batch_size=batch, num_qubits=n_qubits,
                             disable_stabilizer_randomization=True)
    for k, inst in enumerate(insts):
        sim.do(inst)
        if k in events:
            _inject(sim, n_qubits, batch, events[k])
        if stop_after is not None and k == stop_after:
            break
    return sim


def _run_table(insts, n_qubits, q_of, times, cases, p_t):
    results, runs = {}, 0
    for label in _TIMES:
        group = [case for case in cases if case[1] == label]
        batch = len(group)
        events = {times[label]: []}
        for j, (name, _, pm) in enumerate(group):
            pm = p_t if pm == 'P_t' else {q_of[p]: pauli for p, pauli in pm.items()}
            events[times[label]].append((j, pm))
        sim = _run_stream(insts, n_qubits, batch, events)
        runs += 1
        dets = sim.get_detector_flips(bit_packed=False)
        obs = sim.get_observable_flips(bit_packed=False)
        for j, (name, _, _) in enumerate(group):
            results[name] = (dets[:, j].copy(), obs[:, j].copy(), sim, j)
    return results, runs


def _align(exec_keys, ref_keys):
    """Permutation p with exec_keys[p[i]] == ref_keys[i], or None."""
    if collections.Counter(exec_keys) != collections.Counter(ref_keys):
        return None
    pos = collections.defaultdict(list)
    for i, k in enumerate(exec_keys):
        pos[k].append(i)
    return np.array([pos[k].pop(0) for k in ref_keys], dtype=np.int64)


def _exec_times(sampler, api, ic_nl, stream, c):
    """Injection indices of the execution stream for corner c."""
    pre_end = len(ic_nl) - 1
    suffix0 = len(ic_nl) + 1
    last2q = _last_two_qubit_gate(ic_nl, pre_end, set(sampler.cult_qubits_per_corner[c]))
    return {"T0'": last2q - 1, 'T0': last2q, 'T1': pre_end,
            'T2': _tick_after(stream, suffix0, 1), 'T3': _tick_after(stream, suffix0, 3)}


def test_ic_escape_continuity_injection_table(sampler):
    """[old API via adapter] R1/R11: deterministic injection table, execution
    path vs independent reference; metrics 1-8 of R10.

    Baseline (2fdfd8f) values recorded in the step-1 run: d3/d5 each
    ic_internal_logical_error_hidden_count=4, ic_logical_error_hidden_count=4,
    boundary_error_visibility_mismatch_count=24, e2e_flow_response_mismatch
    _count=48 (detector sets not alignable; A2/B1 pass the IC with observable
    0 and decoder verdict "no error").

    Per-case verdict (F2/F3): every case records ic_passed (no corner-c IC
    detector fired), and — only if it passed — the real ``_decode_corner``
    result on that single shot (n_kept, n_errors), escape_discarded
    (n_kept == 0) and expected_discard (a fired corner-c detector, in decoder
    order, lies in ``escape_decoders[c].postselected_detectors``).  IC-failed
    cases record decoder/escape_discarded = None with a skipped_reason.
    Expectations: A1 not passed; A2/B1 kept + error; B0 kept + no error;
    C1 kept + no error; B2-B7/C2 discarded or kept exactly as the
    postselection rule says (reported)."""
    d = sampler._test_dcolor
    api = _api(sampler)
    n = sampler.num_qubits
    master = {i: p for p, i in sampler.master_q2i.items()}
    ic_nl = _noiseless(api['ic_insts'])
    all_ic_rows = np.concatenate([np.asarray(a, dtype=np.int64) for a in api['ic_det']])
    assert len(set(all_ic_rows.tolist())) == len(all_ic_rows)

    metrics = collections.Counter()
    runs_total = 0
    decoder_calls_total = 0
    rows_out = []
    all_overlaps = []
    for c in range(N_CORNERS):
        ref = _reference(d, c)
        cases, XL, info = _case_table(d, c)
        cult = set(sampler.cult_qubits_per_corner[c])
        esc_nl = _noiseless(sampler.escape_instructions[c])
        stream = ic_nl + [sampler.reset_instructions[c]] + esc_nl
        times = _exec_times(sampler, api, ic_nl, stream, c)
        last2q, pre_end = times['T0'], times['T1']
        x_l_exec = [sampler.master_q2i[p] for p in XL]
        p_t_exec, n_unit, overlaps = _back_propagated(ic_nl, last2q, pre_end, cult, x_l_exec, n)
        if overlaps:
            all_overlaps.append((c, overlaps))

        r_last2q = _last_two_qubit_gate(ref.insts, ref.split, None)
        r_times = {"T0'": r_last2q - 1, 'T0': r_last2q, 'T1': ref.split,
                   'T2': _tick_after(ref.insts, ref.split + 1, 1),
                   'T3': _tick_after(ref.insts, ref.split + 1, 3)}
        x_l_ref = [ref.q_of[p] for p in XL]
        p_t_ref, n_unit_ref, overlaps_ref = _back_propagated(
            ref.insts, r_last2q, ref.split, None, x_l_ref, ref.circuit.num_qubits)
        assert n_unit == n_unit_ref
        assert not overlaps_ref, overlaps_ref
        assert {master[q]: p for q, p in p_t_exec.items()} == \
            {ref.pos[q]: p for q, p in p_t_ref.items()}
        p_t_paulis = collections.Counter(p_t_exec.values())

        exec_res, r1 = _run_table(stream, n, sampler.master_q2i, times, cases, p_t_exec)
        ref_res, r2 = _run_table(ref.insts, ref.circuit.num_qubits, ref.q_of, r_times, cases, p_t_ref)
        runs_total += r1 + r2

        # detector alignment by measurement identity.  Identities of the
        # execution stream are computed with the occurrence counter restricted
        # to corner c's own IC measurements + the suffix (the merged stream also
        # contains the other corners' measurements, some at positions the
        # winner's escape reuses).
        corner_pos = _corner_ic_positions(d, c)
        for o in range(N_CORNERS):
            if o != c:
                assert not (corner_pos & _corner_ic_positions(d, o)), (c, o)
        ic_meas_c = _corner_meas_indices(ic_nl, master, corner_pos)
        if api['new']:
            assert ic_meas_c == list(sampler.e2e_ic_meas_positions[c]), c
        counted = _corner_counted(ic_nl, esc_nl, master, corner_pos)
        exec_keys_all = [k for k, _ in _detector_keys(ic_nl + esc_nl, master, counted=counted)]
        ic_rows = np.asarray(api['ic_det'][c], dtype=np.int64)
        other_rows = np.array(sorted(set(all_ic_rows.tolist()) - set(ic_rows.tolist())), dtype=np.int64)
        n_ic = api['n_ic']
        esc_rows = np.arange(n_ic, len(exec_keys_all))
        corner_rows = np.concatenate([ic_rows, esc_rows])
        exec_keys = [exec_keys_all[i] for i in corner_rows]
        ref_keys = [k for k, _ in _detector_keys(ref.insts, ref.pos)]
        perm = _align(exec_keys, ref_keys)
        exec_coords = _det_coords(ic_nl + esc_nl)
        ref_coords = _det_coords(ref.insts)
        is_m9_exec = {int(i) for i in esc_rows
                      if len(exec_coords[int(i)]) > 4 and exec_coords[int(i)][4] == -9}
        is_m9_ref = {i for i in range(ref.n_ic_det, len(ref_keys))
                     if len(ref_coords[i]) > 4 and ref_coords[i][4] == -9}
        obs_row = api['obs_row'](c)

        per_case = {}
        decoder_calls = 0
        for name, label, _ in cases:
            dets, obs, sim, j = exec_res[name]
            rdets, robs, _, _ = ref_res[name]
            e_ic, e_esc = dets[ic_rows], dets[esc_rows]
            e_other = int(dets[other_rows].sum()) + int(sum(obs[o] for o in range(len(obs)) if o != obs_row))
            r_ic, r_esc = rdets[:ref.n_ic_det], rdets[ref.n_ic_det:]
            e_m9 = [xy(complex(exec_coords[i][0], exec_coords[i][1])) for i in sorted(is_m9_exec) if dets[i]]
            r_m9 = [xy(complex(ref_coords[i][0], ref_coords[i][1])) for i in sorted(is_m9_ref) if rdets[i]]
            exact = (perm is not None
                     and np.array_equal(np.concatenate([e_ic, e_esc])[perm], rdets)
                     and bool(obs[obs_row]) == bool(robs[0]))
            vis_match = ((bool(e_ic.any() or e_esc.any()), bool(obs[obs_row]))
                         == (bool(r_ic.any() or r_esc.any()), bool(robs[0])))
            row = {
                'd': d, 'corner': c, 'case': name, 'time': label,
                'exec': {'ic_fired': int(e_ic.sum()), 'esc_fired': int(e_esc.sum()),
                         'obs': int(obs[obs_row]), 'minus9_fired': e_m9[:6],
                         'other_corner_nonzero': e_other},
                'ref': {'ic_fired': int(r_ic.sum()), 'esc_fired': int(r_esc.sum()),
                        'obs': int(robs[0]), 'minus9_fired': r_m9[:6]},
                'detectors_aligned': perm is not None,
                'exact_match': bool(exact), 'visibility_match': bool(vis_match),
            }
            # Per-case verdict (R11/F2): IC selection, escape postselection and
            # decoder verdict of the executed shot.  The decoder is only
            # called for shots that pass the IC (the sampler refuses inputs
            # with fired IC detectors, as sample() never selects them).
            passed = not e_ic.any()
            verdict = None
            escape_discarded = None
            skipped_reason = None
            # decoder-order detector vector of corner c: [IC rows, suffix rows]
            # (baseline decoder: suffix rows only)
            corner_vec = np.concatenate([e_ic, e_esc]) if api['new'] else e_esc
            postselected = sampler.escape_decoders[c].postselected_detectors
            expected_discard = bool(any(corner_vec[k] for k in range(len(corner_vec)) if k in postselected))
            if passed:
                mask = np.zeros(sim.batch_size, dtype=bool)
                mask[j] = True
                n_kept, n_err, _ = sampler._decode_corner(sim, c, mask)
                decoder_calls += 1
                verdict = {'n_kept': n_kept, 'n_errors': n_err}
                escape_discarded = n_kept == 0
            else:
                skipped_reason = 'IC detector fired: corner not selectable, decoder not called'
            row.update(ic_passed=passed, decoder=verdict, escape_discarded=escape_discarded,
                       expected_discard=expected_discard, skipped_reason=skipped_reason)
            if name in ('A2', 'B1'):
                hidden = not (passed and bool(obs[obs_row]) and verdict == {'n_kept': 1, 'n_errors': 1})
                row['hidden'] = hidden
                key = ('ic_internal_logical_error_hidden_count' if name == 'A2'
                       else 'ic_logical_error_hidden_count')
                metrics[f'{key}_d{d}'] += int(hidden)
            if name in ('B2', 'B3', 'B4', 'B5', 'B6', 'B7'):
                metrics[f'boundary_error_visibility_mismatch_count_d{d}'] += int(not vis_match)
                if r_m9 and (d, c) not in _MINUS9_CASE:
                    _MINUS9_CASE[(d, c)] = name
            metrics[f'e2e_flow_response_mismatch_count_d{d}'] += int(not exact) + int(e_other > 0)
            per_case[name] = row
            rows_out.append(row)
            _report('r11_cases', row)

        _report('r11_corner', {
            'd': d, 'corner': c, 'api': 'connected' if api['new'] else 'baseline',
            'positions': info, 'p_t_paulis': dict(p_t_paulis), 'p_t_weight': len(p_t_exec),
            'unitaries_after_T0': n_unit, 'nonunitary_after_T0_overlapping_P_t': overlaps,
            'exec_times': times, 'ref_times': r_times,
            'exec_corner_detectors': int(len(corner_rows)), 'ref_detectors': len(ref_keys),
            'exec_corner_ic_measurements': len(ic_meas_c), 'ref_ic_measurements': ref.n_meas_ic,
            'detectors_aligned': perm is not None,
            'minus9_detectors_exec_suffix': len(is_m9_exec), 'minus9_detectors_ref_suffix': len(is_m9_ref),
            'ref_n_ic_detectors': ref.n_ic_det, 'exec_n_ic_detectors_corner': int(len(ic_rows)),
            'minus9_case_for_r7e': _MINUS9_CASE.get((d, c)),
            'ic_passed_cases': sum(1 for v in per_case.values() if v['ic_passed']),
            'decoder_calls': decoder_calls,
            'escape_discarded_cases': sorted(k for k, v in per_case.items() if v['escape_discarded']),
            'kept_cases': sorted(k for k, v in per_case.items() if v['escape_discarded'] is False),
            'runs': r1 + r2})
        assert decoder_calls == sum(1 for v in per_case.values() if v['ic_passed'])
        decoder_calls_total += decoder_calls
        print(f'[r11] d={d} corner {c}: aligned={perm is not None} '
              + ' '.join(f"{k}:{'ok' if v['exact_match'] else 'DIFF'}" for k, v in per_case.items())
              + f' decoder_calls={decoder_calls} discarded='
              + ','.join(k for k, v in per_case.items() if v['escape_discarded']))

    for key in ('ic_internal_logical_error_hidden_count', 'ic_logical_error_hidden_count',
                'boundary_error_visibility_mismatch_count', 'e2e_flow_response_mismatch_count'):
        metrics.setdefault(f'{key}_d{d}', 0)
    _record_metrics({k: float(v) for k, v in metrics.items()})
    _report('r11_metrics', {'d': d, 'runs': runs_total, 'decoder_calls': decoder_calls_total,
                            'ic_passed_cases': sum(1 for r in rows_out if r['ic_passed']), **metrics})
    print(f'[r11] d={d} runs={runs_total} decoder_calls={decoder_calls_total} metrics={dict(metrics)}')
    assert runs_total == 40
    assert decoder_calls_total == sum(1 for r in rows_out if r['ic_passed'])

    # Pre-declared expectations (R11).
    assert not all_overlaps, ('non-unitary gates after T0 act on supp(P_t)', all_overlaps)
    for row in rows_out:
        name, e, r = row['case'], row['exec'], row['ref']
        assert row['detectors_aligned'], (row['corner'], 'detector identities differ from reference')
        assert e['other_corner_nonzero'] == 0, row
        if row['ic_passed']:
            # escape postselection verdict == rule from postselected_detectors
            assert row['escape_discarded'] == row['expected_discard'], row
            assert row['decoder']['n_kept'] == int(not row['expected_discard']), row
        else:
            assert row['decoder'] is None and row['escape_discarded'] is None and row['skipped_reason'], row
        if name == 'A1':
            assert e['ic_fired'] >= 1 and r['ic_fired'] >= 1, row
            assert not row['ic_passed'], row
        elif name in ('A2', 'B1'):
            assert e['ic_fired'] == 0 and e['esc_fired'] == 0 and e['obs'] == 1, row
            assert row['decoder'] == {'n_kept': 1, 'n_errors': 1}, row
            assert not row['hidden'], row
        elif name == 'B0':
            assert e['ic_fired'] == 0 and e['esc_fired'] == 0 and e['obs'] == 0, row
            assert row['decoder'] == {'n_kept': 1, 'n_errors': 0}, row
        elif name == 'C1':
            assert e['esc_fired'] >= 1, row
            # single fault inside the noise model → kept and corrected (R11 expectation)
            assert row['decoder'] == {'n_kept': 1, 'n_errors': 0}, row
        assert row['exact_match'], row
    for c in range(N_CORNERS):
        assert (d, c) in _MINUS9_CASE, c
    assert all(v == 0 for v in metrics.values()), dict(metrics)


# ── small stim checks (plan step 1 a/b) ───────────────────────────────────

def test_flip_simulator_rec_lookback_across_do_calls():
    sim = stim.FlipSimulator(batch_size=1, num_qubits=2, disable_stabilizer_randomization=True)
    sim.do(stim.CircuitInstruction('R', [0, 1]))
    sim.do(stim.CircuitInstruction('M', [0, 1]))
    sim.broadcast_pauli_errors(pauli='X', mask=np.array([[True], [False]]))
    sim.do(stim.CircuitInstruction('M', [0, 1]))
    sim.do(stim.CircuitInstruction('DETECTOR', [stim.target_rec(-4), stim.target_rec(-2)]))
    sim.do(stim.CircuitInstruction('DETECTOR', [stim.target_rec(-3), stim.target_rec(-1)]))
    sim.do(stim.CircuitInstruction('OBSERVABLE_INCLUDE', [stim.target_rec(-2)], [0]))
    dets = sim.get_detector_flips(bit_packed=False)[:, 0]
    assert dets.tolist() == [True, False]
    assert sim.get_observable_flips(bit_packed=False)[0, 0]


def test_error_instructions_match_broadcast_and_plain_paulis_do_not():
    def frame(ops, broadcast=None):
        sim = stim.FlipSimulator(batch_size=1, num_qubits=3, disable_stabilizer_randomization=True)
        sim.do(stim.CircuitInstruction('R', [0, 1, 2]))
        for op in ops:
            sim.do(op)
        if broadcast is not None:
            for pauli, qs in broadcast:
                mask = np.zeros((3, 1), dtype=np.bool_)
                mask[qs, 0] = True
                sim.broadcast_pauli_errors(pauli=pauli, mask=mask)
        return str(sim.peek_pauli_flips()[0])

    ref = frame([], broadcast=[('X', [0]), ('Y', [1]), ('Z', [2])])
    assert ref == '+XYZ'
    assert frame([stim.CircuitInstruction('X_ERROR', [0], [1.0]),
                  stim.CircuitInstruction('Y_ERROR', [1], [1.0]),
                  stim.CircuitInstruction('Z_ERROR', [2], [1.0])]) == ref
    assert frame([stim.CircuitInstruction('X', [0]), stim.CircuitInstruction('Y', [1]),
                  stim.CircuitInstruction('Z', [2])]) == '+___'
    assert _noiseless([stim.CircuitInstruction('X_ERROR', [0], [1.0])]) == []


# ── [old API] independent geometry checks ─────────────────────────────────

def test_corner_transforms_are_self_consistent():
    """T_c is a unit rotation/mirror placing the origin at the diamond tips
    and preserving the d=15 surface code data set."""
    data = {canon(q) for q in make_surface_code(DSURFACE, DSURFACE).data_set}
    units = {1, -1, 1j, -1j}
    for c in range(N_CORNERS):
        assert canon(T(c, 0)) == canon(_TIPS[c])
        assert canon(T(c, 1) - T(c, 0)) in units
        assert canon(T(c, 1j) - T(c, 0)) in units
        assert {canon(T(c, q)) for q in data} == data, c
        for q in (1, 1j, 2 + 3j):
            assert canon(L(c, q) + shift(c)) == canon(T(c, q))


def test_escape_support_is_placed_at_winner_corner(sampler):
    """[old API] R4: physical gate support of escape_instructions[c] == T_c(gate_0),
    gate_0 ⊆ E_0 (standard escape positions), execution support ⊆ corner c
    e2e positions, two-qubit gates act on neighbours."""
    d = sampler._test_dcolor
    coords = _coords_of(sampler.merged_cult_instructions)
    assert sorted(coords) == list(range(sampler.num_qubits))
    e0 = _standard_escape_positions(d)
    gate0 = {coords[q] for q in _gate_support(sampler.escape_instructions[0])}
    assert gate0 <= e0
    print(f'[r4] d={d}: |E_0 - gate_0| = {len(e0 - gate0)} ({sorted(xy(q) for q in e0 - gate0)[:8]}...)')
    _report('r4_support', {'d': d, 'E0': len(e0), 'gate_0': len(gate0),
                           'E0_minus_gate0': sorted(xy(q) for q in e0 - gate0)})
    for c in range(N_CORNERS):
        insts = sampler.escape_instructions[c]
        support = _gate_support(insts)
        assert all(q in coords for q in support), c
        support_pos = {coords[q] for q in support}
        expected = {canon(T(c, p)) for p in gate0}
        assert support_pos == expected, (
            f'corner {c}: gate support != T_c(gate_0); '
            f'missing={sorted(xy(q) for q in expected - support_pos)[:10]} '
            f'unexpected={sorted(xy(q) for q in support_pos - expected)[:10]}')
        if c != 0:
            assert support_pos != gate0, c
        exec_support = _gate_support(insts, include_noise=True)
        c_positions = set(_coords_of(sampler.e2e_remapped_circuits[c].flattened()).values())
        assert {coords[q] for q in exec_support} <= c_positions, c
        assert support <= exec_support
        for inst in insts:
            if _is_two_qubit(inst.name):
                qs = _qubit_targets(inst)
                for a, b in zip(qs[::2], qs[1::2]):
                    assert abs(coords[a] - coords[b]) == pytest.approx(1.0), (
                        c, inst.name, xy(coords[a]), xy(coords[b]))
        _report('r4_support', {'d': d, 'corner': c, 'gate_support': len(support),
                               'exec_support': len(exec_support),
                               'exec_minus_gate': len(exec_support - support)})


def test_reset_targets_are_losers_only(sampler):
    """[old API] R3: reset_instructions[c] == ∪_{o≠c} cult_o, disjoint from cult_c."""
    for c in range(N_CORNERS):
        inst = sampler.reset_instructions[c]
        assert inst.name == 'R'
        targets = set(_qubit_targets(inst))
        expected = set()
        for o in range(N_CORNERS):
            if o != c:
                expected |= sampler.cult_qubits_per_corner[o]
        assert targets == expected, c
        assert not (targets & sampler.cult_qubits_per_corner[c]), c


def test_basis_x_probe_matches_baseline_behaviour():
    """R4: basis='X' construction behaves as observed at the baseline commit.

    Baseline observation (82f5ece, d=3): ValueError raised inside
    make_end2end_cultivation_circuit → gen.compile_chunks_into_circuit while
    appending chunk index 3 ("A flow input wasn't satisfied").  This test
    pins that behaviour; it does not add or remove X support.
    """
    with pytest.raises(ValueError) as info:
        SharedQubitCultivationSampler(
            dcolor=3, dsurface=DSURFACE, basis='X', r_growing=3, r_end=R_END,
            inject_style='unitary', noise_strength=NOISE)
    msg = str(info.value)
    assert "A flow input wasn't satisfied" in msg, msg
    assert 'chunk index 3' in msg, msg
    funcs = [f.name for f in traceback.extract_tb(info.tb)]
    assert 'make_end2end_cultivation_circuit' in funcs, funcs
    assert 'compile_chunks_into_circuit' in funcs, funcs
    print('[x-probe] ValueError in make_end2end_cultivation_circuit: '
          + msg.splitlines()[0])
    _report('x_probe', {'exception': type(info.value).__name__,
                        'message': msg.splitlines()[0], 'frames': funcs[-4:]})


# ── [new API] allocation / index map ──────────────────────────────────────

def test_master_index_map_and_extra_positions(sampler):
    """R4: master_q2i bijection, extra positions, qubit counts, roles,
    gate/execution supports as two separate attributes."""
    d = sampler._test_dcolor
    q2i = sampler.master_q2i
    assert sorted(q2i.values()) == list(range(sampler.num_qubits))
    coords = _coords_of(sampler.merged_cult_instructions)
    assert {q2i[p]: p for p in q2i} == coords
    assert _coords_of(sampler.e2e_ic_instructions) == coords

    base = _independent_base_positions(d)
    assert set(sampler.base_positions) == set(base)
    n_before, n_after = EXPECTED_NUM_QUBITS[d]
    assert len(base) == n_before
    assert sampler.num_qubits == n_after

    union: set[complex] = set()
    for c in range(N_CORNERS):
        extra = set(sampler.extra_escape_positions_per_corner[c])
        expected = {canon(complex(x, y)) for x, y in EXPECTED_EXTRA[d][c]}
        assert extra == expected, (c, sorted(xy(q) for q in extra))
        assert not (extra & base)
        union |= extra
        hybrid = make_hybrid_color_surface_code(
            dcolor=d, dsurface=DSURFACE, obs_location='right'
        ).with_transformed_coords(lambda q, c=c: T(c, q))
        data_pos = {canon(q) for q in hybrid.data_set}
        extra_data = {xy(q) for q in extra & data_pos}
        assert extra_data == EXPECTED_EXTRA_DATA[d][c], (c, extra_data)
        assert set(sampler.escape_data_positions_per_corner[c]) == data_pos
        _report('allocation', {
            'd': d, 'corner': c, 'extra_count': len(extra),
            'data_role': sorted(extra_data),
            'measure_role': sorted(xy(q) for q in extra - data_pos)})
    assert len(union) == EXPECTED_EXTRA_UNION_SIZE[d]
    assert set(q2i) == set(base) | union
    print(f'[alloc] d={d} num_qubits {n_before} → {sampler.num_qubits} (+{len(union)})')
    _report('allocation', {'d': d, 'num_qubits_before': n_before,
                           'num_qubits_after': sampler.num_qubits,
                           'extra_union': len(union)})

    for c in range(N_CORNERS):
        gate = sampler.escape_gate_qubits_per_corner[c]
        execs = sampler.escape_qubits_per_corner[c]
        assert all(q < sampler.num_qubits for q in execs)
        assert gate == _gate_support(sampler.escape_instructions[c])
        assert execs == _gate_support(sampler.escape_instructions[c], include_noise=True)
        assert gate <= execs
        assert all(q < sampler.num_qubits
                   for q in _qubit_targets(sampler.reset_instructions[c]))


# ── [new API] connected circuit ↔ independent reference / N_c ─────────────

def test_connected_circuit_equals_reference_instruction_by_instruction(sampler):
    """R2(i-b) [strict, F1]: the physical C_c (``e2e_remapped_circuits[c]``)
    equals the independently compiled continuous reference circuit (IC
    chunks T_c + escape chunks L_c + shift_c, ``_Ref``) instruction by
    instruction after excluding only QUBIT_COORDS: same length and, at every
    index, the same ``_normalize`` key (name, gate args, qubit targets by
    physical position incl. Pauli kind and inversion flag, rec[-k] values,
    combiners, SHIFT_COORDS args, DETECTOR coords[0:5] including the spatial
    coordinates of the -9 boundary detectors; OBSERVABLE_INCLUDE c ↔ 0).
    Corner tagging is asserted separately (DETECTOR has 6 args with
    coord[5] == c, every OBSERVABLE_INCLUDE index == c).  The first mismatch
    is written to the r2_strict report section and fails the test."""
    d = sampler._test_dcolor
    master = {i: p for p, i in sampler.master_q2i.items()}
    for c in range(N_CORNERS):
        ref = _reference(d, c)
        ours_all = sampler.e2e_remapped_circuits[c].flattened()
        for inst in ours_all:
            if inst.name == 'DETECTOR':
                args = inst.gate_args_copy()
                assert len(args) == 6 and int(round(args[5])) == c, (c, str(inst))
            elif inst.name == 'OBSERVABLE_INCLUDE':
                assert int(round(inst.gate_args_copy()[0])) == c, (c, str(inst))
        ours = [i for i in ours_all if i.name != 'QUBIT_COORDS']
        refs = [i for i in ref.insts if i.name != 'QUBIT_COORDS']
        n_compared = 0
        first_mismatch = None
        for k in range(min(len(ours), len(refs))):
            a = _normalize(ours[k], master, 0, lambda i, c=c: 0 if i == c else i)
            b = _normalize(refs[k], ref.pos, 0)
            if a != b:
                category = ('name' if a[0] != b[0] else 'args' if a[1] != b[1]
                            else 'targets')
                if ours[k].name == 'DETECTOR' and a[0] == b[0] and a[1] != b[1]:
                    category = 'coords'
                first_mismatch = {'corner': c, 'index': k, 'ours': str(ours[k]),
                                  'ref': str(refs[k]), 'category': category}
                break
            n_compared += 1
        entry = {'d': d, 'corner': c, 'ours_instructions': len(ours),
                 'ref_instructions': len(refs), 'compared_equal': n_compared,
                 'detectors': sum(1 for i in ours if i.name == 'DETECTOR'),
                 'boundary_minus9_detectors': sum(
                     1 for i in ours if i.name == 'DETECTOR' and i.gate_args_copy()[4] == -9),
                 'first_mismatch': first_mismatch}
        _report('r2_strict', entry)
        print(f'[r2-strict] d={d} corner {c}: {n_compared}/{len(ours)} instructions equal '
              f'(ref {len(refs)}); first mismatch: {first_mismatch}')
        assert first_mismatch is None, entry
        assert len(ours) == len(refs), entry
        assert n_compared == len(ours)


def test_connected_circuit_matches_independent_reference(sampler):
    """R2(i) auxiliary (multiset) check — NOT a substitute for the strict
    instruction-by-instruction test above: C_0 == make_end2end_cultivation_
    circuit(None); the physical C_c and the independently compiled continuous
    circuit (IC chunks T_c + escape chunks L_c + shift_c) have the same
    TICK-block gate multisets, detector identities (all, incl. boundary),
    non-boundary detector coordinates, observable identities (index c ↔ 0)
    and SHIFT_COORDS."""
    d = sampler._test_dcolor
    plain = cultiv.make_end2end_cultivation_circuit(
        dcolor=d, dsurface=DSURFACE, basis='Y', r_growing=d, r_end=R_END,
        inject_style='unitary', qubit_transform=None, _skip_layer_optimization=True)
    assert sampler.e2e_local_circuits[0] == plain
    master = {i: p for p, i in sampler.master_q2i.items()}
    for c in range(N_CORNERS):
        ref = _reference(d, c)
        ours = sampler.e2e_remapped_circuits[c].flattened()
        assert _coords_of(ours).keys() <= set(range(sampler.num_qubits))
        assert set(_coords_of(ours).values()) == set(ref.pos.values()), c
        assert _gate_signature(ours, master) == _gate_signature(ref.insts, ref.pos), c
        keys_ours = _detector_keys(ours, master)
        keys_ref = _detector_keys(ref.insts, ref.pos)
        assert len(keys_ours) == len(keys_ref) == ref.circuit.num_detectors
        assert collections.Counter(k for k, _ in keys_ours) == \
            collections.Counter(k for k, _ in keys_ref), c
        co_ours = _det_coords(ours)
        co_ref = _det_coords(ref.insts)
        interior_ours = collections.Counter(
            tuple(round(x, 6) for x in co_ours[i][:5]) for i, (_, b) in enumerate(keys_ours) if not b)
        interior_ref = collections.Counter(
            tuple(round(x, 6) for x in (list(co_ref[i]) + [0.0] * 5)[:5]) for i, (_, b) in enumerate(keys_ref) if not b)
        assert interior_ours == interior_ref, c
        n_boundary = sum(b for _, b in keys_ours)
        obs_ours = _observable_ids(ours, master)
        obs_ref = _observable_ids(ref.insts, ref.pos)
        assert all(i == c for i, _ in obs_ours) and all(i == 0 for i, _ in obs_ref)
        assert collections.Counter(r for _, r in obs_ours) == collections.Counter(r for _, r in obs_ref), c
        assert [str(i) for i in ours if i.name == 'SHIFT_COORDS'] == \
            [str(i) for i in ref.insts if i.name == 'SHIFT_COORDS']
        assert sampler.e2e_remapped_circuits[c].num_observables == c + 1
        _report('r2_reference', {'d': d, 'corner': c, 'detectors': len(keys_ours),
                                 'boundary_detectors': n_boundary,
                                 'observable_includes': len(obs_ours),
                                 'tick_blocks': len(_gate_signature(ours, master))})


def test_prefix_suffix_correspond_to_decoder_circuit(sampler):
    """R2(ii): prefix_c (noiseless) ≡ C_c prefix and suffix_c (noisy) ≡ N_c
    suffix instruction-by-instruction under index/coordinate relabelling;
    OBSERVABLE_INCLUDE indices all c and 1:1 with N_c's index-0 includes."""
    d = sampler._test_dcolor
    master = {i: p for p, i in sampler.master_q2i.items()}
    n_meas = sampler.e2e_ic_num_measurements
    for c in range(N_CORNERS):
        local = sampler.e2e_local_circuits[c].flattened()
        noisy = sampler.e2e_noisy_local_circuits[c].flattened()
        local_pos = {i: canon(p + shift(c)) for i, p in _coords_of(local).items()}
        k_l = _split_index(local, n_meas)
        k_n = _split_index(noisy, n_meas)
        prefix = sampler.e2e_prefix_instructions[c]
        suffix = sampler.e2e_suffix_instructions[c]
        assert len(prefix) == k_l + 1 and len(suffix) == len(noisy) - k_n - 1
        for a, b in zip(local[:k_l + 1], prefix):
            assert _normalize(a, local_pos, shift(c), lambda i, c=c: c) == _normalize(b, master), (c, str(a), str(b))
        for a, b in zip(noisy[k_n + 1:], suffix):
            assert _normalize(a, local_pos, shift(c), lambda i, c=c: c) == _normalize(b, master), (c, str(a), str(b))
        # the noiseless N_c prefix has the same gates as the C_c prefix
        assert _gate_signature(_noiseless(noisy[:k_n + 1]), local_pos) == _gate_signature(local[:k_l + 1], local_pos)
        obs_phys = _observable_ids(prefix + suffix, master)
        obs_local = _observable_ids(noisy, local_pos)
        assert [i for i, _ in obs_phys] == [c] * len(obs_phys) and len(obs_phys) > 0
        assert [i for i, _ in obs_local] == [0] * len(obs_local)
        assert [r for _, r in obs_phys] == [r for _, r in obs_local], c
        assert sampler.e2e_noisy_local_circuits[c].num_observables == 1
        n_pre = sum(1 for i, _ in enumerate(prefix) if prefix[i].name == 'OBSERVABLE_INCLUDE')
        _report('r2_observables', {'d': d, 'corner': c, 'observable_includes': len(obs_phys),
                                   'in_prefix': n_pre, 'in_suffix': len(obs_phys) - n_pre})


def test_suffix_record_references_point_at_ic_measurements(sampler):
    """R2(v): every rec[-k] of escape_instructions[c] that reaches into the IC
    identifies the same measurement (position, pauli, occurrence) as the
    corresponding reference in N_c; OBSERVABLE_INCLUDE indices are c.
    Metric: suffix_record_reference_mismatch_count_d{d} == 0."""
    d = sampler._test_dcolor
    master = {i: p for p, i in sampler.master_q2i.items()}
    mismatches = 0
    n_ic_refs_total = 0
    n_refs_total = 0
    for c in range(N_CORNERS):
        ic_nl = _noiseless(sampler.e2e_ic_instructions)
        suffix_exec = sampler.escape_instructions[c]
        exec_stream = ic_nl + suffix_exec
        corner_pos = _corner_ic_positions(d, c)
        counted = _corner_counted(ic_nl, suffix_exec, master, corner_pos)
        ic_meas_c = _corner_meas_indices(ic_nl, master, corner_pos)
        assert ic_meas_c == list(sampler.e2e_ic_meas_positions[c]), c
        # occurrence counter restricted to corner c (see _measurement_ids)
        meas_exec, _ = _measurement_ids(exec_stream, master, counted=counted)
        noisy = sampler.e2e_noisy_local_circuits[c].flattened()
        local_pos = {i: canon(p + shift(c)) for i, p in _coords_of(noisy).items()}
        meas_loc, _ = _measurement_ids(noisy, local_pos)
        n_merged = sum(_count_meas(i) for i in ic_nl)
        n_loc_ic = sampler.e2e_ic_num_measurements
        assert len(ic_meas_c) == n_loc_ic
        # explicit local → merged embedding of the IC measurements
        embed = {j: ic_meas_c[j] for j in range(n_loc_ic)}
        # walk both suffixes in parallel
        k_n = _split_index(noisy, n_loc_ic)
        suffix_loc = noisy[k_n + 1:]
        assert len(suffix_loc) == len(suffix_exec)
        m_exec, m_loc = n_merged, n_loc_ic
        for a, b in zip(suffix_loc, suffix_exec):
            assert a.name == b.name
            if a.name in ('DETECTOR', 'OBSERVABLE_INCLUDE'):
                ta, tb = a.targets_copy(), b.targets_copy()
                assert len(ta) == len(tb)
                for x, y in zip(ta, tb):
                    ia, ib = m_loc + x.value, m_exec + y.value
                    n_refs_total += 1
                    into_ic = ia < n_loc_ic
                    if into_ic:
                        n_ic_refs_total += 1
                        assert ib < n_merged and ib in counted, (c, ia, ib)
                        if embed[ia] != ib:
                            mismatches += 1
                    else:
                        assert ib >= n_merged and ia - n_loc_ic == ib - n_merged
                    if meas_loc[ia] != meas_exec[ib]:
                        mismatches += 1
                if b.name == 'OBSERVABLE_INCLUDE' and int(round(b.gate_args_copy()[0])) != c:
                    mismatches += 1
            else:
                m_exec += _count_meas(b)
                m_loc += _count_meas(a)
    _record_metrics({f'suffix_record_reference_mismatch_count_d{d}': float(mismatches)})
    print(f'[r2v] d={d}: {n_ic_refs_total} IC record references in the suffixes '
          f'({n_refs_total} references checked), mismatches={mismatches}')
    _report('r2_records', {'d': d, 'ic_references': n_ic_refs_total,
                           'references_checked': n_refs_total, 'mismatches': mismatches})
    assert n_ic_refs_total > 0
    assert mismatches == 0


# ── [new API] reset / winner preservation / initialisation ────────────────

def _expected_reset_basis(d: int, c: int) -> dict[complex, str]:
    """Physical position → basis of the first re-initialisation in the escape
    (growth init_basis for new data qubits, tile basis for measure qubits)."""
    code1b = make_color_code(d, obs_location='x-top-z-bottom-right')
    code2a = make_hybrid_color_surface_code(dcolor=d, dsurface=DSURFACE, obs_location='transition')
    code2b = make_hybrid_color_surface_code(dcolor=d, dsurface=DSURFACE, obs_location='right')
    code3 = make_post_escape_matchable_code(dcolor=d, dsurface=DSURFACE)
    out: dict[complex, str] = {}
    for q in code2a.data_set - code1b.data_set:
        out[canon(T(c, q))] = 'XZ'[q.imag < 0]
    for code in (code2b, code3):
        for tile in code.tiles:
            p = canon(T(c, tile.measure_qubit))
            out.setdefault(p, tile.basis)
    return out


def test_new_escape_qubits_are_reset_before_use(sampler):
    """R3: every suffix gate qubit outside the winner's IC set is first used
    by a reset (physical gates only, noise ignored); reused loser qubits are
    re-initialised in the growth/round basis; no gate between the loser R and
    that re-initialisation; unused loser qubits are reported."""
    d = sampler._test_dcolor
    master = {i: p for p, i in sampler.master_q2i.items()}
    for c in range(N_CORNERS):
        gate = sampler.escape_gate_qubits_per_corner[c]
        cult = sampler.cult_qubits_per_corner[c]
        reset_t = set(_qubit_targets(sampler.reset_instructions[c]))
        fresh = gate - cult
        first_use: dict[int, str] = {}
        for inst in sampler.escape_instructions[c]:
            if not _is_physical(inst):
                continue
            for q in _qubit_targets(inst):
                first_use.setdefault(q, inst.name)
        bad = {q: first_use.get(q) for q in fresh if first_use.get(q) not in _RESET_NAMES}
        assert not bad, (c, bad)
        assert fresh, c
        expected = _expected_reset_basis(d, c)
        reused = reset_t & gate
        unused = reset_t - gate
        wrong = {}
        for q in reused:
            p = master[q]
            got = _RESET_BASIS.get(first_use[q])
            if expected.get(p) != got:
                wrong[xy(p)] = (expected.get(p), first_use[q])
        assert not wrong, (c, wrong)
        new_data = canon(T(c, NEW_DATA_PROBE[d]))
        assert first_use[sampler.master_q2i[new_data]] == 'RX', c
        print(f'[r3] d={d} corner {c}: fresh={len(fresh)} reused losers={len(reused)} unused losers={len(unused)}')
        _report('r3_reset', {'d': d, 'corner': c, 'fresh_qubits': len(fresh),
                             'reused_loser_qubits': len(reused), 'unused_loser_qubits': len(unused)})


def test_forced_winner_escape_preserves_outside_frames(sampler):
    """R3 + metric: one batch_size=1 forced-winner noisy IC run per corner
    (seed 0, randomization disabled).  Injects X frames outside the execution
    support and on the winner's IC qubits; checks the loser reset keeps the
    winner frame and the suffix does not touch qubits outside its execution
    support ∪ reset targets."""
    d = sampler._test_dcolor
    n = sampler.num_qubits
    frame_change_total = 0
    runs = 0
    for c in range(N_CORNERS):
        sim = sampler._run_ic_batch(
            1, seed=METRIC_SEED, disable_stabilizer_randomization=True)
        runs += 1
        s_c = sampler.escape_qubits_per_corner[c]
        reset_t = set(_qubit_targets(sampler.reset_instructions[c]))
        cult = sampler.cult_qubits_per_corner[c]
        q_out = sorted(set(range(n)) - s_c - reset_t)
        assert q_out, c
        assert not (cult & reset_t)
        mask = np.zeros((n, 1), dtype=np.bool_)
        mask[q_out, 0] = True
        mask[sorted(cult), 0] = True
        sim.broadcast_pauli_errors(pauli='X', mask=mask)
        xs0, zs0 = sim.peek_pauli_flips()[0].to_numpy(bit_packed=False)
        cult_idx = sorted(cult)
        assert xs0[cult_idx].any() and xs0[q_out].any()

        sim_r = sim.copy()
        sim_r.do(sampler.reset_instructions[c])
        xs_r, zs_r = sim_r.peek_pauli_flips()[0].to_numpy(bit_packed=False)
        assert np.array_equal(xs_r[cult_idx], xs0[cult_idx]), c
        assert np.array_equal(zs_r[cult_idx], zs0[cult_idx]), c
        assert not xs_r[sorted(reset_t)].any()
        assert np.array_equal(xs_r[q_out], xs0[q_out]) and np.array_equal(zs_r[q_out], zs0[q_out])

        sim_c = sampler._run_escape_on_copy(sim, c)
        xs_c, zs_c = sim_c.peek_pauli_flips()[0].to_numpy(bit_packed=False)
        changed = int(np.count_nonzero(xs_c[q_out] != xs0[q_out])
                      + np.count_nonzero(zs_c[q_out] != zs0[q_out]))
        assert changed == 0, c
        frame_change_total += changed
    assert runs == METRIC_SHOTS
    assert frame_change_total == 0
    _record_metrics({f'escape_outside_support_frame_change_count_d{d}': frame_change_total})
    _report('metrics_r3', {'d': d, 'runs': runs, 'batch_size': 1, 'seed': METRIC_SEED,
                           'frame_change': frame_change_total})


# ── [new API] IC preservation at existing positions ───────────────────────

def test_merged_ic_preserved_at_existing_positions(sampler):
    """R4: IC-only merged circuit equals the reference built from base
    positions only, except for the extra QUBIT_COORDS and idle noise on the
    extra qubits (unchanged behaviour)."""
    from cultiv._decoding._shared_qubit_sampler import _build_merged_ic
    d = sampler._test_dcolor
    base = _independent_base_positions(d)
    ref_insts, ref_cult = _build_merged_ic(
        dcolor=d, basis='Y', inject_style='unitary', noise_strength=NOISE,
        positions=set(base))
    ref_pos = {i: q for i, q in enumerate(gen.sorted_complex(base))}
    assert _coords_of(ref_insts) == ref_pos
    cur_pos = {i: p for p, i in sampler.master_q2i.items()}
    extra_union = set(cur_pos.values()) - set(base)
    assert extra_union == set().union(
        *map(set, sampler.extra_escape_positions_per_corner))

    cur_decl = set(_coords_of(sampler.merged_cult_instructions).values())
    assert cur_decl == set(base) | extra_union

    ref_seq = [i for i in ref_insts if i.name != 'QUBIT_COORDS']
    cur_seq = [i for i in sampler.merged_cult_instructions if i.name != 'QUBIT_COORDS']
    assert len(ref_seq) == len(cur_seq)
    n_idle_extra = 0
    for a, b in zip(ref_seq, cur_seq):
        assert a.name == b.name, (str(a), str(b))
        if a.name in _NOISE_NAMES and not _is_two_qubit(a.name) and a.name != 'E' \
                and a.name != 'ELSE_CORRELATED_ERROR':
            pos_b = [cur_pos[q] for q in _qubit_targets(b)]
            kept = [p for p in pos_b if p in base]
            excess = [p for p in pos_b if p not in base]
            assert set(excess) <= extra_union, str(b)
            n_idle_extra += len(excess)
            assert kept == [ref_pos[q] for q in _qubit_targets(a)], (str(a), str(b))
            assert a.gate_args_copy() == b.gate_args_copy()
        else:
            assert _normalize(a, ref_pos) == _normalize(b, cur_pos), (str(a), str(b))
    assert n_idle_extra > 0

    for c in range(N_CORNERS):
        assert {ref_pos[q] for q in ref_cult[c]} == \
            {cur_pos[q] for q in sampler.cult_qubits_per_corner[c]}
    ref_det = _get_detector_coords_from_circuit(_as_circuit(ref_insts))
    cur_det = _get_detector_coords_from_circuit(_as_circuit(sampler.merged_cult_instructions))
    assert ref_det == cur_det
    assert len(cur_det) == sampler.num_ic_detectors
    ref_per_corner = [[] for _ in range(N_CORNERS)]
    for k, coords in ref_det.items():
        if len(coords) >= 5 and coords[4] == -9:
            ref_per_corner[int(coords[5])].append(k)
    for c in range(N_CORNERS):
        assert list(sampler.cult_det_per_corner[c]) == sorted(ref_per_corner[c])
    _report('r4_ic_only', {'d': d, 'ic_instructions': len(cur_seq),
                           'extra_idle_noise_targets': n_idle_extra,
                           'ic_detectors': sampler.num_ic_detectors})


def test_prefix_equals_ic_only_without_end_boundary(sampler):
    """R4/R5: per corner, the noiseless prefix has the same gate schedule as
    the separately compiled IC-only circuit minus its end MPP block, and its
    detector set equals the IC-only detectors minus those referencing the end
    boundary.  Split/TICK/idle-noise facts of R5 are checked and reported."""
    d = sampler._test_dcolor
    master = {i: p for p, i in sampler.master_q2i.items()}
    n_meas = sampler.e2e_ic_num_measurements
    prefix_ticks = []
    for c in range(N_CORNERS):
        prefix = sampler.e2e_prefix_instructions[c]
        suffix = sampler.e2e_suffix_instructions[c]
        assert _as_circuit(prefix).num_measurements == n_meas
        assert prefix[-1].name == 'TICK'
        assert all(not _is_physical(i) for i in prefix[len(prefix) - 1:])
        n_tick = sum(1 for i in prefix if i.name == 'TICK')
        prefix_ticks.append(n_tick)
        assert n_tick == sampler.e2e_split_tick[c]
        # first physical instruction of the suffix is a reset
        first = next(i for i in suffix if _is_physical(i))
        assert first.name in ('R', 'RX', 'RZ'), str(first)
        # MPPs only in the trailing boundary block
        last_phys_non_mpp = max(k for k, i in enumerate(suffix) if _is_physical(i) and i.name != 'MPP')
        first_mpp = min(k for k, i in enumerate(suffix) if i.name == 'MPP')
        assert first_mpp > last_phys_non_mpp, c
        assert all(not _is_physical(i) or i.name == 'MPP' for i in suffix[first_mpp:])
        assert not any(i.name in _NOISE_NAMES for i in suffix[first_mpp:])
        # idle noise targets outside the gate support ⊆ winner IC-only qubits
        gate = sampler.escape_gate_qubits_per_corner[c]
        idle_extra = set()
        for inst in suffix:
            if inst.name == 'DEPOLARIZE1':
                idle_extra |= set(_qubit_targets(inst)) - gate
        assert idle_extra <= sampler.cult_qubits_per_corner[c] - gate, c
        # IC-only circuit of this corner (independent compile)
        chunks = [ch.with_transformed_coords(lambda q, c=c: T(c, q)) for ch in _make_ic_chunks(d)]
        compiler = gen._chunk.ChunkCompiler(flow_to_extra_coords_func=flow_to_extra_coords)
        compiler.append(chunks[0].mpp_init_chunk())
        for ch in chunks:
            compiler.append(ch)
        compiler.append(chunks[-1].mpp_end_chunk())
        ic_only = compiler.finish_circuit().flattened()
        ic_pos = _coords_of(ic_only)
        trail = len(ic_only)
        while trail > 0 and ic_only[trail - 1].name in ('MPP', 'TICK', 'DETECTOR',
                                                         'OBSERVABLE_INCLUDE', 'SHIFT_COORDS'):
            trail -= 1
        assert any(i.name == 'MPP' for i in ic_only[trail:])
        assert _gate_signature(prefix, master) == _gate_signature(ic_only[:trail], ic_pos), c
        keys_prefix = collections.Counter(k for k, _ in _detector_keys(prefix, master))
        keys_ic = _detector_keys(ic_only, ic_pos, with_max_ref=True)
        kept = collections.Counter(k for k, _, m in keys_ic if m < n_meas)
        removed = [k for k, _, m in keys_ic if m >= n_meas]
        assert keys_prefix == kept, c
        n_m9_suffix = sum(1 for i in suffix if i.name == 'DETECTOR'
                          and len(i.gate_args_copy()) > 4 and i.gate_args_copy()[4] == -9)
        n_suffix_ticks = sum(1 for i in suffix if i.name == 'TICK')
        opt_ticks = _optimized_standalone_escape_ticks(d, c) if c in (0, 1) else None
        print(f'[r5] d={d} corner {c}: prefix TICKs={n_tick} suffix TICKs={n_suffix_ticks} '
              f'(optimised standalone escape TICKs={opt_ticks}); IC-only end-boundary detectors '
              f'removed={len(removed)}, -9 detectors in suffix={n_m9_suffix}; '
              f'idle-noise-only qubits={len(idle_extra)}')
        _report('r5_schedule', {
            'd': d, 'corner': c, 'prefix_ticks': n_tick, 'suffix_ticks': n_suffix_ticks,
            'optimized_standalone_escape_ticks': opt_ticks,
            'prefix_measurements': n_meas, 'prefix_detectors': sum(keys_prefix.values()),
            'ic_only_end_boundary_detectors_removed': len(removed),
            'minus9_detectors_in_suffix': n_m9_suffix,
            'suffix_idle_noise_qubits_outside_gate_support': len(idle_extra),
            'suffix_idle_noise_positions': sorted(xy(master[q]) for q in idle_extra)})
    assert len(set(prefix_ticks)) == 1


# ── [new API] decoder error model ─────────────────────────────────────────

def _dem_errors(circuit):
    """(detector set, observables, p) of every error of the DEM of a FLAT
    circuit (decompose_errors=False).  stim merges error mechanisms with
    identical symptoms into one term with a combined probability, but keeps
    the mechanisms of a REPEAT block separate from the ones outside it; the
    two circuits compared in R6 must therefore both be flattened, otherwise
    the same physical error mechanisms appear as different (unmerged) terms."""
    assert not any(isinstance(inst, stim.CircuitRepeatBlock) for inst in circuit)
    dem = circuit.detector_error_model(decompose_errors=False).flattened()
    out = []
    for inst in dem:
        if inst.type != 'error':
            continue
        dets = frozenset(t.val for t in inst.targets_copy() if t.is_relative_detector_id())
        obs = tuple(sorted(t.val for t in inst.targets_copy() if t.is_logical_observable_id()))
        out.append((dets, obs, round(inst.args_copy()[0], 9)))
    return out


def test_decoder_dem_matches_projected_execution_stream(sampler):
    """R6: decoder = N_c; detector layout n_ic_c + n_esc_c == N_c detectors ≤
    decoder.num_dets; corner c IC detectors of the merged prefix ↔ N_c prefix
    detectors 1:1 by identity; the DEM of the executed stream (merged noisy
    IC + R + suffix) projected onto corner c (observable c → 0) equals the
    N_c DEM as a multiset.  Metric decoder_dem_projection_mismatch_terms.

    Projection details: (1) both circuits are flattened (REPEAT blocks keep
    identical-symptom mechanisms unmerged, see _dem_errors); (2) the
    OBSERVABLE_INCLUDE annotations of the other corners are removed from the
    execution stream before the analysis — their observables only contain
    the IC contribution, are never completed and anticommute with the growth
    resets on reused loser qubits, so stim reports them as non-deterministic;
    the decoder of corner c never sees them.  Errors with symptoms in other
    corners' detectors are dropped after asserting that they carry no
    corner-c symptom."""
    d = sampler._test_dcolor
    master = {i: p for p, i in sampler.master_q2i.items()}
    total_mismatch = 0
    projections = 0
    for c in range(N_CORNERS):
        noisy = sampler.e2e_noisy_local_circuits[c]
        noisy_flat = noisy.flattened()
        n_ic_c = len(sampler.e2e_ic_det_per_corner[c])
        n_esc_c = sum(1 for i in sampler.escape_instructions[c] if i.name == 'DETECTOR')
        assert n_ic_c + n_esc_c == noisy.num_detectors <= sampler.escape_decoders[c].num_dets
        assert sampler.escape_decoders[c].task.circuit == noisy
        assert noisy_flat.num_detectors == noisy.num_detectors
        assert noisy_flat.num_observables == noisy.num_observables == 1
        # IC detectors: identity 1:1 in order
        keys_merged = _detector_keys(_noiseless(sampler.e2e_ic_instructions), master)
        keys_ic = [keys_merged[int(i)][0] for i in sampler.e2e_ic_det_per_corner[c]]
        local_pos = {i: canon(p + shift(c)) for i, p in _coords_of(noisy_flat).items()}
        keys_local = [k for k, _ in _detector_keys(noisy_flat, local_pos)]
        assert keys_ic == keys_local[:n_ic_c], c
        # DEM projection
        exec_insts = []
        n_other_obs = 0
        for inst in sampler.e2e_ic_instructions + [sampler.reset_instructions[c]] + sampler.escape_instructions[c]:
            if inst.name == 'OBSERVABLE_INCLUDE' and int(round(inst.gate_args_copy()[0])) != c:
                n_other_obs += 1
                continue
            exec_insts.append(inst)
        assert n_other_obs > 0
        exec_circuit = _as_circuit(exec_insts)
        assert exec_circuit.num_detectors == sampler.num_e2e_ic_detectors + n_esc_c
        n_merged = sampler.num_e2e_ic_detectors
        ic_map = {int(idx): j for j, idx in enumerate(sampler.e2e_ic_det_per_corner[c])}
        projected = collections.Counter()
        dropped_other = 0
        for dets, obs, p in _dem_errors(exec_circuit):
            mapped, other = set(), False
            for det in dets:
                if det < n_merged:
                    if det in ic_map:
                        mapped.add(ic_map[det])
                    else:
                        other = True
                else:
                    mapped.add(det - n_merged + n_ic_c)
            obs_c = tuple(0 for o in obs if o == c)
            assert all(o == c for o in obs), (c, dets, obs)
            if other:
                assert not mapped and not obs_c, (c, dets, obs)
                dropped_other += 1
                continue
            projected[(frozenset(mapped), obs_c, p)] += 1
        projections += 1
        ref = collections.Counter(_dem_errors(noisy_flat))
        diff = sum((projected - ref).values()) + sum((ref - projected).values())
        total_mismatch += diff
        print(f'[r6] d={d} corner {c}: N_c errors={sum(ref.values())} projected={sum(projected.values())} '
              f'other-corner errors dropped={dropped_other} other-corner observable includes '
              f'removed={n_other_obs} diff_terms={diff}')
        _report('r6_dem', {'d': d, 'corner': c, 'n_ic_detectors': n_ic_c, 'n_esc_detectors': n_esc_c,
                           'decoder_num_dets': sampler.escape_decoders[c].num_dets,
                           'nc_dem_errors': sum(ref.values()), 'projected_errors': sum(projected.values()),
                           'other_corner_errors_dropped': dropped_other,
                           'other_corner_observable_includes_removed': n_other_obs, 'diff_terms': diff,
                           'example_diff': [str(k) for k in list((projected - ref) + (ref - projected))[:3]]})
    assert projections == N_CORNERS
    _record_metrics({f'decoder_dem_projection_mismatch_terms_d{d}': float(total_mismatch)})
    assert total_mismatch == 0


# ── [new API] public sample() ─────────────────────────────────────────────

class _RecordingList(list):
    def __init__(self, items):
        super().__init__(items)
        self.iterations = 0

    def __iter__(self):
        self.iterations += 1
        return super().__iter__()


def _scenarios():
    mixed = np.zeros((N_CORNERS, 4), dtype=bool)
    mixed[0, 0] = True
    mixed[1, 1] = mixed[3, 1] = True
    mixed[:, 3] = True
    yield 'mixed', mixed
    for k in range(N_CORNERS):
        m = np.zeros((N_CORNERS, 4), dtype=bool)
        m[k, :] = True
        yield f'single-{k}', m
    yield 'all-fail', np.zeros((N_CORNERS, 4), dtype=bool)


def _instrumented_sample(sampler, monkeypatch, shots, *, ic_insts, esc_insts, corner_pass=None):
    """Run sampler.sample(shots) with the given IC/escape instruction lists,
    _winner_rng seeded 0 and recording wrappers.  Returns
    (result, escape_calls, decode_calls, rec_lists)."""
    monkeypatch.setattr(sampler, '_winner_rng', np.random.default_rng(METRIC_SEED))
    monkeypatch.setattr(sampler, 'e2e_ic_instructions', list(ic_insts))
    rec_lists = [_RecordingList(l) for l in esc_insts]
    monkeypatch.setattr(sampler, 'escape_instructions', rec_lists)
    if corner_pass is not None:
        monkeypatch.setattr(sampler, '_corner_pass', lambda det_flips, f=corner_pass: f.copy())
    orig_run = type(sampler)._run_escape_on_copy
    orig_dec = type(sampler)._decode_corner
    escape_calls: list[int] = []
    decode_calls: list[tuple] = []

    def run_wrapper(sim, c, *, _orig=orig_run):
        before = [l.iterations for l in rec_lists]
        out = _orig(sampler, sim, c)
        after = [l.iterations for l in rec_lists]
        assert after[c] == before[c] + 1
        assert all(after[o] == before[o] for o in range(N_CORNERS) if o != c)
        escape_calls.append(c)
        return out

    def dec_wrapper(sim_c, c, c_mask, *, _orig=orig_dec):
        out = _orig(sampler, sim_c, c, c_mask)
        decode_calls.append((c, np.array(c_mask, dtype=bool), *out))
        return out

    monkeypatch.setattr(sampler, '_run_escape_on_copy', run_wrapper)
    monkeypatch.setattr(sampler, '_decode_corner', dec_wrapper)
    result = sampler.sample(shots)
    monkeypatch.undo()
    return result, escape_calls, decode_calls, rec_lists


def test_public_sample_with_controlled_inputs(sampler, monkeypatch):
    """R7: public sample(4) with forced corner_pass (noiseless IC so that the
    forced winners are consistent), noisy escape, seeded winner rng:
    the escape runs exactly once per winning corner, decode masks match,
    aggregates are consistent."""
    d = sampler._test_dcolor
    master = {i: p for p, i in sampler.master_q2i.items()}
    ic_nl = _noiseless(sampler.e2e_ic_instructions)
    n_calls = 0
    for name, forced in _scenarios():
        shots = forced.shape[1]
        draw = np.random.default_rng(METRIC_SEED).random((N_CORNERS, shots))
        exp_any = forced.any(axis=0)
        exp_winners = np.argmax(draw * forced, axis=0)
        exp_mask = {c: (exp_winners == c) & exp_any for c in range(N_CORNERS)}
        result, escape_calls, decode_calls, rec_lists = _instrumented_sample(
            sampler, monkeypatch, shots, ic_insts=ic_nl, esc_insts=sampler.escape_instructions,
            corner_pass=forced)
        n_calls += 1
        expected_corners = {c for c in range(N_CORNERS) if exp_mask[c].any()}
        assert set(escape_calls) == expected_corners, (name, escape_calls)
        assert len(escape_calls) == len(expected_corners)
        assert [c for c, *_ in decode_calls] == escape_calls
        for c, mask, n_kept, n_err, counter in decode_calls:
            assert np.array_equal(mask, exp_mask[c]), (name, c)
            assert {master[q] for q in _gate_support(rec_lists[c])} == \
                {master[q] for q in sampler.escape_gate_qubits_per_corner[c]}
            assert 0 <= n_kept <= int(mask.sum())
            assert sum(counter.values()) == n_kept
        if name == 'all-fail':
            assert not escape_calls and not decode_calls
            assert result.discards == shots and result.errors == 0
            assert not result.custom_counts
        if name.startswith('single-'):
            k = int(name.split('-')[1])
            assert escape_calls == [k]
            assert decode_calls[0][1].all()
        exp_discards = int(np.count_nonzero(~exp_any)) + sum(
            int(mask.sum()) - n_kept for _, mask, n_kept, _, _ in decode_calls)
        exp_errors = sum(n_err for *_, n_err, _ in decode_calls)
        assert result.shots == shots
        assert result.discards == exp_discards, name
        assert result.errors == exp_errors, name
        cc = result.custom_counts
        assert sum(cc.values()) == shots - result.discards, name
        assert sum(v for k, v in cc.items() if k.startswith('E')) == result.errors
        assert sum(v for k, v in cc.items() if k.startswith('C')) == \
            shots - result.discards - result.errors
        _report('r7_controlled', {'d': d, 'scenario': name, 'shots': shots,
                                  'winners': exp_winners.tolist(), 'any_pass': exp_any.tolist(),
                                  'escape_calls': escape_calls, 'discards': result.discards,
                                  'errors': result.errors, 'custom_counts': dict(cc)})
    assert n_calls == 6


def _error_instructions(pm: dict[int, str]):
    out = []
    for pauli in 'XYZ':
        qs = sorted(q for q, p in pm.items() if p == pauli)
        if qs:
            out.append(stim.CircuitInstruction(f'{pauli}_ERROR', qs, [1.0]))
    return out


def _with_insertions(insts, insertions):
    """insertions: {index: [instructions]} inserted right AFTER index
    (index -1 → before everything)."""
    out = list(insertions.get(-1, []))
    for k, inst in enumerate(insts):
        out.append(inst)
        out.extend(insertions.get(k, []))
    return out


def test_public_sample_deterministic_injections(sampler, monkeypatch):
    """R7 (a)-(e): noise-stripped IC/escape streams with X_ERROR(1)/Y_ERROR(1)/
    Z_ERROR(1) inserted at the R11 time points for ALL four corners; real
    selection, real decoders, _winner_rng seed 0, shots=4.
      (a) nothing            → errors 0, discards 0
      (b) A1 all corners     → discards 4, no escape call
      (c) A2 all corners     → errors 4, discards 0
      (d) B1 all corners     → errors 4, discards 0
      (e) the B case firing a -9 boundary detector in the reference, all
          corners → discards 4, errors 0, one escape/decode call per winner
          corner, no re-selection.
    Plus the F5 equivalence check: the frame right after an inserted error
    instruction equals the frame after broadcast_pauli_errors at the same
    point (batch 1, per corner, cases A1/A2/B1/(e))."""
    d = sampler._test_dcolor
    api = _api(sampler)
    n = sampler.num_qubits
    ic_nl = _noiseless(sampler.e2e_ic_instructions)
    esc_nl = [_noiseless(l) for l in sampler.escape_instructions]
    specs = {}        # corner → {case: (time_label, {master_q: pauli})}
    times = {}
    for c in range(N_CORNERS):
        cases, XL, _ = _case_table(d, c)
        stream = ic_nl + [sampler.reset_instructions[c]] + esc_nl[c]
        t = _exec_times(sampler, api, ic_nl, stream, c)
        times[c] = t
        cult = set(sampler.cult_qubits_per_corner[c])
        p_t, _, overlaps = _back_propagated(ic_nl, t['T0'], t['T1'], cult,
                                            [sampler.master_q2i[p] for p in XL], n)
        assert not overlaps
        by_name = {}
        for name, label, pm in cases:
            pm = p_t if pm == 'P_t' else {sampler.master_q2i[p]: pauli for p, pauli in pm.items()}
            by_name[name] = (label, pm)
        specs[c] = by_name
    e_case = {c: _MINUS9_CASE.get((d, c), 'B2') for c in range(N_CORNERS)}
    assert all(v.startswith('B') and v != 'B0' and v != 'B1' for v in e_case.values())

    def ic_with(case_of_corner):
        """IC stream with the given case's error inserted for every corner."""
        ins = collections.defaultdict(list)
        for c in range(N_CORNERS):
            name = case_of_corner(c)
            if name is None:
                continue
            label, pm = specs[c][name]
            idx = times[c][label]
            assert label in ("T0'", 'T0', 'T1'), label
            ins[idx].extend(_error_instructions(pm))
        return _with_insertions(ic_nl, ins)

    # F5 equivalence: inserted error instruction ≡ broadcast_pauli_errors.
    n_equiv = 0
    for c in range(N_CORNERS):
        for name in ('A1', 'A2', 'B1', e_case[c]):
            label, pm = specs[c][name]
            idx = times[c][label]
            modified = _with_insertions(ic_nl, {idx: _error_instructions(pm)})
            stop = idx + len(_error_instructions(pm))
            sim_a = _run_stream(modified, n, 1, {}, stop_after=stop)
            sim_b = _run_stream(ic_nl, n, 1, {idx: [(0, pm)]}, stop_after=idx)
            n_equiv += 1
            assert sim_a.peek_pauli_flips()[0] == sim_b.peek_pauli_flips()[0], (c, name)
            assert sim_a.peek_pauli_flips()[0].weight == len(pm)
    assert n_equiv == 4 * N_CORNERS

    outcomes = {}
    n_sample_calls = 0

    def run(label, ic_insts):
        nonlocal n_sample_calls
        result, escape_calls, decode_calls, _ = _instrumented_sample(
            sampler, monkeypatch, 4, ic_insts=ic_insts, esc_insts=esc_nl)
        n_sample_calls += 1
        outcomes[label] = (result, escape_calls, decode_calls)
        _report('r7_deterministic', {
            'd': d, 'variant': label, 'shots': result.shots, 'errors': result.errors,
            'discards': result.discards, 'escape_calls': escape_calls,
            'decode': [(c, int(m.sum()), k, e) for c, m, k, e, _ in decode_calls],
            'custom_counts': dict(result.custom_counts)})
        return result, escape_calls, decode_calls

    r, calls, dec = run('a_none', ic_nl)
    assert r.shots == 4 and r.errors == 0 and r.discards == 0
    assert sum(int(m.sum()) for _, m, *_ in dec) == 4 and all(k == int(m.sum()) for _, m, k, *_ in dec)

    r, calls, dec = run('b_A1_all', ic_with(lambda c: 'A1'))
    assert r.discards == 4 and r.errors == 0 and not calls and not dec

    r, calls, dec = run('c_A2_all', ic_with(lambda c: 'A2'))
    assert r.errors == 4 and r.discards == 0, (r.errors, r.discards)
    assert len(calls) == len(set(calls)) and sum(k for *_, k, _e, _c in dec) == 4

    r, calls, dec = run('d_B1_all', ic_with(lambda c: 'B1'))
    assert r.errors == 4 and r.discards == 0, (r.errors, r.discards)

    r, calls, dec = run('e_minus9_all', ic_with(lambda c: e_case[c]))
    assert r.discards == 4 and r.errors == 0, (r.errors, r.discards)
    assert len(calls) == len(set(calls)) >= 1          # one escape per winner corner
    assert [c for c, *_ in dec] == calls                # one decode per escape, no re-selection
    assert sum(int(m.sum()) for _, m, *_ in dec) == 4 and all(k == 0 for *_, k, _e, _c in dec)
    assert n_sample_calls == 5
    print(f'[r7] d={d}: 5 × sample(4) deterministic variants, {n_equiv} injection-equivalence runs; '
          f'(e) cases={e_case}')
    _report('r7_summary', {'d': d, 'sample_calls': n_sample_calls, 'equivalence_runs': n_equiv,
                           'e_cases': e_case})


# ── [new API] deterministic structure checks ──────────────────────────────

def test_no_simultaneous_gate_conflicts(sampler):
    """Within each TICK block of the physical suffix (noise stripped) each
    qubit takes part in at most one gate application.  The loser reset
    ``R`` is a separate noiseless layer executed immediately before the first
    suffix block (no TICK, no noise — the same timing as the previous
    separately compiled version, R3 "reset 시점 불변"); it has no duplicate
    targets itself.  The reused loser qubits are therefore reset twice in a
    row (R, then the growth RX/R of the first block): this duplicate
    initialisation is the one accepted in the approved plan, and the only
    first-block instructions that touch an R target are resets."""
    for c in range(N_CORNERS):
        stripped = _noiseless(sampler.escape_instructions[c])
        blocks = _blocks(stripped)
        worst = 0
        for bi, block in enumerate(blocks):
            uses = collections.Counter()
            for inst in block:
                if inst.name == 'MPP':
                    continue        # boundary block: products share qubits by design
                for q in _qubit_targets(inst):
                    uses[q] += 1
            if uses:
                worst = max(worst, max(uses.values()))
                assert max(uses.values()) <= 1, (c, bi, [str(i)[:40] for i in block][:5])
        reset = sampler.reset_instructions[c]
        reset_t = _qubit_targets(reset)
        assert reset.name == 'R' and len(reset_t) == len(set(reset_t))
        assert not reset.gate_args_copy()                      # noiseless
        first_use_in_block0 = {}
        for inst in blocks[0]:
            for q in _qubit_targets(inst):
                first_use_in_block0.setdefault(q, inst.name)
        twice = {q: first_use_in_block0[q] for q in reset_t if q in first_use_in_block0}
        assert all(name in ('R', 'RX', 'RZ') for name in twice.values()), (c, twice)
        _report('r5_conflicts', {'d': sampler._test_dcolor, 'corner': c,
                                 'tick_blocks': len(blocks), 'max_uses_per_qubit': worst,
                                 'loser_reset_targets': len(reset_t),
                                 'loser_targets_reset_again_in_first_block': len(twice),
                                 'first_block_reset_names': sorted(set(twice.values()))})


def _det_coord_list(circuit, transform):
    out = []
    for _, coords in sorted(_get_detector_coords_from_circuit(circuit).items()):
        coords = list(coords)
        while len(coords) < 2:
            coords.append(0.0)
        p = transform(complex(coords[0], coords[1]))
        out.append((round(p.real, 6), round(p.imag, 6),
                    *[round(x, 6) for x in coords[2:5]]))
    return out


def test_detector_key_distinguishes_round_swaps():
    """The occurrence index in _measurement_ids separates detectors that
    reference the same stabiliser supports in different rounds; keys are
    invariant under qubit relabelling and equivariant under a transform."""
    circuit = stim.Circuit("""
        R 0 1
        M 0 1
        M 0 1
        DETECTOR rec[-4] rec[-1]
        DETECTOR rec[-3] rec[-2]
        DETECTOR rec[-4] rec[-3]
    """)
    pos = {0: 0j, 1: 1 + 0j}
    insts = circuit.flattened()
    old = [k for k, _ in _detector_keys(insts, pos, with_occurrence=False)]
    new = [k for k, _ in _detector_keys(insts, pos)]
    assert old[0] == old[1], 'support-only key must NOT separate round swaps'
    assert new[0] != new[1], 'occurrence key must separate round swaps'
    assert new[0] != new[2] and new[1] != new[2]
    ids, is_mpp = _measurement_ids(insts, pos)
    assert [n for _, n in ids] == [0, 0, 1, 1] and not any(is_mpp)
    relabelled = stim.Circuit("""
        R 1 0
        M 1 0
        M 1 0
        DETECTOR rec[-4] rec[-1]
        DETECTOR rec[-3] rec[-2]
        DETECTOR rec[-4] rec[-3]
    """).flattened()
    assert [k for k, _ in _detector_keys(relabelled, {1: 0j, 0: 1 + 0j})] == new
    moved = [k for k, _ in _detector_keys(insts, {q: 28 - p.conjugate() for q, p in pos.items()})]
    assert moved == [k for k, _ in _detector_keys(relabelled, {1: 28 + 0j, 0: 27 + 0j})]
    mpp = stim.Circuit("""
        MPP X0*X1
        MPP X0*X1
        M 0
        DETECTOR rec[-3] rec[-2]
        DETECTOR rec[-2] rec[-1]
    """).flattened()
    keys = _detector_keys(mpp, pos)
    assert [b for _, b in keys] == [True, True]
    ids, is_mpp = _measurement_ids(mpp, pos)
    assert [n for _, n in ids] == [0, 1, 0] and is_mpp == [True, True, False]
    # corner tag (coord[5]) must not change the key
    tagged = stim.Circuit("R 0\nM 0\nDETECTOR(1, 2, 3, 4, 5, 2) rec[-1]").flattened()
    plain = stim.Circuit("R 0\nM 0\nDETECTOR(1, 2, 3, 4, 5) rec[-1]").flattened()
    assert _detector_keys(tagged, {0: 0j}) == _detector_keys(plain, {0: 0j})


def test_detector_identities_are_corner_transformed(sampler):
    """Corner c detectors of N_c (physical frame) == T_c(corner 0): strict
    identity multiset equality for ALL detectors; strict coordinate equality
    for non-boundary detectors; boundary-detector coordinate differences
    reported (non-equivariant gen annotation rule)."""
    d = sampler._test_dcolor
    n0 = sampler.e2e_noisy_local_circuits[0].flattened()
    pos0 = _coords_of(n0)
    for c in range(N_CORNERS):
        nc = sampler.e2e_noisy_local_circuits[c].flattened()
        local_pos = {i: canon(p + shift(c)) for i, p in _coords_of(nc).items()}
        keys_c = _detector_keys(nc, local_pos)
        keys_ref = _detector_keys(n0, {i: canon(T(c, p)) for i, p in pos0.items()})
        assert len(keys_c) == len(keys_ref) == sampler.e2e_noisy_local_circuits[c].num_detectors
        assert collections.Counter(k for k, _ in keys_c) == collections.Counter(k for k, _ in keys_ref), c
        got = _det_coord_list(sampler.e2e_noisy_local_circuits[c], lambda q, c=c: q + shift(c))
        want = _det_coord_list(sampler.e2e_noisy_local_circuits[0], lambda q, c=c: T(c, q))
        boundary = [b for _, b in keys_c]
        boundary_ref = [b for _, b in keys_ref]
        assert sum(boundary) == sum(boundary_ref)
        interior_got = collections.Counter(g for g, b in zip(got, boundary) if not b)
        interior_want = collections.Counter(w for w, b in zip(want, boundary_ref) if not b)
        assert interior_got == interior_want, c
        boundary_got = collections.Counter(g for g, b in zip(got, boundary) if b)
        boundary_want = collections.Counter(w for w, b in zip(want, boundary_ref) if b)
        n_diff = sum((boundary_got - boundary_want).values())
        _report('r2_equivariance', {'d': d, 'corner': c, 'detectors': len(keys_c),
                                    'boundary_detectors': sum(boundary),
                                    'boundary_coord_annotation_diffs': n_diff})
        if c == 0:
            assert n_diff == 0
