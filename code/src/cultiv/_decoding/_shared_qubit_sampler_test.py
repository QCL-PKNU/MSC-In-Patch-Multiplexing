"""Structural regression tests for SharedQubitCultivationSampler escape placement.

Scope (deterministic, no statistical experiments):
  * The winning corner's escape runs on that corner's own physical qubits
    (independent geometry oracle, existing public attributes only).
  * Expanded master qubit allocation (d=3: 462→485, d=5: 484→510) and the
    master index map.
  * Local-frame decoder circuit ↔ physical-frame executed circuit.
  * Loser reset / winner preservation / first-use initialisation of new qubits.
  * IC circuit preserved at existing positions.
  * Public sample() with controlled cultivation outcomes.
  * Gate-conflict, detector-identity/coordinate, DEM-multiset and
    single-error checks (R10).  Detector identity = the measurements a
    detector references (physical position, pauli, occurrence index); the
    coordinate annotations of MPP-boundary detectors are only reported
    because gen labels them with a sort-order minimum qubit
    (gen/_chunk/_chunk_interface.py:187) that is not equivariant under
    reflection/rotation.  DEM comparisons are reported under both a
    coordinate key and a measurement-identity key, separately.

NOT covered: IC↔escape MPP boundary state/error transfer, fault distance,
E2E error rates, cost accounting.  The availability of the extra positions
on a packed logical-qubit plane is an unverified physical assumption.

Tests marked "[old API]" only use attributes that exist at the baseline
commit so that they fail there for the real defect (not for AttributeError).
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
from cultiv._construction._escape_stage import (
    make_color_code_to_big_matchable_code_escape_chunks,
    make_hybrid_color_surface_code,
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
METRIC_SHOTS = 4   # per d: one batch_size=1 forced-winner run per corner
METRIC_SEED = 0

_ANNOTATIONS = frozenset({
    'QUBIT_COORDS', 'SHIFT_COORDS', 'TICK', 'DETECTOR', 'OBSERVABLE_INCLUDE'})
_NOISE_NAMES = frozenset({
    'DEPOLARIZE1', 'DEPOLARIZE2', 'X_ERROR', 'Y_ERROR', 'Z_ERROR',
    'PAULI_CHANNEL_1', 'PAULI_CHANNEL_2', 'E', 'ELSE_CORRELATED_ERROR',
    'HERALDED_ERASE', 'HERALDED_PAULI_CHANNEL_1'})
_RESET_NAMES = frozenset({'R', 'RX', 'RY', 'RZ', 'MR', 'MRX', 'MRY', 'MRZ'})
_MEAS_BASIS = {'M': 'Z', 'MZ': 'Z', 'MR': 'Z', 'MRZ': 'Z', 'MX': 'X', 'MRX': 'X',
               'MY': 'Y', 'MRY': 'Y'}

# ── Independent geometry specification ────────────────────────────────────
# Diamond tips of the d=15 rotated surface code patch and the per-corner
# placement T_c (defined here from the tip specification, independently of
# the sampler module).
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
# Extra positions that are *data* qubits of the corner's hybrid code.
EXPECTED_EXTRA_DATA = {
    3: {0: set(), 1: {(25, 4)}, 2: set(), 3: set()},
    5: {0: set(), 1: {(21, 8), (23, 7)}, 2: {(21, 8), (21, 9)},
        3: {(7, -9), (7, -8)}},
}
# R10(d3): new data qubit (local frame) whose first use is RX.
NEW_DATA_PROBE = {3: 3 + 4j, 5: 5 + 7j}


# ── Helpers (existing public API only) ────────────────────────────────────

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


def _gate_support(instructions) -> set[int]:
    s: set[int] = set()
    for inst in instructions:
        s.update(_qubit_targets(inst))
    return s


def _is_two_qubit(name: str) -> bool:
    try:
        return stim.gate_data(name).is_two_qubit_gate
    except Exception:
        return False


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


def _measurement_ids(instructions, pos_of, transform, *, with_occurrence=True):
    """Transform-consistent identifier for every measurement of a circuit.

    Measurement ``support`` = sorted tuple of ``(physical position, pauli)``
    of the qubits it reads (single-qubit measurements and MPP products
    alike).  With ``with_occurrence`` the identifier is ``(support, n)``
    where ``n`` is the number of earlier measurements of the *same* support
    in circuit order (the occurrence / round index), so measurements of the
    same stabiliser in different rounds are distinguishable.  Without it the
    identifier is ``(support,)`` (the earlier, round-blind key; kept only for
    the regression check in test_detector_key_distinguishes_round_swaps).

    Returns ``(ids, is_mpp)`` in measurement-record order.
    """
    ids: list[tuple] = []
    is_mpp: list[bool] = []
    seen = collections.Counter()

    def add(support, mpp):
        if with_occurrence:
            ids.append((support, seen[support]))
            seen[support] += 1
        else:
            ids.append((support,))
        is_mpp.append(mpp)

    for inst in instructions:
        name = inst.name
        if name in _MEAS_BASIS:
            for t in inst.targets_copy():
                add(((xy(transform(pos_of[t.qubit_value])), _MEAS_BASIS[name]),), False)
        elif name == 'MPP':
            for group in inst.target_groups():
                add(tuple(sorted(
                    (xy(transform(pos_of[t.qubit_value])),
                     'X' if t.is_x_target else 'Y' if t.is_y_target else 'Z')
                    for t in group)), True)
        elif name in ('MXX', 'MYY', 'MZZ', 'MPAD'):
            raise NotImplementedError(name)
    return ids, is_mpp


def _detector_keys(instructions, pos_of, transform, *, with_occurrence=True):
    """Annotation-independent, transform-equivariant detector identities.

    Each detector is keyed by the sorted tuple of the identifiers of the
    measurements it references (see ``_measurement_ids``: physical position,
    pauli and occurrence index of each referenced measurement) plus the
    non-spatial DETECTOR coordinate components (time, basis/colour tags).
    The spatial (x, y) coordinate annotation is deliberately NOT part of the
    key: for MPP-boundary detectors gen labels the flow centre with
    ``min(port.qubits, key=complex_key)`` (gen/_chunk/_chunk_interface.py:187),
    a sort-order minimum that is not equivariant under reflection/rotation.

    Returns ``[(key, refs_mpp)]`` in detector order, where ``refs_mpp`` tells
    whether the detector references an MPP (boundary) measurement.
    """
    meas, is_mpp = _measurement_ids(
        instructions, pos_of, transform, with_occurrence=with_occurrence)
    out = []
    n_meas = 0
    for inst in instructions:
        name = inst.name
        if name in _MEAS_BASIS:
            n_meas += len(inst.targets_copy())
        elif name == 'MPP':
            n_meas += len(inst.target_groups())
        elif name == 'DETECTOR':
            refs = []
            boundary = False
            for t in inst.targets_copy():
                assert t.is_measurement_record_target
                k = n_meas + t.value
                refs.append(meas[k])
                boundary |= is_mpp[k]
            coords = inst.gate_args_copy()
            out.append(((tuple(sorted(refs)), tuple(round(x, 6) for x in coords[2:])),
                        boundary))
    assert n_meas == len(meas)
    return out


def _first_mpp(instructions):
    for inst in instructions:
        if inst.name == 'MPP':
            return inst
    raise AssertionError('no MPP in escape instructions')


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


_E0_CACHE: dict[int, frozenset[complex]] = {}
_BASE_CACHE: dict[int, frozenset[complex]] = {}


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
    """[old API] gate targets of escape_instructions[c] == T_c(E_0)."""
    d = sampler._test_dcolor
    coords = _coords_of(sampler.merged_cult_instructions)
    assert sorted(coords) == list(range(sampler.num_qubits))
    e0 = _standard_escape_positions(d)
    expected_0 = {canon(T(0, p)) for p in e0}
    for c in range(N_CORNERS):
        insts = sampler.escape_instructions[c]
        support = _gate_support(insts)
        assert all(q in coords for q in support), c
        support_pos = {coords[q] for q in support}
        expected = {canon(T(c, p)) for p in e0}
        missing = sorted(xy(q) for q in expected - support_pos)
        unexpected = sorted(xy(q) for q in support_pos - expected)
        assert support_pos == expected, (
            f'corner {c}: escape support != T_c(E_0); '
            f'missing={missing[:10]}... unexpected={unexpected[:10]}...')
        if c != 0:
            assert support_pos != expected_0, c
        for inst in insts:
            if _is_two_qubit(inst.name):
                qs = _qubit_targets(inst)
                for a, b in zip(qs[::2], qs[1::2]):
                    assert abs(coords[a] - coords[b]) == pytest.approx(1.0), (
                        c, inst.name, xy(coords[a]), xy(coords[b]))


def test_reset_targets_are_losers_only(sampler):
    """[old API] R4(a): reset_instructions[c] == ∪_{o≠c} cult_o, disjoint from cult_c."""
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


def _first_mpp_outside_count(sampler, c: int) -> int:
    mpp = _first_mpp(sampler.escape_instructions[c])
    targets = set(_qubit_targets(mpp))
    return len(targets - sampler.cult_qubits_per_corner[c])


def test_first_mpp_targets_lie_in_winner_cult(sampler):
    """[old API] R4(b): escape init boundary acts on the winner's IC qubits."""
    for c in range(N_CORNERS):
        mpp = _first_mpp(sampler.escape_instructions[c])
        targets = set(_qubit_targets(mpp))
        reset = set(_qubit_targets(sampler.reset_instructions[c]))
        outside = targets - sampler.cult_qubits_per_corner[c]
        assert not outside, (
            f'corner {c}: {len(outside)}/{len(targets)} first-MPP targets '
            f'outside winner cult set')
        assert not (targets & reset), c


def test_basis_x_probe_matches_baseline_behaviour():
    """R6: basis='X' construction behaves as observed at the baseline commit.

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
    """R2: master_q2i bijection, extra positions, qubit counts, roles."""
    d = sampler._test_dcolor
    q2i = sampler.master_q2i
    assert sorted(q2i.values()) == list(range(sampler.num_qubits))
    coords = _coords_of(sampler.merged_cult_instructions)
    assert {q2i[p]: p for p in q2i} == coords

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
        # Role (data/measure) from the corner's hybrid code, computed here.
        hybrid = make_hybrid_color_surface_code(
            dcolor=d, dsurface=DSURFACE, obs_location='right'
        ).with_transformed_coords(lambda q, c=c: T(c, q))
        data_pos = {canon(q) for q in hybrid.data_set}
        extra_data = {xy(q) for q in extra & data_pos}
        assert extra_data == EXPECTED_EXTRA_DATA[d][c], (c, extra_data)
        assert set(sampler.escape_data_positions_per_corner[c]) == data_pos
        print(f'[alloc] d={d} corner {c}: extra={len(extra)} '
              f'data-role={sorted(extra_data)} '
              f'measure-role={sorted(xy(q) for q in extra - data_pos)}')
        _report('allocation', {
            'd': d, 'corner': c, 'extra_count': len(extra),
            'data_role': sorted(extra_data),
            'measure_role': sorted(xy(q) for q in extra - data_pos)})
    assert len(union) == EXPECTED_EXTRA_UNION_SIZE[d]
    assert set(q2i) == set(base) | union
    print(f'[alloc] d={d} num_qubits {n_before} → {sampler.num_qubits} '
          f'(+{len(union)})')
    _report('allocation', {'d': d, 'num_qubits_before': n_before,
                           'num_qubits_after': sampler.num_qubits,
                           'extra_union': len(union)})

    for c in range(N_CORNERS):
        assert all(q < sampler.num_qubits for q in sampler.escape_qubits_per_corner[c])
        assert sampler.escape_qubits_per_corner[c] == _gate_support(
            sampler.escape_instructions[c])
        assert all(q < sampler.num_qubits
                   for q in _qubit_targets(sampler.reset_instructions[c]))


# ── [new API] local ↔ physical circuit correspondence ─────────────────────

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


def _normalize(inst, pos_of: dict[int, complex], coord_shift: complex = 0):
    args = list(inst.gate_args_copy())
    if inst.name in ('QUBIT_COORDS', 'DETECTOR'):
        while len(args) < 2:
            args.append(0.0)
        s = complex(coord_shift)
        args[0] = round(args[0] + s.real, 6)
        args[1] = round(args[1] + s.imag, 6)
    return (inst.name, tuple(round(a, 12) for a in args),
            tuple(_target_key(t, pos_of) for t in inst.targets_copy()))


def test_local_and_remapped_circuits_correspond(sampler):
    """R3: decoder (local) circuit == executed (physical) circuit up to
    index/coordinate relabelling; DEM error lists identical."""
    master = {i: p for p, i in sampler.master_q2i.items()}
    for c in range(N_CORNERS):
        local = sampler.escape_local_circuits[c]
        remapped = sampler.escape_remapped_circuits[c]
        local_flat = local.flattened()
        remap_flat = remapped.flattened()
        assert remap_flat == sampler.escape_instructions[c] or \
            [str(i) for i in remap_flat] == [str(i) for i in sampler.escape_instructions[c]]
        assert len(local_flat) == len(remap_flat), c
        local_pos = {i: canon(p + shift(c)) for i, p in _coords_of(local_flat).items()}
        for a, b in zip(local_flat, remap_flat):
            assert _normalize(a, local_pos, shift(c)) == _normalize(b, master), (c, str(a), str(b))
        assert local.num_detectors == remapped.num_detectors
        assert local.num_observables == remapped.num_observables == 1
        assert remapped.num_detectors <= sampler.escape_decoders[c].num_dets
        dem_l = local.detector_error_model(
            decompose_errors=True, ignore_decomposition_failures=True).flattened()
        dem_r = remapped.detector_error_model(
            decompose_errors=True, ignore_decomposition_failures=True).flattened()
        err_l = [str(i) for i in dem_l if i.type == 'error']
        err_r = [str(i) for i in dem_r if i.type == 'error']
        assert err_l == err_r, c
        assert dem_l.num_detectors == dem_r.num_detectors
        assert dem_l.num_observables == dem_r.num_observables
        print(f'[r3] d={sampler._test_dcolor} corner {c}: {len(remap_flat)} '
              f'instructions, {remapped.num_detectors} detectors, '
              f'{len(err_r)} DEM errors, decoder dets={sampler.escape_decoders[c].num_dets}')
        _report('r3', {'d': sampler._test_dcolor, 'corner': c,
                       'instructions': len(remap_flat),
                       'detectors': remapped.num_detectors, 'dem_errors': len(err_r),
                       'decoder_num_dets': sampler.escape_decoders[c].num_dets})


# ── [new API] reset / winner preservation / initialisation ────────────────

def test_new_escape_qubits_are_reset_before_use(sampler):
    """R4(c): every escape qubit outside the winner's IC set is reset first."""
    for c in range(N_CORNERS):
        fresh = sampler.escape_qubits_per_corner[c] - sampler.cult_qubits_per_corner[c]
        first_use: dict[int, str] = {}
        for inst in sampler.escape_instructions[c]:
            if inst.name in _ANNOTATIONS or inst.name in _NOISE_NAMES:
                continue
            for q in _qubit_targets(inst):
                first_use.setdefault(q, inst.name)
        bad = {q: first_use.get(q) for q in fresh
               if first_use.get(q) not in _RESET_NAMES}
        assert not bad, (c, bad)
        assert fresh, c


def test_forced_winner_escape_preserves_outside_frames(sampler):
    """R4(d) + R7 metrics: one batch_size=1 forced-winner run per corner.

    Injects X frames outside the escape support and on the winner's IC
    qubits; checks the loser reset keeps the winner frame and the escape
    does not touch qubits outside its support ∪ reset targets.
    """
    d = sampler._test_dcolor
    n = sampler.num_qubits
    frame_change_total = 0
    first_mpp_outside_total = 0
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
        # broadcast_pauli_errors multiplies into the existing (noisy IC)
        # frame, so record the resulting frame rather than assuming all-X.
        sim.broadcast_pauli_errors(pauli='X', mask=mask)
        xs0, zs0 = sim.peek_pauli_flips()[0].to_numpy(bit_packed=False)
        cult_idx = sorted(cult)
        assert xs0[cult_idx].any() and xs0[q_out].any()

        sim_r = sim.copy()
        sim_r.do(sampler.reset_instructions[c])
        xs_r, zs_r = sim_r.peek_pauli_flips()[0].to_numpy(bit_packed=False)
        assert np.array_equal(xs_r[cult_idx], xs0[cult_idx]), c
        assert np.array_equal(zs_r[cult_idx], zs0[cult_idx]), c
        # R clears the X (bit-flip) frame of the losers; a Z frame on |0> is
        # unobservable and is left as-is by the FlipSimulator.
        assert not xs_r[sorted(reset_t)].any()
        assert np.array_equal(xs_r[q_out], xs0[q_out]) and np.array_equal(zs_r[q_out], zs0[q_out])

        sim_c = sampler._run_escape_on_copy(sim, c)
        xs_c, zs_c = sim_c.peek_pauli_flips()[0].to_numpy(bit_packed=False)
        changed = int(np.count_nonzero(xs_c[q_out] != xs0[q_out])
                      + np.count_nonzero(zs_c[q_out] != zs0[q_out]))
        assert changed == 0, c
        frame_change_total += changed
        first_mpp_outside_total += _first_mpp_outside_count(sampler, c)
    assert runs == METRIC_SHOTS
    assert frame_change_total == 0
    assert first_mpp_outside_total == 0
    _record_metrics({
        f'escape_outside_support_frame_change_count_d{d}': frame_change_total,
        f'escape_first_mpp_outside_winner_cult_count_d{d}': first_mpp_outside_total,
    })
    print(f'[metrics] d={d} runs={runs} (batch_size=1, seed={METRIC_SEED}) '
          f'frame_change={frame_change_total} first_mpp_outside={first_mpp_outside_total}')
    _report('metrics', {'d': d, 'runs': runs, 'batch_size': 1, 'seed': METRIC_SEED,
                        'frame_change': frame_change_total,
                        'first_mpp_outside': first_mpp_outside_total})


# ── [new API] IC preservation at existing positions ───────────────────────

def test_merged_ic_preserved_at_existing_positions(sampler):
    """R5: merged IC equals the reference built from base positions only,
    except for the extra QUBIT_COORDS and idle noise on the extra qubits."""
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
    ref_circuit = stim.Circuit()
    for inst in ref_insts:
        ref_circuit.append(inst)
    cur_circuit = stim.Circuit()
    for inst in sampler.merged_cult_instructions:
        cur_circuit.append(inst)
    ref_det = _get_detector_coords_from_circuit(ref_circuit)
    cur_det = _get_detector_coords_from_circuit(cur_circuit)
    assert ref_det == cur_det
    assert len(cur_det) == sampler.num_ic_detectors
    ref_per_corner = [[] for _ in range(N_CORNERS)]
    for k, coords in ref_det.items():
        if len(coords) >= 5 and coords[4] == -9:
            ref_per_corner[int(coords[5])].append(k)
    for c in range(N_CORNERS):
        assert list(sampler.cult_det_per_corner[c]) == sorted(ref_per_corner[c])
    print(f'[r5] d={d}: {len(cur_seq)} IC instructions identical at base '
          f'positions; extra idle-noise targets={n_idle_extra}')
    _report('r5', {'d': d, 'ic_instructions': len(cur_seq),
                   'extra_idle_noise_targets': n_idle_extra,
                   'ic_detectors': sampler.num_ic_detectors})


# ── [new API] public sample() with controlled inputs ──────────────────────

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


def test_public_sample_with_controlled_inputs(sampler, monkeypatch):
    """R8: public sample(4) with forced corner_pass and seeded winner rng."""
    d = sampler._test_dcolor
    e0 = _standard_escape_positions(d)
    master = {i: p for p, i in sampler.master_q2i.items()}
    n_calls = 0
    for name, forced in _scenarios():
        shots = forced.shape[1]
        draw = np.random.default_rng(0).random((N_CORNERS, shots))
        exp_any = forced.any(axis=0)
        exp_winners = np.argmax(draw * forced, axis=0)
        exp_mask = {c: (exp_winners == c) & exp_any for c in range(N_CORNERS)}

        monkeypatch.setattr(sampler, '_corner_pass', lambda det_flips, f=forced: f.copy())
        monkeypatch.setattr(sampler, '_winner_rng', np.random.default_rng(0))
        rec_lists = [_RecordingList(l) for l in sampler.escape_instructions]
        monkeypatch.setattr(sampler, 'escape_instructions', rec_lists)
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
        n_calls += 1
        monkeypatch.undo()

        expected_corners = {c for c in range(N_CORNERS) if exp_mask[c].any()}
        assert set(escape_calls) == expected_corners, (name, escape_calls)
        assert len(escape_calls) == len(expected_corners)
        assert [c for c, *_ in decode_calls] == escape_calls
        for c, mask, n_kept, n_err, counter in decode_calls:
            assert np.array_equal(mask, exp_mask[c]), (name, c)
            support_pos = {master[q] for q in _gate_support(rec_lists[c])}
            assert support_pos == {canon(T(c, p)) for p in e0}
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
        print(f'[r8] d={d} {name}: winners={exp_winners.tolist()} any={exp_any.tolist()} '
              f'escape_calls={escape_calls} discards={result.discards} '
              f'errors={result.errors}')
        _report('r8', {'d': d, 'scenario': name, 'shots': shots,
                       'winners': exp_winners.tolist(), 'any_pass': exp_any.tolist(),
                       'escape_calls': escape_calls, 'discards': result.discards,
                       'errors': result.errors, 'custom_counts': dict(cc)})
    assert n_calls == 6
    print(f'[r8] d={d}: {n_calls} × sample(4) executed')


# ── [new API] deterministic defect-structure checks ───────────────────────

def _strip(instructions):
    return [i for i in instructions
            if i.name not in _NOISE_NAMES and i.name not in _ANNOTATIONS or i.name == 'TICK']


def _boundary_split(stripped):
    """Indices [lead_end, trail_start) of the body between the MPP boundaries."""
    lead = 0
    while lead < len(stripped) and stripped[lead].name in ('MPP', 'TICK'):
        lead += 1
    trail = len(stripped)
    while trail > 0 and stripped[trail - 1].name in ('MPP', 'TICK'):
        trail -= 1
    assert 0 < lead < trail < len(stripped)
    return lead, trail


def test_no_simultaneous_gate_conflicts(sampler):
    """R10(a): within each TICK block of the physical escape schedule each
    qubit takes part in at most one gate application."""
    for c in range(N_CORNERS):
        stripped = _strip(sampler.escape_instructions[c])
        lead, trail = _boundary_split(stripped)
        blocks: list[list] = [[]]
        for inst in stripped[lead:trail]:
            if inst.name == 'TICK':
                blocks.append([])
            else:
                blocks[-1].append(inst)
        worst = 0
        for bi, block in enumerate(blocks):
            uses = collections.Counter()
            for inst in block:
                if inst.name == 'MPP':
                    for group in inst.target_groups():
                        for t in group:
                            uses[t.qubit_value] += 1
                else:
                    for q in _qubit_targets(inst):
                        uses[q] += 1
            if uses:
                worst = max(worst, max(uses.values()))
                assert max(uses.values()) <= 1, (c, bi, [str(i) for i in block][:5])
        print(f'[r10a] d={sampler._test_dcolor} corner {c}: {len(blocks)} TICK blocks, '
              f'max uses/qubit/block={worst}')
        _report('r10a', {'d': sampler._test_dcolor, 'corner': c,
                         'tick_blocks': len(blocks), 'max_uses_per_qubit': worst})


def _det_coord_list(circuit, transform):
    out = []
    for _, coords in sorted(_get_detector_coords_from_circuit(circuit).items()):
        coords = list(coords)
        while len(coords) < 2:
            coords.append(0.0)
        p = transform(complex(coords[0], coords[1]))
        out.append((round(p.real, 6), round(p.imag, 6),
                    *[round(x, 6) for x in coords[2:]]))
    return out


def test_detector_key_distinguishes_round_swaps():
    """R10(b5): the occurrence index in _measurement_ids separates detectors
    that reference the same stabiliser supports in different rounds.

    Synthetic circuit: two qubits measured in two rounds.  D1 references
    (q0, round 0) and (q1, round 1); D2 references (q0, round 1) and
    (q1, round 0).  The support-only key cannot tell them apart; the key with
    occurrence index can.  The key must also be invariant under qubit
    relabelling and equivariant under a position transform.
    """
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
    old = [k for k, _ in _detector_keys(insts, pos, lambda q: q, with_occurrence=False)]
    new = [k for k, _ in _detector_keys(insts, pos, lambda q: q)]
    assert old[0] == old[1], 'support-only key must NOT separate round swaps'
    assert new[0] != new[1], 'occurrence key must separate round swaps'
    assert new[0] != new[2] and new[1] != new[2]
    ids, is_mpp = _measurement_ids(insts, pos, lambda q: q)
    assert [n for _, n in ids] == [0, 0, 1, 1] and not any(is_mpp)
    # Relabelled circuit (qubit indices swapped, positions swapped) → same keys.
    relabelled = stim.Circuit("""
        R 1 0
        M 1 0
        M 1 0
        DETECTOR rec[-4] rec[-1]
        DETECTOR rec[-3] rec[-2]
        DETECTOR rec[-4] rec[-3]
    """).flattened()
    assert [k for k, _ in _detector_keys(relabelled, {1: 0j, 0: 1 + 0j}, lambda q: q)] == new
    # Transformed positions → keys equal to the transformed original keys.
    moved = [k for k, _ in _detector_keys(insts, pos, lambda q: 28 - q.conjugate())]
    assert moved == [k for k, _ in _detector_keys(
        relabelled, {1: 28 + 0j, 0: 27 + 0j}, lambda q: q)]
    # MPP products are supported and flagged as boundary measurements.
    mpp = stim.Circuit("""
        MPP X0*X1
        MPP X0*X1
        M 0
        DETECTOR rec[-3] rec[-2]
        DETECTOR rec[-2] rec[-1]
    """).flattened()
    keys = _detector_keys(mpp, pos, lambda q: q)
    assert [b for _, b in keys] == [True, True]
    ids, is_mpp = _measurement_ids(mpp, pos, lambda q: q)
    assert [n for _, n in ids] == [0, 1, 0] and is_mpp == [True, True, False]


def test_detector_identities_are_corner_transformed(sampler):
    """R10(b1-b4): corner c detectors (physical frame) == T_c(corner 0).

      b1. The key list of the local circuit equals that of the physical
          circuit in order (local→physical order / measurement record map).
      b2. Detector *identity* (referenced measurements: physical position,
          pauli, occurrence index): strict multiset equality under T_c for
          ALL detectors (boundary included); detector/observable counts equal.
      b3. Detector *coordinate annotations* of detectors that do not reference
          an MPP-boundary measurement: strict multiset equality under T_c.
      b4. Coordinate annotations of MPP-boundary detectors: counted and
          reported only (asserted 0 for corner 0).  gen labels those flows
          with ``min(port.qubits, key=complex_key)``
          (gen/_chunk/_chunk_interface.py:187); a sort-order minimum is not
          equivariant under reflection/rotation, so these annotations differ
          by construction for corners 1-3.  This is metadata, not a physical
          difference (b2 holds).  No global TICK-number equality is required.
    """
    d = sampler._test_dcolor
    master = {i: p for p, i in sampler.master_q2i.items()}
    local0 = sampler.escape_local_circuits[0].flattened()
    pos0 = _coords_of(local0)
    for c in range(N_CORNERS):
        local = sampler.escape_local_circuits[c].flattened()
        local_pos = {i: canon(p + shift(c)) for i, p in _coords_of(local).items()}
        keys_local = _detector_keys(local, local_pos, lambda q: q)
        keys_phys = _detector_keys(sampler.escape_instructions[c], master, lambda q: q)
        keys_ref = _detector_keys(local0, pos0, lambda q, c=c: T(c, q))
        assert keys_local == keys_phys, c
        assert len(keys_local) == len(keys_ref) == sampler.escape_local_circuits[c].num_detectors
        assert collections.Counter(k for k, _ in keys_local) == \
            collections.Counter(k for k, _ in keys_ref), c
        assert sampler.escape_local_circuits[c].num_observables == \
            sampler.escape_local_circuits[0].num_observables

        got = _det_coord_list(sampler.escape_local_circuits[c], lambda q, c=c: q + shift(c))
        got_phys = _det_coord_list(sampler.escape_remapped_circuits[c], lambda q: q)
        want = _det_coord_list(sampler.escape_local_circuits[0], lambda q, c=c: T(c, q))
        assert got == got_phys, c
        boundary = [b for _, b in keys_local]       # corner c detector order
        boundary_ref = [b for _, b in keys_ref]     # corner 0 detector order
        n_boundary = sum(boundary)
        assert n_boundary == sum(boundary_ref)
        interior_got = collections.Counter(g for g, b in zip(got, boundary) if not b)
        interior_want = collections.Counter(w for w, b in zip(want, boundary_ref) if not b)
        assert interior_got == interior_want, (
            f'corner {c}: interior detector coords != T_c(corner 0): '
            f'extra={sorted(interior_got - interior_want)[:8]} '
            f'lacking={sorted(interior_want - interior_got)[:8]}')
        boundary_got = collections.Counter(g for g, b in zip(got, boundary) if b)
        boundary_want = collections.Counter(w for w, b in zip(want, boundary_ref) if b)
        n_boundary_coord_diff = sum((boundary_got - boundary_want).values())
        print(f'[r10b] d={d} corner {c}: {len(keys_local)} detectors identical under T_c '
              f'(position, pauli, occurrence); {n_boundary} MPP-boundary detectors, '
              f'{n_boundary_coord_diff} of them with non-equivariant coordinate annotation')
        _report('r10b', {'d': d, 'corner': c, 'detectors': len(keys_local),
                         'identity_key': 'referenced measurements (position, pauli, occurrence) + coords[2:]',
                         'identity_match_all_detectors': True,
                         'interior_coord_match': True,
                         'boundary_detectors': n_boundary,
                         'boundary_coord_annotation_diffs': n_boundary_coord_diff,
                         'boundary_annotation_rule': 'gen/_chunk/_chunk_interface.py:187 center=min(port.qubits, key=complex_key)'})
        if c == 0:
            assert n_boundary_coord_diff == 0


_DEM_KEY_DEFS = {
    'A_coords': 'frozenset of physical-frame DETECTOR coordinates (T_c(x,y), t, extra...) '
                'of the error\'s detectors, observables, p (rounded 9 digits)',
    'B_measurements': 'frozenset of detector identities = referenced measurements '
                      '(physical position, pauli, occurrence) + coords[2:], observables, '
                      'p (rounded 9 digits)',
}


def _dem_errors(circuit):
    """[(frozenset(detector indices), observables, p)] of a DEM built once
    with decompose_errors=False (decomposition failures are not measured)."""
    dem = circuit.detector_error_model(decompose_errors=False).flattened()
    out = []
    for inst in dem:
        if inst.type != 'error':
            continue
        dets = frozenset(t.val for t in inst.targets_copy() if t.is_relative_detector_id())
        obs = tuple(sorted(t.val for t in inst.targets_copy() if t.is_logical_observable_id()))
        out.append((dets, obs, round(inst.args_copy()[0], 9)))
    return out


def _dem_multisets(errors, circuit, pos_of, pos_transform, coord_transform):
    """Two multisets of the same DEM errors: key A (detector coordinate
    annotations, original plan) and key B (detector measurement identities).

    ``pos_transform`` maps the qubit positions in ``pos_of`` and
    ``coord_transform`` maps the (x, y) DETECTOR coordinate annotations of
    ``circuit`` into the common physical frame.  They differ for a local
    corner circuit: ``pos_of`` may already be physical (identity) while the
    annotations are still local (need ``+ shift_c``).
    """
    coord_key = _det_coord_list(circuit, coord_transform)
    meas_key = [k for k, _ in _detector_keys(circuit.flattened(), pos_of, pos_transform)]
    ms_a = collections.Counter()
    ms_b = collections.Counter()
    for dets, obs, p in errors:
        ms_a[(frozenset(coord_key[k] for k in dets), obs, p)] += 1
        ms_b[(frozenset(meas_key[k] for k in dets), obs, p)] += 1
    return ms_a, ms_b


def test_dem_multiset_comparison_report(sampler):
    """R10(c): report-only comparison of corner c DEM vs corner 0 DEM under
    two separate keys (see _DEM_KEY_DEFS), both in the physical frame:
    A = detector coordinate annotations (original plan; expected to differ
    for c≠0 because of the MPP-boundary annotation rule, see
    test_detector_identities_...), and B = detector measurement identities.
    Results are reported separately; no match is required by either key.
    Regression (F2): key A built from the local circuit with its
    annotations shifted by shift_c must equal key A built from the remapped
    circuit (physical annotations), for the same DEM error list.
    Decomposition failures are NOT measured (decompose_errors=False)."""
    d = sampler._test_dcolor
    master = {i: p for p, i in sampler.master_q2i.items()}
    local0 = sampler.escape_local_circuits[0]
    pos0 = _coords_of(local0.flattened())
    errors0 = _dem_errors(local0)
    for c in range(1, N_CORNERS):
        local = sampler.escape_local_circuits[c]
        local_pos = {i: canon(p + shift(c)) for i, p in _coords_of(local.flattened()).items()}
        errors_c = _dem_errors(local)
        # corner c: positions already physical (identity), annotations local (+shift_c)
        got_a, got_b = _dem_multisets(
            errors_c, local, local_pos, lambda q: q, lambda q, c=c: q + shift(c))
        # same errors keyed through the remapped circuit (physical annotations/indices)
        phys_a, phys_b = _dem_multisets(
            errors_c, sampler.escape_remapped_circuits[c], master, lambda q: q, lambda q: q)
        assert got_a == phys_a and got_b == phys_b, c
        # corner 0 reference: positions and annotations both mapped by T_c
        want_a, want_b = _dem_multisets(
            errors0, local0, pos0, lambda q, c=c: T(c, q), lambda q, c=c: T(c, q))
        diff_a = sum((got_a - want_a).values()) + sum((want_a - got_a).values())
        diff_b = sum((got_b - want_b).values()) + sum((want_b - got_b).values())
        print(f'[r10c] d={d} corner {c} vs 0: errors={len(errors_c)} (corner0 {len(errors0)}) '
              f'keyA(coords) match={got_a == want_a} diff_terms={diff_a}; '
              f'keyB(measurements) match={got_b == want_b} diff_terms={diff_b}; '
              f'decomposition_failures=not measured')
        _report('r10c', {
            'd': d, 'corner': c, 'errors': len(errors_c), 'errors_corner0': len(errors0),
            'frame': 'physical: corner c annotations + shift_c (== remapped circuit), '
                     'corner 0 annotations and positions via T_c',
            'local_shifted_vs_remapped_keys_equal': True,
            'key_A_coords': {'definition': _DEM_KEY_DEFS['A_coords'],
                             'match': got_a == want_a, 'diff_terms': diff_a},
            'key_B_measurements': {'definition': _DEM_KEY_DEFS['B_measurements'],
                                   'match': got_b == want_b, 'diff_terms': diff_b},
            'decomposition_failures': 'not measured (decompose_errors=False)'})
        assert len(errors_c) > 0


def _run_with_injection(instructions, num_qubits, inject_after, qubit, pauli):
    sim = stim.FlipSimulator(
        batch_size=1, num_qubits=num_qubits, disable_stabilizer_randomization=True)
    for k, inst in enumerate(instructions):
        sim.do(inst)
        if k == inject_after and pauli is not None:
            mask = np.zeros((num_qubits, 1), dtype=np.bool_)
            mask[qubit, 0] = True
            sim.broadcast_pauli_errors(pauli=pauli, mask=mask)
    return sim.get_detector_flips(bit_packed=False)[:, 0]


def test_single_pauli_error_propagation(sampler):
    """R10(d): single Pauli errors after initialisation produce the same
    non-empty detector response in the local and the physical circuit."""
    d = sampler._test_dcolor
    master = {i: p for p, i in sampler.master_q2i.items()}
    n_runs = 0
    for c in range(N_CORNERS):
        local = _noiseless(sampler.escape_local_circuits[c].flattened())
        phys = _noiseless(sampler.escape_instructions[c])
        assert len(local) == len(phys)
        assert all(not i.gate_args_copy() for i in local if i.name in _MEAS_BASIS)
        local_pos = {i: canon(p + shift(c)) for i, p in _coords_of(local).items()}
        local_q = {p: i for i, p in local_pos.items()}
        apex = canon(T(c, 0))
        new_data = canon(T(c, NEW_DATA_PROBE[d]))
        assert apex in local_q and new_data in local_q
        # end of the leading MPP boundary section
        lead = 0
        while local[lead].name in ('MPP', 'TICK', 'QUBIT_COORDS', 'DETECTOR',
                                   'OBSERVABLE_INCLUDE', 'SHIFT_COORDS'):
            lead += 1
        lead_end = lead - 1
        assert any(i.name == 'MPP' for i in local[:lead])
        # first reset on the new data qubit
        first_reset = None
        for k, inst in enumerate(local):
            if inst.name in _RESET_NAMES and local_q[new_data] in _qubit_targets(inst):
                first_reset = (k, inst.name)
                break
        assert first_reset is not None, c
        assert first_reset[1] == 'RX', (c, first_reset)
        cases = [
            ('d1 Z@apex after init MPP', lead_end, apex, 'Z'),
            ('d2 X@apex after init MPP', lead_end, apex, 'X'),
            ('d3 Z@new-data after RX', first_reset[0], new_data, 'Z'),
        ]
        ctrl_l = _run_with_injection(local, sampler.escape_local_circuits[c].num_qubits, -1, 0, None)
        ctrl_p = _run_with_injection(phys, sampler.num_qubits, -1, 0, None)
        n_runs += 2
        # Noiseless, randomization-disabled reference runs must be silent.
        assert not ctrl_l.any() and not ctrl_p.any(), c
        det_coords = _get_detector_coords_from_circuit(sampler.escape_remapped_circuits[c])
        for label, after, pos, pauli in cases:
            raw_l = _run_with_injection(
                local, sampler.escape_local_circuits[c].num_qubits, after, local_q[pos], pauli)
            raw_p = _run_with_injection(
                phys, sampler.num_qubits, after, sampler.master_q2i[pos], pauli)
            resp_l = raw_l ^ ctrl_l
            resp_p = raw_p ^ ctrl_p
            n_runs += 2
            assert resp_l.any(), (c, label)
            diff = np.flatnonzero(resp_l != resp_p)
            assert np.array_equal(resp_l, resp_p), (
                c, label, f'ctrl_l.any={ctrl_l.any()} ctrl_p.any={ctrl_p.any()} '
                f'raw_l={np.flatnonzero(raw_l)[:12].tolist()} raw_p={np.flatnonzero(raw_p)[:12].tolist()} '
                f'ctrl_l={np.flatnonzero(ctrl_l)[:12].tolist()} ctrl_p={np.flatnonzero(ctrl_p)[:12].tolist()} '
                f'diff={diff[:12].tolist()} coords={[det_coords[int(k)] for k in diff[:6]]} '
                f'local_q={local_q[pos]} master_q={sampler.master_q2i[pos]} after={after} '
                f'inst={str(local[after])[:40]} / {str(phys[after])[:40]}')
            print(f'[r10d] d={d} corner {c} {label} @{xy(pos)}: '
                  f'{int(resp_l.sum())} detectors fired')
            _report('r10d', {'d': d, 'corner': c, 'case': label, 'position': xy(pos),
                             'detectors_fired': int(resp_l.sum())})
    assert n_runs == 32
    print(f'[r10d] d={d}: {n_runs} injection/control runs')
    _report('r10d', {'d': d, 'runs': n_runs})


# ── [chunk flow] IC + escape continuity in the physical frame ─────────────

def test_chunk_flow_continuity_in_physical_frame(sampler):
    """R1 (chunk flow): corner c IC chunks followed by corner c escape chunks
    (local transform + shift_c) compile continuously with MPP boundaries and
    yield a noiseless DEM."""
    d = sampler._test_dcolor
    e0 = _standard_escape_positions(d)
    for c in range(N_CORNERS):
        ic_chunks = [ch.with_transformed_coords(lambda q, c=c: T(c, q))
                     for ch in _make_ic_chunks(d)]
        esc_chunks = make_color_code_to_big_matchable_code_escape_chunks(
            dcolor=d, dsurface=DSURFACE, basis='Y', r_growing=d, r_end=R_END,
            qubit_transform=lambda q, c=c: L(c, q))
        esc_chunks = [ch.with_transformed_coords(lambda q, c=c: q + shift(c))
                      for ch in esc_chunks]
        for ch in esc_chunks:
            ch.verify()
        circuit = gen.compile_chunks_into_circuit(
            [*ic_chunks, *esc_chunks], add_mpp_boundaries=True,
            flow_to_extra_coords_func=flow_to_extra_coords)
        dem = circuit.detector_error_model()
        assert dem.num_detectors == circuit.num_detectors
        positions = set(_coords_of(circuit.flattened()).values())
        assert {canon(T(c, p)) for p in e0} <= positions, c
        print(f'[flow] d={d} corner {c}: continuous IC+escape compiled, '
              f'{circuit.num_detectors} detectors, {len(positions)} positions')
        _report('flow', {'d': d, 'corner': c, 'detectors': circuit.num_detectors,
                         'positions': len(positions)})
