"""Internal IC padding / packing milestone (plan-19; user: "내부 먼저 작업해보자.").

Executable layout / schedule behaviour of several injection-and-cultivation (IC) circuits running in parallel
on one plane, and the evidence that each IC keeps its intended preparation, checks, outcomes and state while
the others run.  The outer dsurface = 15 surface-finish work is deferred; nothing here imposes distance 15 on
a d3 / d5 IC, changes a production module or the successful-shot counting.

Layout (I1)
-----------
``ICPlacement`` (linear part given by the images of 1 and 1j, translation, optional paper corner) and
``ICLayout(placements, master_positions)`` make no assumption on the number of ICs.  ``build_parallel_ic``
compiles every IC alone with the master qubit set included (common index ``gen.sorted_complex(master)``),
tags its detectors with coord[5] = ic_id, drops observables, rejects record-controlled gates, interleaves at
TICK boundaries (records remapped, ``meas_positions``) and applies the existing noise model once with the
master set as the system.  ``paper_layout`` reproduces the four paper corners; Escape is supported only from
those (``require_escape`` raises ``NotImplementedError`` otherwise).

Two execution boundaries (I4)
-----------------------------
* B_read: ``merged_cult_instructions`` (IC-only, MPP init / end boundaries, -9 selection detectors).  The
  reference R_c^read compiles IC c from its own positions only and applies the noise model with its own
  qubits as the system.  The end MPP is a test / readout boundary.
* B_open: ``e2e_ic_instructions`` (connected E2E prefix, open output).  The reference R_c^open is
  ``make_end2end_cultivation_circuit(dsurface=15, basis='Y', r_growing=dcolor, r_end=5, unitary, L_c,
  _skip_layer_optimization=True)`` with the same noise model, cut by an independent splitter (verified: a TICK
  separates the last IC measurement from the first physical suffix instruction, every prefix physical
  instruction lies on the IC support, the first suffix physical instruction is the Escape reset) and moved by
  the corner translation.  Its observable fragments are open fragments, not logical certificates.
Circuits of different boundaries are never required to be identical.

C0 projection equivalence (I3) -- the state-preservation certificate
--------------------------------------------------------------------
Every instruction is split into atoms (single target, pair, MPP product, correlated-error product, annotation)
with lossless descriptors: name, all gate arguments, ordered targets as (kind, position, inverted), MPP
product boundaries, record references as numbers local to the IC, and the TICK block structure with the order
inside each block.  ``restrict(S, support_c)`` (local records) must equal ``restrict(R_c, support_c)`` exactly
for noiseless and noisy versions; partially overlapping atoms are failures, never dropped; spectators (atoms
outside support_c) must be operations of other ICs, their annotations or non-IC idle noise in S, and only
non-IC idle noise in R_c.  Instrument argument: if C0 and C1 hold, the merged circuit restricted to the IC
supports is the tensor product of the per-IC reference circuits plus spectator operations on disjoint qubits
whose records are never referenced by the IC's detectors; the conditional quantum instrument of the parallel
circuit therefore factorises into the IC reference instruments (and the spectator part), so every IC's
measurement distribution and outcome-conditioned output state equal the single-IC reference -- within the
declared noise model and at the circuit level only.  Spectator re-initialisation before Escape is covered by
the existing sampler tests; the DEM is not part of the argument.  The syntactic relation report (a, b) --
a: GF(2) record coefficients, b: result-label inversion offset (XOR of the inverted flags of the referenced
measurement targets / MPP Pauli targets) -- is NOT an expected parity and not a certificate.

C1 structure, C2 DEM cross-check, C3 deterministic cross-injection (I5-I7)
-------------------------------------------------------------------------
C1 on the actual merged circuit: disjoint supports, no cross-IC gate / MPP / noise channel, one physical use
per qubit and tick (only inside the B_read noiseless MPP init / end test-boundary blocks may products of one IC
share qubits; reported separately), records partitioned by IC, annotations referencing their own IC's records only, disjoint
selection masks covering everything, no non-noise operation on padding.  C2 (same boundary, diagnostic): no
DEM mechanism with detectors of two ICs, per-IC projection equal to the reference DEM as multisets (1e-9), a
deterministic noiseless circuit.  C3: ``strip_stochastic`` (noise channels and measurement flip arguments
removed; bases, targets, inversion, combiners, record counts, TICKs and physical Pauli gates kept), stabiliser
randomisation off, X / Y / Z injected after every TICK on every active position of IC a, compared with the
reference (IC a's detectors / observable fragments / end frame equal, every other IC silent with identity
frame, uninjected columns silent, injection actually applied).  C3 verifies only the propagation and
isolation of injected errors: stim's frame simulator does not treat physical X / Y / Z gates as frame
changes, so physical operations and signs are certified by C0 alone (negative N9 and the role fixture).
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import stim

import gen
import cultiv
from cultiv import _ic_packing as geo

NOISE_NAMES = frozenset({
    'DEPOLARIZE1', 'DEPOLARIZE2', 'X_ERROR', 'Y_ERROR', 'Z_ERROR',
    'PAULI_CHANNEL_1', 'PAULI_CHANNEL_2', 'E', 'ELSE_CORRELATED_ERROR',
    'HERALDED_ERASE', 'HERALDED_PAULI_CHANNEL_1'})
ANNOTATIONS = frozenset({'QUBIT_COORDS', 'SHIFT_COORDS', 'TICK', 'DETECTOR', 'OBSERVABLE_INCLUDE'})
UNSUPPORTED_MEASUREMENTS = frozenset({'MXX', 'MYY', 'MZZ', 'MPAD', 'HERALDED_ERASE', 'HERALDED_PAULI_CHANNEL_1'})
PRODUCT_GATES = frozenset({'MPP', 'SPP', 'SPP_DAG'})
CORRELATED = frozenset({'E', 'ELSE_CORRELATED_ERROR'})
DSURFACE = 15
R_END = 5
BASIS = 'Y'
INJECT_STYLE = 'unitary'
NOT_A_PARITY = 'syntactic result-label offset, not an expected parity'
OPEN_FRAGMENT = 'open observable fragment of the E2E prefix; not a logical certificate'
CODE_ROOT = Path(__file__).parents[2]
ARTIFACT_DIR = CODE_ROOT / 'assets' / 'gen' / 'lifetime_cost' / 'ic_internal'
FINGERPRINT_FILES = (
    'cultiv/_ic_internal_packing.py', 'cultiv/_ic_internal_packing_run_test.py',
    'cultiv/_decoding/_shared_qubit_sampler.py', 'cultiv/_decoding/_lifetime_sampler.py', 'cultiv/_ic_packing.py',
    'cultiv/_construction/_integration.py', 'cultiv/_construction/_cultivation_stage.py',
    'cultiv/_construction/_injection_stage.py', 'cultiv/_construction/_escape_stage.py',
    'gen/_chunk/_noise.py', 'gen/_chunk/_chunk_compiler.py')
VOLATILE_KEYS = frozenset({'seconds', 'generated_at'})


class LayoutError(ValueError):
    """Invalid IC layout (overlapping reservations, unknown positions, duplicated ids)."""


class RecordControlledGate(ValueError):
    """The builder does not support record-controlled (feedforward) gates."""


# ── layout ────────────────────────────────────────────────────────────────

@dataclasses.dataclass(frozen=True)
class ICPlacement:
    ic_id: int
    dcolor: int
    linear: tuple[complex, complex]          # images of 1 and 1j under the linear part
    translation: complex
    paper_corner: int | None = None

    def transform(self, q: complex) -> complex:
        q = complex(q)
        return q.real * self.linear[0] + q.imag * self.linear[1] + self.translation

    def map(self, q: complex) -> complex:
        return geo.canon(self.transform(q))


def paper_placement(dcolor: int, c: int, ic_id: int | None = None) -> ICPlacement:
    return ICPlacement(ic_id=c if ic_id is None else ic_id, dcolor=dcolor,
                       linear=(geo.corner_linear(c, 1), geo.corner_linear(c, 1j)),
                       translation=geo.corner_tip(c, DSURFACE), paper_corner=c)


def escape_supported(p: ICPlacement) -> bool:
    """Escape (connected E2E) exists only from the four paper corners (exact paper transform)."""
    if p.paper_corner is None:
        return False
    ref = paper_placement(p.dcolor, p.paper_corner, p.ic_id)
    return (ref.linear, ref.translation) == (p.linear, p.translation)


def require_escape(p: ICPlacement) -> int:
    if not escape_supported(p):
        raise NotImplementedError(f'Escape from IC placement {p} is not supported (paper corners only); '
                                  f'arbitrary-position Escape does not follow by translation')
    return p.paper_corner


def ic_factory(dcolor: int):
    if dcolor == 3:
        return cultiv.make_inject_and_cultivate_chunks_d3
    if dcolor == 5:
        return cultiv.make_inject_and_cultivate_chunks_d5
    raise NotImplementedError(f'dcolor={dcolor}')


def placement_chunks(p: ICPlacement, inject_style: str = INJECT_STYLE) -> list:
    return [ch.with_transformed_coords(p.transform) for ch in ic_factory(p.dcolor)(style=inject_style)]


@functools.lru_cache(maxsize=None)
def ic_support(p: ICPlacement, inject_style: str = INJECT_STYLE) -> dict[str, Any]:
    """Support of one placed IC from its own chunks (independent of any merged circuit)."""
    declared: set[complex] = set()
    active: set[complex] = set()
    edges: set[frozenset] = set()
    rec_controlled = 0
    for ch in geo._leaves(placement_chunks(p, inject_style)):
        declared.update(geo.canon(q) for q in ch.q2i)
        s, e = geo.gate_support(ch.circuit, {i: q for q, i in ch.q2i.items()})
        active.update(s)
        edges.update(e)
        rec_controlled += sum(1 for inst in ch.circuit.flattened() if inst.name not in ANNOTATIONS
                              and any(t.is_measurement_record_target for t in inst.targets_copy()))
    rect = geo.rectangle(active)
    return {'declared': frozenset(declared), 'active': frozenset(active), 'edges': frozenset(edges),
            'reserved': rect['lattice_sites'], 'padding': rect['padding_sites'], 'bounds_uv': rect['bounds_uv'],
            'rec_controlled_gates_in_chunks': rec_controlled}


@dataclasses.dataclass(frozen=True)
class ICLayout:
    placements: tuple[ICPlacement, ...]
    master_positions: frozenset

    def __post_init__(self):
        ids = [p.ic_id for p in self.placements]
        if len(set(ids)) != len(ids):
            raise LayoutError(f'duplicated IC ids {ids}')
        if len({p.dcolor for p in self.placements}) > 1:
            raise LayoutError('mixed dcolor in one layout')
        master = {geo.canon(q) for q in self.master_positions}
        for p in self.placements:
            s = ic_support(p)
            missing = s['declared'] - master
            if missing:
                raise LayoutError(f'IC {p.ic_id}: {len(missing)} positions outside the master set')
        for a, b in itertools.combinations(self.placements, 2):
            sa, sb = ic_support(a), ic_support(b)
            if sa['reserved'] & sb['reserved'] or geo.rectangles_intersect(sa['bounds_uv'], sb['bounds_uv']):
                raise LayoutError(f'reservations of IC {a.ic_id} and IC {b.ic_id} overlap')

    def supports(self) -> dict[int, frozenset]:
        return {p.ic_id: ic_support(p)['active'] for p in self.placements}

    def padding(self) -> dict[int, frozenset]:
        return {p.ic_id: ic_support(p)['padding'] for p in self.placements}


def paper_layout(dcolor: int, master_positions: Iterable[complex]) -> ICLayout:
    return ICLayout(tuple(paper_placement(dcolor, c) for c in range(4)), frozenset(master_positions))


# ── builder (I1) ──────────────────────────────────────────────────────────

def _tag(circuit: stim.Circuit, ic_id: int) -> stim.Circuit:
    out = stim.Circuit()
    for inst in circuit.flattened():
        if inst.name == 'OBSERVABLE_INCLUDE':
            continue
        if inst.name == 'DETECTOR':
            args = list(inst.gate_args_copy())
            while len(args) < 6:
                args.append(0.0)
            args[5] = float(ic_id)
            out.append(stim.CircuitInstruction('DETECTOR', inst.targets_copy(), args))
        else:
            out.append(inst)
    return out


def compile_ic(p: ICPlacement, *, include_positions: Iterable[complex] | None, inject_style: str = INJECT_STYLE,
               basis: str = BASIS, post_compile: Callable[[stim.Circuit], stim.Circuit] | None = None) -> stim.Circuit:
    """init + chunks + end of one placed IC; detectors tagged coord[5] = ic_id, observables dropped.
    ``post_compile`` (fixtures only) alters the compiled circuit before the record-control validation."""
    from cultiv._construction._integration import flow_to_extra_coords
    chunks = placement_chunks(p, inject_style)
    compiler = gen._chunk.ChunkCompiler(flow_to_extra_coords_func=flow_to_extra_coords)
    if include_positions is not None:
        compiler.ensure_qubits_included(include_positions)
    compiler.append(chunks[0].mpp_init_chunk())
    for ch in chunks:
        compiler.append(ch)
    compiler.append(chunks[-1].mpp_end_chunk())
    circuit = compiler.finish_circuit()
    if basis == 'X':
        from cultiv._construction._injection_stage import injection_circuit_with_rewritten_injection_rotation
        circuit = injection_circuit_with_rewritten_injection_rotation(circuit, turns=1)
    elif basis != 'Y':
        raise NotImplementedError(f'basis={basis}')
    if post_compile is not None:
        circuit = post_compile(circuit)
    for inst in circuit.flattened():
        if inst.name not in ANNOTATIONS and any(t.is_measurement_record_target for t in inst.targets_copy()):
            raise RecordControlledGate(f'IC {p.ic_id}: record-controlled gate {inst}')
    return _tag(circuit, p.ic_id)


def _count_meas(inst: stim.CircuitInstruction) -> int:
    if inst.name in UNSUPPORTED_MEASUREMENTS:
        raise NotImplementedError(inst.name)
    if inst.name == 'MPP':
        ts = inst.targets_copy()
        return sum(1 for i, t in enumerate(ts) if not t.is_combiner and (i == 0 or not ts[i - 1].is_combiner))
    if inst.name in ANNOTATIONS or inst.name in NOISE_NAMES:
        return 0
    return len(inst.targets_copy()) if stim.gate_data(inst.name).produces_measurements else 0


def interleave(circuits: Sequence[stim.Circuit]) -> tuple[stim.Circuit, list[list[int]]]:
    """TICK-block interleaving with record remapping; SHIFT_COORDS once per block (circuit 0)."""
    blocks = []
    for c in circuits:
        bl, cur = [], []
        for inst in c.flattened():
            if inst.name == 'TICK':
                bl.append(cur)
                cur = []
            else:
                cur.append(inst)
        bl.append(cur)
        blocks.append(bl)
    nb = len(blocks[0])
    if any(len(b) != nb for b in blocks):
        raise ValueError(f'TICK structures differ: {[len(b) for b in blocks]}')
    seen = [0] * len(circuits)
    pos: list[list[int]] = [[] for _ in circuits]
    total = 0
    out = stim.Circuit()
    for k in range(nb):
        for i in range(len(circuits)):
            for inst in blocks[i][k]:
                m = _count_meas(inst)
                if m:
                    pos[i].extend(range(total, total + m))
                    total += m
                    seen[i] += m
                    out.append(inst)
                elif inst.name in ('DETECTOR', 'OBSERVABLE_INCLUDE'):
                    ts = []
                    for t in inst.targets_copy():
                        if t.is_measurement_record_target:
                            ts.append(stim.target_rec(-(total - pos[i][seen[i] + t.value])))
                        else:
                            ts.append(t)
                    out.append(stim.CircuitInstruction(inst.name, ts, inst.gate_args_copy()))
                elif inst.name == 'SHIFT_COORDS':
                    if i == 0:
                        out.append(inst)
                else:
                    out.append(inst)
        if k < nb - 1:
            out.append('TICK')
    return out, pos


def noise_model(p: float):
    return gen.NoiseModel.uniform_depolarizing(p)


def build_parallel_ic(layout: ICLayout, *, noise_strength: float, inject_style: str = INJECT_STYLE,
                      basis: str = BASIS, post_compile: Callable[[stim.Circuit], stim.Circuit] | None = None) -> dict[str, Any]:
    """B_read parallel circuit of a layout (master index = position order of ``gen.sorted_complex(master)``)."""
    master = list(gen.sorted_complex(set(layout.master_positions)))
    q2i = {geo.canon(q): i for i, q in enumerate(master)}
    circuits = []
    for p in layout.placements:
        c = compile_ic(p, include_positions=layout.master_positions, inject_style=inject_style, basis=basis,
                       post_compile=post_compile)
        coords = {i: geo.canon(complex(*v)) for i, v in c.get_final_qubit_coordinates().items()}
        if any(q2i.get(q) != i for i, q in coords.items()):
            raise LayoutError(f'IC {p.ic_id}: compiled index order differs from the master order')
        circuits.append(c)
    merged, meas_positions = interleave(circuits)
    noisy = noise_model(noise_strength).noisy_circuit_skipping_mpp_boundaries(merged)
    return {'circuit': noisy, 'noiseless': merged, 'meas_positions': meas_positions, 'q2i': q2i,
            'ic_ids': [p.ic_id for p in layout.placements],
            'rec_controlled_gates_in_chunks': {p.ic_id: ic_support(p, inject_style)['rec_controlled_gates_in_chunks']
                                               for p in layout.placements}}


# ── references and the independent splitter (I4) ──────────────────────────

def reference_read(p: ICPlacement, *, noise_strength: float, inject_style: str = INJECT_STYLE, basis: str = BASIS):
    """R_c^read: own positions only, noise with its own qubits as the system."""
    c = compile_ic(p, include_positions=None, inject_style=inject_style, basis=basis)
    return {'noiseless': c, 'noisy': noise_model(noise_strength).noisy_circuit_skipping_mpp_boundaries(c),
            'pos_of': {i: geo.canon(complex(*v)) for i, v in c.get_final_qubit_coordinates().items()}}


def ic_measurement_count(p: ICPlacement, inject_style: str = INJECT_STYLE) -> int:
    """Measurements before the end MPP (from the compiled reference: total minus the end-boundary count)."""
    chunks = placement_chunks(p, inject_style)
    ref = compile_ic(p, include_positions=None, inject_style=inject_style)
    return ref.num_measurements - chunks[-1].mpp_end_chunk().circuit.num_measurements


def _physical(inst) -> bool:
    return inst.name not in ANNOTATIONS and inst.name not in NOISE_NAMES


def split_prefix(insts: Sequence[stim.CircuitInstruction], n_meas: int, pos_of: dict[int, complex],
                 support: frozenset) -> tuple[int, dict[str, Any]]:
    """Independent splitter: index t of the TICK that ends the IC prefix (prefix = insts[:t + 1]) and the
    three verifications."""
    cum, k = 0, 0
    while cum < n_meas:
        cum += _count_meas(insts[k])
        k += 1
    if cum != n_meas:
        raise ValueError(f'IC measurement count {n_meas} not aligned with an instruction')
    g = k
    while g < len(insts) and not _physical(insts[g]):
        g += 1
    ticks = [i for i in range(k, g) if insts[i].name == 'TICK']
    t = ticks[-1] if ticks else None
    v = {'tick_between_last_ic_measurement_and_suffix': bool(ticks),
         'no_physical_between': t is not None and not any(_physical(i) for i in insts[k:t + 1])}
    off = []
    for inst in insts[:k]:
        if _physical(inst):
            for tg in inst.targets_copy():
                if not (tg.is_combiner or tg.is_measurement_record_target or tg.is_sweep_bit_target):
                    if pos_of[tg.qubit_value] not in support:
                        off.append(str(inst)[:60])
                        break
    v['prefix_physical_on_ic_support'] = not off
    v['off_support_examples'] = off[:3]
    first = insts[g] if g < len(insts) else None
    v['first_suffix_instruction'] = first.name if first is not None else None
    v['first_suffix_is_escape_reset'] = bool(first is not None and stim.gate_data(first.name).is_reset
                                             and not stim.gate_data(first.name).produces_measurements)
    v['ok'] = all(v[x] for x in ('tick_between_last_ic_measurement_and_suffix', 'no_physical_between',
                                 'prefix_physical_on_ic_support', 'first_suffix_is_escape_reset'))
    if t is None:
        raise ValueError('no TICK between the IC measurements and the suffix')
    return t, v


def _frame(insts, tip: complex, ic_id: int) -> list[stim.CircuitInstruction]:
    out = []
    for inst in insts:
        if inst.name == 'DETECTOR':
            a = list(inst.gate_args_copy())
            while len(a) < 2:
                a.append(0.0)
            a[0] += tip.real
            a[1] += tip.imag
            while len(a) < 6:
                a.append(0.0)
            a[5] = float(ic_id)
            out.append(stim.CircuitInstruction('DETECTOR', inst.targets_copy(), a))
        elif inst.name == 'OBSERVABLE_INCLUDE':
            if int(round(inst.gate_args_copy()[0])) != 0:
                raise ValueError(f'unexpected observable index {inst}')
            out.append(stim.CircuitInstruction('OBSERVABLE_INCLUDE', inst.targets_copy(), [ic_id]))
        else:
            out.append(inst)
    return out


def reference_open(p: ICPlacement, *, noise_strength: float, inject_style: str = INJECT_STYLE, basis: str = BASIS,
                   skip_layer_optimization: bool = True) -> dict[str, Any]:
    """R_c^open: the single-corner connected circuit (production arguments fixed) cut by ``split_prefix``."""
    c = require_escape(p)
    local = cultiv.make_end2end_cultivation_circuit(
        dcolor=p.dcolor, dsurface=DSURFACE, basis=basis, r_growing=p.dcolor, r_end=R_END, inject_style=inject_style,
        qubit_transform=lambda q: geo.corner_linear(c, q), _skip_layer_optimization=skip_layer_optimization)
    noisy = noise_model(noise_strength).noisy_circuit_skipping_mpp_boundaries(local)
    tip = complex(p.translation)
    pos_of = {i: geo.canon(complex(*v) + tip) for i, v in local.get_final_qubit_coordinates().items()}
    n_meas = ic_measurement_count(p, inject_style)
    support = ic_support(p, inject_style)['active']
    out = {'pos_of': pos_of, 'n_ic_measurements': n_meas}
    for key, circ in (('noiseless', local), ('noisy', noisy)):
        flat = list(circ.flattened())
        t, ver = split_prefix(flat, n_meas, pos_of, support)
        out[key] = _frame(flat[:t + 1], tip, p.ic_id)
        out[f'splitter_{key}'] = ver
    out['splitter_ok'] = out['splitter_noiseless']['ok'] and out['splitter_noisy']['ok']
    return out


def production_open(sampler) -> dict[str, Any]:
    return {'insts': list(sampler.e2e_ic_instructions),
            'pos_of': {i: geo.canon(q) for q, i in sampler.master_q2i.items()}}


# ── circuit transforms ────────────────────────────────────────────────────

def noiseless(insts: Iterable[stim.CircuitInstruction]) -> list[stim.CircuitInstruction]:
    """Noise channels dropped and measurement flip arguments removed."""
    return strip_stochastic(insts)


def strip_stochastic(insts: Iterable[stim.CircuitInstruction]) -> list[stim.CircuitInstruction]:
    """Drop every noise channel and every measurement-result flip argument; reject unsupported measurements.
    Bases, targets, inversion flags, combiners, record counts, TICKs and physical Pauli gates are kept."""
    out = []
    for inst in insts:
        if inst.name in UNSUPPORTED_MEASUREMENTS:
            raise NotImplementedError(f'unsupported measurement {inst.name}')
        if inst.name in NOISE_NAMES:
            continue
        if inst.name not in ANNOTATIONS and stim.gate_data(inst.name).produces_measurements and inst.gate_args_copy():
            out.append(stim.CircuitInstruction(inst.name, inst.targets_copy(), []))
        else:
            out.append(inst)
    return out


def as_circuit(insts: Iterable[stim.CircuitInstruction]) -> stim.Circuit:
    c = stim.Circuit()
    for inst in insts:
        c.append(inst)
    return c


# ── atoms and the lossless canonical form (C0) ────────────────────────────

def _groups(name: str, targets: list) -> list[list]:
    if name in PRODUCT_GATES:
        groups, cur, join = [], [], False
        for t in targets:
            if t.is_combiner:
                join = True
                continue
            if cur and not join:
                groups.append(cur)
                cur = []
            cur.append(t)
            join = False
        if cur:
            groups.append(cur)
        return groups
    if name in CORRELATED:
        return [targets]
    if stim.gate_data(name).is_two_qubit_gate:
        return [targets[i:i + 2] for i in range(0, len(targets), 2)]
    return [[t] for t in targets]


def _desc(t, pos_of, meas_count) -> tuple:
    if t.is_measurement_record_target:
        return ('rec', meas_count + t.value)
    if t.is_sweep_bit_target:
        return ('sweep', t.value)
    p = pos_of[t.qubit_value]
    kind = 'X' if t.is_x_target else 'Y' if t.is_y_target else 'Z' if t.is_z_target else 'q'
    return (kind, p.real, p.imag, bool(t.is_inverted_result_target))


def atomize(insts: Iterable[stim.CircuitInstruction], pos_of: dict[int, complex]) -> dict[str, Any]:
    """Blocks of atoms (TICK structure kept), measurement atoms numbered globally, detectors numbered."""
    blocks: list[list[dict]] = [[]]
    meas = 0
    det = 0
    shift: list[float] = []
    meas_atoms: list[dict] = []
    for inst in insts:
        name = inst.name
        if name == 'TICK':
            blocks.append([])
            continue
        if name == 'QUBIT_COORDS':
            continue
        if name == 'SHIFT_COORDS':
            a = inst.gate_args_copy()
            shift = [(shift[i] if i < len(shift) else 0.0) + (a[i] if i < len(a) else 0.0) for i in range(max(len(a), len(shift)))]
            continue
        if name in ('DETECTOR', 'OBSERVABLE_INCLUDE'):
            recs = tuple(meas + t.value for t in inst.targets_copy() if t.is_measurement_record_target)
            a = list(inst.gate_args_copy())
            if name == 'DETECTOR':
                a = [round(x + (shift[i] if i < len(shift) else 0.0), 9) for i, x in enumerate(a)]
                blocks[-1].append({'k': 'det', 'name': name, 'args': tuple(a), 'recs': recs, 'det': det})
                det += 1
            else:
                blocks[-1].append({'k': 'obs', 'name': name, 'args': tuple(a), 'recs': recs})
            continue
        if name in UNSUPPORTED_MEASUREMENTS:
            raise NotImplementedError(name)
        gd = stim.gate_data(name)
        args = tuple(inst.gate_args_copy())
        for g in _groups(name, inst.targets_copy()):
            t = tuple(_desc(x, pos_of, meas) for x in g)
            atom = {'k': 'noise' if name in NOISE_NAMES else 'gate', 'name': name, 'args': args, 't': t,
                    'pos': tuple(complex(d[1], d[2]) for d in t if d[0] in ('q', 'X', 'Y', 'Z')),
                    'recs': tuple(d[1] for d in t if d[0] == 'rec'), 'meas': None}
            if gd.produces_measurements:
                atom['meas'] = meas
                atom['inv'] = int(sum(d[3] for d in t if d[0] in ('q', 'X', 'Y', 'Z')) % 2)
                meas += 1
                meas_atoms.append(atom)
            blocks[-1].append(atom)
    return {'blocks': blocks, 'n_meas': meas, 'n_det': det, 'meas_atoms': meas_atoms, 'n_ticks': len(blocks) - 1}


def _serial(atom: dict, local: dict[int, int]) -> list:
    if atom['k'] in ('det', 'obs'):
        return [atom['name'], list(atom['args']), [local[r] for r in atom['recs']]]
    t = [['rec', local[d[1]]] if d[0] == 'rec' else list(d) for d in atom['t']]
    return [atom['name'], list(atom['args']), t]


def restrict(at: dict[str, Any], support: frozenset, ic: int, supports: dict[int, frozenset]) -> dict[str, Any]:
    """Lossless restriction of an atomized circuit to IC ``ic`` (records renumbered locally) with the
    spectator ledger and every partially overlapping atom recorded as a failure."""
    pos_owner = {q: i for i, s in supports.items() for q in s}
    meas_owner: dict[int, int | None] = {}
    for a in at['meas_atoms']:
        owners = {pos_owner.get(q) for q in a['pos']}
        meas_owner[a['meas']] = owners.pop() if len(owners) == 1 else None
    local: dict[int, int] = {}
    inv: dict[int, int] = {}
    canon: list[list] = []
    fails: list[str] = []
    spect = collections.Counter()
    spect_examples: list[str] = []
    dets: list[int] = []
    obs: list[list] = []
    executed: set = set()
    for b, block in enumerate(at['blocks']):
        out = []
        for a in block:
            if a['k'] in ('det', 'obs'):
                mine = [r in local for r in a['recs']]
                if a['recs'] and all(mine):
                    keep = True
                elif a['recs'] and any(mine):
                    fails.append(f'block {b}: {a["name"]} references records of IC {ic} and other records')
                    continue
                elif not a['recs']:
                    keep = a['k'] == 'det' and len(a['args']) >= 6 and int(a['args'][5]) == ic
                else:
                    keep = False
                if keep:
                    out.append(_serial(a, local))
                    if a['k'] == 'det':
                        dets.append(a['det'])
                    else:
                        obs.append([local[r] for r in a['recs']])
                else:
                    owners = {meas_owner.get(r) for r in a['recs']}
                    if len(owners) == 1 and None not in owners:
                        spect['other_ic_annotation'] += 1
                    else:
                        spect['disallowed'] += 1
                        spect_examples.append(f'block {b}: {a["name"]} {a["recs"][:4]}')
                continue
            inside = [q in support for q in a['pos']]
            if a['pos'] and all(inside):
                if any(r not in local for r in a['recs']):
                    fails.append(f'block {b}: {a["name"]} controlled by a record outside IC {ic}')
                    continue
                if a['meas'] is not None:
                    local[a['meas']] = len(local)
                    inv[local[a['meas']]] = a['inv']
                if a['k'] == 'gate':
                    executed.update(a['pos'])
                out.append(_serial(a, local))
            elif any(inside):
                fails.append(f'block {b}: {a["name"]} {[list(d) for d in a["t"]][:4]} partially on IC {ic}')
            else:
                others = {i for i, s in supports.items() if i != ic and a['pos'] and all(q in s for q in a['pos'])}
                if others:
                    spect['other_ic_op'] += 1
                elif a['k'] == 'noise' and a['name'] == 'DEPOLARIZE1' and not any(q in pos_owner for q in a['pos']):
                    spect['non_ic_idle_noise'] += 1
                else:
                    spect['disallowed'] += 1
                    spect_examples.append(f'block {b}: {a["name"]} {[list(d) for d in a["t"]][:3]}')
        canon.append(out)
    return {'canon': canon, 'fails': fails, 'spectators': dict(spect), 'spectator_examples': spect_examples[:5],
            'dets': dets, 'obs': obs, 'n_meas': len(local), 'inv': inv, 'executed': frozenset(executed),
            'meas_global': [g for g, _ in sorted(local.items(), key=lambda x: x[1])]}


def canon_hash(canon: list) -> str:
    return hashlib.sha256(json.dumps(canon, separators=(',', ':')).encode()).hexdigest()


def first_canon_diff(a: list, b: list) -> str | None:
    if len(a) != len(b):
        return f'TICK blocks {len(a)} != {len(b)}'
    for k, (x, y) in enumerate(zip(a, b)):
        if x != y:
            for j in range(max(len(x), len(y))):
                ax = x[j] if j < len(x) else None
                by = y[j] if j < len(y) else None
                if ax != by:
                    return f'block {k} atom {j}: {str(ax)[:120]} != {str(by)[:120]}'
    return None


def syntactic_relations(r: dict[str, Any]) -> dict[str, Any]:
    """(a, b) per detector / observable fragment: a = GF(2) local record coefficients, b = result-label
    inversion offset.  Not an expected parity."""
    rows = []
    n_det = n_obs = 0
    for k, blk in enumerate(r['canon']):
        for s in blk:
            if s[0] in ('DETECTOR', 'OBSERVABLE_INCLUDE'):
                cnt = collections.Counter(s[2])
                a = sorted(x for x, n in cnt.items() if n % 2)
                if s[0] == 'DETECTOR':
                    ident = f'D{n_det}'
                    n_det += 1
                else:
                    ident = f'L{int(round(s[1][0]))}#{n_obs}'
                    n_obs += 1
                rows.append({'id': ident, 'block': k, 'a': a, 'b': int(sum(r['inv'][x] for x in a) % 2)})
    return {'label': NOT_A_PARITY, 'n': len(rows), 'b_ones': sum(x['b'] for x in rows), 'rows': rows,
            'sha256': hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()}


def spectators_allowed(r: dict[str, Any], *, reference: bool) -> bool:
    allowed = {'non_ic_idle_noise'} if reference else {'other_ic_op', 'other_ic_annotation', 'non_ic_idle_noise'}
    return all(k in allowed for k, v in r['spectators'].items() if v)


def projection_row(S_at, R_at, ic: int, supports: dict[int, frozenset]) -> dict[str, Any]:
    pS = restrict(S_at, supports[ic], ic, supports)
    pR = restrict(R_at, supports[ic], ic, {ic: supports[ic]})
    diff = first_canon_diff(pS['canon'], pR['canon'])
    row = {'equal': diff is None, 'first_difference': diff, 'hash_S': canon_hash(pS['canon']), 'hash_R': canon_hash(pR['canon']),
           'fails_S': pS['fails'][:5], 'fails_R': pR['fails'][:5], 'n_fails': len(pS['fails']) + len(pR['fails']),
           'spectators_S': pS['spectators'], 'spectators_R': pR['spectators'],
           'spectator_examples': pS['spectator_examples'] + pR['spectator_examples'],
           'spectators_ok': spectators_allowed(pS, reference=False) and spectators_allowed(pR, reference=True),
           'ticks': [len(pS['canon']) - 1, len(pR['canon']) - 1], 'measurements': [pS['n_meas'], pR['n_meas']],
           'detectors': [len(pS['dets']), len(pR['dets'])], 'relations_S': syntactic_relations(pS)}
    rel_R = syntactic_relations(pR)
    row['relations_R_sha256'] = rel_R['sha256']
    row['relations_equal'] = rel_R['rows'] == row['relations_S']['rows']
    row['ok'] = row['equal'] and row['n_fails'] == 0 and row['spectators_ok']
    return row, pS, pR


# ── C1 structure ──────────────────────────────────────────────────────────

def mpp_boundary_blocks(at: dict[str, Any]) -> frozenset[int]:
    """Blocks of the noiseless MPP init / end test boundary: the maximal leading and trailing runs of blocks whose
    operations are MPP products only (no other gate, no noise channel)."""
    def pure(block):
        return all(a['k'] in ('det', 'obs') or (a['k'] == 'gate' and a['name'] == 'MPP') for a in block)
    n = len(at['blocks'])
    out = set()
    k = 0
    while k < n and pure(at['blocks'][k]):
        out.add(k)
        k += 1
    k = n - 1
    while k >= 0 and pure(at['blocks'][k]):
        out.add(k)
        k -= 1
    return frozenset(out)


def structural_certificate(at: dict[str, Any], supports: dict[int, frozenset], padding: Iterable[complex], *,
                           boundary_mpp_exception: bool = False) -> dict[str, Any]:
    """``boundary_mpp_exception`` (B_read only): products of one IC inside the MPP init / end test boundary blocks
    may share qubits (reported separately); everywhere else every overlap is a violation."""
    pad = frozenset(padding)
    boundary = mpp_boundary_blocks(at) if boundary_mpp_exception else frozenset()
    pos_owner = {q: i for i, s in supports.items() for q in s}
    v = collections.Counter()
    ex: list[str] = []
    for a, b in itertools.combinations(sorted(supports), 2):
        n = len(supports[a] & supports[b])
        if n:
            v['support_overlap'] += n
    meas_owner = {}
    padding_activation = 0
    mpp_overlaps = 0
    for k, block in enumerate(at['blocks']):
        used = collections.Counter()
        mpp_used = collections.Counter()
        for a in block:
            if a['k'] in ('gate', 'noise'):
                owners = {pos_owner.get(q) for q in a['pos']}
                ics = owners - {None}
                if len(ics) > 1 or (ics and None in owners):
                    v[f'cross_ic_{a["k"]}'] += 1
                    ex.append(f'block {k}: cross-IC {a["name"]}')
                if a['k'] == 'gate':
                    if None in owners:
                        v['non_ic_activation'] += 1
                        if any(q in pad for q in a['pos']):
                            padding_activation += 1
                    # products of the noiseless MPP init / end test boundary of one IC may share qubits; they are
                    # counted separately (cross-IC products and any overlap with another operation stay violations)
                    for q in a['pos']:
                        (mpp_used if a['name'] == 'MPP' and k in boundary else used)[q] += 1
                    if a['recs']:
                        v['record_controlled_gate'] += 1
                if a['meas'] is not None:
                    meas_owner[a['meas']] = ics.pop() if len(ics) == 1 and None not in owners else None
                    if meas_owner[a['meas']] is None:
                        v['unowned_measurement'] += 1
            else:
                owners = {meas_owner.get(r) for r in a['recs']}
                if len(owners) > 1 or None in owners:
                    v['annotation_references_foreign_records'] += 1
                    ex.append(f'block {k}: {a["name"]} owners {sorted(map(str, owners))}')
                elif a['k'] == 'det' and owners and (len(a['args']) < 6 or int(a['args'][5]) != next(iter(owners))):
                    v['detector_tag_mismatch'] += 1
                elif a['k'] == 'obs' and owners and int(round(a['args'][0])) != next(iter(owners)):
                    v['observable_index_mismatch'] += 1
        dup = sum(1 for q, n in used.items() if n > 1) + sum(1 for q in mpp_used if used[q])
        if dup:
            v['duplicate_use_in_tick'] += dup
            ex.append(f'block {k}: {dup} qubits used twice')
        mpp_overlaps += sum(1 for q, n in mpp_used.items() if n > 1)
    return {'violations': dict(v), 'n_violations': sum(v.values()), 'padding_activation': padding_activation,
            'examples': ex[:6], 'meas_owner': meas_owner,
            'boundary_mpp_overlaps_within_one_ic': mpp_overlaps, 'mpp_boundary_blocks': sorted(boundary)}


def detector_owners(at: dict[str, Any], meas_owner: dict[int, int | None]) -> list[int | None]:
    out = []
    for block in at['blocks']:
        for a in block:
            if a['k'] == 'det':
                owners = {meas_owner.get(r) for r in a['recs']}
                out.append(owners.pop() if len(owners) == 1 else (int(a['args'][5]) if not a['recs'] else None))
    return out


def masks(at: dict[str, Any], det_owner: list, ics: Sequence[int], *, selection: str) -> dict[str, Any]:
    """Per-IC selection masks: 'minus9' (coord[4] == -9) or 'all' (every detector of the IC)."""
    coords = [a['args'] for block in at['blocks'] for a in block if a['k'] == 'det']
    out = {}
    for ic in ics:
        out[ic] = [i for i, o in enumerate(det_owner) if o == ic
                   and (selection == 'all' or (len(coords[i]) >= 5 and coords[i][4] == -9))]
    sel = [i for i in range(len(det_owner)) if selection == 'all' or (len(coords[i]) >= 5 and coords[i][4] == -9)]
    union = sorted(itertools.chain.from_iterable(out.values()))
    return {'per_ic': out, 'disjoint': len(union) == len(set(union)), 'covers_all': union == sorted(sel)}


# ── C2 DEM cross-check ────────────────────────────────────────────────────

def _dem_terms(circuit: stim.Circuit) -> list[tuple[float, tuple[int, ...]]]:
    dem = circuit.detector_error_model(decompose_errors=False, allow_gauge_detectors=False)
    out = []
    for inst in dem.flattened():
        if inst.type == 'error':
            ds = tuple(sorted(t.val for t in inst.targets_copy() if t.is_relative_detector_id()))
            if ds:
                out.append((inst.args_copy()[0], ds))
    return out


def _without_observables(insts) -> stim.Circuit:
    return as_circuit(i for i in insts if i.name != 'OBSERVABLE_INCLUDE')


def dem_crosscheck(S_insts, S_dets_by_ic: dict[int, list[int]], refs: dict[int, Sequence]) -> dict[str, Any]:
    owner = {d: ic for ic, ds in S_dets_by_ic.items() for d in ds}
    terms = _dem_terms(_without_observables(S_insts))
    cross = 0
    per_ic: dict[int, collections.Counter] = {ic: collections.Counter() for ic in S_dets_by_ic}
    local = {ic: {d: j for j, d in enumerate(ds)} for ic, ds in S_dets_by_ic.items()}
    for p, ds in terms:
        owners = {owner.get(d) for d in ds}
        if len(owners) != 1 or None in owners:
            cross += 1
            continue
        ic = owners.pop()
        per_ic[ic][(round(p, 9), tuple(sorted(local[ic][d] for d in ds)))] += 1
    rows = {}
    mismatch = 0
    for ic, R_insts in refs.items():
        ref = collections.Counter((round(p, 9), ds) for p, ds in _dem_terms(_without_observables(R_insts)))
        diff = sum(((per_ic[ic] - ref) + (ref - per_ic[ic])).values())
        mismatch += diff
        rows[ic] = {'S_terms': sum(per_ic[ic].values()), 'R_terms': sum(ref.values()), 'mismatch_terms': diff}
    try:
        noiseless_ok = bool(_without_observables(strip_stochastic(S_insts)).detector_error_model(allow_gauge_detectors=False) is not None)
    except ValueError:
        noiseless_ok = False
    sample = stim.Circuit(str(_without_observables(strip_stochastic(S_insts)))).compile_detector_sampler(seed=0).sample(4)
    return {'cross_ic_mechanisms': cross, 'mismatch_terms': mismatch, 'rows': rows, 'n_terms': len(terms),
            'noiseless_deterministic': noiseless_ok, 'noiseless_detectors_fired': int(sample.sum()),
            'role': 'diagnostic cross-check; not the state-preservation argument'}


# ── C3 deterministic cross-injection ──────────────────────────────────────

PAULIS = ('X', 'Y', 'Z')


def run_injections(insts: Sequence[stim.CircuitInstruction], num_qubits: int, plan: Sequence[tuple[int, int, str]],
                   n_zero: int = 2) -> dict[str, Any]:
    """Frame simulation (stabiliser randomisation off) of a stripped circuit; shot j < len(plan) gets the Pauli
    plan[j] = (tick k, qubit, P) right after the k-th TICK; the last n_zero shots are uninjected."""
    batch = len(plan) + n_zero
    by_k: dict[int, list] = collections.defaultdict(list)
    for s, (k, q, P) in enumerate(plan):
        by_k[k].append((s, q, P))
    sim = stim.FlipSimulator(batch_size=batch, num_qubits=num_qubits, disable_stabilizer_randomization=True, seed=0)
    tick = 0
    unapplied = 0
    for inst in insts:
        sim.do(inst)
        if inst.name == 'TICK':
            tick += 1
            if tick in by_k:
                for P in PAULIS:
                    mask = np.zeros((num_qubits, batch), dtype=np.bool_)
                    for s, q, PP in by_k[tick]:
                        if PP == P:
                            mask[q, s] = True
                    if mask.any():
                        sim.broadcast_pauli_errors(pauli=P, mask=mask)
                for s, q, P in by_k[tick]:
                    ps = sim.peek_pauli_flips(instance_index=s)
                    if ps[q] != 'IXYZ'.index(P) or ps.weight != 1:
                        unapplied += 1
    frames = sim.peek_pauli_flips()
    xs = np.zeros((batch, num_qubits), dtype=np.bool_)
    zs = np.zeros((batch, num_qubits), dtype=np.bool_)
    for s, f in enumerate(frames):
        x, z = f.to_numpy()
        xs[s, :len(x)] = x
        zs[s, :len(z)] = z
    return {'dets': sim.get_detector_flips(bit_packed=False), 'obs': sim.get_observable_flips(bit_packed=False),
            'xs': xs, 'zs': zs, 'unapplied': unapplied, 'ticks': tick, 'batch': batch}


def injection_row(S_insts, S_q2i: dict[complex, int], S_dets: dict[int, list[int]], R_insts, R_q2i: dict[complex, int],
                  ic: int, support: frozenset, *, ticks: Iterable[int] | None = None, n_zero: int = 2) -> dict[str, Any]:
    """Compare IC ``ic``'s injected responses in S with the reference; every other IC silent."""
    S_s = strip_stochastic(S_insts)
    R_s = strip_stochastic(R_insts)
    n_ticks = sum(1 for i in S_s if i.name == 'TICK')
    ks = list(range(1, n_ticks + 1)) if ticks is None else list(ticks)
    sup = sorted(support, key=lambda q: (q.real, q.imag))
    plan_S = [(k, S_q2i[q], P) for k in ks for q in sup for P in PAULIS]
    plan_R = [(k, R_q2i[q], P) for k in ks for q in sup for P in PAULIS]
    rs = run_injections(S_s, max(S_q2i.values()) + 1, plan_S, n_zero)
    rr = run_injections(R_s, max(R_q2i.values()) + 1, plan_R, n_zero)
    own = S_dets[ic]
    others = [d for i, ds in S_dets.items() if i != ic for d in ds]
    bad = np.zeros(rs['batch'], dtype=np.bool_)
    if rs['dets'][own].shape != rr['dets'].shape:
        return {'ok': False, 'reason': f'detector shapes {rs["dets"][own].shape} vs {rr["dets"].shape}', 'mismatched_shots': rs['batch'],
                'unapplied': rs['unapplied'] + rr['unapplied'], 'zero_columns_silent': False, 'cases': len(plan_S)}
    bad |= np.any(rs['dets'][own] != rr['dets'], axis=0)
    if others:
        bad |= np.any(rs['dets'][others], axis=0)
    n_obs_S = rs['obs'].shape[0]
    n_obs_R = rr['obs'].shape[0]
    if ic < n_obs_R:
        own_S = rs['obs'][ic] if ic < n_obs_S else np.zeros(rs['batch'], dtype=np.bool_)
        bad |= own_S != rr['obs'][ic]
    for i in range(n_obs_S):
        if i != ic:
            bad |= rs['obs'][i]
    s_idx = [S_q2i[q] for q in sup]
    r_idx = [R_q2i[q] for q in sup]
    bad |= np.any(rs['xs'][:, s_idx] != rr['xs'][:, r_idx], axis=1) | np.any(rs['zs'][:, s_idx] != rr['zs'][:, r_idx], axis=1)
    rest = np.ones(rs['xs'].shape[1], dtype=np.bool_)
    rest[s_idx] = False
    bad |= np.any(rs['xs'][:, rest], axis=1) | np.any(rs['zs'][:, rest], axis=1)
    zero_cols = slice(rs['batch'] - n_zero, rs['batch'])
    zero_ok = not (rs['dets'][:, zero_cols].any() or rs['obs'][:, zero_cols].any())
    responsive = int(np.any(rr['dets'], axis=0).sum())
    return {'ok': not bad.any() and rs['unapplied'] == 0 and rr['unapplied'] == 0 and zero_ok,
            'mismatched_shots': int(bad.sum()), 'unapplied': rs['unapplied'] + rr['unapplied'], 'zero_columns_silent': zero_ok,
            'cases': len(plan_S), 'ticks': len(ks), 'positions': len(sup), 'reference_responsive_cases': responsive}


# ── fixtures: strip and checker roles ─────────────────────────────────────

STRIP_FIXTURE = """R 0
RX 1
TICK
X 0
DEPOLARIZE1(0.01) 0 1
TICK
M(0.01) 0
MX(0.01) !1
TICK
MR(0.01) 0
TICK
MPP(0.01) X1*!Z0
DETECTOR rec[-4]
DETECTOR rec[-3]
DETECTOR rec[-2]
DETECTOR rec[-1]
"""
STRIP_EXPECTED = """R 0
RX 1
TICK
X 0
TICK
M 0
MX !1
TICK
MR 0
TICK
MPP X1*!Z0
DETECTOR rec[-4]
DETECTOR rec[-3]
DETECTOR rec[-2]
DETECTOR rec[-1]
"""


def strip_fixture() -> dict[str, Any]:
    c = stim.Circuit(STRIP_FIXTURE)
    s = as_circuit(strip_stochastic(c.flattened()))
    n_noise = sum(1 for i in s.flattened() if i.name in NOISE_NAMES)
    n_args = sum(1 for i in s.flattened() if i.name not in ANNOTATIONS and stim.gate_data(i.name).produces_measurements
                 and i.gate_args_copy())
    run = run_injections(list(s.flattened()), 2, [], n_zero=4)
    sampled = s.compile_detector_sampler(seed=0).sample(4)
    try:
        strip_stochastic(stim.Circuit('MXX 0 1').flattened())
        unsupported_rejected = False
    except NotImplementedError:
        unsupported_rejected = True
    out = {'noise_channels': n_noise, 'measurement_args': n_args, 'equals_expected': str(s).strip() == STRIP_EXPECTED.strip(),
           'records': [c.num_measurements, s.num_measurements], 'ticks': [c.num_ticks, s.num_ticks],
           'uninjected_detectors_fired': int(run['dets'].sum()) + int(sampled.sum()), 'unsupported_rejected': unsupported_rejected}
    out['ok'] = (n_noise == 0 and n_args == 0 and out['equals_expected'] and out['records'][0] == out['records'][1]
                 and out['ticks'][0] == out['ticks'][1] and out['uninjected_detectors_fired'] == 0 and unsupported_rejected)
    return out


def role_fixture() -> dict[str, Any]:
    """``R 0; M 0`` vs ``R 0; X 0; M 0``: C0 rejects (physical X), C3 frame responses are identical."""
    a = list(stim.Circuit('R 0\nTICK\nM 0\nDETECTOR rec[-1]').flattened())
    b = list(stim.Circuit('R 0\nTICK\nX 0\nM 0\nDETECTOR rec[-1]').flattened())
    pos = {0: 0j}
    sup = frozenset({0j})
    ra = restrict(atomize(a, pos), sup, 0, {0: sup})
    rb = restrict(atomize(b, pos), sup, 0, {0: sup})
    plan = [(1, 0, P) for P in PAULIS]
    ia, ib = run_injections(a, 1, plan), run_injections(b, 1, plan)
    same = bool(np.array_equal(ia['dets'], ib['dets']) and np.array_equal(ia['xs'], ib['xs']) and np.array_equal(ia['zs'], ib['zs']))
    out = {'C0_rejects': ra['canon'] != rb['canon'], 'C3_identical_response': same,
           'C3_responses': ia['dets'].astype(int).tolist()}
    out['ok'] = out['C0_rejects'] and same
    return out


# ── audit (I2), guard and minimality (I9) ─────────────────────────────────

MEASURE_ONLY = frozenset({'M', 'MX', 'MY', 'MZ', 'MR', 'MRX', 'MRY', 'MRZ'})


def roles(pS: dict[str, Any]) -> dict[str, Any]:
    """output_data: positions of the final MPP boundary; transient: positions measured by a single-qubit
    measurement; role_changing: positions measured and afterwards reset / reused (overlaps allowed)."""
    timeline: dict[tuple, list] = collections.defaultdict(list)
    blocks = pS['canon']
    last_non_mpp = max((k for k, blk in enumerate(blocks) for s in blk if s[0] not in ('MPP', 'DETECTOR', 'OBSERVABLE_INCLUDE')
                        and s[0] not in NOISE_NAMES), default=-1)
    output = set()
    for k, blk in enumerate(blocks):
        for s in blk:
            if s[0] in ('DETECTOR', 'OBSERVABLE_INCLUDE') or s[0] in NOISE_NAMES:
                continue
            ps = [(t[1], t[2]) for t in s[2] if t[0] in ('q', 'X', 'Y', 'Z')]
            for p in ps:
                timeline[p].append((k, s[0]))
            if s[0] == 'MPP' and k > last_non_mpp:
                output.update(ps)
    transient = {p for p, ev in timeline.items() if any(n in MEASURE_ONLY for _, n in ev)}
    changing = set()
    for p, ev in timeline.items():
        seen = False
        for _, n in ev:
            if seen and n not in MEASURE_ONLY:
                changing.add(p)
                break
            if n in MEASURE_ONLY:
                seen = True
    return {'output_data': output, 'transient': transient - output, 'role_changing': changing, 'all': set(timeline)}


def execution_audit(pS: dict[str, Any]) -> dict[str, Any]:
    """Per-tick and per-qubit execution of one restricted IC circuit (annotations and noise channels excluded):
    ``operations_per_tick`` (atoms), ``qubits_used_per_tick`` (distinct qubits touched),
    ``activated_qubits_per_tick`` (active occupancy with the existing R / RX ledger rule: a qubit is active from
    its first R / RX on and is never released inside the boundary -- an open output keeps its state until the
    hand-off), ``operation_span_qubits_per_tick`` (DIAGNOSTIC only: qubits between their first and last
    operation; not an occupancy), the operation / basis sequence of every qubit (``name`` or ``MPP:<pauli>``),
    two-qubit gate edges, reset / measurement basis counts and the local -> merged record map."""
    ops, used_sets = [], []
    activated: set = set()
    activated_series: list[int] = []
    early_use = 0
    qubit_ops: dict[tuple, list] = collections.defaultdict(list)
    edges: set = set()
    resets, meas = collections.Counter(), collections.Counter()
    for k, blk in enumerate(pS['canon']):
        n, used = 0, set()
        for s in blk:
            name = s[0]
            if name in ('DETECTOR', 'OBSERVABLE_INCLUDE') or name in NOISE_NAMES:
                continue
            n += 1
            qs = [((t[1], t[2]), t[0]) for t in s[2] if t[0] in ('q', 'X', 'Y', 'Z')]
            for p, kind in qs:
                used.add(p)
                qubit_ops[p].append([k, name if kind == 'q' else f'{name}:{kind}'])
            gd = stim.gate_data(name)
            if gd.is_two_qubit_gate and len(qs) == 2:
                edges.add(tuple(sorted((qs[0][0], qs[1][0]))))
            if gd.produces_measurements:
                meas[name if name != 'MPP' else 'MPP:' + ''.join(kind for _, kind in qs)] += 1
            elif gd.is_reset:
                resets[name] += 1
            if name in ('R', 'RX'):
                activated.update(p for p, _ in qs)
            elif name != 'MPP':
                early_use += sum(1 for p, _ in qs if p not in activated)
        ops.append(n)
        used_sets.append(used)
        activated_series.append(len(activated))
    life = {p: (min(k for k, _ in ev), max(k for k, _ in ev)) for p, ev in qubit_ops.items()}
    span = [sum(1 for lo, hi in life.values() if lo <= k <= hi) for k in range(len(ops))]
    key = lambda p: f'{p[0]},{p[1]}'
    return {'operations_per_tick': ops, 'qubits_used_per_tick': [len(u) for u in used_sets],
            'activated_qubits_per_tick': activated_series, 'operation_span_qubits_per_tick': span,
            'non_mpp_use_before_activation': early_use,
            'qubits_used_sets_per_tick': [[list(p) for p in sorted(u)] for u in used_sets],
            'qubit_ops': {key(p): ev for p, ev in sorted(qubit_ops.items())},
            'gate_edges': [[list(a), list(b)] for a, b in sorted(edges)],
            'reset_bases': dict(sorted(resets.items())), 'measurement_bases': dict(sorted(meas.items())),
            'record_map_local_to_merged': list(pS['meas_global'])}


EXEC_AUDIT_FIXTURE = 'R 0 1 2\nTICK\nCX 0 1\nTICK\nM 0 2\nMX 1\nDETECTOR rec[-3]'
OPEN_OUTPUT_FIXTURE = 'R 0 1\nTICK\nCX 0 1\nTICK\nM 1\nTICK\nTICK'
EARLY_USE_FIXTURE = 'H 0\nTICK\nR 0'


def execution_audit_fixture() -> dict[str, Any]:
    """Hand values.  (1) ops [3, 1, 3], qubits used [3, 2, 3] (CX: two qubits, one operation), activated
    [3, 3, 3] (qubit 2 idles in tick 1 and stays active), per-qubit sequences, one edge, record map [0, 1, 2].
    (2) open output: qubit 0 keeps its state after its last operation (tick 1) through two idle TICKs:
    activated [2, 2, 2, 2, 2], whereas the operation-span diagnostic falls to [2, 2, 1, 0, 0].  (3) a gate
    before the first R / RX is counted as a use before activation."""
    def run(text, pos):
        sup = frozenset(pos.values())
        return execution_audit(restrict(atomize(stim.Circuit(text).flattened(), pos), sup, 0, {0: sup}))
    a = run(EXEC_AUDIT_FIXTURE, {0: 0j, 1: 1j, 2: 2j})
    want = {'operations_per_tick': [3, 1, 3], 'qubits_used_per_tick': [3, 2, 3], 'activated_qubits_per_tick': [3, 3, 3],
            'operation_span_qubits_per_tick': [3, 3, 3], 'non_mpp_use_before_activation': 0,
            'qubit_ops': {'0.0,0.0': [[0, 'R'], [1, 'CX'], [2, 'M']], '0.0,1.0': [[0, 'R'], [1, 'CX'], [2, 'MX']],
                          '0.0,2.0': [[0, 'R'], [2, 'M']]},
            'gate_edges': [[[0.0, 0.0], [0.0, 1.0]]], 'reset_bases': {'R': 3}, 'measurement_bases': {'M': 2, 'MX': 1},
            'record_map_local_to_merged': [0, 1, 2]}
    bad = [k for k, v in want.items() if a[k] != v]
    o = run(OPEN_OUTPUT_FIXTURE, {0: 0j, 1: 1j})
    want_o = {'qubits_used_per_tick': [2, 2, 1, 0, 0], 'activated_qubits_per_tick': [2, 2, 2, 2, 2],
              'operation_span_qubits_per_tick': [2, 2, 1, 0, 0]}
    bad += [f'open_output.{k}' for k, v in want_o.items() if o[k] != v]
    e = run(EARLY_USE_FIXTURE, {0: 0j})
    if e['non_mpp_use_before_activation'] != 1 or e['activated_qubits_per_tick'] != [0, 1]:
        bad.append('early_use')
    return {'got': {k: a[k] for k in want}, 'open_output': {k: o[k] for k in want_o},
            'early_use': {k: e[k] for k in ('non_mpp_use_before_activation', 'activated_qubits_per_tick')},
            'mismatched_fields': bad, 'ok': not bad}


def ledger_tick_correspondence(insts: Sequence[stim.CircuitInstruction], pos_of: dict[int, complex],
                               supports: dict[int, frozenset], ledger_sets: Sequence[frozenset] | None = None) -> dict[str, Any]:
    """The existing lifetime R / RX ledger (``_lifetime_cost.activated_sets``) applied to the TICK blocks of the
    actual stream: per-IC activated counts per tick; and, when the ledger's own layer sets are given, the tick at
    which each layer set is reached (``A_tick[t-1] <= A_layer <= A_tick[t]``, monotone in t)."""
    from cultiv._lifetime_cost import activated_sets
    blocks, cur = [], []
    for inst in insts:
        if inst.name == 'QUBIT_COORDS':
            continue
        if inst.name == 'TICK':
            blocks.append(cur)
            cur = []
        else:
            cur.append(inst)
    blocks.append(cur)
    tick_sets, _ = activated_sets(blocks)
    per_ic = {ic: [len({pos_of[i] for i in s} & sup) for s in tick_sets] for ic, sup in supports.items()}
    out: dict[str, Any] = {'per_ic_activated_per_tick': per_ic, 'n_ticks': len(tick_sets) - 1}
    if ledger_sets is not None:
        t, layer_to_tick, bad = 0, [], 0
        for A in ledger_sets:
            while t < len(tick_sets) and not set(A) <= tick_sets[t]:
                t += 1
            ok = t < len(tick_sets) and (t == 0 or tick_sets[t - 1] <= set(A))
            layer_to_tick.append(t if ok else None)
            bad += not ok
        out.update(layer_to_tick=layer_to_tick, unmatched_layers=bad, n_layers=len(ledger_sets),
                   final_equal=bool(ledger_sets) and set(ledger_sets[-1]) == tick_sets[-1])
    return out


def padding_status(checks: dict[str, bool]) -> dict[str, Any]:
    """``not_needed`` iff C0, C1, C3 hold and no padding activation; otherwise ``unresolved`` with the causes.
    ``needed`` is never produced in this milestone."""
    causes = [k for k in ('C0', 'C1', 'C3', 'padding_inactive') if not checks.get(k)]
    return {'additional_guard_for_fixed_paper_layout_in_declared_model': 'not_needed' if not causes else 'unresolved',
            'causes': causes, 'scope': 'fixed paper layout, declared uniform depolarising model; no hardware crosstalk claim'}


def minimality(p: ICPlacement) -> dict[str, Any]:
    s = ic_support(p)
    return {'F_support': {'reserved': len(s['active']), 'padding': 0,
                          'domain': 'reservations that contain the fixed active support; minimum = the support itself'},
            'F_rect': {'reserved': len(s['reserved']), 'padding': len(s['padding']), 'bounds_uv': list(s['bounds_uv']),
                       'domain': 'axis-aligned (u, v) lattice rectangles containing the fixed support; the enclosing rectangle is the unique minimum'},
            'operational_note': 'with C0 / C1 / C3 holding, no padding site is activated; the padding is reservation only'}


def _xy(q) -> list[float]:
    return [round(float(q.real), 6), round(float(q.imag), 6)]


def _sorted_pos(ps) -> list[list[float]]:
    return [_xy(q) for q in sorted(ps, key=lambda q: (q.real, q.imag))]


# ── negative controls (I8) ────────────────────────────────────────────────

def _block_bounds(insts) -> list[int]:
    """Instruction index that ends each block (index of its TICK, or len for the last block)."""
    ends = [i for i, x in enumerate(insts) if x.name == 'TICK']
    return ends + [len(insts)]


def insert_at_block_end(insts: list, b: int, new: Sequence[stim.CircuitInstruction]) -> list:
    i = _block_bounds(insts)[b]
    return list(insts[:i]) + list(new) + list(insts[i:])


def _gate_timeline(at) -> dict[complex, list[tuple[int, str]]]:
    tl: dict[complex, list] = collections.defaultdict(list)
    for k, block in enumerate(at['blocks']):
        for a in block:
            if a['k'] == 'gate':
                for q in a['pos']:
                    tl[q].append((k, a['name']))
    return tl


def _free_pair_before_z(at, s0: frozenset, s1: frozenset):
    """(block b, q0 in s0, q1 in s1): both unused in block b and next operated by a Z measurement."""
    tl = _gate_timeline(at)

    def ok(q, b):
        ev = tl.get(q, [])
        if any(k == b for k, _ in ev):
            return False
        nxt = [n for k, n in ev if k > b]
        return bool(nxt) and nxt[0] in ('M', 'MR', 'MZ', 'MRZ')
    for b in range(1, len(at['blocks'])):
        a0 = [q for q in sorted(s0, key=lambda q: (q.real, q.imag)) if ok(q, b)]
        a1 = [q for q in sorted(s1, key=lambda q: (q.real, q.imag)) if ok(q, b)]
        if a0 and a1:
            return b, a0[0], a1[0]
    return None


def _free_block(at, q, *, last: bool = False):
    tl = _gate_timeline(at)
    used = {k for k, _ in tl.get(q, [])}
    first_use = min(used) if used else 0
    cands = [b for b in range(1, len(at['blocks'])) if b not in used and b > first_use]
    return (cands[-1] if last else cands[0]) if cands else None


def loser_reset_violations(reset_inst: stim.CircuitInstruction, winner_qubits: Iterable[int]) -> int:
    """Existing loser-only rule: the loser reset never touches a qubit of the winning IC."""
    w = set(winner_qubits)
    return sum(1 for t in reset_inst.targets_copy() if t.qubit_value in w)


# ── payload, SVG and artifacts (I10) ──────────────────────────────────────

def source_fingerprint() -> dict[str, Any]:
    files = {}
    h = hashlib.sha256()
    for rel in FINGERPRINT_FILES:
        p = CODE_ROOT / 'src' / rel
        d = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else 'missing'
        files[rel] = d
        h.update(rel.encode())
        h.update(d.encode())
    return {'files': files, 'combined': h.hexdigest()}


def render_svg(payload: dict[str, Any]) -> str:
    """Deterministic (u, v) diagram: master sites (grey), reserved rectangles, padding (hollow), active sites."""
    colours = ['#d62728', '#1f77b4', '#2ca02c', '#9467bd', '#8c564b', '#e377c2']
    pts = [geo.uv(complex(*p)) for p in payload['layout']['master_positions_xy']]
    lo_u, hi_u = min(p[0] for p in pts) - 1, max(p[0] for p in pts) + 1
    lo_v, hi_v = min(p[1] for p in pts) - 1, max(p[1] for p in pts) + 1
    sc = 24

    def X(u):
        return round((u - lo_u) * sc, 2)

    def Y(v):
        return round((hi_v - v) * sc, 2)
    w, h = round((hi_u - lo_u) * sc, 2), round((hi_v - lo_v) * sc, 2) + 40
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
           f'<text x="4" y="{h - 22}" font-size="12">internal IC layout d{payload["dcolor"]} (u right, v up); filled: active, '
           f'hollow: padding, box: reserved rectangle</text>',
           f'<text x="4" y="{h - 6}" font-size="12">guard: {payload["guard"]["additional_guard_for_fixed_paper_layout_in_declared_model"]}'
           f' (declared model, fixed paper layout)</text>']
    for u, v in sorted(pts):
        out.append(f'<circle cx="{X(u)}" cy="{Y(v)}" r="2" fill="#bbbbbb"/>')
    for row in payload['ics']:
        col = colours[row['ic_id'] % len(colours)]
        lu, hu, lv, hv = row['bounds_uv']
        out.append(f'<rect x="{X(lu - 0.5)}" y="{Y(hv + 0.5)}" width="{round((hu - lu + 1) * sc, 2)}" height="{round((hv - lv + 1) * sc, 2)}" '
                   f'fill="none" stroke="{col}" stroke-width="1.5"/>')
        for p in row['padding_xy']:
            u, v = geo.uv(complex(*p))
            out.append(f'<circle cx="{X(u)}" cy="{Y(v)}" r="5" fill="none" stroke="{col}"/>')
        for p in row['active_xy']:
            u, v = geo.uv(complex(*p))
            out.append(f'<circle cx="{X(u)}" cy="{Y(v)}" r="5" fill="{col}"/>')
        u, v = geo.uv(complex(*row['active_xy'][0]))
        out.append(f'<text x="{X(lu)}" y="{Y(hv + 0.8)}" font-size="12" fill="{col}">IC {row["ic_id"]}</text>')
    out.append('</svg>')
    return '\n'.join(out) + '\n'


def strip_volatile(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: strip_volatile(v) for k, v in x.items() if k not in VOLATILE_KEYS}
    if isinstance(x, list):
        return [strip_volatile(v) for v in x]
    return x


def dumps(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=1, sort_keys=True, default=str) + '\n'


def artifact_names(dcolor: int) -> tuple[str, str]:
    return f'ic_internal_layout_d{dcolor}.json', f'ic_internal_layout_d{dcolor}.svg'


def write_artifacts(payload: dict[str, Any], directory: Path | str = ARTIFACT_DIR) -> list[str]:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    js, svg = artifact_names(payload['dcolor'])
    stored = dict(payload, source_fingerprint=source_fingerprint())
    (d / js).write_text(dumps(stored))
    (d / svg).write_text(render_svg(payload))
    return [js, svg]


def verify_artifacts(fresh: dict[int, dict[str, Any]], directory: Path | str = ARTIFACT_DIR) -> list[str]:
    """Existence of the four files, current fingerprint, every value equal to the fresh re-derivation (volatile
    timings excluded) and byte-identical SVG."""
    d = Path(directory)
    probs = []
    fp = source_fingerprint()['combined']
    present = sorted(p.name for p in d.iterdir()) if d.exists() else []
    expected = sorted(n for dc in fresh for n in artifact_names(dc))
    if [n for n in present if n not in expected]:
        probs.append(f'unexpected files: {[n for n in present if n not in expected]}')
    for dc, payload in fresh.items():
        js, svg = artifact_names(dc)
        if not (d / js).exists() or not (d / svg).exists():
            probs.append(f'd{dc}: artifact missing')
            continue
        try:
            stored = json.loads((d / js).read_text())
        except ValueError as ex:
            probs.append(f'd{dc}: unreadable JSON {ex}')
            continue
        if stored.get('source_fingerprint', {}).get('combined') != fp:
            probs.append(f'd{dc}: source fingerprint differs from the current sources')
        a = strip_volatile({k: v for k, v in stored.items() if k != 'source_fingerprint'})
        b = strip_volatile(json.loads(dumps(payload)))
        if a != b:
            diff = next((k for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)), None)
            probs.append(f'd{dc}: stored payload differs from the re-derivation at {diff!r}')
        if (d / svg).read_text() != render_svg(payload):
            probs.append(f'd{dc}: SVG not reproduced byte for byte')
    return probs


# ── evaluation of one dcolor (I1-I9) ──────────────────────────────────────

NOISE = 1e-3


def build_samplers(dcolor: int, noise_strength: float = NOISE):
    """The production sampler (existing NOISE, basis Y, unitary, r_growing = dcolor, r_end = 5) and the lifetime
    ledger on top of it (unchanged modules, called only)."""
    from cultiv._decoding._shared_qubit_sampler import SharedQubitCultivationSampler
    from cultiv._decoding._lifetime_sampler import LifetimeCostSampler
    s = SharedQubitCultivationSampler(dcolor=dcolor, dsurface=DSURFACE, basis=BASIS, r_growing=dcolor, r_end=R_END,
                                      inject_style=INJECT_STYLE, noise_strength=noise_strength)
    return s, LifetimeCostSampler(dcolor=dcolor, base=s)


@functools.lru_cache(maxsize=None)
def evaluate_default(dcolor: int) -> dict[str, Any]:
    s, lt = build_samplers(dcolor)
    return evaluate(dcolor, s, lt, noise_strength=NOISE)

def _ctx(dcolor: int, sampler, noise_strength: float) -> dict[str, Any]:
    layout = paper_layout(dcolor, sampler.master_q2i.keys())
    sup = layout.supports()
    S_pos = {i: geo.canon(q) for q, i in sampler.master_q2i.items()}
    S_q2i = {q: i for i, q in S_pos.items()}
    ctx = {'dcolor': dcolor, 'layout': layout, 'sup': sup, 'pad': layout.padding(), 'S_pos': S_pos, 'S_q2i': S_q2i,
           'noise': noise_strength, 'S': {'read': list(sampler.merged_cult_instructions), 'open': list(sampler.e2e_ic_instructions)},
           'R': {'read': {}, 'open': {}}, 'R_pos': {'read': {}, 'open': {}}, 'splitter': {}}
    for p in layout.placements:
        rr = reference_read(p, noise_strength=noise_strength)
        ctx['R']['read'][p.ic_id] = {'noisy': list(rr['noisy'].flattened()), 'noiseless': list(rr['noiseless'].flattened())}
        ctx['R_pos']['read'][p.ic_id] = rr['pos_of']
        ro = reference_open(p, noise_strength=noise_strength)
        ctx['R']['open'][p.ic_id] = {'noisy': ro['noisy'], 'noiseless': ro['noiseless']}
        ctx['R_pos']['open'][p.ic_id] = ro['pos_of']
        ctx['splitter'][p.ic_id] = {'noiseless': ro['splitter_noiseless'], 'noisy': ro['splitter_noisy'],
                                    'n_ic_measurements': ro['n_ic_measurements']}
    return ctx


def _builder_section(ctx, sampler) -> dict[str, Any]:
    from cultiv._decoding._shared_qubit_sampler import _COMBINED_TRANSFORMS
    layout, d = ctx['layout'], ctx['dcolor']
    built = build_parallel_ic(layout, noise_strength=ctx['noise'])
    got = [str(x) for x in built['circuit'].flattened()]
    want = [str(x) for x in ctx['S']['read']]
    checks = {'paper_builder_equals_merged_cult_instructions': got == want}
    checks['probe_points'] = all(geo.canon(p.transform(z)) == geo.canon(_COMBINED_TRANSFORMS[p.paper_corner](z))
                                 for p in layout.placements for z in (1, 1j, 2 + 3j))
    # interleaving with overlapping local indices: records follow their own circuit
    a = stim.Circuit('R 0\nTICK\nM 0\nDETECTOR rec[-1]')
    b = stim.Circuit('R 0 1\nTICK\nM 1\nM 0\nDETECTOR rec[-2]')
    merged, mp = interleave([a, b])
    dets = [x['recs'] for blk in atomize(merged.flattened(), {0: 0j, 1: 1j})['blocks'] for x in blk if x['k'] == 'det']
    checks['interleave_record_fixture'] = mp == [[0], [1, 2]] and dets == [(0,), (1,)]
    partial = {}
    real_path = {}
    for n in (1, 2):
        sub = ICLayout(layout.placements[:n], layout.master_positions)
        bp = build_parallel_ic(sub, noise_strength=ctx['noise'])
        rr = [reference_read(p, noise_strength=ctx['noise']) for p in sub.placements]
        refs = [r['noiseless'].num_measurements for r in rr]
        partial[n] = {'measurements': bp['circuit'].num_measurements, 'reference_sum': sum(refs),
                      'ok': bp['circuit'].num_measurements == sum(refs) and [len(x) for x in bp['meas_positions']] == refs}
        if n == 2:
            # actual builder path with overlapping local index spaces: each IC alone uses indices from 0, the built
            # circuit maps every target to its own master position, records follow their IC, supports stay disjoint
            local_idx = [set(r['pos_of']) for r in rr]
            sup2 = {p.ic_id: ic_support(p)['active'] for p in sub.placements}
            b_at = atomize(bp['noiseless'].flattened(), {i: q for q, i in bp['q2i'].items()})
            rows = []
            for j, p in enumerate(sub.placements):
                pb = restrict(b_at, sup2[p.ic_id], p.ic_id, sup2)
                pr = restrict(atomize(rr[j]['noiseless'].flattened(), rr[j]['pos_of']), sup2[p.ic_id], p.ic_id, {p.ic_id: sup2[p.ic_id]})
                rows.append(pb['canon'] == pr['canon'] and not pb['fails'] and pb['meas_global'] == bp['meas_positions'][j]
                            and spectators_allowed(pb, reference=False))
            real_path = {'local_index_overlap': len(local_idx[0] & local_idx[1]), 'per_ic_ok': rows,
                         'supports_disjoint': not (sup2[sub.placements[0].ic_id] & sup2[sub.placements[1].ic_id])}
    checks['index_overlap_real_builder_path'] = bool(real_path['local_index_overlap'] and all(real_path['per_ic_ok'])
                                                     and real_path['supports_disjoint'])
    checks['partial_layouts'] = all(v['ok'] for v in partial.values())
    # record-controlled gate passed through the actual compile / build path is rejected there
    try:
        build_parallel_ic(ICLayout(layout.placements[:1], layout.master_positions), noise_strength=ctx['noise'],
                          post_compile=lambda c: c + stim.Circuit('CX rec[-1] 0'))
        checks['record_controlled_rejected_by_builder'] = False
    except RecordControlledGate:
        checks['record_controlled_rejected_by_builder'] = True
    p0 = layout.placements[0]
    try:
        require_escape(dataclasses.replace(p0, translation=p0.translation + 2))
        checks['non_corner_escape_raises'] = False
    except NotImplementedError:
        checks['non_corner_escape_raises'] = True
    try:
        ICLayout((p0, dataclasses.replace(p0, ic_id=99)), layout.master_positions)
        checks['overlap_rejected'] = False
    except LayoutError:
        checks['overlap_rejected'] = True
    ctx['built_meas_positions'] = built['meas_positions']
    return {'checks': checks, 'partial_layouts': partial, 'index_overlap_real_path': real_path,
            'mismatch': sum(1 for v in checks.values() if not v),
            'rec_controlled_gates_in_chunks': built['rec_controlled_gates_in_chunks'],
            'distinction': 'full instruction-list identity is a regression check; C0 projection identity is the evidence'}


def evaluate(dcolor: int, sampler, lifetime=None, *, noise_strength: float = 1e-3, with_injection: bool = True,
             with_negatives: bool = True) -> dict[str, Any]:
    import time
    t0 = time.time()
    ctx = _ctx(dcolor, sampler, noise_strength)
    layout, sup, pad = ctx['layout'], ctx['sup'], ctx['pad']
    ics = [p.ic_id for p in layout.placements]
    pad_union = frozenset().union(*pad.values())
    out: dict[str, Any] = {'dcolor': dcolor, 'noise_strength': noise_strength,
                           'params': {'dsurface': DSURFACE, 'basis': BASIS, 'r_growing': dcolor, 'r_end': R_END,
                                      'inject_style': INJECT_STYLE, 'skip_layer_optimization': True}}
    out['builder'] = _builder_section(ctx, sampler)
    # atoms of S and R for every boundary / variant
    at: dict[tuple, Any] = {}
    for bnd in ('read', 'open'):
        noisy = ctx['S'][bnd]
        at[('S', bnd, 'noisy')] = atomize(noisy, ctx['S_pos'])
        at[('S', bnd, 'noiseless')] = atomize(noiseless(noisy), ctx['S_pos'])
        for ic in ics:
            for var in ('noisy', 'noiseless'):
                at[('R', bnd, var, ic)] = atomize(ctx['R'][bnd][ic][var], ctx['R_pos'][bnd][ic])
    # C0 projection (I3 / I4)
    proj = {}
    restricted = {}
    mism = 0
    for bnd in ('read', 'open'):
        for var in ('noiseless', 'noisy'):
            for ic in ics:
                row, pS, pR = projection_row(at[('S', bnd, var)], at[('R', bnd, var, ic)], ic, sup)
                proj[f'{bnd}/{var}/IC{ic}'] = row
                restricted[(bnd, var, ic)] = (pS, pR)
                mism += 0 if row['ok'] else 1
    # selection masks
    mask_rows = {}
    for bnd, sel, prod in (('read', 'minus9', sampler.cult_det_per_corner), ('open', 'all', sampler.e2e_ic_det_per_corner)):
        st = structural_certificate(at[('S', bnd, 'noisy')], sup, pad_union)
        owners = detector_owners(at[('S', bnd, 'noisy')], st['meas_owner'])
        mS = masks(at[('S', bnd, 'noisy')], owners, ics, selection=sel)
        rows = {}
        for ic in ics:
            pS, pR = restricted[(bnd, 'noisy', ic)]
            loc = {g: j for j, g in enumerate(pS['dets'])}
            local_S = sorted(loc[g] for g in mS['per_ic'][ic])
            R_at = at[('R', bnd, 'noisy', ic)]
            r_owners = detector_owners(R_at, structural_certificate(R_at, {ic: sup[ic]}, ())['meas_owner'])
            local_R = masks(R_at, r_owners, [ic], selection=sel)['per_ic'][ic]
            rows[ic] = {'production_equals_S': [int(x) for x in prod[ic]] == mS['per_ic'][ic], 'S_equals_reference': local_S == local_R,
                        'size': len(local_S)}
            mism += (not rows[ic]['production_equals_S']) + (not rows[ic]['S_equals_reference'])
        mask_rows[bnd] = {'selection': sel, 'disjoint': mS['disjoint'], 'covers_all': mS['covers_all'], 'per_ic': rows}
    for ic in ics:
        mism += sum(1 for v in ('noiseless', 'noisy') if not ctx['splitter'][ic][v]['ok'])
    # ownership completeness: every S measurement / detector belongs to exactly one IC reference
    for bnd in ('read', 'open'):
        S_at = at[('S', bnd, 'noisy')]
        n_meas = sum(restricted[(bnd, 'noisy', ic)][0]['n_meas'] for ic in ics)
        n_det = sum(len(restricted[(bnd, 'noisy', ic)][0]['dets']) for ic in ics)
        if n_meas != S_at['n_meas'] or n_det != S_at['n_det']:
            mism += 1
    out['projection'] = {'rows': proj, 'masks': mask_rows, 'splitter': ctx['splitter'], 'mismatch': mism,
                         'labels': {'relations': NOT_A_PARITY, 'open_observables': OPEN_FRAGMENT,
                                    'read_end_mpp': 'test / readout boundary'},
                         'certificate': 'exact lossless projection identity (sole evidence); instrument factorisation within the declared model'}
    # C1 (I5)
    struct = {}
    s_viol = pad_act = 0
    for bnd in ('read', 'open'):
        st = structural_certificate(at[('S', bnd, 'noisy')], sup, pad_union, boundary_mpp_exception=(bnd == 'read'))
        struct[bnd] = {k: v for k, v in st.items() if k != 'meas_owner'}
        struct[bnd]['masks_disjoint_and_complete'] = mask_rows[bnd]['disjoint'] and mask_rows[bnd]['covers_all']
        s_viol += st['n_violations'] + (0 if struct[bnd]['masks_disjoint_and_complete'] else 1)
        pad_act += st['padding_activation']
    out['structural'] = {'rows': struct, 'violations': s_viol, 'padding_activation': pad_act}
    # C2 (I6)
    dem = {}
    cross = terms = 0
    for bnd in ('read', 'open'):
        dets = {ic: restricted[(bnd, 'noisy', ic)][0]['dets'] for ic in ics}
        try:
            r = dem_crosscheck(ctx['S'][bnd], dets, {ic: ctx['R'][bnd][ic]['noisy'] for ic in ics})
        except ValueError as ex:
            r = {'error': f'{type(ex).__name__}: {str(ex)[:300]}', 'cross_ic_mechanisms': 0, 'mismatch_terms': 1,
                 'noiseless_deterministic': False, 'noiseless_detectors_fired': 0}
        dem[bnd] = r
        cross += r['cross_ic_mechanisms']
        terms += r['mismatch_terms'] + (0 if r['noiseless_deterministic'] else 1) + r['noiseless_detectors_fired']
    out['dem'] = {'rows': dem, 'cross_ic_mechanisms': cross, 'mismatch_terms': terms}
    # C3 (I7)
    inj = {'strip_fixture': strip_fixture(), 'role_fixture': role_fixture(), 'rows': {}}
    inj_mism = 0 if inj['strip_fixture']['ok'] else 1
    if with_injection:
        for bnd in ('read', 'open'):
            dets = {ic: restricted[(bnd, 'noisy', ic)][0]['dets'] for ic in ics}
            for ic in ics:
                R_q2i = {q: i for i, q in ctx['R_pos'][bnd][ic].items()}
                r = injection_row(ctx['S'][bnd], ctx['S_q2i'], dets, ctx['R'][bnd][ic]['noisy'], R_q2i, ic, sup[ic])
                inj['rows'][f'{bnd}/IC{ic}'] = r
                inj_mism += r['mismatched_shots'] + r['unapplied'] + (0 if r['ok'] else 1)
    inj['mismatch'] = inj_mism
    inj['role'] = 'propagation / isolation of injected errors only; physical operations and signs are certified by C0'
    inj['metadata'] = {'shots': 4, 'seed': 0, 'note': 'metric metadata; the actual case counts are in rows'}
    out['injection'] = inj
    # audit (I2)
    out['audit'] = _audit(ctx, sampler, lifetime, restricted, at)
    # negatives (I8)
    if with_negatives:
        out['negatives'] = negative_controls(ctx, sampler, at, restricted)
    # guard / minimality (I9)
    checks = {'C0': out['projection']['mismatch'] == 0, 'C1': out['structural']['violations'] == 0,
              'C3': with_injection and inj_mism == 0, 'padding_inactive': pad_act == 0}
    out['guard'] = padding_status(checks)
    out['guard']['checks'] = checks
    fx = padding_status({'C0': True, 'C1': False, 'C3': True, 'padding_inactive': True})
    out['guard']['rule_fixture_record_alias'] = fx
    out['minimality'] = {str(p.ic_id): minimality(p) for p in layout.placements}
    out['layout'] = {'master_positions_xy': _sorted_pos(ctx['S_q2i']), 'escape_supported': {str(p.ic_id): escape_supported(p) for p in layout.placements},
                     'placements': [{'ic_id': p.ic_id, 'linear_xy': [_xy(p.linear[0]), _xy(p.linear[1])], 'translation_xy': _xy(p.translation),
                                     'paper_corner': p.paper_corner} for p in layout.placements]}
    out['ics'] = [{'ic_id': p.ic_id, 'active_xy': _sorted_pos(sup[p.ic_id]), 'padding_xy': _sorted_pos(pad[p.ic_id]),
                   'bounds_uv': list(ic_support(p)['bounds_uv']), 'n_active': len(sup[p.ic_id]), 'n_padding': len(pad[p.ic_id]),
                   'n_reserved': len(ic_support(p)['reserved'])} for p in layout.placements]
    out['metrics'] = {
        'ic_internal_layout_builder_mismatch_count': out['builder']['mismatch'],
        'ic_internal_footprint_ledger_mismatch_count': out['audit']['mismatch'],
        'ic_internal_projection_equivalence_mismatch_count': out['projection']['mismatch'],
        'ic_internal_structural_independence_violation_count': out['structural']['violations'],
        'ic_internal_padding_activation_count': out['structural']['padding_activation'],
        'ic_internal_cross_ic_dem_mechanism_count': out['dem']['cross_ic_mechanisms'],
        'ic_internal_single_vs_parallel_dem_mismatch_terms': out['dem']['mismatch_terms'],
        'ic_internal_injection_response_mismatch_count': out['injection']['mismatch'],
        'ic_internal_negative_control_miss_count': out['negatives']['misses'] if with_negatives else None}
    out['scope'] = {'outer_surface_finish': 'deferred and incomplete (not run, not relabelled)',
                    'not_certified': ['outer surface-finish', 'T fidelity', 'statistical performance', 'absence of hardware crosstalk']}
    out['seconds'] = round(time.time() - t0, 1)
    return out


def _audit(ctx, sampler, lifetime, restricted, at) -> dict[str, Any]:
    layout, sup, pad = ctx['layout'], ctx['sup'], ctx['pad']
    std, _ = geo.standard_patch(DSURFACE)
    env = geo.envelope_sites(DSURFACE)
    rows = {}
    mism = 0
    # the existing R / RX ledger rule on the TICK blocks of both actual streams; B_open is also matched against
    # the lifetime sampler's own layer sets (layer -> tick)
    ledgers = {'read': ledger_tick_correspondence(ctx['S']['read'], ctx['S_pos'], sup),
               'open': ledger_tick_correspondence(ctx['S']['open'], ctx['S_pos'], sup,
                                                  list(lifetime.ic_activated) if lifetime is not None else None)}
    if lifetime is None or ledgers['open'].get('unmatched_layers') or not ledgers['open'].get('final_equal'):
        mism += 1
    for p in layout.placements:
        ic = p.ic_id
        pS, _ = restricted[('read', 'noisy', ic)]
        rl = roles(pS)
        role_pos = {complex(*x) for x in rl['all']}
        out_pos = {complex(*x) for x in rl['output_data']}
        tr_pos = {complex(*x) for x in rl['transient']}
        ch_pos = {complex(*x) for x in rl['role_changing']}
        s = ic_support(p)
        two_q = sum(1 for blk in pS['canon'] for x in blk if x[0] not in NOISE_NAMES and len([t for t in x[2] if isinstance(t, list) and t[0] == 'q']) == 2)
        mpp = [x for blk in pS['canon'] for x in blk if x[0] == 'MPP']
        row = {'n_active': len(s['active']), 'n_padding': len(s['padding']), 'n_reserved': len(s['reserved']),
               'executed_equals_support': pS['executed'] == s['active'],
               'roles': {'output_data': len(out_pos), 'transient': len(tr_pos), 'role_changing': len(ch_pos)},
               'roles_cover_support': (out_pos | tr_pos) == set(s['active']) and role_pos == set(s['active']),
               'role_positions_xy': {'output_data': _sorted_pos(out_pos), 'transient': _sorted_pos(tr_pos), 'role_changing': _sorted_pos(ch_pos)},
               'two_qubit_gates': two_q, 'chunk_gate_edges': len(s['edges']),
               'feedforward_record_controlled_gates': s['rec_controlled_gates_in_chunks'],
               'measurements_B_read': pS['n_meas'],
               'mpp_products': len(mpp), 'mpp_combiners': sum(max(0, len(x[2]) - 1) for x in mpp),
               'mpp_role': 'MPP init / end are test / readout boundaries of B_read',
               'outside_B449': len(s['active'] - std), 'outside_B481': len(s['active'] - env),
               'noise_atoms': sum(1 for blk in pS['canon'] for x in blk if x[0] in NOISE_NAMES),
               'annotations': sum(1 for blk in pS['canon'] for x in blk if x[0] in ('DETECTOR', 'OBSERVABLE_INCLUDE'))}
        if ctx['dcolor'] == 3:
            cat = p.map(1j)
            row['d3_cat_qubit_xy'] = _xy(cat)
            row['d3_cat_role_changing_or_transient'] = cat in (ch_pos | tr_pos)
            mism += 0 if row['d3_cat_role_changing_or_transient'] else 1
        mism += (not row['executed_equals_support']) + (not row['roles_cover_support'])
        # execution audit of both boundaries (actual instructions) with independent cross-checks
        chunk_edges = {tuple(sorted(((q.real, q.imag) for q in e))) for e in s['edges']}
        expected_map = {'read': list(ctx['built_meas_positions'][ic]), 'open': [int(x) for x in sampler.e2e_ic_meas_positions[ic]]}
        row['execution'] = {}
        for bnd in ('read', 'open'):
            pB, _ = restricted[(bnd, 'noisy', ic)]
            ea = execution_audit(pB)
            used_pos = {complex(*map(float, k.split(','))) for k in ea['qubit_ops']}
            led = ledgers[bnd]['per_ic_activated_per_tick'][ic]
            chk = {'record_map_matches': ea['record_map_local_to_merged'] == expected_map[bnd],
                   'record_map_source': 'build_parallel_ic meas_positions' if bnd == 'read' else 'sampler e2e_ic_meas_positions',
                   'edges_within_chunk_edges': all(tuple(map(tuple, e)) in chunk_edges for e in ea['gate_edges']),
                   'qubits_within_support': used_pos <= set(s['active']),
                   'executed_support_complete': used_pos == set(s['active']) if bnd == 'read' else True,
                   'activated_equals_R_RX_ledger_per_tick': ea['activated_qubits_per_tick'] == led,
                   'final_activated_equals_support': ea['activated_qubits_per_tick'][-1] == len(s['active']),
                   'activated_never_released': all(x <= y for x, y in zip(ea['activated_qubits_per_tick'], ea['activated_qubits_per_tick'][1:]))}
            row['execution'][bnd] = {**ea, 'checks': chk,
                                     'occupancy_note': 'activated_qubits_per_tick is the occupancy (R / RX ledger rule, open output kept); '
                                                       'operation_span_qubits_per_tick is a diagnostic only'}
            mism += sum(1 for k, v in chk.items() if v is False)
        rows[str(ic)] = row
    fx = execution_audit_fixture()
    mism += 0 if fx['ok'] else 1
    union = frozenset().union(*sup.values())
    pad_union = frozenset().union(*pad.values())
    ledger = {}
    if lifetime is not None:
        act = {ctx['S_pos'][i] for i in lifetime.ic_activated[-1]}
        ledger = {'lifetime_ic_activated_final': len(act), 'union_active': len(union), 'equal': act == union,
                  'only_in_lifetime': _sorted_pos(act - union)[:8], 'only_in_support': _sorted_pos(union - act)[:8]}
        mism += 0 if ledger['equal'] else 1
    else:
        mism += 1
        ledger = {'equal': False, 'reason': 'lifetime ledger fixture not supplied'}
    overlap = len(union & pad_union)
    mism += overlap > 0
    gaps = {}
    for a, b in itertools.combinations(layout.placements, 2):
        da = min(max(abs(geo.uv(x)[0] - geo.uv(y)[0]), abs(geo.uv(x)[1] - geo.uv(y)[1])) for x in sup[a.ic_id] for y in sup[b.ic_id])
        gaps[f'{a.ic_id}-{b.ic_id}'] = da
    led_summary = {b: {k: v for k, v in L.items() if k != 'per_ic_activated_per_tick'} for b, L in ledgers.items()}
    return {'rows': rows, 'execution_audit_fixture': fx, 'lifetime_ledger': ledger, 'ledger_tick_correspondence': led_summary,
            'padding_active_overlap': overlap,
            'ic_spacing_uv_chebyshev': gaps,
            'mismatch': mism, 'distance_note': 'no distance 15 is imposed on a d3 / d5 IC'}


def negative_controls(ctx, sampler, at, restricted) -> dict[str, Any]:
    """N1-N12 with their required detectors; a required detector that does not detect is one miss."""
    sup, pad, layout = ctx['sup'], ctx['pad'], ctx['layout']
    S = ctx['S']['read']
    S_at = at[('S', 'read', 'noisy')]
    q2i = ctx['S_q2i']
    pad_union = frozenset().union(*pad.values())
    ics = [p.ic_id for p in layout.placements]
    dets = {ic: restricted[('read', 'noisy', ic)][0]['dets'] for ic in ics}
    R_read = {ic: at[('R', 'read', 'noisy', ic)] for ic in ics}

    def c0(insts, which=None):
        a = atomize(insts, ctx['S_pos'])
        return {ic: projection_row(a, R_read[ic], ic, sup)[0]['ok'] for ic in (which or ics)}

    def c1(insts):
        return structural_certificate(atomize(insts, ctx['S_pos']), sup, pad_union, boundary_mpp_exception=True)

    def c2(insts):
        return dem_crosscheck(insts, dets, {})['cross_ic_mechanisms']

    def c3(insts, ic, ticks):
        R_q2i = {q: i for i, q in ctx['R_pos']['read'][ic].items()}
        return injection_row(insts, q2i, dets, ctx['R']['read'][ic]['noisy'], R_q2i, ic, sup[ic], ticks=ticks)

    rows: dict[str, Any] = {}

    def record(name, detected: dict[str, bool], **obs):
        rows[name] = {'detected_by': detected, 'misses': sum(1 for v in detected.values() if not v), **obs}

    I = lambda name, *qs, args=(): stim.CircuitInstruction(name, [q2i[q] for q in qs], list(args))
    pair = _free_pair_before_z(S_at, sup[ics[0]], sup[ics[1]])
    if pair is None:
        record('N1_cross_ic_CX', {'C1': False, 'C0': False, 'C2': False, 'C3': False}, note='no free pair found')
        record('N7_cross_ic_DEPOLARIZE2', {'C1': False, 'C2': False}, note='no free pair found')
    else:
        b, q0, q1 = pair
        m = insert_at_block_end(S, b, [I('CX', q0, q1)])
        r3 = c3(m, ics[0], [b])
        record('N1_cross_ic_CX', {'C1': c1(m)['violations'].get('cross_ic_gate', 0) > 0, 'C0': not all(c0(m, ics[:2]).values()),
                                  'C2': c2(m) > 0, 'C3': not r3['ok']}, block=b, qubits_xy=[_xy(q0), _xy(q1)])
        m = insert_at_block_end(S, b, [I('DEPOLARIZE2', q0, q1, args=[ctx['noise']])])
        record('N7_cross_ic_DEPOLARIZE2', {'C1': c1(m)['violations'].get('cross_ic_noise', 0) > 0, 'C2': c2(m) > 0}, block=b)
    # N2 record alias: a detector of IC1 re-pointed at an IC0 record
    st = structural_certificate(S_at, sup, pad_union)
    owner = st['meas_owner']
    n, alias = 0, None
    for i, inst in enumerate(S):
        if inst.name == 'DETECTOR':
            recs = [n + t.value for t in inst.targets_copy() if t.is_measurement_record_target]
            if recs and all(owner.get(r) == ics[1] for r in recs) and (alias is None or len(recs) >= 2 or len(alias[1]) < 2):
                prev0 = [r for r in range(n) if owner.get(r) == ics[0]]
                if prev0:
                    alias = (i, recs, prev0[-1], n)        # the last detector, preferring one with >= 2 records
        else:
            n += _count_meas(inst)
    if alias:
        i, recs, r0, n_at = alias
        ts = [stim.target_rec(r0 - n_at)] + [t for t in S[i].targets_copy() if t.is_measurement_record_target][1:]
        m = list(S[:i]) + [stim.CircuitInstruction('DETECTOR', ts, S[i].gate_args_copy())] + list(S[i + 1:])
        v2 = c1(m)['violations']
        record('N2_record_alias', {'C1': v2.get('annotation_references_foreign_records', 0) + v2.get('detector_tag_mismatch', 0) > 0,
                                   'C0': not all(c0(m, ics[:2]).values())}, aliased_detector_records=len(recs),
               observation={'C1_violations': v2})
    else:
        record('N2_record_alias', {'C1': False, 'C0': False}, note='no detector found')
    # N3 duplicate use in one tick
    tl = _gate_timeline(S_at)
    q = sorted(sup[ics[0]], key=lambda z: (z.real, z.imag))[0]
    b = next(k for k, _ in tl[q] if k >= 1)
    m = insert_at_block_end(S, b, [I('H', q)])
    record('N3_duplicate_use', {'C1': c1(m)['violations'].get('duplicate_use_in_tick', 0) > 0}, block=b)
    # N3b / N3c: two MPP products on one qubit in one tick outside the B_read test boundary, and in B_open
    bnd_blocks = mpp_boundary_blocks(S_at)
    tl_q = {k for k, _ in tl[q]}
    b = next(k for k in range(1, len(S_at['blocks'])) if k not in tl_q and k not in bnd_blocks and k > min(tl_q))
    mpp = stim.CircuitInstruction('MPP', [stim.target_x(q2i[q]), stim.target_z(q2i[q])])
    m = insert_at_block_end(S, b, [mpp])
    record('N3b_interior_mpp_overlap', {'C1': c1(m)['violations'].get('duplicate_use_in_tick', 0) > 0}, block=b,
           boundary_blocks=sorted(bnd_blocks))
    S_open_at = at[('S', 'open', 'noisy')]
    b = _free_block(S_open_at, q)
    m = insert_at_block_end(ctx['S']['open'], b, [mpp])
    st_o = structural_certificate(atomize(m, ctx['S_pos']), sup, pad_union, boundary_mpp_exception=False)
    record('N3c_open_mpp_overlap', {'C1': st_o['violations'].get('duplicate_use_in_tick', 0) > 0}, block=b)
    # N4 RX on padding
    pq = sorted(pad[ics[0]] & set(q2i), key=lambda z: (z.real, z.imag))
    if pq:
        m = insert_at_block_end(S, 1, [I('RX', pq[0])])
        st4 = c1(m)
        record('N4_padding_RX', {'padding_check': st4['padding_activation'] > 0, 'C0_ownership': not all(c0(m).values())},
               padding_xy=_xy(pq[0]))
    else:
        record('N4_padding_RX', {'padding_check': False, 'C0_ownership': False}, note='no padding site in the master set')
    # N5 overlapping placement
    p0 = layout.placements[0]
    try:
        ICLayout((p0, dataclasses.replace(p0, ic_id=99)), layout.master_positions)
        record('N5_overlapping_layout', {'layout_validation': False})
    except LayoutError:
        record('N5_overlapping_layout', {'layout_validation': True})
    # N6 reset on another IC's position (attributed to that IC by position)
    q = sorted(sup[ics[1]], key=lambda z: (z.real, z.imag))[0]
    b = _free_block(S_at, q)
    m = insert_at_block_end(S, b, [I('R', q)])
    record('N6_foreign_reset', {'C0': not c0(m, [ics[1]])[ics[1]]}, block=b,
           observation={'C1_position_ownership_violations': c1(m)['n_violations'],
                        'note': 'position-based ownership alone passes this control'})
    # N8 loser reset including a winner qubit (existing loser-only rule)
    actual = [loser_reset_violations(sampler.reset_instructions[c], sampler.cult_qubits_per_corner[c]) for c in range(len(ics))]
    w = sorted(sampler.cult_qubits_per_corner[0])[0]
    bad = stim.CircuitInstruction('R', list(sampler.reset_instructions[0].targets_copy()) + [stim.GateTarget(w)])
    record('N8_loser_reset_includes_winner', {'loser_only_rule': loser_reset_violations(bad, sampler.cult_qubits_per_corner[0]) > 0},
           observation={'actual_reset_violations': actual})
    if any(actual):
        rows['N8_loser_reset_includes_winner']['misses'] += 1
    # N9 physical X on a local output data qubit
    pS0, _ = restricted[('read', 'noisy', ics[0])]
    outs = sorted({complex(*x) for x in roles(pS0)['output_data']}, key=lambda z: (z.real, z.imag))
    q = outs[0] if outs else sorted(sup[ics[0]], key=lambda z: (z.real, z.imag))[0]
    b = _free_block(S_at, q, last=True)
    m = insert_at_block_end(S, b, [I('X', q)])
    r3 = c3(m, ics[0], [b])
    record('N9_physical_X_output', {'C0': not c0(m, [ics[0]])[ics[0]]}, block=b,
           observation={'C3_identical_to_reference': r3['ok'], 'note': 'frame simulation ignores physical Pauli gates; C0 is required'})
    # N10 reset basis changed (one IC0 target)
    n10 = None
    for i, inst in enumerate(S):
        if inst.name in ('R', 'RX', 'RY', 'RZ'):
            ts = [t for t in inst.targets_copy() if ctx['S_pos'][t.qubit_value] in sup[ics[0]]]
            if ts:
                rest = [t for t in inst.targets_copy() if t is not ts[0] and t.qubit_value != ts[0].qubit_value]
                new = 'R' if inst.name == 'RX' else 'RX'
                rep = ([stim.CircuitInstruction(inst.name, rest, inst.gate_args_copy())] if rest else []) + [stim.CircuitInstruction(new, [ts[0]])]
                n10 = list(S[:i]) + rep + list(S[i + 1:])
                break
    record('N10_reset_basis', {'C0': n10 is not None and not c0(n10, [ics[0]])[ics[0]]})
    # N11a measurement result inverted (record position unchanged)
    n11a, weak = None, None
    for i, inst in enumerate(S):
        if inst.name in ('M', 'MX', 'MR', 'MRX'):
            ts = inst.targets_copy()
            j = next((k for k, t in enumerate(ts) if ctx['S_pos'][t.qubit_value] in sup[ics[0]]), None)
            if j is not None:
                ts[j] = stim.target_inv(ts[j].qubit_value)
                n11a = list(S[:i]) + [stim.CircuitInstruction(inst.name, ts, inst.gate_args_copy())] + list(S[i + 1:])
                break
    if n11a is not None:
        a_m = atomize(n11a, ctx['S_pos'])
        r_m = restrict(a_m, sup[ics[0]], ics[0], sup)
        r_o = restricted[('read', 'noisy', ics[0])][0]
        drop = lambda c: [[[s[0], s[1], [t[:3] if isinstance(t, list) and len(t) == 4 else t for t in s[2]]] for s in blk] for blk in c]
        weak = drop(r_m['canon']) == drop(r_o['canon'])
    record('N11a_result_inverted', {'C0': n11a is not None and not c0(n11a, [ics[0]])[ics[0]]},
           observation={'position_basis_record_set_comparison_passes': weak})
    # N11b detector record target changed (still IC0 records)
    n11b = None
    n = 0
    for i, inst in enumerate(S):
        if inst.name == 'DETECTOR':
            recs = [n + t.value for t in inst.targets_copy() if t.is_measurement_record_target]
            if recs and all(owner.get(r) == ics[0] for r in recs):
                cand = [r for r in range(n) if owner.get(r) == ics[0] and r not in recs]
                if cand:
                    ts = [stim.target_rec(cand[-1] - n)] + [stim.target_rec(r - n) for r in recs[1:]]
                    n11b = list(S[:i]) + [stim.CircuitInstruction('DETECTOR', ts, inst.gate_args_copy())] + list(S[i + 1:])
                    break
        else:
            n += _count_meas(inst)
    record('N11b_detector_record_changed', {'C0': n11b is not None and not c0(n11b, [ics[0]])[ics[0]]})
    # N12 reference generated with the layer-optimisation default
    try:
        ro = reference_open(layout.placements[0], noise_strength=ctx['noise'], skip_layer_optimization=False)
        row, _, _ = projection_row(at[('S', 'open', 'noisy')], atomize(ro['noisy'], ro['pos_of']), ics[0], sup)
        det12 = (not row['ok']) or (not ro['splitter_ok'])
        obs12 = {'C0_ok': row['ok'], 'splitter_ok': ro['splitter_ok'], 'first_difference': row['first_difference']}
    except (ValueError, NotImplementedError) as ex:
        det12, obs12 = True, {'splitter_or_construction_error': f'{type(ex).__name__}: {str(ex)[:160]}'}
    record('N12_layer_optimised_reference', {'C0_or_splitter': det12}, observation=obs12)
    rf = role_fixture()
    misses = sum(r['misses'] for r in rows.values()) + (0 if rf['ok'] else 1)
    return {'rows': rows, 'role_fixture': rf, 'misses': misses, 'boundary': 'B_read (N12: B_open)'}
