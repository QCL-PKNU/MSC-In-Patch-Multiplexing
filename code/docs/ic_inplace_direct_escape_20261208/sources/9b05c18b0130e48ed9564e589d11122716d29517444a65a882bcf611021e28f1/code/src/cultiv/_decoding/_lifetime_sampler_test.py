"""Acceptance tests for the lifetime record sampler, store and CLI (plan R2-R9).

Metrics (COLLAB_METRICS_FILE, shots=4, seed=0; each asserted exactly 0, summed over d3/d5):
  * lifetime_layer_alignment_mismatch_count   — upstream circuit_to_layers called independently
                                                on the merged IC prefix, the per-corner suffix
                                                streams, the concatenated branch streams and N_c
                                                vs the sampler's stored layer boundaries.
  * lifetime_activated_set_mismatch_count     — upstream ``sample_times`` qs loop re-implemented
                                                here vs the sampler's A_k (per branch and Single);
                                                reset aliases; loser reset contributes nothing.
  * lifetime_postselection_rule_mismatch_count— sampler postselection sets vs the decoder
                                                ``_discard_mask`` bits (IC all + suffix) detector by
                                                detector; inclusion of the upstream coordinate rule
                                                is reported only.
  * lifetime_record_consistency_mismatch_count— sample_batch(shots=4, seed=0) vs an independent
                                                upstream-style layer-by-layer re-derivation with the
                                                same seeds (IC first-fail, winners, suffix first-fail,
                                                decoder counts) for multiplex and single.
  * lifetime_store_roundtrip_mismatch_count   — write → reload → re-aggregate, orphan recovery,
                                                rejections, file-split invariance.
Non-metric: 64-shot reproducibility, deterministic injection table
(A1/A2/B0/B1/B2-B7/C1/C2/LIC), decode-record equivalence with ``_decode_corner``,
Single == N_0, static map layout == ``_ic_packing`` independent computation, CLI smoke.
"""

import collections
import io
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import stim

import cultiv
import gen
from cultiv import _ic_packing as geo
from cultiv import _lifetime_cost as lc
from cultiv import _lifetime_store as store
from cultiv._construction._color_code import make_color_code
from cultiv._decoding._lifetime_sampler import (
    LifetimeCostSampler, _decode_corner_records, record_dtype, records_to_counts,
)
from cultiv._decoding._shared_qubit_sampler import _COMBINED_TRANSFORMS, _as_circuit
from cultiv.make_lifetime_plot import circuit_to_layers

METRIC_SHOTS = 4
METRIC_SEED = 0
N_CORNERS = 4
NOISE = 1e-3
R_END = 5
_METRICS = collections.Counter()
_ANNOTATIONS = frozenset({'QUBIT_COORDS', 'SHIFT_COORDS', 'TICK', 'DETECTOR', 'OBSERVABLE_INCLUDE'})
_NOISE_NAMES = frozenset({
    'DEPOLARIZE1', 'DEPOLARIZE2', 'X_ERROR', 'Y_ERROR', 'Z_ERROR',
    'PAULI_CHANNEL_1', 'PAULI_CHANNEL_2', 'E', 'ELSE_CORRELATED_ERROR',
    'HERALDED_ERASE', 'HERALDED_PAULI_CHANNEL_1'})
_MEAS = ('M', 'MX', 'MY', 'MR', 'MRX', 'MRY', 'MPP')


def _record_metrics(values: dict[str, float]) -> None:
    for k, v in values.items():
        _METRICS[k] += v
    path = os.environ.get('COLLAB_METRICS_FILE')
    if not path:
        return
    p = Path(path)
    try:
        existing = json.loads(p.read_text())
        metrics = dict(existing.get('metrics', {}))
    except (OSError, ValueError):
        metrics = {}
    metrics.update({k: float(v) for k, v in _METRICS.items()})
    p.write_text(json.dumps({'metrics': metrics, 'shots': METRIC_SHOTS, 'seed': METRIC_SEED}, indent=2) + '\n')


def _report(section: str, data) -> None:
    path = os.environ.get('COLLAB_METRICS_FILE')
    if not path:
        return
    p = Path(path).with_name('lifetime_sampler_report.json')
    try:
        existing = json.loads(p.read_text())
    except (OSError, ValueError):
        existing = {}
    existing.setdefault(section, []).append(data)
    p.write_text(json.dumps(existing, indent=1, default=str) + '\n')


def canon(q):
    q = complex(q)
    return complex(round(q.real, 4) + 0.0, round(q.imag, 4) + 0.0)


def T(c, q):
    return canon(_COMBINED_TRANSFORMS[c](complex(q)))


# ── fixtures ──────────────────────────────────────────────────────────────

@pytest.fixture(scope='module', params=[3, 5], ids=['d3', 'd5'])
def lifetime(request):
    d = request.param
    t0 = time.monotonic()
    s = LifetimeCostSampler(dcolor=d, dsurface=15, basis='Y', r_growing=d, r_end=R_END, inject_style='unitary',
                            noise_strength=NOISE, layout='paper')
    dt = time.monotonic() - t0
    print(f'\n[build] d={d} lifetime sampler built in {dt:.1f}s layers ic={s.n_ic_layers} total={s.n_layers} single={s.n_single_layers}')
    _report('build', {'d': d, 'seconds': round(dt, 1), 'n_ic_layers': s.n_ic_layers, 'n_layers': s.n_layers,
                      'n_single_layers': s.n_single_layers, 'num_qubits': s.base.num_qubits,
                      'bytes_per_shot_multiplex': record_dtype(4).itemsize, 'bytes_per_shot_single': record_dtype(1).itemsize})
    s._test_d = d
    return s


@pytest.fixture(autouse=True)
def _timed(request):
    t0 = time.monotonic()
    yield
    _report('durations', {'test': request.node.name, 'seconds': round(time.monotonic() - t0, 2)})


# ── helpers ───────────────────────────────────────────────────────────────

def _count_meas(inst) -> int:
    if inst.name == 'MPP':
        return len(inst.target_groups())
    if inst.name in _MEAS:
        return len(inst.targets_copy())
    return 0


def _qubits(inst):
    if inst.name in _ANNOTATIONS:
        return []
    return [t.qubit_value for t in inst.targets_copy()
            if not t.is_combiner and not t.is_measurement_record_target and not t.is_sweep_bit_target]


def _noiseless(instructions):
    out = []
    for inst in instructions:
        if inst.name in _NOISE_NAMES:
            continue
        if (inst.name in _MEAS) and inst.gate_args_copy():
            out.append(stim.CircuitInstruction(inst.name, inst.targets_copy(), []))
        else:
            out.append(inst)
    return out


def _layer_instruction_counts(layers):
    return [len(l) for l in layers]


def _layer_facts(layers, pos_of, positions_filter=None):
    """Per layer: (measurements, sorted R/RX positions) restricted to positions_filter (if given)."""
    out = []
    for layer in layers:
        n_meas = 0
        resets = set()
        for inst in layer:
            if inst.name in ('R', 'RX'):
                for q in _qubits(inst):
                    p = pos_of[q]
                    if positions_filter is None or p in positions_filter:
                        resets.add(p)
            if _count_meas(inst):
                if positions_filter is None:
                    n_meas += _count_meas(inst)
                elif inst.name == 'MPP':
                    n_meas += sum(1 for g in inst.target_groups() if all(pos_of[t.qubit_value] in positions_filter for t in g))
                else:
                    n_meas += sum(1 for t in inst.targets_copy() if pos_of[t.qubit_value] in positions_filter)
        out.append((n_meas, tuple(sorted(resets, key=lambda p: (p.real, p.imag)))))
    return out


def _corner_ic_positions(d, c):
    f = cultiv.make_inject_and_cultivate_chunks_d3 if d == 3 else cultiv.make_inject_and_cultivate_chunks_d5
    out = set()
    for ch in f(style='unitary'):
        if hasattr(ch, 'q2i'):
            out |= {T(c, q) for q in ch.q2i}
        elif hasattr(ch, 'chunks'):
            for sub in ch.chunks:
                if hasattr(sub, 'q2i'):
                    out |= {T(c, q) for q in sub.q2i}
    return frozenset(out)


# ── R2: layer alignment (metric) ──────────────────────────────────────────

def test_layer_alignment(lifetime):
    s = lifetime
    b = s.base
    d = s._test_d
    master = {i: p for p, i in b.master_q2i.items()}
    mismatches = 0
    ic_layers = circuit_to_layers(_as_circuit(b.e2e_ic_instructions))
    if _layer_instruction_counts(ic_layers) != _layer_instruction_counts(s.ic_layers):
        mismatches += 1
    if len(ic_layers) != s.n_ic_layers:
        mismatches += 1
    rows = []
    for c in range(N_CORNERS):
        suffix_stream = [b.reset_instructions[c]] + list(b.escape_instructions[c])
        suffix_layers = circuit_to_layers(_as_circuit(suffix_stream))
        concat = circuit_to_layers(_as_circuit(list(b.e2e_ic_instructions) + suffix_stream))
        nc = b.e2e_noisy_local_circuits[c]
        nc_layers = circuit_to_layers(nc)
        # (i) concatenated layering == IC layering followed by suffix layering (instruction spans)
        if _layer_instruction_counts(concat) != _layer_instruction_counts(ic_layers) + _layer_instruction_counts(suffix_layers):
            mismatches += 1
        # (ii) == N_c layer count and sampler bookkeeping
        if len(concat) != len(nc_layers) or len(concat) != s.n_layers or len(suffix_layers) != len(s.suffix_layers[c]):
            mismatches += 1
        if _layer_instruction_counts(suffix_layers) != _layer_instruction_counts(s.suffix_layers[c]):
            mismatches += 1
        # (iii)/(iv) per-layer measurement counts and reset positions of corner c vs N_c
        corner_pos = _corner_ic_positions(d, c)
        local_pos = {i: canon(complex(v[0], v[1]) + _COMBINED_TRANSFORMS[c](0)) for i, v in nc.get_final_qubit_coordinates().items()}
        ic_facts = _layer_facts(ic_layers, master, corner_pos)
        suf_facts = _layer_facts(suffix_layers, master)
        nc_facts = _layer_facts(nc_layers, local_pos)
        exec_facts = ic_facts + suf_facts
        # the loser reset R (first suffix layer) targets other corners' IC positions: exclude them from the comparison
        loser_pos = {master[q] for q in _qubits(b.reset_instructions[c])}
        exec_cmp = [(m, tuple(p for p in r if p not in loser_pos)) for m, r in exec_facts]
        nc_cmp = [(m, tuple(p for p in r if p not in loser_pos)) for m, r in nc_facts]
        n_diff = sum(1 for a, bb in zip(exec_cmp, nc_cmp) if a != bb) + abs(len(exec_cmp) - len(nc_cmp))
        mismatches += n_diff
        # detector→layer maps
        det_layers = []
        for k, layer in enumerate(ic_layers):
            det_layers.extend([k + 1] * layer.num_detectors)
        if det_layers != s.ic_det_layer.tolist():
            mismatches += 1
        sdl = []
        for k, layer in enumerate(suffix_layers):
            sdl.extend([k + 1 + len(ic_layers)] * layer.num_detectors)
        if sdl != s.suffix_det_layer[c].tolist():
            mismatches += 1
        rows.append({'corner': c, 'ic_layers': len(ic_layers), 'suffix_layers': len(suffix_layers), 'nc_layers': len(nc_layers),
                     'per_layer_diffs': n_diff})
    # single: N_0 layering stored == independent
    single_layers = circuit_to_layers(b.e2e_noisy_local_circuits[0])
    if _layer_instruction_counts(single_layers) != _layer_instruction_counts(s.single_layers) or len(single_layers) != s.n_layers:
        mismatches += 1
    sdl0 = []
    for k, layer in enumerate(single_layers):
        sdl0.extend([k + 1] * layer.num_detectors)
    if sdl0 != s.single_det_layer.tolist():
        mismatches += 1
    # IC/escape boundary of N_0 == merged IC layer count
    if s.n_single_ic_layers != s.n_ic_layers:
        mismatches += 1
    print(f'[layers] d={d} ic={s.n_ic_layers} total={s.n_layers} rows={rows} mismatches={mismatches}')
    _report('layers', {'d': d, 'rows': rows, 'mismatches': mismatches, 'n_ic_layers': s.n_ic_layers, 'n_layers': s.n_layers})
    _record_metrics({'lifetime_layer_alignment_mismatch_count': mismatches})
    observed = mismatches
    assert isinstance(observed, int) and observed == 0


# ── R2: activated sets (metric) ───────────────────────────────────────────

def _upstream_qs(layers, initial=()):
    used = set(initial)
    sets = []
    for layer in layers:
        for inst in layer:
            if inst.name in ['R', 'RX']:
                for t in inst.targets_copy():
                    used.add(t.qubit_value)
        sets.append(frozenset(used))
    return sets


def test_activated_sets(lifetime):
    s = lifetime
    b = s.base
    d = s._test_d
    mismatches = 0
    names = {inst.name for inst in b.e2e_ic_instructions} | {i.name for c in range(N_CORNERS) for i in b.escape_instructions[c]}
    names |= {inst.name for inst in b.e2e_noisy_local_circuits[0].flattened()}
    aliases = names & {'RZ', 'RY', 'MZ', 'MR', 'MRX', 'MRY', 'MRZ'}
    if aliases:
        mismatches += len(aliases)
    ic_layers = circuit_to_layers(_as_circuit(b.e2e_ic_instructions))
    ic_sets = _upstream_qs(ic_layers)
    if ic_sets != list(s.ic_activated):
        mismatches += 1
    master = {i: p for p, i in b.master_q2i.items()}
    for c in range(N_CORNERS):
        stream = list(b.e2e_ic_instructions) + [b.reset_instructions[c]] + list(b.escape_instructions[c])
        sets = _upstream_qs(circuit_to_layers(_as_circuit(stream)))
        if sets != list(s.branch_activated[c]):
            mismatches += 1
        if [len(x) for x in sets] != s.qs_branch[c]:
            mismatches += 1
        # loser reset adds nothing: every R target of the loser reset is already activated after the IC
        reset_t = set(_qubits(b.reset_instructions[c]))
        if not reset_t <= s.ic_activated[-1]:
            mismatches += 1
        # monotone, and the sum of newly activated equals the final count
        if any(len(sets[k]) > len(sets[k + 1]) for k in range(len(sets) - 1)):
            mismatches += 1
        if sum(len(n) for n in s.branch_new[c]) != len(s.branch_activated[c][-1]):
            mismatches += 1
    single_sets = _upstream_qs(circuit_to_layers(b.e2e_noisy_local_circuits[0]))
    if single_sets != list(s.single_activated) or [len(x) for x in single_sets] != s.qs_single:
        mismatches += 1
    never = set(range(b.num_qubits)) - set().union(*(a[-1] for a in s.branch_activated))
    print(f'[activation] d={d} qs_ic_final={s.qs_ic[-1]} qs_branch_final={[q[-1] for q in s.qs_branch]} '
          f'qs_single_final={s.qs_single[-1]} never_activated={len(never)} mismatches={mismatches}')
    _report('activation', {'d': d, 'qs_ic': s.qs_ic, 'qs_branch_final': [q[-1] for q in s.qs_branch],
                           'qs_single': s.qs_single, 'never_activated_positions': sorted((master[q].real, master[q].imag) for q in never),
                           'mismatches': mismatches})
    _record_metrics({'lifetime_activated_set_mismatch_count': mismatches})
    observed = mismatches
    assert isinstance(observed, int) and observed == 0


# ── R2: postselection rule (metric) ───────────────────────────────────────

def test_postselection_rule(lifetime):
    s = lifetime
    b = s.base
    d = s._test_d
    mismatches = 0
    report = []
    for c in range(N_CORNERS):
        dec = b.escape_decoders[c]
        bits = np.unpackbits(dec._discard_mask, bitorder='little')[:dec.num_dets]
        n_ic_c = len(b.e2e_ic_det_per_corner[c])
        n_suf = len(s.suffix_det_layer[c])
        if s.ic_postselect[c].tolist() != sorted(int(x) for x in b.e2e_ic_det_per_corner[c]):
            mismatches += 1
        expected_suffix = [j for j in range(n_suf) if bits[n_ic_c + j]]
        if s.suffix_postselect[c].tolist() != expected_suffix:
            mismatches += 1
        if set(expected_suffix) != {d_ - n_ic_c for d_ in dec.postselected_detectors if n_ic_c <= d_ < n_ic_c + n_suf}:
            mismatches += 1
        # inclusion of the upstream coordinate rule (reported only)
        coords = b.e2e_noisy_local_circuits[c].get_detector_coordinates()
        upstream = {k for k, co in coords.items() if len(co) == 3 or co[-1] == -9 or co[4] == 0 or co[4] == 4}
        sampler_set = set(range(n_ic_c)) | {n_ic_c + j for j in expected_suffix}
        report.append({'corner': c, 'upstream_rule': len(upstream), 'sampler': len(sampler_set),
                       'upstream_subset_of_sampler': upstream <= sampler_set,
                       'sampler_minus_upstream': len(sampler_set - upstream)})
    dec0 = b.escape_decoders[0]
    bits0 = np.unpackbits(dec0._discard_mask, bitorder='little')[:dec0.num_dets]
    n_ic_0 = len(b.e2e_ic_det_per_corner[0])
    n_det_0 = b.e2e_noisy_local_circuits[0].num_detectors
    if s.single_ic_postselect.tolist() != list(range(n_ic_0)):
        mismatches += 1
    if s.single_escape_postselect.tolist() != [k for k in range(n_ic_0, n_det_0) if bits0[k]]:
        mismatches += 1
    if (s.single_escape_postselect - n_ic_0).tolist() != s.suffix_postselect[0].tolist():
        mismatches += 1
    print(f'[postselect] d={d} {report} mismatches={mismatches}')
    _report('postselection', {'d': d, 'rows': report, 'mismatches': mismatches})
    _record_metrics({'lifetime_postselection_rule_mismatch_count': mismatches})
    observed = mismatches
    assert isinstance(observed, int) and observed == 0


# ── R2: record consistency (metric, shots=4, seed=0) ─────────────────────

def _survivor_first_fail(sim_factory, layers, postselected_by_group, det_offset=0):
    """Upstream-style loop: run layer by layer, track survivors per group; return first-fail layers."""
    sim = sim_factory()
    groups = {g: np.asarray(sorted(p), dtype=np.int64) for g, p in postselected_by_group.items()}
    first = {g: np.full(sim.batch_size, -1, dtype=np.int64) for g in groups}
    cur_det = det_offset
    for k, layer in enumerate(layers):
        sim.do(layer)
        if cur_det < sim.num_detectors:
            flips = sim.get_detector_flips(bit_packed=False)
            for g, idx in groups.items():
                sel = idx[(idx >= cur_det) & (idx < sim.num_detectors)]
                if len(sel):
                    fired = flips[sel, :].any(axis=0)
                    newly = fired & (first[g] < 0)
                    first[g][newly] = k + 1
            cur_det = sim.num_detectors
    return sim, first


def test_record_consistency(lifetime):
    s = lifetime
    b = s.base
    d = s._test_d
    mismatches = 0
    shots, seed = METRIC_SHOTS, METRIC_SEED
    # ── multiplex ──
    rec = s.sample_batch('multiplex', 0, shots, seed)
    rng = np.random.default_rng([seed, 0])
    sim_seed = int(rng.integers(0, 2 ** 31 - 1))
    ic_layers = circuit_to_layers(_as_circuit(b.e2e_ic_instructions))
    sim, first = _survivor_first_fail(
        lambda: stim.FlipSimulator(batch_size=shots, num_qubits=b.num_qubits, seed=sim_seed),
        ic_layers, {c: b.e2e_ic_det_per_corner[c].tolist() for c in range(N_CORNERS)})
    for c in range(N_CORNERS):
        if rec['corner_first_fail_layer'][:, c].tolist() != first[c].tolist():
            mismatches += 1
    corner_pass = np.stack([first[c] < 0 for c in range(N_CORNERS)])
    draw = rng.random((N_CORNERS, shots)) * corner_pass
    winners = np.argmax(draw, axis=0)
    escape_seeds = [int(rng.integers(0, 2 ** 31 - 1)) for _ in range(N_CORNERS)]
    any_pass = corner_pass.any(axis=0)
    if rec['winner'].tolist() != np.where(any_pass, winners, -1).tolist():
        mismatches += 1
    det_flips = sim.get_detector_flips(bit_packed=False)
    # first failing detector index consistency
    for c in range(N_CORNERS):
        idx = b.e2e_ic_det_per_corner[c]
        for sh in range(shots):
            fired = [int(i) for i in idx if det_flips[i, sh]]
            exp = fired[0] if fired else -1
            if int(rec['corner_first_fail_det'][sh, c]) != exp:
                mismatches += 1
    n_ic = b.num_e2e_ic_detectors
    for c in range(N_CORNERS):
        mask = (winners == c) & any_pass
        if not mask.any():
            continue
        sim_c = sim.copy(seed=escape_seeds[c])
        suffix_layers = circuit_to_layers(_as_circuit([b.reset_instructions[c]] + list(b.escape_instructions[c])))
        sim_c2, first_s = _survivor_first_fail(lambda: sim_c, suffix_layers,
                                               {'s': [n_ic + int(j) for j in s.suffix_postselect[c]]}, det_offset=n_ic)
        exp_layer = np.where(first_s['s'] >= 0, first_s['s'] + len(ic_layers), -1)
        if rec['escape_first_fail_layer'][mask].tolist() != exp_layer[mask].tolist():
            mismatches += 1
        n_kept, n_err, counter = b._decode_corner(sim_c2, c, mask)
        rk, re, rc = records_to_counts(rec[mask])
        if (n_kept, n_err, counter) != (rk, re, collections.Counter(rc)):
            mismatches += 1
        esc = sim_c2.get_detector_flips(bit_packed=False)[n_ic:, :]
        for sh in np.flatnonzero(mask):
            fired = [int(j) for j in s.suffix_postselect[c] if esc[j, sh]]
            exp = fired[0] if fired else -1
            if int(rec['escape_first_fail_det'][sh]) != exp:
                mismatches += 1
    # all-IC-fail attempts never run the Escape and never decode
    allfail = rec['winner'] < 0
    if (rec['decoder_ran'][allfail].any() or (rec['escape_first_fail_layer'][allfail] != -1).any()):
        mismatches += 1
    # ── single ──
    rec1 = s.sample_batch('single', 0, shots, seed)
    rng1 = np.random.default_rng([seed, 0])
    seed1 = int(rng1.integers(0, 2 ** 31 - 1))
    n0 = b.e2e_noisy_local_circuits[0]
    layers0 = circuit_to_layers(n0)
    n_ic_0 = len(b.e2e_ic_det_per_corner[0])
    sim1, first1 = _survivor_first_fail(
        lambda: stim.FlipSimulator(batch_size=shots, num_qubits=n0.num_qubits, seed=seed1),
        layers0, {'ic': list(range(n_ic_0)), 'esc': s.single_escape_postselect.tolist()})
    if rec1['corner_first_fail_layer'][:, 0].tolist() != first1['ic'].tolist():
        mismatches += 1
    passed = first1['ic'] < 0
    exp_esc = np.where(passed, first1['esc'], -1)
    if rec1['escape_first_fail_layer'].tolist() != exp_esc.tolist():
        mismatches += 1
    dets1 = sim1.get_detector_flips(bit_packed=False)
    dec0 = b.escape_decoders[0]
    keep = ~np.any(np.packbits(np.pad(dets1.T, ((0, 0), (0, dec0.num_dets - dets1.shape[0]))), axis=1, bitorder='little') & dec0._discard_mask, axis=1)
    if rec1['decoder_ran'].tolist() != keep.tolist():
        mismatches += 1
    if keep.any():
        packed = np.packbits(np.pad(dets1.T, ((0, 0), (0, dec0.num_dets - dets1.shape[0]))), axis=1, bitorder='little')[keep]
        pred, gaps = dec0._decode_batch_overwrite_last_byte(packed)
        obs = sim1.get_observable_flips(bit_packed=False)[0, keep]
        if rec1['prediction'][keep].tolist() != pred.astype(int).tolist() or rec1['actual_obs'][keep].tolist() != obs.astype(int).tolist():
            mismatches += 1
        if not np.allclose(rec1['gap'][keep], gaps):
            mismatches += 1
    print(f'[records] d={d} mux winners={rec["winner"].tolist()} decoder_ran={rec["decoder_ran"].tolist()} '
          f'single ic_pass={passed.tolist()} decoder_ran={rec1["decoder_ran"].tolist()} mismatches={mismatches}')
    _report('records', {'d': d, 'shots': shots, 'seed': seed, 'mux_winners': rec['winner'].tolist(),
                        'mux_corner_first_fail': rec['corner_first_fail_layer'].tolist(),
                        'mux_escape_first_fail': rec['escape_first_fail_layer'].tolist(),
                        'mux_gaps': [None if math.isnan(g) else g for g in rec['gap'].tolist()],
                        'single_ic_first_fail': rec1['corner_first_fail_layer'][:, 0].tolist(),
                        'single_escape_first_fail': rec1['escape_first_fail_layer'].tolist(),
                        'mismatches': mismatches})
    _record_metrics({'lifetime_record_consistency_mismatch_count': mismatches})
    observed = mismatches
    assert isinstance(observed, int) and observed == 0


# ── non-metric: reproducibility and decode equivalence ────────────────────

def test_reproducibility_64_shots(lifetime):
    s = lifetime
    a = s.sample_batch('multiplex', 3, 64, 7)
    bb = s.sample_batch('multiplex', 3, 64, 7)
    assert a.tobytes() == bb.tobytes()
    c = s.sample_batch('multiplex', 4, 64, 7)
    assert a.tobytes() != c.tobytes()
    s1 = s.sample_batch('single', 0, 64, 7)
    s2 = s.sample_batch('single', 0, 64, 7)
    assert s1.tobytes() == s2.tobytes()
    n_kept, n_err, counts = records_to_counts(a)
    print(f'[repro] d={s._test_d} 64-shot multiplex: any_pass={int((a["winner"] >= 0).sum())} kept={n_kept} errors={n_err}; '
          f'single: ic_pass={int((s1["winner"] >= 0).sum())} kept={int(s1["decoder_ran"].sum())}')
    _report('repro', {'d': s._test_d, 'mux_any_pass': int((a['winner'] >= 0).sum()), 'mux_kept': n_kept, 'mux_errors': n_err,
                      'single_ic_pass': int((s1['winner'] >= 0).sum()), 'single_kept': int(s1['decoder_ran'].sum())})


def test_decode_records_equals_decode_corner(lifetime):
    s = lifetime
    b = s.base
    sim = s.run_ic(64, 11)
    ic = s.ic_outcomes(sim)
    winners, any_pass = s.select_winners(ic['corner_pass'], np.random.default_rng(11))
    checked = 0
    for c in range(N_CORNERS):
        mask = (winners == c) & any_pass
        if not mask.any():
            continue
        sim_c = s.run_escape(sim, c)
        n_kept, n_err, counter = b._decode_corner(sim_c, c, mask)
        dec = _decode_corner_records(b, sim_c, c, mask)
        keep = dec['keep_mask']
        err = dec['prediction'] != dec['actual_obs'][keep]
        cnt = collections.Counter(f'E{round(float(g))}' if e else f'C{round(float(g))}' for g, e in zip(dec['gap'], err))
        assert (n_kept, n_err, counter) == (int(keep.sum()), int(err.sum()), cnt), c
        assert dec['gap'].dtype == np.float64
        checked += 1
    assert checked >= 1


# ── non-metric: deterministic injection table ─────────────────────────────

def _last_two_qubit_gate(insts, allowed):
    for k in range(len(insts) - 1, -1, -1):
        try:
            two = stim.gate_data(insts[k].name).is_two_qubit_gate
        except Exception:
            two = False
        if two and set(_qubits(insts[k])) & allowed:
            return k
    raise AssertionError('no two-qubit gate')


def _back_propagated(insts, start, end, allowed, x_l_qubits, n_qubits):
    unitaries = stim.Circuit()
    others = []
    for k in range(start + 1, end + 1):
        inst = insts[k]
        if inst.name in _ANNOTATIONS or inst.name in _NOISE_NAMES:
            continue
        qs = [q for q in _qubits(inst) if q in allowed]
        if not qs:
            continue
        g = stim.gate_data(inst.name)
        if g.is_unitary and g.is_single_qubit_gate:
            unitaries.append(inst.name, qs)
        else:
            others.append((inst.name, qs))
    ps = stim.PauliString(n_qubits)
    for q in x_l_qubits:
        ps[q] = 'X'
    pt = ps.before(unitaries)
    out = {i: '_XYZ'[pt[i]] for i in pt.pauli_indices()}
    assert not [n for n, qs in others if set(qs) & set(out)]
    return out


def _run_with_injection(insts, n_qubits, at_index, paulis):
    sim = stim.FlipSimulator(batch_size=1, num_qubits=n_qubits, disable_stabilizer_randomization=True)
    for k, inst in enumerate(insts):
        sim.do(inst)
        if k == at_index:
            for pauli in 'XYZ':
                mask = np.zeros((n_qubits, 1), dtype=np.bool_)
                for q, p in paulis.items():
                    if p == pauli:
                        mask[q, 0] = True
                if mask.any():
                    sim.broadcast_pauli_errors(pauli=pauli, mask=mask)
    return sim


def test_injection_table(lifetime):
    """A1 / A2 / B0 / B1 / B2-B7 / C1 / LIC with noiseless streams (batch 1 per case and corner).

    A1  Z on the apex before the last IC two-qubit gate      → corner fails in the IC
    A2  back-propagated logical P_t at T0                      → passes IC, kept, decoder error
    B0  nothing                                                → kept, no error
    B1  X_L at T1 (end of the IC prefix)                       → passes IC, kept, decoder error
    B2-B7 single Paulis at T1                                  → whichever fires a -9 boundary detector:
        escape_first_fail_layer = first hybrid-round layer, decoder not run (no re-selection)
    C1  Z on a new Escape data qubit after the first suffix TICK → escape detector fires, kept, corrected
    C2  X on the apex after the third suffix TICK (T3 of the approved table; the plan fixes only
        "C2@T3", the Pauli/qubit choice is declared here) → passes IC; a -9 boundary detector of the
        first hybrid-round layer fires, decoder not run (discard, no re-selection)
    LIC Z on an IC ancilla right before its final MX in the last IC layer → corner first-fail layer == L_ic;
        with all four corners injected the attempt is IC-all-fail with F = L_ic: E2E effective cost = L_ic
        layers (IC cost kept, no Escape), IC-only original mode = L_ic - 1.
    """
    s = lifetime
    b = s.base
    d = s._test_d
    n = b.num_qubits
    master = {i: p for p, i in b.master_q2i.items()}
    ic_nl = _noiseless(b.e2e_ic_instructions)
    esc_nl = [_noiseless(b.escape_instructions[c]) for c in range(N_CORNERS)]
    cc = make_color_code(d)
    data = sorted(cc.data_set, key=gen.complex_key)
    tile_count = collections.Counter(q for tile in cc.tiles for q in tile.data_set)
    best = max(tile_count[q] for q in data)
    interior = min((q for q in data if tile_count[q] == best), key=gen.complex_key)
    boundary = max((q for q in data if q.imag == 0), key=lambda q: q.real)
    new_data_probe = {3: 3 + 4j, 5: 5 + 7j}[d]
    rows = []

    def run_case(c, name, ic_index, ic_paulis, esc_index=None, esc_paulis=None):
        sim = _run_with_injection(ic_nl, n, ic_index, ic_paulis)
        ic = s.ic_outcomes(sim)
        row = {'corner': c, 'case': name, 'ic_first_fail_layer': int(ic['corner_first_fail_layer'][c, 0]),
               'ic_first_fail_det': int(ic['corner_first_fail_det'][c, 0]), 'corner_pass': bool(ic['corner_pass'][c, 0])}
        if ic['corner_pass'][c, 0]:
            sim_c = sim.copy()
            sim_c.do(b.reset_instructions[c])
            for k, inst in enumerate(esc_nl[c]):
                sim_c.do(inst)
                if esc_index is not None and k == esc_index:
                    for pauli in 'XYZ':
                        mask = np.zeros((n, 1), dtype=np.bool_)
                        for q, p in esc_paulis.items():
                            if p == pauli:
                                mask[q, 0] = True
                        if mask.any():
                            sim_c.broadcast_pauli_errors(pauli=pauli, mask=mask)
            out = s.escape_outcomes(sim_c, c, np.array([True]))
            row.update(escape_first_fail_layer=int(out['escape_first_fail_layer'][0]),
                       escape_first_fail_det=int(out['escape_first_fail_det'][0]), decoder_ran=bool(out['keep_mask'][0]))
            if out['keep_mask'][0]:
                row['error'] = bool(out['prediction'][0] != out['actual_obs'][0])
                row['gap'] = float(out['gap'][0])
        rows.append(row)
        return row

    L_ic = s.n_ic_layers
    lic_rows = []
    for c in range(N_CORNERS):
        cult = set(b.cult_qubits_per_corner[c])
        t0 = _last_two_qubit_gate(ic_nl, cult)
        t1 = len(ic_nl) - 1
        apex = b.master_q2i[T(c, 0)]
        x_l = {b.master_q2i[T(c, q)]: 'X' for q in data}
        p_t = _back_propagated(ic_nl, t0, t1, cult, list(x_l), n)
        r = run_case(c, 'A1', t0 - 1, {apex: 'Z'})
        assert not r['corner_pass'] and 1 <= r['ic_first_fail_layer'] <= L_ic, r
        r = run_case(c, 'A2', t0, p_t)
        assert r['corner_pass'] and r['decoder_ran'] and r['error'], r
        r = run_case(c, 'B0', t1, {})
        assert r['corner_pass'] and r['decoder_ran'] and not r['error'] and r['escape_first_fail_layer'] == -1, r
        r = run_case(c, 'B1', t1, x_l)
        assert r['corner_pass'] and r['decoder_ran'] and r['error'], r
        minus9 = None
        first_hybrid_layer = int(s.suffix_det_layer[c][s.suffix_postselect[c][0]]) if len(s.suffix_postselect[c]) else None
        for name, q, p in (('B2', apex, 'X'), ('B3', apex, 'Z'), ('B4', b.master_q2i[T(c, interior)], 'X'),
                           ('B5', b.master_q2i[T(c, interior)], 'Z'), ('B6', b.master_q2i[T(c, boundary)], 'X'),
                           ('B7', b.master_q2i[T(c, boundary)], 'Z')):
            r = run_case(c, name, t1, {q: p})
            assert r['corner_pass'], r
            if not r['decoder_ran'] and minus9 is None:
                minus9 = r
        assert minus9 is not None, 'no B case fired a postselected (-9 boundary) suffix detector'
        assert minus9['escape_first_fail_layer'] == first_hybrid_layer, (minus9, first_hybrid_layer)
        assert minus9['escape_first_fail_det'] in set(s.suffix_postselect[c].tolist())
        # C1: Z on a new escape data qubit after the first suffix TICK
        first_tick = next(k for k, inst in enumerate(esc_nl[c]) if inst.name == 'TICK')
        r = run_case(c, 'C1', t1, {}, esc_index=first_tick, esc_paulis={b.master_q2i[T(c, new_data_probe)]: 'Z'})
        assert r['corner_pass'] and r['decoder_ran'] and not r['error'], r
        # C2: X on the apex (a colour-code data qubit of the winner) at T3 = after the third suffix TICK,
        # i.e. after the loser reset and the Escape's new-qubit initialisation, before the first
        # hybrid-round detectors.  Expected response (same mechanism as the -9 B cases, but injected
        # during the Escape): the IC verdict is untouched (corner passes); the X anticommutes with
        # the Z-type colour stabilizers containing the apex, whose first-round comparison with the
        # IC's final measurement is a -9 boundary detector fused with the IC flow; it fires in the
        # first hybrid-round layer, the shot is discarded by the postselection rule and the decoder
        # never runs (no re-selection).  The detector coordinate is read independently from N_c.
        ticks = [k for k, inst in enumerate(esc_nl[c]) if inst.name == 'TICK']
        assert len(ticks) >= 3, len(ticks)
        r = run_case(c, 'C2', t1, {}, esc_index=ticks[2], esc_paulis={apex: 'X'})
        assert r['corner_pass'] and not r['decoder_ran'], r
        assert r['escape_first_fail_layer'] == first_hybrid_layer, (r, first_hybrid_layer)
        j = r['escape_first_fail_det']
        assert j in set(s.suffix_postselect[c].tolist()), r
        co = b.e2e_noisy_local_circuits[c].get_detector_coordinates()[len(b.e2e_ic_det_per_corner[c]) + j]
        assert co[-1] == -9, (r, co)
        # LIC: Z on an IC ancilla right before its final MX in the last IC layer
        last_layer_start = sum(len(l) for l in s.ic_layers[:-1])
        mx_idx = next(k for k in range(len(ic_nl) - 1, -1, -1)
                      if ic_nl[k].name == 'MX' and set(_qubits(ic_nl[k])) & cult)
        anc = next(q for q in _qubits(ic_nl[mx_idx]) if q in cult)
        r = run_case(c, 'LIC', mx_idx - 1, {anc: 'Z'})
        assert not r['corner_pass'] and r['ic_first_fail_layer'] == L_ic, (r, L_ic)
        assert r['ic_first_fail_det'] in set(s.ic_postselect[c].tolist())
        assert int(s.ic_det_layer[r['ic_first_fail_det']]) == L_ic
        lic_rows.append((mx_idx - 1, anc))
    # LIC on all four corners at once: IC-all-fail attempt with F = L_ic
    sim = stim.FlipSimulator(batch_size=1, num_qubits=n, disable_stabilizer_randomization=True)
    by_index = collections.defaultdict(list)
    for idx, anc in lic_rows:
        by_index[idx].append(anc)
    for k, inst in enumerate(ic_nl):
        sim.do(inst)
        if k in by_index:
            mask = np.zeros((n, 1), dtype=np.bool_)
            for anc in by_index[k]:
                mask[anc, 0] = True
            sim.broadcast_pauli_errors(pauli='Z', mask=mask)
    ic = s.ic_outcomes(sim)
    assert (ic['corner_first_fail_layer'][:, 0] == L_ic).all()
    cff = np.where(ic['corner_first_fail_layer'] < 0, L_ic + 1, ic['corner_first_fail_layer'])
    any_pass, att = lc.attempt_first_fail_ic(cff, L_ic)
    assert not any_pass[0] and att[0] == L_ic
    e2e_eff = lc.effective_first_fail(int(att[0]), s.n_layers, kept=False)
    ic_eff = lc.effective_first_fail(int(att[0]), L_ic, kept=False)
    assert e2e_eff == L_ic and ic_eff == L_ic - 1
    assert lc.per_shot_cost(e2e_eff, s.qs_branch[0]) == sum(s.qs_ic[:L_ic])
    print(f'[inject] d={d} {len(rows)} cases; LIC all-fail: F={att[0]} e2e_eff={e2e_eff} ic_only_eff={ic_eff}')
    _report('injection', {'d': d, 'rows': rows, 'lic_all_fail': {'F': int(att[0]), 'e2e_eff': e2e_eff, 'ic_only_eff': ic_eff}})


# ── R3/R4: single circuit and static map ──────────────────────────────────

def test_single_is_corner0_connected_circuit(lifetime):
    s = lifetime
    b = s.base
    assert s.single_circuit == b.e2e_noisy_local_circuits[0]
    assert s.n_single_layers == s.n_layers
    assert len(s.single_ic_postselect) == len(b.e2e_ic_det_per_corner[0])
    # per-layer measurement counts of N_0 == corner-0 branch (IC part restricted to corner 0 + suffix)
    master = {i: p for p, i in b.master_q2i.items()}
    local_pos = {i: canon(complex(v[0], v[1])) for i, v in s.single_circuit.get_final_qubit_coordinates().items()}
    n0 = [m for m, _ in _layer_facts(s.single_layers, local_pos)]
    corner0 = _corner_ic_positions(s._test_d, 0)
    branch = [m for m, _ in _layer_facts(s.ic_layers, master, corner0)] + [m for m, _ in _layer_facts(s.suffix_layers[0], master)]
    assert n0 == branch


def test_static_map_layout_matches_ic_packing(lifetime):
    s = lifetime
    b = s.base
    d = s._test_d
    sm = s.static_map()
    layout = sm['layout']
    assert layout['layout'] == 'paper' and layout['shift_xy'] == [0.0, 0.0]
    for c in range(N_CORNERS):
        sites = {canon(complex(*p)) for p in layout['ic_placement']['corners'][c]['sites_xy']}
        assert sites == set(_corner_ic_positions(d, c)), c
        assert layout['corner_tips_xy'][c] == [T(c, 0).real, T(c, 0).imag]
        mat = layout['corner_linear_matrices_xy'][c]
        for q in (1, 1j, 2 + 3j):
            lin = T(c, q) - T(c, 0)
            assert [mat[0][0] * q.real + mat[0][1] * q.imag, mat[1][0] * q.real + mat[1][1] * q.imag] == [lin.real, lin.imag]
    assert not any(c['contained_in_data_square'] for c in layout['ic_placement']['corners'])
    qs = sm['multiplex']['qs_ic']
    assert all(qs[k] <= qs[k + 1] for k in range(len(qs) - 1))
    for c in range(N_CORNERS):
        branch = sm['multiplex']['qs_branch'][c]
        assert branch[:len(qs)] == qs and all(branch[k] <= branch[k + 1] for k in range(len(branch) - 1))
        assert sum(len(x) for x in sm['multiplex']['N_k_ic_xy']) + sum(len(x) for x in sm['multiplex']['N_k_suffix_xy'][c]) == branch[-1]
    assert sm['time_raw']['device_time_model'] is None and sm['time_raw']['undecided_time_items']
    assert len(sm['multiplex']['ic_detectors']) == b.num_e2e_ic_detectors
    assert all(len(row['measurements']) >= 1 for row in sm['multiplex']['ic_detectors'])
    assert sm['hashes']['single_circuit'] == sm['hashes']['local_noisy_circuits'][0]
    print(f"[static] d={d} qs_ic_final={qs[-1]} branch_final={[q[-1] for q in sm['multiplex']['qs_branch']]} "
          f"ic_ticks={sm['multiplex']['ic_ticks']} suffix_ticks={sm['multiplex']['suffix_ticks']}")


# ── R5/R6: store round trip (metric) ──────────────────────────────────────

def test_store_roundtrip(lifetime, tmp_path):
    s = lifetime
    d = s._test_d
    problems: list[str] = []

    def check(ok: bool, label: str) -> None:
        if not ok:
            problems.append(label)

    cfg = store.RunConfig(dcolor=d, mode='multiplex', shots=4, base_seed=0, batch_size=2, shots_per_file=2,
                          gap_thresholds=(0, 5, 10))
    a_dir = tmp_path / 'A'
    summary = store.run(s, cfg, a_dir)
    manifest, static, records, progress = store.load_records(a_dir)
    check(len(progress['parts']) == 2 and len(records) == 4, 'parts/records count')
    again = store.analyze(a_dir)
    stored = json.loads((a_dir / store.SUMMARY).read_text())
    check(json.loads(json.dumps(again, default=store._default, sort_keys=True)) == stored, 'analyze == stored summary')
    check(manifest['device_time_model'] is None and manifest['representative_gap_threshold'] is None, 'undecided fields')
    check(manifest['upstream_reference']['sha256'] == lc.UPSTREAM_SHA256, 'upstream reference')
    # records == direct sampling (same seeds, batch order)
    direct = np.concatenate([s.sample_batch('multiplex', 0, 2, 0), s.sample_batch('multiplex', 1, 2, 0)])
    check(direct.tobytes() == records.tobytes(), 'records == direct sampling')
    # file split invariance
    cfg_b = store.RunConfig(**{**cfg.to_json(), 'shots_per_file': 4, 'gap_thresholds': cfg.gap_thresholds, 'r_growing': None})
    store.run(s, cfg_b, tmp_path / 'B')
    _, _, rec_b, prog_b = store.load_records(tmp_path / 'B')
    check(rec_b.tobytes() == records.tobytes() and len(prog_b['parts']) == 1, 'file split invariance')
    # single mode round trip
    cfg_s = store.RunConfig(dcolor=d, mode='single', shots=4, base_seed=0, batch_size=2, shots_per_file=2, gap_thresholds=(0, 5))
    sum_s = store.run(s, cfg_s, tmp_path / 'S')
    _, _, rec_s, _ = store.load_records(tmp_path / 'S')
    check(rec_s.dtype.descr == record_dtype(1).descr and sum_s['mode'] == 'single' and len(rec_s) == 4, 'single round trip')
    direct_s = np.concatenate([s.sample_batch('single', 0, 2, 0), s.sample_batch('single', 1, 2, 0)])
    check(direct_s.tobytes() == rec_s.tobytes(), 'single records == direct sampling')
    # resume: orphan part adopted; orphan removed → regenerated identically
    c_dir = tmp_path / 'C'
    shutil.copytree(a_dir, c_dir)
    prog = json.loads((c_dir / store.PROGRESS).read_text())
    prog['parts'] = prog['parts'][:1]
    (c_dir / store.PROGRESS).write_text(json.dumps(prog))
    store.run(s, cfg, c_dir)
    prog_c = json.loads((c_dir / store.PROGRESS).read_text())
    check(len(prog_c['parts']) == 2 and any(e['action'] == 'adopted' for e in prog_c['recovery_log']), 'orphan adopted')
    _, _, rec_c, _ = store.load_records(c_dir)
    check(rec_c.tobytes() == records.tobytes(), 'records after adoption')
    d_dir = tmp_path / 'D'
    shutil.copytree(a_dir, d_dir)
    prog = json.loads((d_dir / store.PROGRESS).read_text())
    prog['parts'] = prog['parts'][:1]
    (d_dir / store.PROGRESS).write_text(json.dumps(prog))
    (d_dir / store.BATCH_DIR / store.part_name(1)).unlink()
    store.run(s, cfg, d_dir)
    _, _, rec_d, _ = store.load_records(d_dir)
    check(rec_d.tobytes() == records.tobytes(), 'records after regeneration')
    # rejections
    rejected = []
    try:
        store.run(s, store.RunConfig(**{**cfg.to_json(), 'base_seed': 1, 'gap_thresholds': cfg.gap_thresholds, 'r_growing': None}), a_dir)
    except store.ResumeRejected:
        rejected.append('other config')
    try:
        store.run(s, cfg, a_dir, resume=False)
    except store.ResumeRejected:
        rejected.append('resume=False')
    e_dir = tmp_path / 'E'
    shutil.copytree(a_dir, e_dir)
    m = json.loads((e_dir / store.MANIFEST).read_text())
    m['hashes']['ic_merged_instructions'] = '0' * 64
    (e_dir / store.MANIFEST).write_text(json.dumps(m))
    try:
        store.run(s, cfg, e_dir)
    except store.ResumeRejected:
        rejected.append('altered manifest hash')
    f_dir = tmp_path / 'F'
    shutil.copytree(a_dir, f_dir)
    part = f_dir / store.BATCH_DIR / store.part_name(0)
    part.write_bytes(part.read_bytes() + b'\x00')
    try:
        store.run(s, cfg, f_dir)
    except store.ResumeRejected:
        rejected.append('altered part (resume)')
    try:
        store.load_records(f_dir)
    except ValueError:
        rejected.append('altered part (load)')
    g_dir = tmp_path / 'G'
    g_dir.mkdir()
    (g_dir / 'stray.txt').write_text('x')
    try:
        store.run(s, cfg, g_dir)
    except store.ResumeRejected:
        rejected.append('non-empty foreign dir')
    try:
        store.RunConfig(dcolor=d, mode='multiplex', shots=4, layout='inset15')
    except ValueError:
        rejected.append('unsupported layout')
    try:
        store.RunConfig(dcolor=d, mode='multiplex', shots=4, batch_size=3, shots_per_file=4)
    except ValueError:
        rejected.append('shots_per_file not a batch multiple')
    check(len(rejected) == 8, f'rejections: {rejected}')

    def snapshot(directory: Path) -> dict[str, str]:
        return {str(p.relative_to(directory)): store._sha256(p) for p in sorted(directory.rglob('*')) if p.is_file()}

    # F37: a configuration whose generation parameters differ from the sampler that would produce the
    # records is rejected before anything is built or written (new directory stays absent, an existing
    # run stays byte-identical); the manifest can never pair a config with foreign sampler params
    f37 = []
    for kw in ({'noise_strength': 5e-4}, {'r_end': R_END - 1}, {'r_growing': d + 1}, {'basis': 'X'},
               {'dsurface': 13}, {'inject_style': 'degenerate'}):
        bad = store.RunConfig(**{**cfg.to_json(), 'gap_thresholds': cfg.gap_thresholds, **kw})
        new_dir = tmp_path / f'F37-{list(kw)[0]}'
        try:
            store.run(s, bad, new_dir)
            check(False, f'mismatched config accepted: {kw}')
        except store.SamplerConfigMismatch as ex:
            f37.append(list(kw)[0])
            check(list(kw)[0] in str(ex) and 'sampler parameters differ' in str(ex), f'F37 message: {ex}')
        check(not new_dir.exists(), f'F37 wrote into a new directory: {kw}')
        try:
            store.build_manifest(s, bad)
            check(False, f'manifest built for a mismatched config: {kw}')
        except store.SamplerConfigMismatch:
            pass
    before = snapshot(a_dir)
    try:
        store.run(s, store.RunConfig(**{**cfg.to_json(), 'gap_thresholds': cfg.gap_thresholds, 'noise_strength': 5e-4}), a_dir)
        check(False, 'mismatched config accepted on resume')
    except store.SamplerConfigMismatch:
        f37.append('resume')
    check(snapshot(a_dir) == before, 'existing run untouched after F37 rejection')
    check(f37 == ['noise_strength', 'r_end', 'r_growing', 'basis', 'dsurface', 'inject_style', 'resume'], f'F37 rejections: {f37}')
    # the matching configuration passes the same check and the stored manifest pairs config with sampler params
    store.check_sampler_config(s, cfg)
    check(all(manifest['config'][k] == manifest['sampler_params'][k] for k in store.SAMPLER_CONFIG_KEYS),
          'manifest config == sampler params on the shared keys')
    # F32: tampered static_map (qs curve) and altered/missing circuit files are rejected by analyze and resume,
    # and a rejection leaves the directory untouched
    h_dir = tmp_path / 'H'
    shutil.copytree(a_dir, h_dir)
    sm = json.loads((h_dir / store.STATIC_MAP).read_text())
    sm['multiplex']['qs_branch'][0][-1] += 1
    (h_dir / store.STATIC_MAP).write_bytes(store._json_bytes(sm))
    before = snapshot(h_dir)
    for fn, exc in ((lambda: store.analyze(h_dir), ValueError), (lambda: store.run(s, cfg, h_dir), store.ResumeRejected)):
        try:
            fn()
            check(False, 'tampered static_map accepted')
        except exc as ex:
            check('static_map' in str(ex), f'static_map rejection message: {ex}')
    check(snapshot(h_dir) == before, 'directory untouched after static_map rejection')
    i_dir = tmp_path / 'I'
    shutil.copytree(a_dir, i_dir)
    (i_dir / store.CIRCUIT_DIR / 'ic_merged.stim').write_text('TICK\n')
    (i_dir / store.CIRCUIT_DIR / 'single_N0.stim').unlink()
    before = snapshot(i_dir)
    for fn, exc in ((lambda: store.analyze(i_dir), ValueError), (lambda: store.run(s, cfg, i_dir), store.ResumeRejected)):
        try:
            fn()
            check(False, 'altered/missing circuit accepted')
        except exc as ex:
            check('circuit file' in str(ex), f'circuit rejection message: {ex}')
    check(snapshot(i_dir) == before, 'directory untouched after circuit rejection')
    # F33/F34: an orphan at an expected part name from another generation identity (same configuration)
    # is rejected, not adopted and not overwritten; a foreign file (single-mode part) likewise
    j_dir = tmp_path / 'J'
    shutil.copytree(a_dir, j_dir)
    prog = json.loads((j_dir / store.PROGRESS).read_text())
    prog['parts'] = prog['parts'][:1]
    (j_dir / store.PROGRESS).write_bytes(store._json_bytes(prog))
    orphan = j_dir / store.BATCH_DIR / store.part_name(1)
    with np.load(orphan, allow_pickle=False) as z:
        header = json.loads(str(z['header']))
        arrays = {k: z[k] for k in z.files if k != 'header'}
    header['generation_identity'] = '0' * 64            # same config, different generation identity
    buf = io.BytesIO()
    np.savez_compressed(buf, header=np.asarray(json.dumps(header, sort_keys=True)), **arrays)
    orphan.write_bytes(buf.getvalue())
    before = snapshot(j_dir)
    try:
        store.run(s, cfg, j_dir)
        check(False, 'orphan of another generation adopted')
    except store.ResumeRejected as ex:
        check('generation identity differs' in str(ex) and 'kept untouched' in str(ex), f'orphan rejection message: {ex}')
    check(snapshot(j_dir) == before, 'orphan and progress untouched after rejection')
    k_dir = tmp_path / 'K'
    shutil.copytree(a_dir, k_dir)
    prog = json.loads((k_dir / store.PROGRESS).read_text())
    prog['parts'] = prog['parts'][:1]
    (k_dir / store.PROGRESS).write_bytes(store._json_bytes(prog))
    foreign_src = tmp_path / 'S' / store.BATCH_DIR / store.part_name(1)
    (k_dir / store.BATCH_DIR / store.part_name(1)).write_bytes(foreign_src.read_bytes())
    (k_dir / store.BATCH_DIR / 'stray.npz').write_bytes(b'not a part')
    before = snapshot(k_dir)
    try:
        store.run(s, cfg, k_dir)
        check(False, 'foreign part adopted')
    except store.ResumeRejected as ex:
        check('kept untouched' in str(ex), f'foreign rejection message: {ex}')
    check(snapshot(k_dir) == before, 'foreign files and progress untouched after rejection')
    # F36: a real partial (tail) batch — shots not a multiple of batch_size
    cfg_p = store.RunConfig(dcolor=d, mode='multiplex', shots=5, base_seed=0, batch_size=2, shots_per_file=2,
                            gap_thresholds=(0, 5))
    p_dir = tmp_path / 'P'
    store.run(s, cfg_p, p_dir)
    man_p, _, rec_p, prog_p = store.load_records(p_dir)
    check(cfg_p.batches() == [(0, 0, 2), (1, 2, 4), (2, 4, 5)] and man_p['batch_policy']['tail_batch_shots'] == 1, 'tail batch layout')
    direct_p = np.concatenate([s.sample_batch('multiplex', 0, 2, 0), s.sample_batch('multiplex', 1, 2, 0),
                               s.sample_batch('multiplex', 2, 1, 0)])
    check(len(rec_p) == 5 and len(prog_p['parts']) == 3 and direct_p.tobytes() == rec_p.tobytes(), 'tail batch records == direct sampling')
    check(rec_p[:4].tobytes() == records.tobytes(), 'tail run shares the first two batches with the 4-shot run')
    q_dir = tmp_path / 'Q'
    shutil.copytree(p_dir, q_dir)
    prog = json.loads((q_dir / store.PROGRESS).read_text())
    prog['parts'] = prog['parts'][:2]
    (q_dir / store.PROGRESS).write_bytes(store._json_bytes(prog))
    (q_dir / store.BATCH_DIR / store.part_name(2)).unlink()
    store.run(s, cfg_p, q_dir)
    _, _, rec_q, prog_q = store.load_records(q_dir)
    check(rec_q.tobytes() == rec_p.tobytes() and len(prog_q['parts']) == 3, 'tail batch regenerated identically on resume')
    cfg_p4 = store.RunConfig(**{**cfg_p.to_json(), 'shots_per_file': 4, 'gap_thresholds': cfg_p.gap_thresholds, 'r_growing': None})
    store.run(s, cfg_p4, tmp_path / 'P4')
    _, _, rec_p4, prog_p4 = store.load_records(tmp_path / 'P4')
    check(rec_p4.tobytes() == rec_p.tobytes() and len(prog_p4['parts']) == 2, 'tail batch file split invariance')
    # zero-kept: a threshold above every gap gives None costs
    hi = store.analyze(a_dir, thresholds=[10 ** 6])
    row = hi['by_threshold'][str(10 ** 6)]
    check(row['kept'] == 0 and row['original_last_two_layers']['qubit_rounds_per_kept'] is None, 'zero kept → None')
    mismatches = len(problems)
    print(f"[store] d={d} parts={len(progress['parts'])} bytes/shot={summary['bytes_per_shot']} "
          f"kept@0={summary['by_threshold']['0']['kept']} rejected={rejected} problems={problems}")
    _report('store', {'d': d, 'bytes_per_shot': summary['bytes_per_shot'], 'parts': len(progress['parts']),
                      'by_threshold': summary['by_threshold'], 'ic_only': summary['ic_only'], 'rejected': rejected,
                      'part_bytes': [p['bytes'] for p in progress['parts']], 'problems': problems})
    _record_metrics({'lifetime_store_roundtrip_mismatch_count': mismatches})
    observed = mismatches
    assert isinstance(observed, int) and observed == 0, problems


# ── R8: CLI smoke (d3 only) ───────────────────────────────────────────────

@pytest.mark.parametrize('lifetime', [3], ids=['d3'], indirect=True)
def test_cli_smoke(lifetime, tmp_path, capsys):
    """Plan R8 smoke: d3 paper, shots 4, batch 2, 2 files (the d3 module sampler is reused)."""
    s = lifetime
    assert s._test_d == 3
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    try:
        import run_lifetime_cost as cli
    finally:
        sys.path.pop(0)
    assert 'run_experiment' not in sys.modules
    out = tmp_path / 'cli'
    rc = cli.main(['run', '--layout', 'paper', '--dcolor', '3', '--mode', 'multiplex', '--shots', '4', '--batch-size', '2',
                   '--shots-per-file', '2', '--out', str(out), '--seed', '0'], sampler_factory=lambda args: s)
    assert rc == 0
    assert len(list((out / store.BATCH_DIR).iterdir())) == 2
    rc = cli.main(['analyze', '--layout', 'paper', '--in', str(out)])
    assert rc == 0
    captured = capsys.readouterr().out
    assert 'representative threshold: undecided' in captured
    assert 'run_experiment' not in sys.modules
    rc = cli.main(['tip-interface'])
    assert rc == 0
    assert 'INCOMPLETE' in capsys.readouterr().out
