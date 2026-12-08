"""Lossless per-shot lifetime records for the Fig.15 cost analysis (plan R2-R4).

Layout ``'paper'`` only: the current ``SharedQubitCultivationSampler`` is used
unchanged (its connected IC→Escape construction, winner selection, loser
reset, suffix execution and decoders).  Other layouts raise explicitly; the
inward Phase-I placement has no Escape circuit yet.

Two modes
---------
* ``multiplex``: four corners on the shared patch.  Phase 1 runs the merged
  noisy IC prefix (``e2e_ic_instructions``); every corner's first failing IC
  layer / detector is recorded (ALL corner detectors are postselected, exactly
  the ``_corner_pass`` criterion).  A winner is drawn with ``_select_winners``
  (one ``random((4, batch))`` draw from the batch RNG).  Phase 2 resets the
  losers and runs the winner's suffix on a copy; the first failing suffix
  layer / detector is recorded with the decoder's postselected detector set.
  Phase 3 decodes the surviving shots with ``_decode_corner_records``
  (per-shot prediction / actual observable / float64 gap; identical selection
  and decoding to ``_decode_corner``).
* ``single``: corner 0's connected noisy circuit ``N_0``
  (``e2e_noisy_local_circuits[0]``) alone, same schedule / noise / decoder /
  postselection.  This is the fair same-condition Single of the approved plan;
  the per-corner IC marginal of the multiplex records is a different quantity
  (``corner_marginal_ic_only``) and is never presented as a Single run.

Layers
------
Upstream ``circuit_to_layers`` is applied to the executed streams: the merged
IC prefix, the per-corner ``[loser reset] + suffix`` stream and ``N_0``.  The
layer index of a detector is the index (1-based) of the layer that contains
its DETECTOR instruction; first-fail layers are therefore the upstream
``ts`` layers.  ``static_map`` records the instruction / TICK / measurement /
detector boundaries of every layer, the cumulative activated sets ``A_k`` and
the newly activated positions ``N_k`` (upstream R/RX accounting; a repeated
reset of an activated qubit adds nothing, padding never used is never
activated), per winner branch.

Seeds
-----
Batch ``i`` of a run with ``base_seed`` uses ``rng = np.random.default_rng([base_seed, i])``;
the FlipSimulator seed is ``rng.integers(2**31 - 1)``, the winner draw comes
from the same ``rng`` afterwards, followed by four per-corner Escape seeds
(``rng.integers(2**31 - 1)`` each, in corner order) used for the seeded
``sim.copy(seed=...)`` of the winner branches.  Records therefore depend on
``(base_seed, batch index, batch shot count)`` only, never on the file split.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Literal

import numpy as np
import stim

from cultiv._lifetime_cost import (
    activated_sets, circuit_to_layers, passed_sentinel, upstream_reference,
)
from cultiv._decoding._shared_qubit_sampler import (
    SharedQubitCultivationSampler, _N_CORNERS, _as_circuit,
)

Mode = Literal['single', 'multiplex']
MODES = ('single', 'multiplex')
LAYOUTS = ('paper',)
DEFAULT_BATCH_SIZE = 256
DEFAULT_GAP_THRESHOLDS = tuple(range(0, 41))


def record_dtype(n_corners: int) -> np.dtype:
    return np.dtype([
        ('corner_first_fail_layer', '<i2', (n_corners,)),   # 1-based layer; -1 = never fired (passed IC)
        ('corner_first_fail_det', '<i4', (n_corners,)),     # detector index of the first fired postselected detector; -1
        ('winner', '<i1'),                                  # winner corner; -1 if no corner passed (no Escape executed)
        ('escape_first_fail_layer', '<i2'),                 # 1-based layer in the full stream; -1 none / Escape not run
        ('escape_first_fail_det', '<i4'),                   # suffix-local (multiplex) or N_0 (single) detector index; -1
        ('decoder_ran', '?'),                               # True only if all postselected detectors were silent
        ('prediction', '<i1'),                              # decoder prediction (0/1); -1 if decoder did not run
        ('actual_obs', '<i1'),                              # actual observable flip (0/1); -1 if decoder did not run
        ('gap', '<f8'),                                     # decoder gap (dB, float64); NaN if decoder did not run
    ])


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def instructions_sha256(instructions) -> str:
    return sha256_text('\n'.join(str(i) for i in instructions))


def _layer_bounds(layers: list[stim.Circuit]) -> list[dict[str, int]]:
    """Per layer: instruction span, ticks, measurements, detectors, resets, two-qubit gates."""
    out = []
    inst_cursor = meas_cursor = det_cursor = 0
    for k, layer in enumerate(layers):
        n_inst = len(layer)
        n_meas = layer.num_measurements
        n_det = layer.num_detectors
        n_tick = sum(1 for i in layer if i.name == 'TICK')
        n_reset = sum(len(i.targets_copy()) for i in layer if i.name in ('R', 'RX'))
        n_2q = 0
        for i in layer:
            try:
                if stim.gate_data(i.name).is_two_qubit_gate and i.name not in ('DEPOLARIZE2',):
                    n_2q += len(i.targets_copy()) // 2
            except Exception:
                pass
        out.append({'layer': k + 1, 'instruction_start': inst_cursor, 'instruction_end': inst_cursor + n_inst,
                    'ticks': n_tick, 'measurement_start': meas_cursor, 'measurements': n_meas,
                    'detector_start': det_cursor, 'detectors': n_det, 'reset_targets': n_reset,
                    'two_qubit_gates': n_2q})
        inst_cursor += n_inst
        meas_cursor += n_meas
        det_cursor += n_det
    return out


def _detector_layer_map(layers: list[stim.Circuit], offset: int = 0) -> np.ndarray:
    out = []
    for k, layer in enumerate(layers):
        out.extend([k + 1 + offset] * layer.num_detectors)
    return np.asarray(out, dtype=np.int64)


def _first_fail(det_flips: np.ndarray, postselected: np.ndarray, det_layer: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(first failing layer, detector index) per shot; -1 where nothing fired."""
    n = det_flips.shape[1]
    layer = np.full(n, -1, dtype=np.int64)
    det = np.full(n, -1, dtype=np.int64)
    if len(postselected) == 0:
        return layer, det
    fired = det_flips[postselected, :]
    any_fired = fired.any(axis=0)
    first = np.argmax(fired, axis=0)
    idx = postselected[first]
    layer[any_fired] = det_layer[idx[any_fired]]
    det[any_fired] = idx[any_fired]
    return layer, det


class LifetimeCostSampler:
    """Per-shot lifetime records on top of the unchanged ``SharedQubitCultivationSampler``."""

    def __init__(self, *, dcolor: int, dsurface: int = 15, basis: str = 'Y', r_growing: int | None = None,
                 r_end: int = 5, inject_style: str = 'unitary', noise_strength: float = 1e-3,
                 layout: str = 'paper', base: SharedQubitCultivationSampler | None = None):
        if layout not in LAYOUTS:
            raise ValueError(f'layout {layout!r} has no executable Escape circuit in this phase; '
                             f'only {LAYOUTS} is supported')
        self.layout = layout
        self.params = {'dcolor': dcolor, 'dsurface': dsurface, 'basis': basis,
                       'r_growing': dcolor if r_growing is None else r_growing, 'r_end': r_end,
                       'inject_style': inject_style, 'noise_strength': noise_strength, 'layout': layout}
        self.base = base if base is not None else SharedQubitCultivationSampler(
            dcolor=dcolor, dsurface=dsurface, basis=basis, r_growing=self.params['r_growing'], r_end=r_end,
            inject_style=inject_style, noise_strength=noise_strength)
        b = self.base
        self.n_corners = _N_CORNERS

        # ── multiplex streams and layers ──
        self.ic_circuit = _as_circuit(b.e2e_ic_instructions)
        self.ic_layers = circuit_to_layers(self.ic_circuit)
        self.n_ic_layers = len(self.ic_layers)
        self.suffix_streams = [[b.reset_instructions[c]] + list(b.escape_instructions[c]) for c in range(self.n_corners)]
        self.suffix_layers = [circuit_to_layers(_as_circuit(s)) for s in self.suffix_streams]
        self.n_layers_branch = [self.n_ic_layers + len(l) for l in self.suffix_layers]
        if len(set(self.n_layers_branch)) != 1:
            raise ValueError(f'branch layer counts differ: {self.n_layers_branch}')
        self.n_layers = self.n_layers_branch[0]
        self.ic_det_layer = _detector_layer_map(self.ic_layers)
        if len(self.ic_det_layer) != b.num_e2e_ic_detectors:
            raise ValueError('IC detector/layer map size mismatch')
        self.suffix_det_layer = [_detector_layer_map(l, offset=self.n_ic_layers) for l in self.suffix_layers]
        self.ic_postselect = [np.asarray(b.e2e_ic_det_per_corner[c], dtype=np.int64) for c in range(self.n_corners)]
        self.n_ic_det_corner = [len(p) for p in self.ic_postselect]
        self.suffix_postselect = []
        for c in range(self.n_corners):
            n_ic_c = self.n_ic_det_corner[c]
            n_suf = len(self.suffix_det_layer[c])
            ps = sorted(d - n_ic_c for d in b.escape_decoders[c].postselected_detectors if n_ic_c <= d < n_ic_c + n_suf)
            self.suffix_postselect.append(np.asarray(ps, dtype=np.int64))
        # activation (upstream R/RX accounting), per branch
        self.ic_activated, self.ic_new = activated_sets(self.ic_layers)
        self.branch_activated = []
        self.branch_new = []
        for c in range(self.n_corners):
            cum, new = activated_sets(self.suffix_layers[c], initial=self.ic_activated[-1])
            self.branch_activated.append(list(self.ic_activated) + cum)
            self.branch_new.append(list(self.ic_new) + new)
        self.qs_branch = [[len(a) for a in acts] for acts in self.branch_activated]
        self.qs_ic = [len(a) for a in self.ic_activated]

        # ── single (N_0) ──
        self.single_circuit = b.e2e_noisy_local_circuits[0]
        self.single_layers = circuit_to_layers(self.single_circuit)
        self.n_single_layers = len(self.single_layers)
        self.single_det_layer = _detector_layer_map(self.single_layers)
        n_ic_0 = self.n_ic_det_corner[0]
        n_det_0 = self.single_circuit.num_detectors
        self.single_ic_postselect = np.arange(n_ic_0, dtype=np.int64)
        self.single_escape_postselect = np.asarray(
            sorted(d for d in b.escape_decoders[0].postselected_detectors if n_ic_0 <= d < n_det_0), dtype=np.int64)
        self.single_postselect = np.concatenate([self.single_ic_postselect, self.single_escape_postselect])
        self.single_activated, self.single_new = activated_sets(self.single_layers)
        self.qs_single = [len(a) for a in self.single_activated]
        self.n_single_ic_layers = int(self.single_det_layer[n_ic_0 - 1]) if n_ic_0 else 0

        # ── hashes ──
        self.hashes = {
            'ic_merged_instructions': instructions_sha256(b.e2e_ic_instructions),
            'escape_instructions': [instructions_sha256(s) for s in b.escape_instructions],
            'reset_instructions': [sha256_text(str(r)) for r in b.reset_instructions],
            'local_noisy_circuits': [sha256_text(str(c)) for c in b.e2e_noisy_local_circuits],
            'local_circuits': [sha256_text(str(c)) for c in b.e2e_local_circuits],
            'single_circuit': sha256_text(str(self.single_circuit)),
        }
        self._static_map_cache: dict[str, Any] | None = None
        self._circuit_texts_cache: dict[str, str] | None = None

    def circuit_texts(self) -> dict[str, str]:
        """Stored circuit files (name -> stim text); rendered once per sampler."""
        if self._circuit_texts_cache is None:
            b = self.base
            out = {'ic_merged.stim': str(self.ic_circuit)}
            for c in range(self.n_corners):
                out[f'suffix_with_reset_c{c}.stim'] = '\n'.join(str(i) for i in self.suffix_streams[c])
                out[f'local_noisy_N{c}.stim'] = str(b.e2e_noisy_local_circuits[c])
                out[f'local_C{c}.stim'] = str(b.e2e_local_circuits[c])
            out['single_N0.stim'] = str(self.single_circuit)
            self._circuit_texts_cache = out
        return dict(self._circuit_texts_cache)

    # ── static map (plan R4) ──────────────────────────────────────────────

    def static_map(self) -> dict[str, Any]:
        """Static layer/detector/measurement/activation map (plan R4).

        Deterministic for a sampler, so it is built once and a deep copy of the
        cached result is returned (the store serialises it on every ``run``).
        """
        if self._static_map_cache is None:
            self._static_map_cache = self._build_static_map()
        return copy.deepcopy(self._static_map_cache)

    def _build_static_map(self) -> dict[str, Any]:
        from cultiv import _ic_packing as geo
        b = self.base
        master = {i: p for p, i in b.master_q2i.items()}
        d = self.params['dcolor']

        def pos_list(indices):
            return [geo.xy(master[q]) for q in sorted(indices)]

        det_table = []
        coords = _detector_coords(self.ic_circuit)
        meas_refs = _detector_measurement_refs(self.ic_circuit)
        for det in range(b.num_e2e_ic_detectors):
            cs = coords.get(det, [])
            det_table.append({'index': det, 'corner': int(cs[5]) if len(cs) > 5 else None,
                              'coords': list(cs), 'layer': int(self.ic_det_layer[det]),
                              'measurements': meas_refs[det]})
        suffix_tables = []
        for c in range(self.n_corners):
            circ = _as_circuit(self.suffix_streams[c])
            cs_map = _detector_coords(circ)
            refs = _detector_measurement_refs(circ)
            rows = []
            for j in range(circ.num_detectors):
                cs = cs_map.get(j, [])
                rows.append({'suffix_index': j, 'nc_index': self.n_ic_det_corner[c] + j, 'coords': list(cs),
                             'layer': int(self.suffix_det_layer[c][j]), 'postselected': bool(j in set(self.suffix_postselect[c].tolist())),
                             'measurements_suffix_local': refs[j]})
            suffix_tables.append(rows)
        corner_meas = [[int(m) for m in b.e2e_ic_meas_positions[c]] for c in range(self.n_corners)]
        return {
            'schema_version': 1,
            'layout': geo.layout_metadata(d, self.layout),
            'params': self.params,
            'hashes': self.hashes,
            'upstream_reference': upstream_reference(),
            'num_qubits': b.num_qubits,
            'positions_xy': [geo.xy(master[i]) for i in range(b.num_qubits)],
            'site_roles': {
                'ic_corner': [pos_list(b.cult_qubits_per_corner[c]) for c in range(self.n_corners)],
                'escape_gate_corner': [pos_list(b.escape_gate_qubits_per_corner[c]) for c in range(self.n_corners)],
                'escape_data_corner': [[geo.xy(q) for q in sorted(b.escape_data_positions_per_corner[c], key=geo.ckey)]
                                       for c in range(self.n_corners)],
                'extra_escape_positions_corner': [[geo.xy(q) for q in sorted(b.extra_escape_positions_per_corner[c], key=geo.ckey)]
                                                  for c in range(self.n_corners)],
                'reset_targets_corner': [pos_list(t.qubit_value for t in b.reset_instructions[c].targets_copy())
                                         for c in range(self.n_corners)],
            },
            'boundary_classification': {f'{master[i].real:g},{master[i].imag:g}': geo.classify_site(master[i], d)
                                        for i in range(b.num_qubits)},
            'multiplex': {
                'n_ic_layers': self.n_ic_layers, 'n_layers': self.n_layers,
                'ic_layers': _layer_bounds(self.ic_layers),
                'suffix_layers': [_layer_bounds(l) for l in self.suffix_layers],
                'ic_measurement_positions_per_corner': corner_meas,
                'ic_detectors': det_table,
                'ic_postselected_per_corner': [p.tolist() for p in self.ic_postselect],
                'suffix_detectors': suffix_tables,
                'suffix_postselected_per_corner': [p.tolist() for p in self.suffix_postselect],
                'qs_ic': self.qs_ic,
                'qs_branch': self.qs_branch,
                'A_ic_final_xy': pos_list(self.ic_activated[-1]),
                'N_k_ic_xy': [pos_list(s) for s in self.ic_new],
                'N_k_suffix_xy': [[pos_list(s) for s in self.branch_new[c][self.n_ic_layers:]] for c in range(self.n_corners)],
                'A_final_branch_size': [len(a[-1]) for a in self.branch_activated],
                'never_activated_positions_xy': [pos_list(set(range(b.num_qubits)) - set().union(*(a[-1] for a in self.branch_activated)))],
                'ic_ticks': sum(1 for i in b.e2e_ic_instructions if i.name == 'TICK'),
                'suffix_ticks': [sum(1 for i in s if i.name == 'TICK') for s in self.suffix_streams],
            },
            'single': {
                'circuit': 'e2e_noisy_local_circuits[0] (N_0, local frame, corner 0)',
                'n_layers': self.n_single_layers, 'n_ic_layers': self.n_single_ic_layers,
                'layers': _layer_bounds(self.single_layers),
                'ic_postselected': self.single_ic_postselect.tolist(),
                'escape_postselected': self.single_escape_postselect.tolist(),
                'qs': self.qs_single,
                'ticks': self.single_circuit.num_ticks,
            },
            'policies': {
                'stage_boundary': 'IC prefix / Escape suffix split at the TICK before the first Escape gate (SharedQubitCultivationSampler)',
                'ic_selection': 'ALL detectors of a corner in the merged prefix must be silent (_corner_pass)',
                'winner': 'argmax of rng.random((4, batch)) * corner_pass (_select_winners); no re-selection',
                'escape_postselection': 'escape_decoders[c].postselected_detectors (desaturation decoder discard mask)',
                'final_selection': 'gap >= threshold for every threshold in the summary table; representative threshold undecided',
                'cost': 'upstream Fig.15 cumulative R/RX activation; original_last_two_layers default, full_rounds optional',
                'failed_attempts': 'charged for every executed layer up to the replacement rule; IC-all-fail attempts run no Escape',
            },
            'units': {'layer': 'upstream circuit_to_layers layer', 'tick': 'stim TICK', 'gap': 'decibels (float64)',
                      'cost': 'qubit x layer (upstream "qubit·rounds")'},
            'time_raw': {'event_time_unit': 'layer index and TICK count of the executed stream',
                         'device_time_model': None,
                         'undecided_time_items': ['physical gate/measurement durations', 'decoder latency',
                                                  'classical feedback / winner selection latency', 'reset-reuse latency',
                                                  'queueing policy between attempts']},
        }

    # ── composable sampling steps ─────────────────────────────────────────

    @staticmethod
    def batch_rng(base_seed: int, batch_index: int) -> np.random.Generator:
        return np.random.default_rng([int(base_seed), int(batch_index)])

    @staticmethod
    def sim_seed(rng: np.random.Generator) -> int:
        return int(rng.integers(0, 2 ** 31 - 1))

    def run_ic(self, shots: int, seed: int | None) -> stim.FlipSimulator:
        return self.base._run_ic_batch(shots, seed=seed)

    def ic_outcomes(self, sim: stim.FlipSimulator) -> dict[str, np.ndarray]:
        det_flips = sim.get_detector_flips(bit_packed=False)
        n = det_flips.shape[1]
        layer = np.full((self.n_corners, n), -1, dtype=np.int64)
        det = np.full((self.n_corners, n), -1, dtype=np.int64)
        for c in range(self.n_corners):
            layer[c], det[c] = _first_fail(det_flips, self.ic_postselect[c], self.ic_det_layer)
        corner_pass = layer < 0
        return {'corner_first_fail_layer': layer, 'corner_first_fail_det': det, 'corner_pass': corner_pass,
                'det_flips': det_flips}

    def select_winners(self, corner_pass: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        saved = self.base._winner_rng
        self.base._winner_rng = rng
        try:
            return self.base._select_winners(corner_pass)
        finally:
            self.base._winner_rng = saved

    def run_escape(self, sim: stim.FlipSimulator, c: int, seed: int | None = None) -> stim.FlipSimulator:
        """Phase 2 of ``SharedQubitCultivationSampler._run_escape_on_copy`` with a seeded copy.

        ``FlipSimulator.copy()`` reseeds the copy from a fresh random source by
        default, which would make the suffix noise irreproducible; the records
        therefore copy with an explicit per-corner seed drawn from the batch RNG.
        The executed instructions are exactly those of ``_run_escape_on_copy``:
        loser reset, optional idle-noise instruction (None in the connected
        construction), then the winner's suffix.
        """
        sim_c = sim.copy(seed=seed) if seed is not None else sim.copy()
        sim_c.do(self.base.reset_instructions[c])
        if self.base.idle_noise_inst is not None:
            sim_c.do(self.base.idle_noise_inst)
        for inst in self.base.escape_instructions[c]:
            sim_c.do(inst)
        return sim_c

    def escape_outcomes(self, sim_c: stim.FlipSimulator, c: int, c_mask: np.ndarray) -> dict[str, np.ndarray]:
        all_dets = sim_c.get_detector_flips(bit_packed=False)
        esc = all_dets[self.base.num_e2e_ic_detectors:, :][:, c_mask]
        layer, det = _first_fail(esc, self.suffix_postselect[c], self.suffix_det_layer[c])
        dec = _decode_corner_records(self.base, sim_c, c, c_mask)
        if not np.array_equal(dec['keep_mask'], layer < 0):
            raise AssertionError('postselection mask of the decoder differs from the suffix first-fail rule')
        return {'escape_first_fail_layer': layer, 'escape_first_fail_det': det, **dec}

    def single_outcomes(self, sim: stim.FlipSimulator) -> dict[str, np.ndarray]:
        det_flips = sim.get_detector_flips(bit_packed=False)
        n = det_flips.shape[1]
        ic_layer, ic_det = _first_fail(det_flips, self.single_ic_postselect, self.single_det_layer)
        esc_layer, esc_det = _first_fail(det_flips, self.single_escape_postselect, self.single_det_layer)
        dec = _decode_single_records(self.base, sim, det_flips)
        passed_ic = ic_layer < 0
        if not np.array_equal(dec['keep_mask'], passed_ic & (esc_layer < 0)):
            raise AssertionError('single postselection mask differs from the decoder discard mask')
        esc_layer = np.where(passed_ic, esc_layer, -1)
        esc_det = np.where(passed_ic, esc_det, -1)
        return {'ic_first_fail_layer': ic_layer, 'ic_first_fail_det': ic_det, 'escape_first_fail_layer': esc_layer,
                'escape_first_fail_det': esc_det, **dec}

    # ── one batch ─────────────────────────────────────────────────────────

    def sample_batch(self, mode: Mode, batch_index: int, shots: int, base_seed: int) -> np.ndarray:
        if mode not in MODES:
            raise ValueError(mode)
        rng = self.batch_rng(base_seed, batch_index)
        seed = self.sim_seed(rng)
        if mode == 'single':
            rec = np.zeros(shots, dtype=record_dtype(1))
            sim = stim.FlipSimulator(batch_size=shots, num_qubits=self.single_circuit.num_qubits, seed=seed)
            sim.do(self.single_circuit)
            out = self.single_outcomes(sim)
            rec['corner_first_fail_layer'][:, 0] = out['ic_first_fail_layer']
            rec['corner_first_fail_det'][:, 0] = out['ic_first_fail_det']
            passed = out['ic_first_fail_layer'] < 0
            rec['winner'] = np.where(passed, 0, -1)
            rec['escape_first_fail_layer'] = out['escape_first_fail_layer']
            rec['escape_first_fail_det'] = out['escape_first_fail_det']
            _fill_decoder(rec, np.ones(shots, dtype=bool), out)
            return rec
        rec = np.zeros(shots, dtype=record_dtype(self.n_corners))
        sim = self.run_ic(shots, seed)
        ic = self.ic_outcomes(sim)
        rec['corner_first_fail_layer'] = ic['corner_first_fail_layer'].T
        rec['corner_first_fail_det'] = ic['corner_first_fail_det'].T
        winners, any_pass = self.select_winners(ic['corner_pass'], rng)
        escape_seeds = [self.sim_seed(rng) for _ in range(self.n_corners)]
        rec['winner'] = np.where(any_pass, winners, -1)
        rec['escape_first_fail_layer'] = -1
        rec['escape_first_fail_det'] = -1
        rec['prediction'] = -1
        rec['actual_obs'] = -1
        rec['gap'] = np.nan
        for c in range(self.n_corners):
            c_mask = (winners == c) & any_pass
            if not c_mask.any():
                continue
            sim_c = self.run_escape(sim, c, escape_seeds[c])
            out = self.escape_outcomes(sim_c, c, c_mask)
            rec['escape_first_fail_layer'][c_mask] = out['escape_first_fail_layer']
            rec['escape_first_fail_det'][c_mask] = out['escape_first_fail_det']
            _fill_decoder(rec, c_mask, out)
        return rec


def _fill_decoder(rec: np.ndarray, mask: np.ndarray, out: dict[str, np.ndarray]) -> None:
    idx = np.flatnonzero(mask)
    keep = out['keep_mask']
    rec['decoder_ran'][idx] = keep
    pred = np.full(len(idx), -1, dtype=np.int8)
    act = np.full(len(idx), -1, dtype=np.int8)
    gap = np.full(len(idx), np.nan, dtype=np.float64)
    pred[keep] = out['prediction'].astype(np.int8)
    act[keep] = out['actual_obs'][keep].astype(np.int8)
    gap[keep] = out['gap']
    rec['prediction'][idx] = pred
    rec['actual_obs'][idx] = act
    rec['gap'][idx] = gap
    rec['prediction'][idx[~keep]] = -1


# ── decoding with per-shot records (identical selection/decoding to _decode_corner) ──

def _decode_packed(decoder, corner_dets: np.ndarray, actual_obs_raw: np.ndarray) -> dict[str, np.ndarray]:
    n_c = corner_dets.shape[0]
    N_dec = decoder.num_dets
    if corner_dets.shape[1] > N_dec:
        raise AssertionError('more detectors than the decoder expects')
    padded = np.zeros((n_c, N_dec), dtype=np.bool_)
    padded[:, :corner_dets.shape[1]] = corner_dets
    packed = np.packbits(padded, axis=1, bitorder='little')
    keep_mask = ~np.any(packed & decoder._discard_mask, axis=1)
    packed_kept = packed[keep_mask]
    if len(packed_kept) == 0:
        return {'keep_mask': keep_mask, 'prediction': np.zeros(0, dtype=bool), 'gap': np.zeros(0, dtype=np.float64),
                'actual_obs': actual_obs_raw.astype(bool)}
    predictions, gaps = decoder._decode_batch_overwrite_last_byte(packed_kept)
    return {'keep_mask': keep_mask, 'prediction': np.asarray(predictions, dtype=bool),
            'gap': np.asarray(gaps, dtype=np.float64), 'actual_obs': actual_obs_raw.astype(bool)}


def _decode_corner_records(base: SharedQubitCultivationSampler, sim_c: stim.FlipSimulator, c: int,
                           c_mask: np.ndarray) -> dict[str, np.ndarray]:
    """Per-shot version of ``SharedQubitCultivationSampler._decode_corner`` (same inputs, same mask, same decode)."""
    decoder = base.escape_decoders[c]
    all_dets = sim_c.get_detector_flips(bit_packed=False)
    ic_dets = all_dets[base.e2e_ic_det_per_corner[c], :][:, c_mask]
    if ic_dets.any():
        raise AssertionError('corner selected as winner has fired IC detectors')
    esc_dets = all_dets[base.num_e2e_ic_detectors:, :][:, c_mask]
    corner_dets = np.concatenate([ic_dets, esc_dets], axis=0).T
    actual = sim_c.get_observable_flips(bit_packed=False)[c, c_mask]
    return _decode_packed(decoder, corner_dets, actual)


def _decode_single_records(base: SharedQubitCultivationSampler, sim: stim.FlipSimulator,
                           det_flips: np.ndarray) -> dict[str, np.ndarray]:
    decoder = base.escape_decoders[0]
    actual = sim.get_observable_flips(bit_packed=False)[0, :]
    return _decode_packed(decoder, det_flips.T, actual)


def records_to_counts(rec: np.ndarray) -> tuple[int, int, dict[str, int]]:
    """(n_kept, n_errors, {'E<gap>'/'C<gap>': count}) in the convention of ``_decode_corner``."""
    import collections
    keep = rec['decoder_ran']
    n_kept = int(keep.sum())
    err = (rec['prediction'][keep] != rec['actual_obs'][keep])
    counter = collections.Counter()
    for g, e in zip(rec['gap'][keep], err):
        counter[f'E{round(float(g))}' if e else f'C{round(float(g))}'] += 1
    return n_kept, int(err.sum()), dict(counter)


# ── helpers for the static map ────────────────────────────────────────────

def _detector_coords(circuit: stim.Circuit) -> dict[int, list[float]]:
    return {k: list(v) for k, v in circuit.get_detector_coordinates().items()}


def _detector_measurement_refs(circuit: stim.Circuit) -> list[list[int]]:
    """Absolute measurement indices referenced by every DETECTOR of a flat circuit."""
    refs = []
    n = 0
    for inst in circuit.flattened():
        if inst.name == 'DETECTOR':
            refs.append([n + t.value for t in inst.targets_copy() if t.is_measurement_record_target])
        else:
            try:
                data = stim.gate_data(inst.name)
                if data.produces_measurements:
                    if inst.name == 'MPP':
                        n += len(inst.target_groups())
                    else:
                        n += len(inst.targets_copy())
            except Exception:
                pass
    return refs
