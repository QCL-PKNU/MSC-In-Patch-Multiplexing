"""R6 Φ: window-distance monotonicity in the number of waiting N_T rounds (proof: ``code/docs/outer/phi_lemma.md``).

Window family (approved P2 phenomenological model, ``_surface_finish_timeline.c_full_program``):
window(n, φ, model) = Prep_N@t0 · W^n · Body(φ), W = one N_wait tile round of N_T followed by its error slice.

δ_n  deleting the first waiting round R1 of window(n+1) gives window(n).
M    detector map window(n+1) -> window(n): D(R1) (prep vs R1) and D(R2, R1) both go to D'(R1') (XOR); every later
     detector index shifts by T (= number of N_T tiles); observables are unchanged.
Φ    mechanism map: Pauli error of the slice after R1 -> the same Pauli in the slice after the preparation; a
     measurement flip of an R1 record -> nothing; every other mechanism -> the same mechanism one slice / T records
     earlier.

Mechanical check (``check_window_pair``): for EVERY circuit-level mechanism e of window(n+1) (stim
``explain_detector_error_model_errors``, all representatives), the symptom of Φ(e) in window(n) equals M(symptom
of e).  Φ is linear and maps one mechanism to at most one, so an undetected logical error E of window(n+1) gives
an undetected logical error Φ(E) of window(n) with |Φ(E)| <= |E|: d(n) <= d(n+1); with Θ (the builder emits the
same W for every n) by induction d(k) >= d(k mod period) for the retry streams.

Premises (per cell × φ × model): Φ1 builder pin + map check for every evaluated n; Φ2 only slice Paulis and
measurement flips; Φ3 the preparation slice acts on (a superset of) the qubits of the slice after R1; Φ4 no R1
record in an observable or probe; Φ5 the R1 / R2 detectors compare adjacent rounds tile by tile; Φ6 the distance is
the minimum mechanism count of this model (no correlated / hook mechanism).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence

import stim

PERIOD = 6
BUILDER_FILES = ('cultiv/_construction/_pheno_window.py', 'cultiv/_construction/_surface_finish_timeline.py',
                 'cultiv/_construction/_surface_finish_interface.py', 'cultiv/_construction/_packed_certification.py',
                 'cultiv/_construction/_common_interface.py')


# the builder sources the proof (phi_proof_v2.md, Θ) was made for; any other bytes need a new proof
PROVEN_BUILDER_PIN = {
    'cultiv/_construction/_pheno_window.py': 'f0b637f0aaba54122d635f46e0a552aff6a60071125cdd2eb6794b0b74f0c2fd',
    'cultiv/_construction/_surface_finish_timeline.py': 'd6039041a180836f653a53e0f519ab0856c14064f9323c95b6293c531417d86d',
    'cultiv/_construction/_surface_finish_interface.py': 'f275f00d42198a9db3e331170d6adb54b6848afa0658bb67dcfe837a32dca6d4',
    'cultiv/_construction/_packed_certification.py': '2e20ad57816ae45beaf0d975c64b5c20727f0244b81fc04eb6983373ae4f29e1',
    'cultiv/_construction/_common_interface.py': 'e188d74f2a19e8e2b639ac055731b42819d7713c579c1905cc735242f3c998cb',
}
NOISE_GATES = frozenset({'X_ERROR', 'Z_ERROR'})
MEASURE_GATES = frozenset({'MPP', 'M', 'MX'})
ANNOTATIONS = frozenset({'DETECTOR', 'OBSERVABLE_INCLUDE', 'QUBIT_COORDS', 'SHIFT_COORDS'})


def builder_pin() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    return {f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in BUILDER_FILES}


def segments(circ: stim.Circuit) -> list[list[str]]:
    """Gate / noise / measurement instructions per TICK segment (annotations removed): the Θ structure."""
    out: list[list[str]] = [[]]
    for inst in circ.flattened():
        if inst.name == 'TICK':
            out.append([])
        elif inst.name not in ANNOTATIONS:
            out[-1].append(str(inst))
    return out


def theta_pair(c_n: stim.Circuit, c_n1: stim.Circuit) -> dict[str, Any]:
    """Θ for one step: window(n+1) = window(n) with one extra waiting segment W after the preparation segment, W equal
    to window(n)'s first waiting segment (n >= 1), and everything else identical instruction by instruction."""
    a, b = segments(c_n), segments(c_n1)
    probs = []
    if len(b) != len(a) + 1:
        probs.append(f'segment count {len(b)} != {len(a)} + 1')
    if a[:1] != b[:1]:
        probs.append('preparation segment differs')
    if len(a) > 1 and len(b) > 1 and b[1] != a[1]:
        probs.append('the extra waiting segment W differs from the first waiting segment of window(n)')
    if a[1:] != b[2:]:
        k = next((i for i, (x, y) in enumerate(zip(a[1:], b[2:])) if x != y), None)
        probs.append(f'segments after W differ (first at window(n) segment {None if k is None else k + 1})')
    return {'ok': not probs, 'problems': probs}


def phi1(circuits: dict[int, stim.Circuit], pin: dict[str, str] | None = None) -> dict[str, Any]:
    """Φ1: the builder is the proven one (pinned digests) and Θ holds for EVERY consecutive pair of evaluated n.
    ``pin`` (default: the digests of the builder files now) exists for the negative control."""
    pin = builder_pin() if pin is None else pin
    pin_ok = pin == PROVEN_BUILDER_PIN
    ns = sorted(circuits)
    bad = {f'{n}->{n + 1}': theta_pair(circuits[n], circuits[n + 1])['problems'] for n in ns if n + 1 in circuits}
    bad = {k: v for k, v in bad.items() if v}
    return {'ok': pin_ok and not bad, 'pin_ok': pin_ok, 'n_evaluated': ns, 'theta_failures': bad}


def phi2(circ: stim.Circuit) -> dict[str, Any]:
    """Φ2: the only noise is single-qubit X_ERROR / Z_ERROR (slice channels) and flip probabilities on MPP / M / MX;
    every circuit-level mechanism comes from such a channel, flips one qubit in that channel's basis or one
    measurement of such an instruction (no correlated / hook / two-qubit mechanism)."""
    probs = []
    for inst in circ.flattened():
        if inst.name in ANNOTATIONS or inst.name == 'TICK':
            continue
        gd = stim.gate_data(inst.name)
        if gd.is_noisy_gate and not gd.produces_measurements and inst.name not in NOISE_GATES:
            probs.append(f'noise instruction {inst.name} outside the model')
        if gd.produces_measurements and inst.gate_args_copy() and inst.name not in MEASURE_GATES:
            probs.append(f'noisy measurement {inst.name} outside the model')
    for e in circ.explain_detector_error_model_errors(reduce_to_one_representative_error=False):
        for loc in e.circuit_error_locations:
            gate = loc.instruction_targets.gate
            if loc.flipped_measurement is not None and loc.flipped_measurement.record_index is not None:
                if gate not in MEASURE_GATES or loc.flipped_pauli_product:
                    probs.append(f'measurement-flip mechanism from {gate}')
                continue
            fp = list(loc.flipped_pauli_product)
            if gate not in NOISE_GATES or len(fp) != 1 or fp[0].gate_target.pauli_type != gate[0]:
                probs.append(f'mechanism from {gate} flipping {[(t.gate_target.value, t.gate_target.pauli_type) for t in fp]}')
    return {'ok': not probs, 'problems': sorted(set(probs))[:10]}


def slice_channels(circ: stim.Circuit) -> dict[int, set[tuple[int, str, float]]]:
    out: dict[int, set] = {}
    tick = 0
    for inst in circ.flattened():
        if inst.name == 'TICK':
            tick += 1
        elif inst.name in NOISE_GATES:
            p = inst.gate_args_copy()[0]
            out.setdefault(tick, set()).update((t.value, inst.name[0], p) for t in inst.targets_copy())
    return out


def phi3(circ: stim.Circuit) -> dict[str, Any]:
    """Φ3: per channel (qubit, basis, probability) the preparation slice contains the slice after R1."""
    ch = slice_channels(circ)
    s0, s1 = ch.get(0, set()), ch.get(1, set())
    missing = sorted(s1 - s0)
    return {'ok': bool(s1) and not missing, 'missing_in_prep_slice': missing[:6], 'n_s0': len(s0), 'n_s1': len(s1)}


def wait_and_phase(b_prep_layer: int, k: int, attempt_layers: int) -> dict[str, int]:
    """n_wait(k) and φ(k) of the retry stream with k failed attempts (the draft's ``c_full_specs`` rule applied at
    the stream's own B_prep: completed N_T rounds before B_prep, and the phase B_prep mod 6)."""
    start = b_prep_layer + k * attempt_layers
    return {'b_prep': start, 'phase': start % PERIOD, 'n_wait': start // PERIOD}


def _locations(circ: stim.Circuit) -> list[tuple[tuple, tuple[int, ...], tuple[int, ...]]]:
    """(location key, detectors, observables) of every circuit-level mechanism."""
    dem = circ.detector_error_model(allow_gauge_detectors=False)
    out = []
    for e in circ.explain_detector_error_model_errors(dem_filter=None, reduce_to_one_representative_error=False):
        terms = [t.dem_target for t in e.dem_error_terms]
        dets = tuple(sorted(t.val for t in terms if t.is_relative_detector_id()))
        obs = tuple(sorted(t.val for t in terms if t.is_logical_observable_id()))
        for loc in e.circuit_error_locations:
            if loc.flipped_measurement is not None and loc.flipped_measurement.record_index is not None:
                key = ('flip', loc.flipped_measurement.record_index)
            else:
                paulis = tuple(sorted((t.gate_target.value, t.gate_target.pauli_type) for t in loc.flipped_pauli_product))
                key = ('pauli', loc.tick_offset, paulis)
            out.append((key, dets, obs))
    return out


def check_window_pair(w_n: dict[str, Any], w_n1: dict[str, Any], n_tiles: int, r1_records: Sequence[int]) -> dict[str, Any]:
    """Every mechanism of window(n+1) against Φ / M (see module docstring)."""
    T = n_tiles
    sym_n: dict[tuple, tuple] = {}
    for key, dets, obs in _locations(w_n['circuit']):
        sym_n[key] = (dets, obs)
    r1 = set(r1_records)
    probs, n_checked, kinds = [], 0, set()
    for key, dets, obs in _locations(w_n1['circuit']):
        n_checked += 1
        kinds.add(key[0])
        mapped: set[int] = set()
        for dd in dets:
            mapped ^= {dd if dd < T else dd - T}
        if key[0] == 'flip':
            if key[1] in r1:
                img = None
            else:
                img = ('flip', key[1] - T)
        else:
            tick = key[1]
            img = ('pauli', 0 if tick in (0, 1) else tick - 1, key[2])
        if img is None:
            if mapped or obs:
                probs.append(f'{key}: R1 flip maps to nothing but M(symptom) = {sorted(mapped)} obs {obs}')
            continue
        got = sym_n.get(img)
        if got is None:
            probs.append(f'{key}: image {img} is not a mechanism of window(n)')
            continue
        if tuple(sorted(mapped)) != got[0] or obs != got[1]:
            probs.append(f'{key}: symptom of Φ(e) {got} != M(symptom) {(tuple(sorted(mapped)), obs)}')
    return {'n_mechanisms_checked': n_checked, 'kinds': sorted(kinds), 'problems': probs[:10], 'n_problems': len(probs)}


def toy_windows(phase: int, model: str, n_wait: int, *, size: int = 3) -> dict[str, Any]:
    from cultiv._construction import _common_interface as ci
    from cultiv._construction import _pheno_window as pw
    from cultiv._construction import _surface_finish_interface as sfi
    from cultiv._construction import _surface_finish_timeline as sft
    p, stages, centres = sft.toy_block(size)
    layers = sft.stage_layer_counts(stages, centres)
    n = ci.rect_code(0, size - 1, size + 1, 2 * size, 'A', 'standard', name='N')
    fam = sfi.typed_seam_family(p, n, required=3)
    m = sfi.merged_code(p, n, fam['selected_band'])
    strip = sfi.seam_region(p, n)['sites']
    spec = sft.c_full_program(p, n, m, strip, p_prep=p, block_stages=stages, block_layers=layers, phase=phase, n_wait=n_wait,
                              model=model, merge_rounds=2, r_end=1, block_side=set(p.data))
    built = pw.build_window(spec['program'], final_codes=spec['final_codes'], terminal=spec['terminal'], probes=spec['probes'])
    return {'built': built, 'n_tiles': len(n.tiles), 'spec': spec}


def premises(w_n1: dict[str, Any], n_tiles: int) -> dict[str, Any]:
    """Φ2-Φ5 on window(n+1) (n+1 >= 2)."""
    b = w_n1['built']
    T = n_tiles
    recmeta = b['recmeta']
    prep_n = next(x for x in b['boundaries'] if x['kind'] == 'prep')
    r1_start = prep_n['records'][1]
    r1 = list(range(r1_start, r1_start + T))
    r2 = list(range(r1_start + T, r1_start + 2 * T))
    circ = b['circuit']
    obs_recs = set().union(*[set(cert_bits(v)) for v in b['observables'].values()]) if b['observables'] else set()
    det = b['detectors']
    d_r1 = det[:T]
    d_r2 = det[T:2 * T]
    phi5 = all(set(cert_bits(x['records'])) & set(r1) and not set(cert_bits(x['records'])) & set(r2) for x in d_r1) and \
        all(len(set(cert_bits(x['records'])) & set(r1)) >= 1 and len(set(cert_bits(x['records'])) & set(r2)) >= 1 for x in d_r2)
    return {'r1_records': r1,
            'phi2_slice_paulis_and_flips_only': phi2(circ)['ok'],
            'phi3_prep_slice_contains_r1_slice_channels': phi3(circ)['ok'],
            'phi4_r1_not_in_observables_or_probes': not (obs_recs & set(r1)) and all(
                not (set(r1) & set(v.get('records', []) if isinstance(v, dict) else [])) for v in b.get('probes', {}).values()),
            'phi5_adjacent_round_detectors': bool(phi5),
            'r1_labels': sorted({recmeta[j]['label'].split(':')[0] for j in r1})}


def cert_bits(mask: int) -> list[int]:
    return [k for k in range(int(mask).bit_length()) if mask >> k & 1]


def toy_family_check(n_values: Sequence[int] = (1, 2, 3), phases: Sequence[int] = tuple(range(PERIOD)),
                     models: Sequence[str] = ('D-glob', 'D-code')) -> dict[str, Any]:
    """Φ / M on the toy C_full family for every phase, model and n -> n+1, with Φ2-Φ5 and a distance cross-check."""
    rows = {}
    ok = True
    for model in models:
        for ph in phases:
            for nw in n_values:
                a = toy_windows(ph, model, nw)
                b = toy_windows(ph, model, nw + 1)
                pr = premises(b, b['n_tiles'])
                chk = check_window_pair(a['built'], b['built'], b['n_tiles'], pr['r1_records'])
                da = _graphlike_distance(a['built']['circuit'])
                db = _graphlike_distance(b['built']['circuit'])
                row = {'map': chk, 'premises': {k: v for k, v in pr.items() if k.startswith('phi')},
                       'r1_labels': pr['r1_labels'], 'distance_n': da, 'distance_n1': db,
                       'monotone': da is None or db is None or db >= da}
                row['ok'] = (chk['n_problems'] == 0 and all(row['premises'].values()) and row['monotone'] and chk['n_mechanisms_checked'] > 0)
                ok &= row['ok']
                rows[f'{model}/phase{ph}/n{nw}'] = row
    # Φ1: pinned builder + Θ for every consecutive n of the evaluated range (per phase / model)
    p1 = {}
    for model in models:
        for ph in phases:
            circs = {n: toy_windows(ph, model, n)['built']['circuit'] for n in range(1, THETA_N_MAX + 1)}
            p1[f'{model}/phase{ph}'] = phi1(circs)
            ok &= p1[f'{model}/phase{ph}']['ok']
    return {'rows': rows, 'phi1': p1, 'ok': ok, 'builder_pin': builder_pin()}


THETA_N_MAX = 14


def _graphlike_distance(circ: stim.Circuit) -> int | None:
    try:
        return len(circ.shortest_graphlike_error(ignore_ungraphlike_errors=True, canonicalize_circuit_errors=True))
    except ValueError:
        return None


def negative_controls() -> dict[str, bool]:
    """The map check must fail for broken families: (a) R1 records included in an observable; (b) the
    preparation slice removed (Φ3); (c) a builder whose W differs for larger n is caught by the map check."""
    out = {}
    a = toy_windows(0, 'D-glob', 1)
    b = toy_windows(0, 'D-glob', 2)
    pr = premises(b, b['n_tiles'])
    # (a) observable containing an R1 record: Φ4 fails
    bb = dict(b['built'], observables={0: sum(1 << r for r in pr['r1_records'][:1])})
    out['r1_in_observable_detected'] = not premises(dict(b, built=bb), b['n_tiles'])['phi4_r1_not_in_observables_or_probes']
    # (b) preparation slice removed: delete the X/Z errors of tick 0 in window(n+1)
    c = stim.Circuit()
    tick = 0
    for inst in b['built']['circuit'].flattened():
        if inst.name == 'TICK':
            tick += 1
        if tick == 0 and inst.name in ('X_ERROR', 'Z_ERROR'):
            continue
        c.append(inst)
    out['prep_slice_removed_detected'] = not phi3(c)['ok']
    # (b') one channel weakened (Z dropped from the preparation slice, X kept): the per-channel Φ3 still detects it
    c2 = stim.Circuit()
    tick = 0
    for inst in b['built']['circuit'].flattened():
        if inst.name == 'TICK':
            tick += 1
        if tick == 0 and inst.name == 'Z_ERROR':
            continue
        c2.append(inst)
    out['prep_slice_channel_dropped_detected'] = not phi3(c2)['ok']
    # (c) a family whose window(n+1) is NOT window(n) plus one round (a different phase): the map check fails
    other = toy_windows(3, 'D-glob', 2)
    out['different_builder_detected'] = check_window_pair(a['built'], other['built'], other['n_tiles'], pr['r1_records'])['n_problems'] > 0
    # (d) hook / correlated model: a two-qubit correlated error after a body measurement is outside Φ2
    hook = stim.Circuit()
    added = False
    for inst in b['built']['circuit'].flattened():
        hook.append(inst)
        if not added and inst.name == 'MPP' and inst.gate_args_copy():
            qs = [t.value for t in inst.targets_copy() if not t.is_combiner][:2]
            hook.append('CORRELATED_ERROR', [stim.target_x(qs[0]), stim.target_x(qs[1])], 0.001)
            added = True
    out['hook_model_detected'] = added and not phi2(hook)['ok']
    hook2 = b['built']['circuit'].copy()
    hook2.append('DEPOLARIZE2', [0, 1], 0.001)
    out['two_qubit_channel_detected'] = not phi2(hook2)['ok']
    # (e) a builder that changes only for n >= 13: the full-range Θ (n = 1..14) catches it, a short range would not
    circs = {n: toy_windows(0, 'D-glob', n)['built']['circuit'] for n in range(1, THETA_N_MAX + 1)}
    late = {n: (cc if n < 13 else _with_extra_body_error(cc)) for n, cc in circs.items()}
    out['builder_change_at_n13_detected'] = not phi1(late)['ok']
    out['short_range_would_miss_it'] = phi1({n: late[n] for n in range(1, 4)})['ok']
    short = {n: circs[n] for n in range(1, 4)}
    out['pin_mismatch_detected'] = phi1(short)['ok'] and not phi1(short, pin=dict(builder_pin(), **{BUILDER_FILES[0]: '0' * 64}))['ok']
    return out


def _with_extra_body_error(circ: stim.Circuit) -> stim.Circuit:
    """A window whose body carries one extra error channel (a builder difference)."""
    out = stim.Circuit()
    ticks = 0
    n_ticks = sum(1 for inst in circ.flattened() if inst.name == 'TICK')
    for inst in circ.flattened():
        out.append(inst)
        if inst.name == 'TICK':
            ticks += 1
            if ticks == n_ticks - 2:
                out.append('X_ERROR', [0], 0.002)
    return out
