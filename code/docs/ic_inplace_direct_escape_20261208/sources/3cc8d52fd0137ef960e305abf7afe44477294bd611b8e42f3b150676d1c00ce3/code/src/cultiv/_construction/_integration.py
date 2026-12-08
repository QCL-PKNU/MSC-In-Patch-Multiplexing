from typing import Callable, Literal

import stim

import gen
from ._color_code import make_color_code, make_color_code_grow_chunk, \
    make_chunk_color_code_superdense_cycle
from ._cultivation_stage import make_inject_and_cultivate_chunks_d3, \
    make_inject_and_cultivate_chunks_d5
from ._escape_stage import \
    make_post_escape_matchable_code, \
    make_hybrid_code_round_chunk, make_color_code_to_big_matchable_code_escape_chunks
from ._injection_stage import injection_circuit_with_rewritten_injection_rotation
from ._surface_code import make_surface_code_idle_chunk, make_surface_code


# ── 4-corner parallel cultivation ────────────────────────────────────────────
# The d=15 matchable-code space is a diamond (rotated surface code) with tips at:
#   LEFT   (0,  0)   RIGHT  (28,  0)   TOP  (14, 14)   BOTTOM (14, -14)
#
# Each corner's cultivation apex (the tip of the triangular color-code patch)
# is placed exactly on the nearest diamond tip.  Escape grows inward toward
# the diamond centre (14, 0).
#
#   0 (LEFT):   identity            → apex (0, 0)   escape: +x
#   1 (RIGHT):  mirror_x + shift    → apex (28, 0)  escape: −x
#   2 (TOP):    90° CW rotation     → apex (14, 14) escape: −y
#   3 (BOTTOM): 90° CCW rotation    → apex (14,−14) escape: +y
#
# Corner index (0-3) is encoded as coord[5] in every DETECTOR annotation so
# that samplers can identify corners unambiguously even when coordinate ranges
# overlap (e.g. for d=5 patches where rotated zones can share x/y values).


def _count_measurements(item: stim.CircuitInstruction) -> int:
    """Count the number of measurement results produced by a single instruction."""
    name = item.name
    if name in ('M', 'MX', 'MY', 'MZ', 'MR', 'MRX', 'MRY', 'MRZ'):
        return len(item.targets_copy())
    if name == 'MPP':
        # A new measurement group starts at each non-combiner target that is NOT
        # preceded by a combiner (boundary between groups) or is the first target.
        targets = item.targets_copy()
        return sum(
            1 for i, t in enumerate(targets)
            if not t.is_combiner and (i == 0 or not targets[i - 1].is_combiner)
        )
    if name in ('MXX', 'MYY', 'MZZ'):
        return len(item.targets_copy()) // 2
    return 0


def _interleave_circuits(circuits: list[stim.Circuit]) -> stim.Circuit:
    """Interleave multiple already-translated circuits at TICK boundaries.

    All circuits must have the same number of TICK-delimited blocks.
    rec[-k] references in DETECTOR and OBSERVABLE_INCLUDE are remapped to
    correctly address measurements in the combined (interleaved) stream.
    SHIFT_COORDS is emitted only once per TICK block (from circuit 0).
    """
    n = len(circuits)
    flat = [c.flattened() for c in circuits]

    def split_by_ticks(
            circuit: stim.Circuit,
    ) -> list[list[stim.CircuitInstruction]]:
        blocks: list[list[stim.CircuitInstruction]] = []
        current: list[stim.CircuitInstruction] = []
        for item in circuit:
            if item.name == 'TICK':
                blocks.append(current)
                current = []
            else:
                current.append(item)
        blocks.append(current)
        return blocks

    all_blocks = [split_by_ticks(c) for c in flat]
    n_blocks = len(all_blocks[0])
    if not all(len(b) == n_blocks for b in all_blocks):
        raise ValueError(
            f"All circuits must have the same TICK structure; "
            f"block counts = {[len(b) for b in all_blocks]}"
        )

    # Per-circuit measurement tracking for rec[-k] remapping.
    cum_meas: list[int] = [0] * n
    meas_positions: list[list[int]] = [[] for _ in range(n)]
    cum_combined: int = 0

    result = stim.Circuit()

    for block_idx in range(n_blocks):
        for circuit_idx in range(n):
            for item in all_blocks[circuit_idx][block_idx]:
                name = item.name

                # Measurement instructions — record combined positions.
                n_meas = _count_measurements(item)
                if n_meas > 0:
                    for j in range(n_meas):
                        meas_positions[circuit_idx].append(cum_combined + j)
                    cum_combined += n_meas
                    cum_meas[circuit_idx] += n_meas
                    result.append(item)
                    continue

                # DETECTOR / OBSERVABLE_INCLUDE — remap rec[-k] targets.
                if name in ('DETECTOR', 'OBSERVABLE_INCLUDE'):
                    new_targets = []
                    for t in item.targets_copy():
                        if t.is_measurement_record_target:
                            k = -t.value          # rec[-k] ⟹ t.value == −k
                            abs_c = cum_meas[circuit_idx] - k
                            combined_pos = meas_positions[circuit_idx][abs_c]
                            new_k = cum_combined - combined_pos
                            new_targets.append(stim.target_rec(-new_k))
                        else:
                            new_targets.append(t)
                    result.append(
                        stim.CircuitInstruction(name, new_targets,
                                                item.gate_args_copy())
                    )
                    continue

                # SHIFT_COORDS — emit only once (all copies are identical).
                if name == 'SHIFT_COORDS':
                    if circuit_idx == 0:
                        result.append(item)
                    continue

                # Everything else (gates, QUBIT_COORDS, …).
                result.append(item)

        if block_idx < n_blocks - 1:
            result.append(stim.CircuitInstruction('TICK', [], []))

    return result


def _translate_target(t: stim.GateTarget, qubit_offset: int) -> stim.GateTarget:
    """Shift the qubit index of *t* by *qubit_offset*; leave non-qubit targets unchanged."""
    if t.is_qubit_target:
        return stim.GateTarget(t.qubit_value + qubit_offset)
    if t.is_x_target:
        return stim.target_pauli(t.qubit_value + qubit_offset, 'X',
                                 invert=t.is_inverted_result_target)
    if t.is_y_target:
        return stim.target_pauli(t.qubit_value + qubit_offset, 'Y',
                                 invert=t.is_inverted_result_target)
    if t.is_z_target:
        return stim.target_pauli(t.qubit_value + qubit_offset, 'Z',
                                 invert=t.is_inverted_result_target)
    # rec[-k], combiner (*), sweep[k] — keep unchanged
    return t


def _translate_circuit(
        circuit: stim.Circuit,
        *,
        qubit_offset: int,
        dx: float,
        dy: float,
        obs_offset: int,
        mirror_x: bool = False,
        mirror_y: bool = False,
        x_span: float = 0.0,
        y_span: float = 0.0,
        rotate_cw90: int = 0,
) -> stim.Circuit:
    """Return a copy of *circuit* transformed to a different corner.

    Args:
        circuit:      Source circuit (may contain REPEAT blocks).
        qubit_offset: Added to every qubit index.
        dx, dy:       Added to every QUBIT_COORDS / DETECTOR spatial annotation.
        obs_offset:   Added to every OBSERVABLE_INCLUDE index.
        mirror_x:     If True, reflect x coordinates: x → x_span - x.
        mirror_y:     If True, reflect y coordinates: y → y_span - y.
        x_span:       x_min + x_max of the base circuit (for mirror axis).
        y_span:       y_min + y_max of the base circuit (for mirror axis).
        rotate_cw90:  Number of 90° clockwise rotations to apply after mirroring
                      (0=identity, 1=90°CW, 2=180°, 3=270°CW=90°CCW).
                      Transform: each 90°CW step maps (rx, ry) → (ry, −rx).

    Full transform applied to spatial coordinates (mirror first, then rotate):
        rx = (x_span − x) if mirror_x else x
        ry = (y_span − y) if mirror_y else y
        (rx, ry) rotated rotate_cw90 times by 90° CW
        final_x = rx + dx,  final_y = ry + dy

    DETECTOR annotations also receive coord[5] = obs_offset (= corner index)
    so that samplers can identify corners unambiguously even when spatial
    coordinate ranges overlap (e.g. for d=5 rotated patches).
    """
    n_rot = rotate_cw90 % 4

    def _transform_xy(x: float, y: float) -> tuple[float, float]:
        rx = (x_span - x) if mirror_x else x
        ry = (y_span - y) if mirror_y else y
        for _ in range(n_rot):
            rx, ry = ry, -rx
        return rx + dx, ry + dy

    result = stim.Circuit()
    for item in circuit:
        if isinstance(item, stim.CircuitRepeatBlock):
            translated_body = _translate_circuit(
                item.body_copy(),
                qubit_offset=qubit_offset,
                dx=dx, dy=dy,
                obs_offset=obs_offset,
                mirror_x=mirror_x, mirror_y=mirror_y,
                x_span=x_span, y_span=y_span,
                rotate_cw90=rotate_cw90,
            )
            result.append(stim.CircuitRepeatBlock(item.repeat_count, translated_body))
            continue

        name = item.name
        args = list(item.gate_args_copy())
        targets = item.targets_copy()

        if name == 'QUBIT_COORDS':
            new_targets = [stim.GateTarget(t.qubit_value + qubit_offset)
                           for t in targets]
            nx, ny = _transform_xy(args[0], args[1])
            result.append(stim.CircuitInstruction(
                name, new_targets, [nx, ny]))

        elif name == 'SHIFT_COORDS':
            # SHIFT_COORDS is cumulative.  Apply the same linear transform
            # (mirror + rotate, but NOT translate) to the spatial components.
            # In practice these circuits only shift the time coordinate
            # (index 2), so spatial components are 0 and this is a no-op.
            new_args = list(args)
            sx = new_args[0] if len(new_args) >= 1 else 0.0
            sy = new_args[1] if len(new_args) >= 2 else 0.0
            sx = -sx if mirror_x else sx
            sy = -sy if mirror_y else sy
            for _ in range(n_rot):
                sx, sy = sy, -sx
            if len(new_args) >= 1:
                new_args[0] = sx
            if len(new_args) >= 2:
                new_args[1] = sy
            result.append(stim.CircuitInstruction(name, [], new_args))

        elif name == 'DETECTOR':
            new_targets = [stim.target_rec(t.value) for t in targets]
            if len(args) >= 2:
                nx, ny = _transform_xy(args[0], args[1])
                new_args = [nx, ny] + list(args[2:])
                # Encode corner index as coord[5] for unambiguous corner
                # identification independent of spatial coordinate ranges.
                while len(new_args) < 6:
                    new_args.append(0.0)
                new_args[5] = float(obs_offset)
            else:
                new_args = list(args)
            result.append(stim.CircuitInstruction(name, new_targets, new_args))

        elif name == 'OBSERVABLE_INCLUDE':
            new_targets = [stim.target_rec(t.value) for t in targets]
            result.append(stim.CircuitInstruction(
                name, new_targets, [int(args[0]) + obs_offset]))

        elif name == 'TICK':
            result.append(stim.CircuitInstruction('TICK', [], []))

        else:
            new_targets = [_translate_target(t, qubit_offset) for t in targets]
            result.append(stim.CircuitInstruction(name, new_targets, args))

    return result


def _get_circuit_coord_span(circuit: stim.Circuit) -> tuple[float, float]:
    """Return (x_min+x_max, y_min+y_max) from QUBIT_COORDS in the circuit."""
    xs: list[float] = []
    ys: list[float] = []
    for inst in circuit.flattened():
        if inst.name == 'QUBIT_COORDS':
            a = inst.gate_args_copy()
            xs.append(a[0])
            ys.append(a[1])
    return min(xs) + max(xs), min(ys) + max(ys)


def _get_circuit_coord_bbox(circuit: stim.Circuit) -> tuple[float, float, float, float]:
    """Return (x_min, x_max, y_min, y_max) from QUBIT_COORDS in the circuit."""
    xs: list[float] = []
    ys: list[float] = []
    for inst in circuit.flattened():
        if inst.name == 'QUBIT_COORDS':
            a = inst.gate_args_copy()
            xs.append(a[0])
            ys.append(a[1])
    return min(xs), max(xs), min(ys), max(ys)


def make_escape_to_big_matchable_code_circuit(
        *,
        dcolor: int,
        dsurface: int,
        basis: Literal['X', 'Y', 'Z'],
        r_growing: int,
        r_end: int,
) -> stim.Circuit:
    chunks = make_color_code_to_big_matchable_code_escape_chunks(
        dcolor=dcolor,
        dsurface=dsurface,
        basis=basis,
        r_growing=r_growing,
        r_end=r_end,
    )
    layer_circuit = gen.LayerCircuit.from_stim_circuit(gen.compile_chunks_into_circuit(
        chunks,
        add_mpp_boundaries=True,
        flow_to_extra_coords_func=flow_to_extra_coords,
    ))
    return layer_circuit.with_locally_optimized_layers().to_stim_circuit()


def make_inject_and_cultivate_circuit(
        *,
        dcolor: int,
        inject_style: Literal['degenerate', 'bell', 'unitary'],
        basis: Literal['X', 'Y'],
) -> stim.Circuit:
    if dcolor == 3:
        inject_chunks = make_inject_and_cultivate_chunks_d3(style=inject_style)
    elif dcolor == 5:
        inject_chunks = make_inject_and_cultivate_chunks_d5(style=inject_style)
    else:
        raise NotImplementedError(f'{dcolor=}')
    layer_circuit = gen.LayerCircuit.from_stim_circuit(gen.compile_chunks_into_circuit(
        inject_chunks,
        add_mpp_boundaries=True,
        flow_to_extra_coords_func=flow_to_extra_coords,
    ))
    result = layer_circuit.with_locally_optimized_layers().to_stim_circuit()
    if basis == 'X':
        result = injection_circuit_with_rewritten_injection_rotation(result, turns=1)
    elif basis == 'Y':
        pass
    else:
        raise NotImplementedError(f'{basis=}')
    return result


def make_4corner_inject_and_cultivate_circuit(
        *,
        dcolor: int,
        inject_style: Literal['degenerate', 'bell', 'unitary'],
        basis: Literal['X', 'Y'],
) -> stim.Circuit:
    """Run injection+cultivation at all 4 diamond tips in parallel (TICK-interleaved).

    All four corners execute the same base circuit simultaneously: their
    operations are interleaved at every TICK boundary so the combined circuit
    has the same depth as a single-corner circuit.  Each corner operates on a
    disjoint qubit range and exposes one logical observable (indices 0–3).

    Rotation-based placement — apex of each triangular patch lands exactly on
    the corresponding diamond tip (d=15 rotated surface code):
        0 (LEFT):   identity            apex (0,  0) escape →+x
        1 (RIGHT):  mirror_x + shift    apex (28, 0) escape →−x
        2 (TOP):    90° CW rotation     apex (14,14) escape →−y
        3 (BOTTOM): 90° CCW rotation    apex (14,−14) escape →+y

    Corner index is encoded as coord[5] in every DETECTOR annotation so that
    samplers can identify corners unambiguously regardless of spatial overlaps.

    Post-select on cultivation detectors (extra coord index 4 == −9) to decide
    which corners succeeded.  Pick one successful corner and proceed to escape.
    If all four corners fail, discard the shot and retry.
    """
    base = make_inject_and_cultivate_circuit(
        dcolor=dcolor,
        inject_style=inject_style,
        basis=basis,
    )
    n_qubits = base.num_qubits
    x_span, y_span = _get_circuit_coord_span(base)
    _, x_max, _, _ = _get_circuit_coord_bbox(base)

    # (dx, dy, mirror_x, mirror_y, rotate_cw90)
    # Diamond tips: LEFT=(0,0), RIGHT=(28,0), TOP=(14,14), BOTTOM=(14,-14).
    # apex (x=0,y=0) in base circuit maps to diamond tip after transform+translate.
    _CORNER_CONFIGS: list[tuple[float, float, bool, bool, int]] = [
        (0.0,            0.0,   False, False, 0),  # 0: LEFT
        (28.0 - x_max,  0.0,   True,  False, 0),  # 1: RIGHT  (mirror_x)
        (14.0,           14.0,  False, False, 1),  # 2: TOP    (90° CW)
        (14.0,          -14.0,  False, False, 3),  # 3: BOTTOM (90° CCW = 270° CW)
    ]

    corner_circuits = [
        _translate_circuit(
            base,
            qubit_offset=corner_idx * n_qubits,
            dx=dx,
            dy=dy,
            obs_offset=corner_idx,
            mirror_x=mx,
            mirror_y=my,
            x_span=x_span,
            y_span=y_span,
            rotate_cw90=rot,
        )
        for corner_idx, (dx, dy, mx, my, rot) in enumerate(_CORNER_CONFIGS)
    ]
    return _interleave_circuits(corner_circuits)


def _reindex_target(t: stim.GateTarget, remap: dict[int, int]) -> stim.GateTarget:
    """Remap qubit index of *t* according to *remap*; leave non-qubit targets unchanged."""
    if t.is_qubit_target:
        return stim.GateTarget(remap[t.qubit_value])
    if t.is_x_target:
        return stim.target_pauli(remap[t.qubit_value], 'X',
                                 invert=t.is_inverted_result_target)
    if t.is_y_target:
        return stim.target_pauli(remap[t.qubit_value], 'Y',
                                 invert=t.is_inverted_result_target)
    if t.is_z_target:
        return stim.target_pauli(remap[t.qubit_value], 'Z',
                                 invert=t.is_inverted_result_target)
    return t


def _reindex_circuit(
        circuit: stim.Circuit,
        remap: dict[int, int],
) -> stim.Circuit:
    """Return a copy of *circuit* with all qubit indices remapped.

    Args:
        circuit: Source circuit (may contain REPEAT blocks).
        remap:   Mapping old_qubit_index → new_qubit_index.

    Non-qubit targets (rec[-k], combiners, sweep bits) are unchanged.
    QUBIT_COORDS, DETECTOR, OBSERVABLE_INCLUDE annotations are preserved.
    """
    result = stim.Circuit()
    for item in circuit:
        if isinstance(item, stim.CircuitRepeatBlock):
            result.append(stim.CircuitRepeatBlock(
                item.repeat_count,
                _reindex_circuit(item.body_copy(), remap),
            ))
            continue

        name = item.name
        args = item.gate_args_copy()
        targets = item.targets_copy()

        if name == 'QUBIT_COORDS':
            new_targets = [stim.GateTarget(remap[t.qubit_value]) for t in targets]
            result.append(stim.CircuitInstruction(name, new_targets, args))
        elif name in ('DETECTOR', 'OBSERVABLE_INCLUDE', 'SHIFT_COORDS', 'TICK'):
            result.append(item)
        else:
            new_targets = [_reindex_target(t, remap) for t in targets]
            result.append(stim.CircuitInstruction(name, new_targets, args))

    return result



def make_4corner_end2end_circuit(
        *,
        dcolor: int,
        dsurface: int,
        basis: Literal['X', 'Y', 'Z'],
        r_growing: int,
        r_end: int,
        inject_style: Literal['degenerate', 'bell', 'unitary'],
) -> stim.Circuit:
    """Full cultivation+escape circuit at all 4 diamond tips in parallel.

    Each corner runs the complete injection → cultivation → escape pipeline
    on a disjoint qubit range with the correct per-corner orientation.
    The four pipelines are TICK-interleaved so the combined circuit has the
    same depth as a single-corner circuit.

    Per-corner topology:
        0 (LEFT):   identity             apex (0,  0)  escape →+x  bell_dir=+1
        1 (RIGHT):  mirror x             apex (28, 0)  escape →-x  bell_dir=-1
        2 (TOP):    90° CW rotation      apex (14, 14) escape →-y  bell_dir=-1j
        3 (BOTTOM): 90° CCW rotation     apex (14,-14) escape →+y  bell_dir=+1j

    Each corner's escape circuit is built from scratch with the appropriate
    qubit_transform so that:
      - init_basis for new escape qubits uses q.imag < 0 in the ROTATED frame
        (correctly assigns X/Z basis relative to the escape direction)
      - make_hybrid_code_round_chunk uses the correct bell_dir and perp1/perp2
        offsets derived from the rotated code structure
      - injection/cultivation qubit coordinate labels are updated to match
        (gate operations remain equivalent under uniform depolarizing noise)

    Observable indices 0–3 correspond to corners LEFT, RIGHT, TOP, BOTTOM.
    Corner index is encoded as coord[5] in every DETECTOR annotation.

    Compatible samplers: BestOf4Sampler, HardwareCultivationSampler.
    """
    # Per-corner qubit_transform and position on the d=15 diamond.
    # qubit_transform: applied at gen level (changes gate operations + coords)
    # dx, dy: added via _translate_circuit (position on diamond, no rotation)
    _CORNER_SPECS: list[tuple[Callable[[complex], complex], float, float]] = [
        (lambda q: q,                          0.0,   0.0),   # 0: LEFT   identity
        (lambda q: -q.real + q.imag * 1j,     28.0,  0.0),   # 1: RIGHT  mirror_x
        (lambda q: q.imag - q.real * 1j,      14.0,  14.0),  # 2: TOP    90° CW
        (lambda q: -q.imag + q.real * 1j,     14.0, -14.0),  # 3: BOTTOM 90° CCW
    ]

    corner_circuits = []
    n_qubits = None
    for corner_idx, (qt, dx, dy) in enumerate(_CORNER_SPECS):
        base = make_end2end_cultivation_circuit(
            dcolor=dcolor,
            dsurface=dsurface,
            basis=basis,
            r_growing=r_growing,
            r_end=r_end,
            inject_style=inject_style,
            qubit_transform=qt,
            _skip_layer_optimization=True,
        )
        if n_qubits is None:
            n_qubits = base.num_qubits
        # Shift qubit indices to this corner's range; add position offset;
        # encode corner index in obs and DETECTOR coord[5].
        translated = _translate_circuit(
            base,
            qubit_offset=corner_idx * n_qubits,
            dx=dx,
            dy=dy,
            obs_offset=corner_idx,
            # No additional mirror/rotate: orientation is already baked in by qt.
        )
        corner_circuits.append(translated)

    return _interleave_circuits(corner_circuits)


def make_end2end_cultivation_circuit(
        *,
        dcolor: int,
        dsurface: int,
        basis: Literal['X', 'Y', 'Z'],
        r_growing: int,
        r_end: int,
        inject_style: Literal['degenerate', 'bell', 'unitary'],
        qubit_transform: 'Callable[[complex], complex] | None' = None,
        _skip_layer_optimization: bool = False,
) -> stim.Circuit:
    """Build a single-corner end-to-end cultivation circuit.

    Args:
        qubit_transform: Optional coordinate transform for per-corner orientation.
            Applied to ALL chunk qubit positions before compilation so that:
              - injection/cultivation chunks have updated coordinate labels
              - escape chunks use properly rotated qubit coordinates (affecting
                init_basis assignment and bell_dir in make_hybrid_code_round_chunk)
            Use:
              LEFT   (+x escape): None / identity
              RIGHT  (-x escape): lambda q: -q.real + q.imag * 1j
              TOP    (-y escape): lambda q: q.imag - q.real * 1j   (90° CW)
              BOTTOM (+y escape): lambda q: -q.imag + q.real * 1j  (90° CCW)
    """
    if dcolor == 3:
        inject_chunks = make_inject_and_cultivate_chunks_d3(style=inject_style)
    elif dcolor == 5:
        inject_chunks = make_inject_and_cultivate_chunks_d5(style=inject_style)
    else:
        raise NotImplementedError(f'{dcolor=}')

    # Apply qubit_transform to inject chunks so their qubit positions match
    # the rotated escape codes (updates q2i keys and flow complex positions).
    if qubit_transform is not None:
        inject_chunks = [c.with_transformed_coords(qubit_transform) for c in inject_chunks]

    chunks = [
        *inject_chunks,
        *make_color_code_to_big_matchable_code_escape_chunks(
            dcolor=dcolor,
            dsurface=dsurface,
            basis=basis,
            r_growing=r_growing,
            r_end=r_end,
            qubit_transform=qubit_transform,
        ),
    ]
    compiled = gen.compile_chunks_into_circuit(
        chunks,
        add_mpp_boundaries=True,
        flow_to_extra_coords_func=flow_to_extra_coords,
    )
    if _skip_layer_optimization:
        return compiled
    c = gen.LayerCircuit.from_stim_circuit(compiled)
    c = c.with_locally_optimized_layers()
    c = c.with_whole_layers_slid_as_to_merge_with_previous_layer_of_same_type(gen.ResetLayer)
    c = c.with_whole_layers_slid_as_early_as_possible_for_merge_with_same_layer(gen.InteractLayer)
    c = c.with_locally_optimized_layers()
    c = c.with_whole_measurement_layers_slid_earlier()
    return c.to_stim_circuit()


def make_idle_matchable_code_circuit(
        *,
        dcolor: int,
        dsurface: int,
        basis: Literal['X', 'Y', 'Z'],
        rounds: int,
) -> stim.Circuit:
    stable_code = make_post_escape_matchable_code(dcolor=dcolor, dsurface=dsurface)
    chunks = [
        make_hybrid_code_round_chunk(code=stable_code, obs_basis=basis) * rounds,
    ]
    layer_circuit = gen.LayerCircuit.from_stim_circuit(gen.compile_chunks_into_circuit(
        chunks,
        add_mpp_boundaries=True,
        flow_to_extra_coords_func=flow_to_extra_coords,
    ))
    return layer_circuit.with_locally_optimized_layers().to_stim_circuit()


BASIS_COLOR_TO_EXTRA_COORDS = {
    'Xr': (0, 0),
    'Xg': (1, 1),
    'Xb': (2, 2),
    'Zr': (3, 3),
    'Zg': (4, 4),
    'Zb': (5, 5),
    'X_': (0, 6),
    'Z_': (3, 7),
}


def flow_to_extra_coords(flow: gen.Flow) -> list[float]:
    colors = set()
    bases = set()
    for flag in flow.flags:
        if flag.startswith('color='):
            colors.add(flag[len('color='):])
        if flag.startswith('basis='):
            bases.add(flag[len('basis='):])

    assert 'postselect' not in flow.flags
    if 'stage=cultivation' in flow.flags or 'stage=injection' in flow.flags:
        return [-1, -9]
    if len(bases) != 1 or len(colors) > 1:
        raise NotImplementedError(f'{flow=}')

    basis, = bases
    color, = colors or '_'
    coords = list(BASIS_COLOR_TO_EXTRA_COORDS[basis + color])
    return coords



def make_escape_to_big_color_code_circuit(*, start_width: int, end_width: int, rounds: int, basis: Literal['X', 'Y', 'Z']) -> stim.Circuit:
    chunks = [
        make_color_code_grow_chunk(start_width, end_width, basis=basis),
        make_chunk_color_code_superdense_cycle(make_color_code(end_width), obs_basis=basis).time_reversed() * rounds,
    ]
    return gen.compile_chunks_into_circuit(
        chunks,
        add_mpp_boundaries=True,
        flow_to_extra_coords_func=flow_to_extra_coords,
    )


def make_surface_code_memory_circuit(*, dsurface: int, rounds: int, basis: Literal['X', 'Y', 'Z']) -> stim.Circuit:
    code = make_surface_code(width=dsurface, height=dsurface)
    init = code.with_observables_from_basis('Y').mpp_init_chunk() if basis == 'Y' else code.transversal_init_chunk(basis=basis)
    chunks = [
        init,
        make_surface_code_idle_chunk(code=code, basis=basis) * rounds,
        init.time_reversed(),
    ]
    circuit = gen.compile_chunks_into_circuit(chunks)
    circuit = gen.LayerCircuit.from_stim_circuit(circuit)
    circuit = circuit.with_locally_optimized_layers()
    return circuit.to_stim_circuit()
