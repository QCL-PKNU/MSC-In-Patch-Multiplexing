from typing import Literal, Callable

import sinter

import gen
from ._color_code import make_color_code
from ._surface_code import make_surface_code


def _find_bell_dir(code: gen.StabilizerCode) -> complex:
    """Detect the direction from X ancilla to Z ancilla in superdense tile pairs.

    In the LEFT-oriented hybrid code this is always +1 (+x direction).
    After a qubit_transform (rotation/mirror) it becomes the rotated version.
    Returns the bell direction complex number, or 1 (default LEFT) if none found.

    The correct bell pair always has a unit-length diff (one of +1, -1, +1j, -1j).
    After ablation some spurious cross-matches can tie in overlap but have a
    non-unit diff; we break ties by preferring the unit-length candidate.
    """
    superdense_flags = frozenset([
        'cycle=superdense', 'cycle=bell-flagged-Z', 'cycle=bell-flagged-X',
    ])
    z_superdense = {
        tile.measure_qubit: tile
        for tile in code.stabilizers.tiles
        if tile.basis == 'Z'
        if tile.flags & superdense_flags
    }
    for tile in code.stabilizers.tiles:
        if tile.basis == 'X' and (tile.flags & superdense_flags):
            x_data = tile.data_set
            if not x_data:
                continue
            best_m = None
            best_overlap = 0
            best_is_unit = False
            for z_m, z_tile in z_superdense.items():
                overlap = len(x_data & z_tile.data_set)
                diff = z_m - tile.measure_qubit
                is_unit = abs(diff) == 1
                if (overlap > best_overlap
                        or (overlap == best_overlap and is_unit and not best_is_unit)):
                    best_overlap = overlap
                    best_m = z_m
                    best_is_unit = is_unit
            if best_m is not None and best_overlap >= 2:
                return best_m - tile.measure_qubit
    return complex(1)  # Default: LEFT orientation


def make_hybrid_color_surface_code(
        *,
        dcolor: int,
        dsurface: int,
        obs_location: Literal['left', 'right', 'transition']
) -> gen.StabilizerCode:
    if dsurface < dcolor * 2:
        raise ValueError(f'{dsurface=} < {dcolor=} * 2')

    color_code = make_color_code(dcolor)
    surface_code = make_surface_code(dsurface, dsurface)
    bottom_left_obs_x_qubits = set()

    tiles = []
    for tile in color_code.tiles:
        if tile.basis == 'X' and len(tile.data_qubits) == 4 and 'color=b' in tile.flags:
            m = tile.measure_qubit

            # Extended blue hexagon along the bottom-right boundary of the color code.
            tiles.append(tile.with_edits(data_qubits=[
                m + d
                for d in [-1, 1j, 1 + 1j, 2, -1j, 1 - 1j]
            ]))

            # Trapezoids below the bottom-right boundary of the color code.
            m2 = m
            for k in range(int(m.real) - dcolor + 1):
                m2 += 2j
                tiles.append(gen.Tile(
                    measure_qubit=m2 + 1,
                    data_qubits=[m2 + d for d in [-1, -1j, 1j, 1 - 1j]],
                    bases='Z',
                    flags={'basis=Z', 'cycle=superdense'} | ({'color=r'} if k == 0 else set()),
                ))
                tiles.append(gen.Tile(
                    measure_qubit=m2,
                    data_qubits=[m2 + d for d in [1 - 1j, 1 + 1j, 1j, 2]],
                    bases='X',
                    flags={'basis=X', 'cycle=superdense'},
                ))

            # Boundary stabiblizers along the bottom left of the patch.
            m2 += 2j
            tiles.append(gen.Tile(
                measure_qubit=m2 + 1,
                data_qubits=[m2 + d for d in [-1j, 1 - 1j]],
                bases='Z',
                flags={'basis=Z', 'cycle=superdense'},
            ))
            tiles.append(gen.Tile(
                measure_qubit=m2,
                data_qubits=[None],
                bases='X',
                flags={'basis=X', 'cycle=superdense'},
            ))
            bottom_left_obs_x_qubits.add(m2 - 1j)
            bottom_left_obs_x_qubits.add(m2 - 1j + 1)
        elif tile.basis == 'Z' and len(tile.data_qubits) == 4 and 'color=r' in tile.flags:
            m = tile.measure_qubit - 1

            # Extended and deformed red hexagon along the top boundary of the color code.
            tiles.append(tile.with_edits(data_qubits=[
                m + d
                for d in [-1, 1j, 1 + 1j, 2, 2-1j, - 1j]
            ]))

            # Green pentagon along the top boundary of the color code.
            m2 = m + 3 - 1j
            tiles.append(gen.Tile(
                measure_qubit=m2,
                data_qubits=[m2 + d for d in [-1, 1j, 1j - 1, -1j, 1]],
                bases='X',
                flags={'basis=X', 'color=g', 'cycle=pentagon-above-color-code'},
            ))

            # Uncolored triangle along thBe top boundary of the color code.
            m3 = m2 - 2
            tiles.append(gen.Tile(
                measure_qubit=m3,
                data_qubits=[m3 + d for d in [1, -1, -1j]],
                bases='X',
                flags={'basis=X', 'cycle=triangle-above-color-code'},
            ))
        else:
            tiles.append(tile)

    used_qubits = gen.Patch(tiles).used_set
    bottom_left_obs_x_qubits |= color_code.get_observable_by_basis(0, 'X').keys()
    bottom_left_obs_x_qubits |= surface_code.get_observable_by_basis(0, 'X').keys() - used_qubits
    for tile in surface_code.tiles:
        if tile.measure_qubit not in used_qubits:
            tiles.append(tile.with_edits(flags={'cycle=shingle' if len(tile.data_set) == 4 else 'cycle=shingle-boundary', f'basis={tile.basis}'}))

    patch = gen.Patch(tiles)
    if obs_location == 'right':
        right_qubits = [
            max(group, key=lambda e: e.real)
            for group in sinter.group_by(patch.data_set, key=lambda e: e.imag).values()
        ]
        obs_x_qubits = [q for q in right_qubits if q.imag <= 0]
        obs_z_qubits = [q for q in right_qubits if q.imag >= 0]
    elif obs_location == 'left':
        obs_x_qubits = bottom_left_obs_x_qubits
        obs_z_qubits = color_code.get_observable_by_basis(0, 'Z').keys() | surface_code.get_observable_by_basis(0, 'Z').keys()
    elif obs_location == 'transition':
        prev_code = make_color_code(base_width=dcolor, obs_location='x-top-z-bottom-right')
        obs_x_qubits = prev_code.get_observable_by_basis(0, 'X').keys() | {q for q in patch.data_set if q.imag == 0 and q.real > dcolor * 2 - 2}
        obs_z_qubits = prev_code.get_observable_by_basis(0, 'Z').keys() | {q for q in patch.data_set if q.imag == -1 and q.real > dcolor * 2 - 2}
    else:
        raise NotImplementedError(f'{obs_location=}')

    obs_x = gen.PauliMap(xs=obs_x_qubits)
    obs_z = gen.PauliMap(zs=obs_z_qubits)

    return gen.StabilizerCode(
        stabilizers=patch,
        logicals=[(obs_x, obs_z)],
    )


def make_color_code_grown_into_surface_code_then_ablated_into_matchable_code_simple(
        *,
        dcolor: int,
        dsurface: int,
        desaturate: bool = True,
) -> gen.StabilizerCode:
    grown_code = make_hybrid_color_surface_code(dcolor=dcolor, dsurface=dsurface, obs_location='left')

    tiles = [
        tile
        for tile in grown_code.tiles
        if not ('color=r' in tile.flags and 'basis=X' in tile.flags)
        if not ('color=g' in tile.flags and 'basis=Z' in tile.flags)
    ]

    if desaturate:
        tiles = [
            tile.with_edits(flags=tile.flags - {'color=r', 'color=b', 'color=g'})
            for tile in tiles
        ]

    return grown_code.with_edits(stabilizers=gen.Patch(tiles))


def make_color_code_all_to_transition_reflow(code1: gen.StabilizerCode, code2: gen.StabilizerCode) -> gen.ChunkReflow:
    code1 = code1.with_observables_from_basis('Y')
    code2 = code2.with_observables_from_basis('Y')

    out2in = {}
    for tile in code1.tiles:
        ps = tile.to_data_pauli_string()
        out2in[ps] = [ps]

    start = code1.logicals[0].keyed(0)
    end = code2.logicals[0].keyed(0)
    out2in[end] = [start, *[
        tile.to_data_pauli_string()
        for tile in code1.tiles
        if ('color=g' in tile.flags and 'basis=X' in tile.flags) or ('color=r' in tile.flags and 'basis=Z' in tile.flags)
    ]]

    return gen.ChunkReflow(out2in=out2in)


def make_color_code_to_big_matchable_code_escape_chunks(
        *,
        dcolor: int,
        dsurface: int,
        basis: Literal['X', 'Y', 'Z'],
        r_growing: int,
        r_end: int,
        qubit_transform: Callable[[complex], complex] | None = None,
) -> list[gen.Chunk | gen.ChunkReflow | gen.ChunkLoop]:
    """Build escape chunks from the color code into the big matchable code.

    Args:
        qubit_transform: Optional coordinate transform applied to all code qubit
            positions before building chunks.  Use this to build per-corner escape
            circuits with the correct orientation:
              LEFT   (+x escape): None / identity
              RIGHT  (-x escape): lambda q: -q.real + q.imag * 1j
              TOP    (-y escape): lambda q: q.imag - q.real * 1j  (90° CW)
              BOTTOM (+y escape): lambda q: -q.imag + q.real * 1j (90° CCW)
            The ``init_basis`` assignment for new escape qubits
            (``'XZ'[q.imag < 0]``) is evaluated after the transform, so it
            automatically adapts to the rotated geometry.
    """
    assert r_growing > 0
    assert dcolor % 2 == 1
    assert dsurface >= dcolor * 2

    if qubit_transform is None:
        qt = lambda q: q
    else:
        qt = qubit_transform

    code1a = make_color_code(dcolor, obs_location='all').with_transformed_coords(qt)
    code1b = make_color_code(dcolor, obs_location='x-top-z-bottom-right').with_transformed_coords(qt)
    code2a = make_hybrid_color_surface_code(dcolor=dcolor, dsurface=dsurface, obs_location='transition').with_transformed_coords(qt)
    code2b = make_hybrid_color_surface_code(dcolor=dcolor, dsurface=dsurface, obs_location='right').with_transformed_coords(qt)
    code3 = make_post_escape_matchable_code(dcolor=dcolor, dsurface=dsurface).with_transformed_coords(qt)

    return [
        make_color_code_all_to_transition_reflow(code1a, code1b),
        make_color_code_to_growing_code_chunk(start_code=code1b, end_code=code2a, obs_basis=basis, qubit_transform=qt),
        make_hybrid_code_round_chunk(prev_code=code2a, code=code2b, obs_basis=basis, qubit_transform=qt),
        make_hybrid_code_round_chunk(code=code2b, obs_basis=basis, qubit_transform=qt) * (r_growing - 1),
        make_hybrid_code_round_chunk(prev_code=code2b, code=code3, obs_basis=basis, qubit_transform=qt),
        make_hybrid_code_round_chunk(code=code3, obs_basis=basis, qubit_transform=qt) * r_end,
    ]


def make_color_code_grown_into_surface_code_then_ablated_into_matchable_code_full_edges(
        *,
        dcolor: int,
        dsurface: int,
        desaturate: bool = True,
) -> gen.StabilizerCode:
    grown_code = make_hybrid_color_surface_code(dcolor=dcolor, dsurface=dsurface, obs_location='left')

    tiles = [
        tile
        for tile in grown_code.tiles
        if not ('color=r' in tile.flags and 'basis=X' in tile.flags)
        if not ('color=g' in tile.flags and 'basis=Z' in tile.flags)
        if not ('color=b' in tile.flags and 'basis=Z' in tile.flags)
    ]

    remove_z = set()
    for tile in grown_code.tiles:
        if 'color=g' in tile.flags and 'basis=X' in tile.flags and len(tile.data_set) in [4, 6]:
            m = tile.measure_qubit
            edges = [(m - 1, m - 1j), (m + 2, m + 1 - 1j)]
            if len(tile.data_set) == 4:
                edges.append((m - 1j, m + 1 + 1j))
            for a, b in edges:
                if a in grown_code.data_set and b in grown_code.data_set:
                    remove_z.add(a)
                    remove_z.add(b)
                    tiles.append(gen.Tile(
                        data_qubits=[a, b],
                        bases='Z',
                        measure_qubit=a,
                        flags={'basis=Z', 'color=r'},
                    ))
        if 'color=b' in tile.flags and 'basis=X' in tile.flags and len(tile.data_set) in [4, 6]:
            m = tile.measure_qubit
            edges = [(m - 1j, m + 1 - 1j)]
            for a, b in edges:
                if a in grown_code.data_set and b in grown_code.data_set:
                    remove_z.add(a)
                    remove_z.add(b)
                    tiles.append(gen.Tile(
                        data_qubits=[a, b],
                        bases='Z',
                        measure_qubit=a,
                        flags={'basis=Z', 'color=r'},
                    ))

    if desaturate:
        tiles = [
            tile.with_edits(flags=tile.flags - {'color=r', 'color=b', 'color=g'})
            for tile in tiles
        ]

    remove_z.clear()
    return grown_code.with_edits(
        stabilizers=gen.Patch(tiles),
        logicals=[
            (grown_code.logicals[0][0], gen.PauliMap(zs=grown_code.logicals[0][1].keys() - remove_z)),
        ]
    )


def make_post_escape_matchable_code(
        *,
        dcolor: int,
        dsurface: int,
        desaturate: bool = True,
) -> gen.StabilizerCode:
    grown_code = make_hybrid_color_surface_code(
        dcolor=dcolor,
        dsurface=dsurface,
        obs_location='right',
    )

    tiles = []

    left_boundary_greens = {
        tile.measure_qubit
        for tile in grown_code.tiles
        if tile.basis == 'Z'
        if 'color=g' in tile.flags
        if len(tile.data_qubits) == 4
    }

    near_left_boundary_blues = {
        tile.measure_qubit
        for tile in grown_code.tiles
        if tile.basis == 'Z'
        if 'color=b' in tile.flags
        if tile.measure_qubit - 2 + 1j in left_boundary_greens
    }

    bottom_blues = {
        tile.measure_qubit
        for tile in grown_code.tiles
        if tile.basis == 'Z'
        if 'color=b' in tile.flags
        if len(tile.data_qubits) == 4
    }

    near_bottom_greens = {
        tile.measure_qubit
        for tile in grown_code.tiles
        if tile.basis == 'Z'
        if 'color=g' in tile.flags
        if tile.measure_qubit - 1j + 2 in bottom_blues
    }

    near_left_boundary_greens = {
        tile.measure_qubit
        for tile in grown_code.tiles
        if tile.basis == 'Z'
        if 'color=g' in tile.flags
        if len(tile.data_qubits) == 6
        if tile.measure_qubit + 2j in near_left_boundary_blues
        if tile.measure_qubit not in near_bottom_greens
    }

    for tile in grown_code.tiles:
        m = tile.measure_qubit
        if m in near_left_boundary_greens:
            tiles.append(tile.with_edits(
                data_qubits=[m + 1j, m - 1 + 1j],
                flags=tile.flags ^ {'lost-to-transition'},
            ))
        elif m in left_boundary_greens:
            # Split into two-body operators.
            extra_flags = {'cycle=superdense-boundary-edge', 'cycle=superdense'}
            tiles.append(tile.with_edits(
                measure_qubit=m - 1 + 1j,
                data_qubits=[m + 1j, m - 1 - 1j],
                flags=tile.flags ^ extra_flags
            ))
            tiles.append(tile.with_edits(
                data_qubits=[m + 1, m - 1j],
            ))
        elif m in near_left_boundary_blues or m in bottom_blues:
            dropped = {m - 2, m - 1 + 1j}
            if m - 2j in near_left_boundary_greens:
                dropped |= {m - 1j, m - 1 - 1j}
            tiles.append(tile.with_edits(
                data_qubits=set(tile.data_qubits) ^ dropped,
                flags=tile.flags,
            ))
        elif m in near_bottom_greens:
            extra_flags = {'lost-to-transition'}
            if m - 4 in left_boundary_greens and len(grown_code.stabilizers.m2tile[m - 3j - 2].data_set) != 5:
                extra_flags.clear()
            tiles.append(tile.with_edits(
                data_qubits=[m + 1, m - 1j],
                flags=tile.flags ^ extra_flags,
            ))
        elif 'color=r' in tile.flags:
            # Drop the red X stabilizers.
            if tile.basis == 'X':
                tile = tile.with_edits(data_qubits=[None])
            tiles.append(tile.with_edits(flags=tile.flags ^ {'cycle=bell-flagged-Z', 'cycle=superdense'}))
        elif 'color=g' in tile.flags and len(tile.data_qubits) != 5:
            # Drop the green Z stabilizers.
            if tile.basis == 'Z':
                tile = tile.with_edits(data_qubits=[None])
            tiles.append(tile.with_edits(flags=tile.flags ^ {'cycle=bell-flagged-X', 'cycle=superdense'}))
        else:
            tiles.append(tile)

    if desaturate:
        tiles = [
            tile.with_edits(flags=tile.flags - {'color=r', 'color=b', 'color=g'})
            for tile in tiles
        ]

    return gen.StabilizerCode(
        stabilizers=gen.Patch(tiles),
        logicals=grown_code.logicals,
    )


def make_color_code_to_growing_code_chunk(
    *,
    start_code: gen.StabilizerCode,
    end_code: gen.StabilizerCode,
    obs_basis: Literal['X', 'Y', 'Z'],
    qubit_transform: Callable[[complex], complex] | None = None,
) -> gen.Chunk:
    builder = gen.Builder.for_qubits(end_code.used_set | start_code.used_set)
    new_qubits = end_code.stabilizers.data_set - start_code.stabilizers.data_set

    # Determine the init basis for each new qubit.  In the canonical LEFT
    # geometry the rule is ``'XZ'[q.imag < 0]``: qubits below the color
    # code (negative imaginary part) are initialised in Z, above in X.
    #
    # When a qubit_transform is applied (e.g. 90° rotation for the TOP or
    # BOTTOM corners) the "below" direction rotates too.  We detect the
    # rotated direction by mapping the canonical -1j (downward) direction
    # through the transform, then testing each qubit against that direction.
    if qubit_transform is not None:
        z_dir = qubit_transform(-1j)
        z_dir_conj = z_dir.conjugate()
        init_basis = {q: 'XZ'[(q * z_dir_conj).real > 0] for q in new_qubits}
    else:
        init_basis = {q: 'XZ'[q.imag < 0] for q in new_qubits}

    builder.append('RX', {q for q, p in init_basis.items() if p == 'X'})
    builder.append('RZ', {q for q, p in init_basis.items() if p == 'Z'})

    discarded = []
    flows = []
    for end_tile in end_code.stabilizers.tiles:
        if not end_tile.data_set:
            continue
        m = end_tile.measure_qubit
        b = end_tile.basis
        start_tile = start_code.stabilizers.m2tile.get(m)
        if start_tile is None:
            start_tile = end_tile.with_edits(data_qubits=[None], bases=end_tile.basis)

        if any(init_basis.get(q, b) != b for q in end_tile.data_set):
            discarded.append(end_tile)
        else:
            flows.append(gen.Flow(
                start=start_tile,
                end=end_tile,
                center=m,
                flags=end_tile.flags,
            ))

    flows.extend(start_code.auto_obs_passthrough_flows(obs_basis=obs_basis, next_code=end_code))

    chunk = gen.Chunk(
        discarded_outputs=discarded,
        circuit=builder.circuit,
        q2i=builder.q2i,
        flows=flows,
    )

    return chunk


def make_hybrid_code_round_chunk(
        *,
        code: gen.StabilizerCode,
        prev_code: gen.StabilizerCode | None = None,
        obs_basis: Literal['X', 'Y', 'Z'],
        qubit_transform: Callable[[complex], complex] | None = None,
) -> gen.Chunk:
    # ── Detect orientation from code structure ─────────────────────────────
    # bell_dir: complex direction from X ancilla to Z ancilla in superdense pairs.
    # LEFT (+x escape): bell_dir = +1
    # RIGHT (-x escape): bell_dir = -1
    # TOP  (-y escape): bell_dir = -1j
    # BOTTOM (+y escape): bell_dir = +1j
    bell_dir = _find_bell_dir(code)

    # Shingle CX directions: south/east/west/north in the surface-code frame.
    # In the canonical LEFT geometry these are -1j/+1/-1/+1j.  Under a
    # qubit_transform the cardinal directions rotate (or reflect) accordingly.
    if qubit_transform is not None:
        sh_south = qubit_transform(-1j)
        sh_east = qubit_transform(complex(1))
        sh_west = qubit_transform(complex(-1))
        sh_north = qubit_transform(1j)
    else:
        sh_south = -1j
        sh_east = complex(1)
        sh_west = complex(-1)
        sh_north = 1j

    # Reflection reverses handedness. Transform the canonical perpendiculars
    # with the same map as the shingle gates instead of rotating a reflected
    # Bell axis. Keep the inferred frame for callers without a transform.
    perp1 = sh_north if qubit_transform is not None else bell_dir * 1j
    perp2 = sh_south if qubit_transform is not None else -bell_dir * 1j

    builder = gen.Builder.for_qubits(code.used_set)
    bell_pairs = [
        (tile.measure_qubit, tile.measure_qubit + bell_dir)
        for tile in code.stabilizers.tiles
        if tile.basis == 'X'
        if 'cycle=superdense' in tile.flags or 'cycle=bell-flagged-X' in tile.flags or 'cycle=bell-flagged-Z' in tile.flags
    ]

    cx1 = list(bell_pairs)
    cx2 = []
    cx3 = []
    cx4 = []
    cx5 = []
    cx6 = []
    cx7 = []
    cx8 = list(bell_pairs)

    for tile in code.stabilizers.tiles:
        def tile_cx(out: list, a: complex, b: complex, *, rev: bool = False):
            if rev:
                a, b = b, a
            if a in tile.data_set or b in tile.data_set:
                out.append((a, b))

        m = tile.measure_qubit
        if tile.basis == 'X' and ('cycle=superdense' in tile.flags or 'cycle=bell-flagged-X' in tile.flags):
            tile_cx(cx2, m, m - bell_dir)
            tile_cx(cx2, m + bell_dir, m + 2 * bell_dir)
            tile_cx(cx3, m, m + perp1)
            tile_cx(cx3, m + bell_dir, m + bell_dir + perp1)
            tile_cx(cx4, m, m + perp2)
            tile_cx(cx4, m + bell_dir, m + bell_dir + perp2)
        elif tile.basis == 'Z' and 'cycle=shingle' in tile.flags:
            tile_cx(cx4, m + sh_south, m)
            tile_cx(cx5, m + sh_east, m)
            tile_cx(cx6, m + sh_west, m)
            tile_cx(cx8, m + sh_north, m)
        elif tile.basis == 'X' and 'cycle=shingle' in tile.flags:
            tile_cx(cx4, m, m + sh_south)
            tile_cx(cx5, m, m + sh_west)
            tile_cx(cx6, m, m + sh_east)
            tile_cx(cx8, m, m + sh_north)
        elif 'cycle=shingle-boundary' in tile.flags:
            tile_cx(cx1, m, m + sh_south if m + sh_south in tile.data_set else m + sh_north, rev=tile.basis == 'Z')
            tile_cx(cx2, m, m + sh_west if m + sh_west in tile.data_set else m + sh_east, rev=tile.basis == 'Z')
        elif 'cycle=pentagon-above-color-code' in tile.flags:
            # Determine perpendicular directions from actual data qubit positions.
            # The pentagon has 5 data qubits on both sides of the bell axis, but
            # cx3/cx6 target (m - bell_dir + perp_toward) which is only on one side.
            if m - bell_dir + perp1 in tile.data_set:
                pent_toward = perp1
                pent_away = perp2
            else:
                pent_toward = perp2
                pent_away = perp1
            cx1.append((m, m + bell_dir))
            cx3.append((m - bell_dir, m - bell_dir + pent_toward))
            cx3.append((m, m + pent_toward))
            cx4.append((m, m + pent_away))
            cx5.append((m, m - bell_dir))
            cx6.append((m - bell_dir, m - bell_dir + pent_toward))
        elif 'cycle=triangle-above-color-code' in tile.flags:
            # Determine perpendicular direction from actual data qubit positions.
            if m + perp2 in tile.data_set:
                tri_toward = perp2
            else:
                tri_toward = perp1
            cx1.append((m, m + bell_dir))
            cx3.append((m, m + tri_toward))
            cx4.append((m, m - bell_dir))
        elif tile.basis == 'Z' and ('cycle=superdense' in tile.flags or 'cycle=bell-flagged-Z' in tile.flags):
            m -= bell_dir
            tile_cx(cx5, m, m - bell_dir, rev=True)
            tile_cx(cx5, m + bell_dir, m + 2 * bell_dir, rev=True)
            tile_cx(cx6, m, m + perp1, rev=True)
            tile_cx(cx6, m + bell_dir, m + bell_dir + perp1, rev=True)
            tile_cx(cx7, m, m + perp2, rev=True)
            tile_cx(cx7, m + bell_dir, m + bell_dir + perp2, rev=True)
        elif tile.basis == 'X' and 'cycle=bell-flagged-Z' in tile.flags:
            # Handled by Z tile.
            pass
        elif tile.basis == 'Z' and 'cycle=bell-flagged-X' in tile.flags:
            # Handled by X tile.
            pass
        elif tile.basis == 'Z' and 'cycle=superdense-boundary-edge' in tile.flags:
            # Determine which perpendicular direction leads toward the
            # data qubit chain (2 steps from m) vs the boundary.
            if m + 2 * perp2 in tile.data_set:
                be_toward = perp2
                be_away = perp1
            else:
                be_toward = perp1
                be_away = perp2
            cx3.append((m + be_toward, m))
            if m + be_away in code.used_set:
                cx4.append((m + be_away, m))
            else:
                # The away-side qubit doesn't exist (boundary). Connect the
                # bell_dir data qubit directly to the measure qubit instead.
                cx4.append((m + bell_dir, m))
            cx5.append((m + 2 * be_toward, m + be_toward))
            cx6.append((m + be_toward, m))
            cx7.append((m + 2 * be_toward, m + be_toward))
        else:
            raise NotImplementedError(f'{tile=}')

    def _append_cx_step(pairs: list[tuple[complex, complex]],
                        *, num_substeps: int = 1):
        """Emit CX gates for one step, splitting into sub-steps.

        When ``num_substeps > 1``, any colliding pairs are emitted in a
        separate TICK block so that stim does not complain about
        multiple operations on the same qubit within a single moment.

        The ``num_substeps`` parameter is set to the same value for all
        orientations so that every circuit has exactly the same number
        of TICK blocks — a requirement for the 4-corner interleaver.
        """
        substeps: list[list[tuple[complex, complex]]] = [[] for _ in range(num_substeps)]
        used_per_sub: list[set[complex]] = [set() for _ in range(num_substeps)]
        for a, b in pairs:
            placed = False
            for si in range(num_substeps):
                if a not in used_per_sub[si] and b not in used_per_sub[si]:
                    substeps[si].append((a, b))
                    used_per_sub[si].add(a)
                    used_per_sub[si].add(b)
                    placed = True
                    break
            if not placed:
                raise ValueError(
                    f"CX collision could not be resolved in {num_substeps} "
                    f"sub-steps: qubits {a}, {b}")
        for sub in substeps:
            if sub:
                builder.append('CX', sub)
            builder.append("TICK")

    builder.append('RX', code.stabilizers.with_only_x_tiles().measure_set)
    builder.append('RZ', code.stabilizers.with_only_z_tiles().measure_set)
    builder.append("TICK")
    _append_cx_step(cx1)
    _append_cx_step(cx2)
    _append_cx_step(cx3, num_substeps=2)
    _append_cx_step(cx4, num_substeps=2)
    _append_cx_step(cx5)
    _append_cx_step(cx6, num_substeps=2)
    _append_cx_step(cx7, num_substeps=2)
    _append_cx_step(cx8)
    builder.append('MX', code.stabilizers.with_only_x_tiles().measure_set)
    builder.append('MZ', code.stabilizers.with_only_z_tiles().measure_set)
    if prev_code is None:
        prev_code = code

    flows = []
    discards = []
    for tile in code.stabilizers.tiles:
        if tile.data_set:
            flows.append(tile.to_prepare_flow('auto'))
        else:
            flows.append(gen.Flow(
                measurement_indices=builder.lookup_recs([tile.measure_qubit]),
                center=tile.measure_qubit,
                flags=tile.flags,
            ))
    for tile in prev_code.stabilizers.tiles:
        if tile.data_set:
            should_discard = False
            if code is not prev_code:
                new_tile = code.stabilizers.m2tile[tile.measure_qubit]
                if not new_tile.data_set or 'lost-to-transition' in new_tile.flags:
                    should_discard = True
            if should_discard:
                discards.append(tile.to_data_pauli_string())
            else:
                flows.append(tile.to_measure_flow('auto'))
    flows.extend(prev_code.auto_obs_passthrough_flows(next_code=code, obs_basis=obs_basis))

    return gen.Chunk(
        circuit=builder.circuit,
        q2i=builder.q2i,
        flows=flows,
        discarded_inputs=discards,
    )
