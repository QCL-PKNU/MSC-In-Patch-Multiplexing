"""IC packing geometry and footprint accounting (plan R0, Phase I).

Pure geometry over the existing source constructions; no new sites, edges or
circuits are created here and no production layout is changed.

Coordinates
-----------
Physical positions are complex numbers ``x + y*1j`` (the coordinates used by
``make_surface_code``, the IC chunks and the end-to-end circuits).  The
surface-code lattice axes are

    u = (x - y) / 2,   v = (x + y) / 2,      x = u + v,   y = v - u.

Data qubits of ``make_surface_code(D, D)`` sit at integer ``(u, v)`` in
``[0, D-1]^2``; measurement qubits at half-integer ``(u, v)``.

Corner frames (plan section 2 of the direction file)
---------------------------------------------------
``T_c(q) = L_c(q + shift) + tip_c`` with the LINEAR part
``L = (identity, -conjugation, -i*q, +i*q)`` and the tips
``(0, 2(D-1), (D-1)(1+i), (D-1)(1-i))``.  The translation (``shift`` in the
local frame, tip in the physical frame) is never passed into the linear part:
``corner_linear`` is linear and ``place`` applies the tip separately.
``corner1='rot180'`` replaces corner 1's mirror by the rotation ``-q`` (recorded
for comparison only).

Boundaries (every count is labelled by the boundary it refers to)
----------------------------------------------------------------
* B449  standard sites: ``make_surface_code(15, 15).used_set`` (449 sites) and
  its measurement-data edges.
* B481  outer checkerboard envelope: ``(u, v) in [-0.5, 14.5]^2`` on the two
  sublattices (481 sites).  Introduced by plan-13 as a comparison envelope,
  not an approved hardware boundary.
* Hull  convex hull of the standard sites in ``(u, v)``.
* H4E2E union of the four paper-layout end-to-end circuits' positions
  (485 / 510 sites for dcolor 3 / 5) and their actual two-qubit gate edges.

Candidates
----------
``SHIFT_P1 = 1 - 1j`` (uv (1, 0)) is the primary inward candidate;
``SHIFT_P2 = 2 + 0j`` (uv (1, 1)) is a comparison.  Nothing here adopts a
candidate; the functions measure containment, pairwise non-overlap (discrete
shared lattice sites AND continuous closed-rectangle intersection), gate
validity against the standard edge set and a limited patch-size sweep.
"""

from __future__ import annotations

import collections
import functools
import itertools
from typing import Any, Callable, Iterable, Literal

import stim

import gen
import cultiv
from cultiv._construction._surface_code import make_surface_code

N_CORNERS = 4
DSURFACE = 15
TIP_DSURFACE = 15
SHIFT_P1 = 1 - 1j
SHIFT_P2 = 2 + 0j
CORNER1_TRANSFORMS = ('mirror', 'rot180')
LAYOUTS: dict[str, dict[str, Any]] = {
    'paper': {'dsurface': 15, 'shift': 0j},
    'inset14_(2,0)': {'dsurface': 14, 'shift': 2 + 0j},
    'inset14_(1,-1)': {'dsurface': 14, 'shift': 1 - 1j},
    'shift15_(1,-1)': {'dsurface': 15, 'shift': 1 - 1j},
    'shift15_(2,0)': {'dsurface': 15, 'shift': 2 + 0j},
}
SWEEP_DSURFACES = (9, 10, 11, 12, 13, 15, 17, 19)
E2E_PARAMS = {'basis': 'Y', 'r_end': 5, 'inject_style': 'unitary', 'skip_layer_optimization': True}
FOOTPRINT_INPUTS = {
    'layouts': {k: {'dsurface': v['dsurface'], 'shift_xy': [v['shift'].real, v['shift'].imag]}
                for k, v in LAYOUTS.items()},
    'corner1_transforms': list(CORNER1_TRANSFORMS),
    'tip_dsurface': TIP_DSURFACE,
    'e2e_params': E2E_PARAMS,
    'r_growing': 'dcolor',
    'boundaries': ['B449', 'B481', 'Hull', 'H4E2E'],
}

_ANNOTATIONS = frozenset({'QUBIT_COORDS', 'SHIFT_COORDS', 'DETECTOR', 'OBSERVABLE_INCLUDE', 'TICK'})
_NOISE_NAMES = frozenset({
    'DEPOLARIZE1', 'DEPOLARIZE2', 'X_ERROR', 'Y_ERROR', 'Z_ERROR',
    'PAULI_CHANNEL_1', 'PAULI_CHANNEL_2', 'E', 'ELSE_CORRELATED_ERROR',
    'HERALDED_ERASE', 'HERALDED_PAULI_CHANNEL_1'})


# ── coordinates ───────────────────────────────────────────────────────────

def canon(q: complex) -> complex:
    q = complex(q)
    return complex(round(q.real, 6) + 0.0, round(q.imag, 6) + 0.0)


def xy(q: complex) -> list[float]:
    q = canon(q)
    return [q.real, q.imag]


def uv(q: complex) -> tuple[float, float]:
    q = canon(q)
    return (round((q.real - q.imag) / 2, 6), round((q.real + q.imag) / 2, 6))


def physical(u: float, v: float) -> complex:
    return canon(complex(u + v, v - u))


def ckey(q: complex) -> tuple[float, float]:
    q = canon(q)
    return (q.real, q.imag)


def uvkey(q: complex) -> tuple[float, float]:
    return uv(q)


def sorted_xy(points: Iterable[complex]) -> list[list[float]]:
    return [xy(p) for p in sorted(points, key=ckey)]


# ── corner frames ─────────────────────────────────────────────────────────

def corner_linear(c: int, q: complex, corner1: str = 'mirror') -> complex:
    """Linear part L_c (rotation/mirror only).  Never add a translation here."""
    q = complex(q)
    if c == 0:
        return q
    if c == 1:
        if corner1 == 'mirror':
            return -q.conjugate()
        if corner1 == 'rot180':
            return -q
        raise ValueError(f'unknown corner-1 transform {corner1!r}')
    if c == 2:
        return -1j * q
    if c == 3:
        return 1j * q
    raise ValueError(c)


def corner_tip(c: int, dsurface: int = TIP_DSURFACE) -> complex:
    return (0j, 2 * (dsurface - 1) + 0j, (dsurface - 1) * (1 + 1j), (dsurface - 1) * (1 - 1j))[c]


def place(c: int, dsurface: int, q: complex, shift: complex = 0j, corner1: str = 'mirror') -> complex:
    """T_c(q) = L_c(q + shift) + tip_c(dsurface): shift in the local frame, tip in the physical frame."""
    return canon(corner_linear(c, complex(q) + complex(shift), corner1) + corner_tip(c, dsurface))


def linear_matrix(c: int, corner1: str = 'mirror') -> list[list[float]]:
    """2x2 matrix of L_c acting on (x, y) column vectors."""
    e1 = corner_linear(c, 1, corner1)
    e2 = corner_linear(c, 1j, corner1)
    return [[e1.real, e2.real], [e1.imag, e2.imag]]


# ── IC support from the source chunks ─────────────────────────────────────

def _leaves(chunks):
    for ch in chunks:
        if hasattr(ch, 'chunks'):
            yield from _leaves(ch.chunks)
        elif hasattr(ch, 'circuit'):
            yield ch


def gate_support(circuit: stim.Circuit | Iterable[stim.CircuitInstruction],
                 index_to_coord: dict[int, complex]) -> tuple[frozenset[complex], frozenset[frozenset[complex]]]:
    """(sites touched by physical instructions, two-qubit gate edges) of a circuit."""
    sites: set[complex] = set()
    edges: set[frozenset[complex]] = set()
    insts = circuit.flattened() if isinstance(circuit, stim.Circuit) else list(circuit)
    for inst in insts:
        if inst.name in _ANNOTATIONS or inst.name in _NOISE_NAMES:
            continue
        targets = inst.targets_copy()
        qs = [t.qubit_value for t in targets
              if not (t.is_combiner or t.is_measurement_record_target or t.is_sweep_bit_target)]
        sites.update(canon(index_to_coord[q]) for q in qs)
        try:
            two = stim.gate_data(inst.name).is_two_qubit_gate
        except Exception:
            two = False
        if two:
            for a, b in zip(targets[::2], targets[1::2]):
                if a.is_measurement_record_target or a.is_sweep_bit_target or \
                        b.is_measurement_record_target or b.is_sweep_bit_target:
                    continue
                edges.add(frozenset((canon(index_to_coord[a.qubit_value]), canon(index_to_coord[b.qubit_value]))))
    return frozenset(sites), frozenset(edges)


@functools.lru_cache(maxsize=None)
def ic_chunks(dcolor: int):
    factory = cultiv.make_inject_and_cultivate_chunks_d3 if dcolor == 3 else cultiv.make_inject_and_cultivate_chunks_d5
    return tuple(factory(style='unitary'))


@functools.lru_cache(maxsize=None)
def ic_support(dcolor: int) -> dict[str, Any]:
    """Declared positions, actually gated positions and two-qubit edges of the IC chunks (corner 0, source frame)."""
    declared: set[complex] = set()
    active: set[complex] = set()
    edges: set[frozenset[complex]] = set()
    for ch in _leaves(ic_chunks(dcolor)):
        declared.update(canon(q) for q in ch.q2i)
        s, e = gate_support(ch.circuit, {i: q for q, i in ch.q2i.items()})
        active.update(s)
        edges.update(e)
    return {
        'declared': frozenset(declared),
        'active': frozenset(active),
        'declared_equals_active': declared == active,
        'edges': frozenset(edges),
    }


def ic_sites(dcolor: int) -> frozenset[complex]:
    return ic_support(dcolor)['active']


def ic_edges(dcolor: int) -> frozenset[frozenset[complex]]:
    return ic_support(dcolor)['edges']


# ── rectangles ────────────────────────────────────────────────────────────

def rectangle(sites: Iterable[complex]) -> dict[str, Any]:
    """Minimum enclosing (u, v) rectangle of ``sites`` and its lattice sites/padding."""
    pts = [uv(p) for p in sites]
    lo_u, hi_u = min(t[0] for t in pts), max(t[0] for t in pts)
    lo_v, hi_v = min(t[1] for t in pts), max(t[1] for t in pts)
    lattice = frozenset(
        physical(u2 / 2, v2 / 2)
        for u2 in range(round(2 * lo_u), round(2 * hi_u) + 1)
        for v2 in range(round(2 * lo_v), round(2 * hi_v) + 1)
        if (u2 - v2) % 2 == 0)
    sites = frozenset(canon(p) for p in sites)
    return {
        'bounds_uv': (lo_u, hi_u, lo_v, hi_v),
        'lattice_sites': lattice,
        'padding_sites': lattice - sites,
        'n_sites': len(sites),
        'n_lattice_sites': len(lattice),
        'n_padding_sites': len(lattice - sites),
        'area_uv': (hi_u - lo_u) * (hi_v - lo_v),
        'area_xy': 2 * (hi_u - lo_u) * (hi_v - lo_v),
    }


def rectangles_intersect(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    """Closed-rectangle intersection in (u, v); touching boundaries count as intersecting."""
    return (max(a[0], b[0]) <= min(a[1], b[1])) and (max(a[2], b[2]) <= min(a[3], b[3]))


# ── boundaries ────────────────────────────────────────────────────────────

@functools.lru_cache(maxsize=None)
def standard_patch(dsurface: int) -> tuple[frozenset[complex], frozenset[frozenset[complex]]]:
    """B449 for dsurface 15: standard sites and measurement-data edges of make_surface_code(D, D)."""
    code = make_surface_code(dsurface, dsurface)
    edges = frozenset(frozenset((canon(t.measure_qubit), canon(q))) for t in code.tiles for q in t.data_set)
    return frozenset(canon(q) for q in code.used_set), edges


@functools.lru_cache(maxsize=None)
def envelope_sites(dsurface: int = DSURFACE) -> frozenset[complex]:
    """B481 for dsurface 15: (u, v) in [-0.5, D-0.5]^2 on the two sublattices."""
    out = set()
    for u2 in range(-1, 2 * dsurface):
        for v2 in range(-1, 2 * dsurface):
            if (u2 - v2) % 2 == 0:
                out.add(physical(u2 / 2, v2 / 2))
    return frozenset(out)


def _convex_hull(points: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    ps = sorted(set(points))
    if len(ps) <= 2:
        return ps

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    lo: list = []
    hi: list = []
    for p in ps:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(ps):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0:
            hi.pop()
        hi.append(p)
    return lo[:-1] + hi[:-1]


@functools.lru_cache(maxsize=None)
def standard_hull(dsurface: int = DSURFACE) -> tuple[tuple[float, float], ...]:
    sites, _ = standard_patch(dsurface)
    return tuple(_convex_hull(uv(p) for p in sites))


def in_hull(q: complex, poly: tuple[tuple[float, float], ...] | None = None) -> bool:
    poly = standard_hull(DSURFACE) if poly is None else poly
    p = uv(q)
    return all((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-8
               for a, b in zip(poly, tuple(poly[1:]) + (poly[0],)))


def in_data_square(q: complex, dsurface: int = DSURFACE) -> bool:
    u, v = uv(q)
    return 0 <= u <= dsurface - 1 and 0 <= v <= dsurface - 1


# ── end-to-end footprint ──────────────────────────────────────────────────

@functools.lru_cache(maxsize=None)
def e2e_corner_circuit(dcolor: int, dsurface: int, c: int, corner1: str = 'mirror') -> stim.Circuit:
    """Single-corner connected circuit built in the local frame L_c (no translation)."""
    return cultiv.make_end2end_cultivation_circuit(
        dcolor=dcolor, dsurface=dsurface, basis=E2E_PARAMS['basis'], r_growing=dcolor,
        r_end=E2E_PARAMS['r_end'], inject_style=E2E_PARAMS['inject_style'],
        qubit_transform=lambda q: corner_linear(c, q, corner1),
        _skip_layer_optimization=E2E_PARAMS['skip_layer_optimization'])


def _final_coords(circuit: stim.Circuit) -> dict[int, complex]:
    return {i: complex(v[0], v[1]) for i, v in circuit.get_final_qubit_coordinates().items()}


@functools.lru_cache(maxsize=None)
def corner_footprint(dcolor: int, dsurface: int, c: int, shift: complex, corner1: str = 'mirror') -> dict[str, Any]:
    """Declared/gate sites and edges of corner c's E2E circuit placed at T_c with the given local shift.

    The circuit is built with the linear transform only; the translation
    ``tip_c(15) + L_c(shift)`` is added to the coordinates afterwards.
    """
    try:
        circuit = e2e_corner_circuit(dcolor, dsurface, c, corner1)
    except (ValueError, AssertionError, KeyError, NotImplementedError) as ex:
        return {'compiles': False, 'error': f'{type(ex).__name__}: {str(ex)[:600]}'}
    delta = corner_tip(c, TIP_DSURFACE) + corner_linear(c, complex(shift), corner1)
    coords = {i: canon(p + delta) for i, p in _final_coords(circuit).items()}
    sites, edges = gate_support(circuit, coords)
    return {
        'compiles': True,
        'declared': frozenset(coords.values()),
        'sites': sites,
        'edges': edges,
        'translation_xy': xy(delta),
    }


def _row_stats(sites: frozenset[complex], edges: frozenset[frozenset[complex]], std_sites, std_edges, env, hull) -> dict[str, Any]:
    pts = [uv(p) for p in sites]
    return {
        'sites': len(sites),
        'bounds_uv': [min(p[0] for p in pts), max(p[0] for p in pts), min(p[1] for p in pts), max(p[1] for p in pts)],
        'outside_standard449': len(sites - std_sites),
        'outside_481_envelope': len(sites - env),
        'outside_standard_hull': sum(not in_hull(p, hull) for p in sites),
        'outside_data_square': sum(not in_data_square(p) for p in sites),
        'edges': len(edges),
        'missing_standard_edges': len(edges - std_edges),
        'not_unit_length_edges': sum(abs(a - b) != 1 for a, b in (tuple(e) for e in edges)),
    }


@functools.lru_cache(maxsize=None)
def h4e2e(dcolor: int) -> tuple[frozenset[complex], frozenset[frozenset[complex]]]:
    """Union of the four paper-layout (dsurface 15, shift 0, mirror) E2E circuits: sites and gate edges."""
    sites: set[complex] = set()
    edges: set[frozenset[complex]] = set()
    for c in range(N_CORNERS):
        fp = corner_footprint(dcolor, DSURFACE, c, 0j, 'mirror')
        sites |= fp['declared']
        edges |= fp['edges']
    return frozenset(sites), frozenset(edges)


def e2e_footprint(dcolor: int, layout: str, corner1: str = 'mirror') -> dict[str, Any]:
    spec = LAYOUTS[layout]
    dsurface, shift = spec['dsurface'], spec['shift']
    std_sites, std_edges = standard_patch(DSURFACE)
    env = envelope_sites(DSURFACE)
    hull = standard_hull(DSURFACE)
    paper_sites, paper_edges = h4e2e(dcolor)
    rows = []
    union: set[complex] = set()
    links: set[frozenset[complex]] = set()
    declared_union: set[complex] = set()
    for c in range(N_CORNERS):
        fp = corner_footprint(dcolor, dsurface, c, shift, corner1)
        if not fp['compiles']:
            rows.append({'corner': c, 'compiles': False, 'error': fp['error']})
            continue
        row = {'corner': c, 'compiles': True, 'translation_xy': fp['translation_xy'],
               'declared_sites': len(fp['declared']),
               'declared_equals_gate_sites': fp['declared'] == fp['sites']}
        row.update(_row_stats(fp['sites'], fp['edges'], std_sites, std_edges, env, hull))
        rows.append(row)
        union |= fp['sites']
        declared_union |= fp['declared']
        links |= fp['edges']
    all_ok = all(r['compiles'] for r in rows)
    out = {
        'layout': layout, 'dsurface': dsurface, 'shift_xy': xy(shift), 'shift_uv': list(uv(shift)),
        'corner1': corner1, 'tip_dsurface': TIP_DSURFACE, 'corners': rows, 'all_corners_compile': all_ok,
    }
    if all_ok:
        out.update({
            'union_sites': len(union),
            'union_declared_sites': len(declared_union),
            'union_outside_standard449': len(union - std_sites),
            'union_outside_481_envelope': len(union - env),
            'union_outside_standard_hull': sum(not in_hull(p, hull) for p in union),
            'union_outside_data_square': sum(not in_data_square(p) for p in union),
            'union_edges': len(links),
            'added_sites_vs_paper_mirror': len(union - paper_sites),
            'added_edges_vs_paper_mirror': len(links - paper_edges),
            'added_edges_vs_paper_mirror_plus_standard': len(links - (paper_edges | std_edges)),
            'outside_hull_xy': sorted_xy(p for p in union if not in_hull(p, hull)),
            'outside_standard449_xy': sorted_xy(union - std_sites),
        })
    return out


def footprint_table(dcolor: int) -> dict[str, Any]:
    """All layouts x corner-1 transforms for one dcolor (10 configurations)."""
    std_sites, std_edges = standard_patch(DSURFACE)
    return {
        'dcolor': dcolor,
        'standard449': {'sites': len(std_sites), 'edges': len(std_edges)},
        'envelope481': {'sites': len(envelope_sites(DSURFACE))},
        'standard_hull_uv': [list(p) for p in standard_hull(DSURFACE)],
        'ic': {k: (len(v) if isinstance(v, frozenset) else v) for k, v in ic_support(dcolor).items()},
        'configurations': [e2e_footprint(dcolor, layout, corner1)
                           for layout in LAYOUTS for corner1 in CORNER1_TRANSFORMS],
    }


# ── IC placement ──────────────────────────────────────────────────────────

def placement(dcolor: int, dsurface: int = DSURFACE, shift: complex = SHIFT_P1, corner1: str = 'mirror') -> dict[str, Any]:
    """Four placed IC rectangles and their containment / non-overlap / gate-validity facts."""
    sites = ic_sites(dcolor)
    edges = ic_edges(dcolor)
    std_sites, std_edges = standard_patch(dsurface)
    corners = []
    for c in range(N_CORNERS):
        placed = frozenset(place(c, dsurface, q, shift, corner1) for q in sites)
        placed_edges = frozenset(frozenset(place(c, dsurface, q, shift, corner1) for q in e) for e in edges)
        rect = rectangle(placed)
        lo_u, hi_u, lo_v, hi_v = rect['bounds_uv']
        corners.append({
            'corner': c,
            'translation_xy': xy(place(c, dsurface, 0, shift, corner1)),
            'sites': placed,
            'edges': placed_edges,
            'bounds_uv': rect['bounds_uv'],
            'reserved_sites': rect['lattice_sites'],
            'padding_sites': rect['padding_sites'],
            'n_ic_sites': len(placed),
            'n_reserved_sites': rect['n_lattice_sites'],
            'n_padding_sites': rect['n_padding_sites'],
            'area_uv': rect['area_uv'],
            'contained_in_data_square': (0 <= lo_u <= hi_u <= dsurface - 1 and 0 <= lo_v <= hi_v <= dsurface - 1),
            'ic_sites_outside_standard': len(placed - std_sites),
            'reserved_sites_outside_standard': len(rect['lattice_sites'] - std_sites),
            'ic_edges_outside_standard': len(placed_edges - std_edges),
        })
    pairs = []
    for a, b in itertools.combinations(range(N_CORNERS), 2):
        pairs.append({
            'corners': [a, b],
            'shared_ic_sites': len(corners[a]['sites'] & corners[b]['sites']),
            'shared_reserved_sites': len(corners[a]['reserved_sites'] & corners[b]['reserved_sites']),
            'rectangles_intersect': rectangles_intersect(corners[a]['bounds_uv'], corners[b]['bounds_uv']),
        })
    feasible = (all(c['contained_in_data_square'] for c in corners)
                and all(c['reserved_sites_outside_standard'] == 0 for c in corners)
                and all(c['ic_edges_outside_standard'] == 0 for c in corners)
                and all(p['shared_reserved_sites'] == 0 and not p['rectangles_intersect'] for p in pairs))
    return {
        'dcolor': dcolor, 'dsurface': dsurface, 'shift_xy': xy(shift), 'shift_uv': list(uv(shift)),
        'corner1': corner1, 'corners': corners, 'pairs': pairs,
        'total_shared_reserved_sites': sum(p['shared_reserved_sites'] for p in pairs),
        'any_rectangles_intersect': any(p['rectangles_intersect'] for p in pairs),
        'feasible': feasible,
    }


def feasibility_sweep(dcolor: int, dsurfaces: Iterable[int] = SWEEP_DSURFACES, shift: complex = SHIFT_P1,
                      corner1: str = 'mirror') -> list[dict[str, Any]]:
    out = []
    for ds in dsurfaces:
        p = placement(dcolor, ds, shift, corner1)
        out.append({
            'dsurface': ds,
            'all_rectangles_in_data_square': all(c['contained_in_data_square'] for c in p['corners']),
            'reserved_sites_outside_standard_total': sum(c['reserved_sites_outside_standard'] for c in p['corners']),
            'ic_edges_outside_standard_total': sum(c['ic_edges_outside_standard'] for c in p['corners']),
            'pair_reserved_overlap_total': p['total_shared_reserved_sites'],
            'any_rectangles_intersect': p['any_rectangles_intersect'],
            'feasible': p['feasible'],
            'scope': 'IC only; no Escape feasibility implied',
        })
    return out


def placement_json(p: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in p.items() if k != 'corners'}
    out['corners'] = []
    for c in p['corners']:
        row = {k: v for k, v in c.items() if k not in ('sites', 'edges', 'reserved_sites', 'padding_sites')}
        row['sites_xy'] = sorted_xy(c['sites'])
        row['padding_sites_xy'] = sorted_xy(c['padding_sites'])
        row['bounds_uv'] = list(c['bounds_uv'])
        out['corners'].append(row)
    return out


# ── site classification (used by the lifetime static map) ─────────────────

def classify_site(q: complex, dcolor: int | None = None) -> dict[str, bool]:
    std_sites, _ = standard_patch(DSURFACE)
    out = {
        'B449': canon(q) in std_sites,
        'B481': canon(q) in envelope_sites(DSURFACE),
        'Hull': in_hull(q),
        'data_square': in_data_square(q),
    }
    if dcolor is not None:
        out['H4E2E'] = canon(q) in h4e2e(dcolor)[0]
    return out


def layout_metadata(dcolor: int, layout: str = 'paper', corner1: str = 'mirror') -> dict[str, Any]:
    """Layout section of the lifetime static map (plan R4)."""
    spec = LAYOUTS[layout]
    p = placement(dcolor, spec['dsurface'], spec['shift'], corner1)
    return {
        'layout': layout,
        'dsurface': spec['dsurface'],
        'tip_dsurface': TIP_DSURFACE,
        'shift_xy': xy(spec['shift']),
        'shift_uv': list(uv(spec['shift'])),
        'corner1': corner1,
        'corner_linear_matrices_xy': [linear_matrix(c, corner1) for c in range(N_CORNERS)],
        'corner_tips_xy': [xy(corner_tip(c, TIP_DSURFACE)) for c in range(N_CORNERS)],
        'uv_definition': 'u=(x-y)/2, v=(x+y)/2',
        'boundaries': {
            'B449': 'make_surface_code(15,15).used_set (449 sites) and its measurement-data edges',
            'B481': 'checkerboard (u,v) in [-0.5,14.5]^2 on both sublattices (481 sites); comparison envelope only',
            'Hull': 'convex hull of the B449 sites in (u,v)',
            'H4E2E': 'union of the four paper-layout E2E circuit positions and their two-qubit gate edges',
        },
        'ic_placement': placement_json(p),
    }
