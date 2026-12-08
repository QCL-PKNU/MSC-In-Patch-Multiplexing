"""plan-16/20 R3 native seam on any side (registered fork ``merged_code_oriented`` of
``_surface_finish_interface.merged_code``).

The draft merged code joins a patch P (below) to a neighbour N (above) and REBUILDS every tile of the region.  The
native branch keeps every tile K of P and of N except the facing slots (the 2-body boundary tiles of the facing
sides), and adds only the tiles of the band between the facing boundaries (the facing rows completed into the
strip and the new strip tiles), by the draft's region rule (>= 3 sites: a tile of the cell's colour basis; 2 sites:
an edge tile if the edge's face type equals that basis; the band colouring per cell row).  Interior / grafted
tiles of P are therefore never rebuilt.

* ``merged_code_oriented(p, n, band, side)``: rho_s maps side s to the top (N: identity, S: 180 deg, E: +90 deg,
  W: -90 deg); the native up-merge is built there and mapped back.  Colour bases are always evaluated at the
  PHYSICAL cell centre.
* ``merged_code_direct(p, n, band, side)``: the same construction written directly in physical coordinates
  (outward axis / lateral axis of the side, face types of the physical edge orientation for that side) -- an
  independent construction; both must agree tile for tile.
* ``split(m, p, n)``: removing the strip data and the band tiles and restoring the facing slots gives back P and N
  exactly (tiles, data).
* matched-input regression: for a standard rect P and the draft N_T above, the native merge equals the draft
  ``merged_code`` byte for byte.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Sequence

from cultiv._construction import _common_interface as ci
from cultiv._construction import _surface_finish_interface as sfi

SIDES = ('N', 'S', 'E', 'W')
_FWD: dict[str, Callable] = {'N': lambda u, v: (u, v), 'S': lambda u, v: (-u, -v),
                             'E': lambda u, v: (-v, u), 'W': lambda u, v: (v, -u)}
_INV: dict[str, Callable] = {'N': lambda u, v: (u, v), 'S': lambda u, v: (-u, -v),
                             'E': lambda u, v: (v, -u), 'W': lambda u, v: (-v, u)}


def _map_q(q, f):
    return f(q[0], q[1])


def tile_key(t: ci.Tile) -> tuple:
    """Total order of tiles incl. centre-less tracking-only generators (measure None, sorted last); for codes
    without them it is the draft's (measure, pauli) order (matched-input byte identity)."""
    return (t.measure is None, () if t.measure is None else tuple(t.measure), t.pauli)


def transform_code(code: ci.Code, f: Callable, name: str | None = None) -> ci.Code:
    data = tuple(sorted(_map_q(q, f) for q in code.data))
    tiles = tuple(sorted((ci.Tile(ci.pauli((_map_q(q, f), b) for q, b in t.pauli), None if t.measure is None else _map_q(t.measure, f))
                          for t in code.tiles), key=tile_key))
    lx = None if code.logical_x is None else ci.pauli((_map_q(q, f), b) for q, b in code.logical_x)
    lz = None if code.logical_z is None else ci.pauli((_map_q(q, f), b) for q, b in code.logical_z)
    us, vs = [q[0] for q in data], [q[1] for q in data]
    return ci.Code(name or code.name, data, tiles, lx, lz, tuple(_num(x) for x in (min(us), max(us), min(vs), max(vs))))


def _num(x):
    """An integral coordinate as int (range() bounds of the seam region), a half-integer unchanged."""
    return int(x) if float(x).is_integer() else x


def _band_tiles(sites: set, band_rows: Sequence[int], band: Sequence[str], u_range: tuple[int, int], phys_centre: Callable,
                face_of_edge: Callable, strip: set | None = None) -> list[ci.Tile]:
    """Draft region rule restricted to the band cell rows (frame where the seam is horizontal: P below); with
    ``strip`` only cells touching a strip site."""
    col = dict(zip(band_rows, band))
    tiles = []
    for v in band_rows:
        for u in range(u_range[0] - 1, u_range[1] + 1):
            corners = [(u, v), (u + 1, v), (u, v + 1), (u + 1, v + 1)]
            inside = [q for q in corners if q in sites]
            if len(inside) < 2 or (strip is not None and not any(q in strip for q in inside)):
                continue
            centre = (u + .5, v + .5)
            pc = phys_centre(centre)
            basis = ci.colour_basis(pc[0], pc[1], col[v])
            if len(inside) >= 3:
                tiles.append(ci.Tile(ci.pauli((q, basis) for q in inside), centre))
                continue
            a, b = inside
            face = face_of_edge(a, b)
            if face is not None and basis == face:
                tiles.append(ci.Tile(ci.pauli([(a, basis), (b, basis)]), centre))
    return tiles


SPANS = ('overlap', 'p_row', 'keep_outside')


def _int_rect(code: ci.Code) -> ci.Code:
    """The code with the rect of its INTEGER data (a protruding graft never bounds the seam region)."""
    ints = [q for q in code.data if float(q[0]).is_integer() and float(q[1]).is_integer()]
    us, vs = [int(q[0]) for q in ints], [int(q[1]) for q in ints]
    return ci.Code(code.name, code.data, code.tiles, code.logical_x, code.logical_z, (min(us), max(us), min(vs), max(vs)))


def _strip_sites(p: ci.Code, n: ci.Code, span: str) -> tuple:
    """Strip sites in the top frame: the draft's lateral overlap of P and N ('overlap'; also 'keep_outside', which in
    addition keeps the facing slots of P / N outside the overlap and builds band tiles only in cells touching a strip
    site), or ('p_row') the whole integer lateral range of P's facing row (a padded P wider than its neighbour)."""
    reg = sfi.seam_region(_int_rect(p), n)
    if span in ('overlap', 'keep_outside'):
        return tuple(reg['sites'])
    top = p.rect[3]
    row = sorted(int(q[0]) for q in p.data if q[1] == top and float(q[0]).is_integer())
    return tuple((u, v) for u in range(row[0], row[-1] + 1) for v in reg['rows'])


def _native_up(p: ci.Code, n: ci.Code, band: Sequence[str], *, phys_centre: Callable, name: str,
               span: str = 'overlap') -> tuple[ci.Code, dict[str, Any]]:
    reg = sfi.seam_region(_int_rect(p), n)
    if len(band) != len(reg['band_cell_rows']):
        raise ValueError(f'band needs {len(reg["band_cell_rows"])} colourings')
    pv1, nv0 = p.rect[3], n.rect[2]
    reg = dict(reg, sites=_strip_sites(p, n, span))
    sites = set(p.data) | set(n.data) | set(reg['sites'])
    strip = set(reg['sites'])
    if span == 'keep_outside':
        # only the facing slots inside the strip's lateral range face the neighbour; the others stay
        lo, hi = min(q[0] for q in strip), max(q[0] for q in strip)
        inside = lambda t: all(lo <= q[0] <= hi for q, _ in t.pauli)
        k_p = [t for t in p.tiles if not (t.measure is not None and t.measure[1] > pv1 and inside(t))]
        k_n = [t for t in n.tiles if not (t.measure is not None and t.measure[1] < nv0 and inside(t))]
    else:
        k_p = [t for t in p.tiles if not (t.measure is not None and t.measure[1] > pv1)]
        k_n = [t for t in n.tiles if not (t.measure is not None and t.measure[1] < nv0)]
    us = [q[0] for q in sites]
    ius = [int(u) for u in us if float(u).is_integer()]        # band cells live on the integer lattice (a graft is never a band site)
    face = lambda a, b: 'Z' if a[0] == b[0] else ('X' if a[1] == b[1] else None)     # draft frame: vertical edge -> Z
    band_t = _band_tiles(sites, reg['band_cell_rows'], band, (min(ius), max(ius)), phys_centre, face,
                         strip if span == 'keep_outside' else None)
    tiles = k_p + k_n + band_t
    data = tuple(sorted(sites))
    lx, lz = ci.auto_css_logicals(data, tiles)
    vs = [q[1] for q in sites]
    m = ci.Code(name, data, tuple(sorted(tiles, key=tile_key)), lx, lz, tuple(_num(x) for x in (min(us), max(us), min(vs), max(vs))))
    return m, {'K_P': len(k_p), 'K_N': len(k_n), 'band_tiles': len(band_t), 'strip_sites': list(reg['sites'])}


def merged_code_oriented(p: ci.Code, n: ci.Code, band: Sequence[str], side: str, *, name: str = 'M', span: str = 'overlap') -> ci.Code:
    f, g = _FWD[side], _INV[side]
    pr, nr = transform_code(p, f), transform_code(n, f)
    m, _ = _native_up(pr, nr, band, phys_centre=lambda c: g(*c), name=name, span=span)
    return transform_code(m, g, name)


def merged_code_direct(p: ci.Code, n: ci.Code, band: Sequence[str], side: str, *, name: str = 'M', span: str = 'overlap') -> ci.Code:
    """Physical-coordinate construction: outward axis a, lateral axis b of side s (no rotation of the codes)."""
    out_axis = {'N': (1, 1), 'S': (1, -1), 'E': (0, 1), 'W': (0, -1)}[side]       # (coordinate index, direction)
    ax, sg = out_axis
    lat = 1 - ax
    a = lambda q: sg * q[ax]
    pa1 = _num(max(a(q) for q in p.data))
    na0 = _num(min(a(q) for q in n.data))
    plat = sorted({int(q[lat]) for q in p.data if float(q[lat]).is_integer()})
    nlat = sorted({q[lat] for q in n.data})
    l0, l1 = max(plat[0], nlat[0]), min(plat[-1], nlat[-1])
    if span == 'p_row':
        row = sorted(int(q[lat]) for q in p.data if a(q) == pa1 and float(q[lat]).is_integer())
        l0, l1 = row[0], row[-1]

    def at(av, lv):                     # physical site with outward coordinate av (signed) and lateral lv
        q = [0, 0]
        q[ax] = sg * av
        q[lat] = lv
        return tuple(q)
    strip = {at(av, lv) for av in range(pa1 + 1, na0) for lv in range(l0, l1 + 1)}
    sites = set(p.data) | set(n.data) | strip
    in_range = (lambda t: all(l0 <= q[lat] <= l1 for q, _ in t.pauli)) if span == 'keep_outside' else (lambda t: True)
    facing_p = lambda t: t.measure is not None and sg * t.measure[ax] > pa1 and in_range(t)
    facing_n = lambda t: t.measure is not None and sg * t.measure[ax] < na0 and in_range(t)
    k_p = [t for t in p.tiles if not facing_p(t)]
    k_n = [t for t in n.tiles if not facing_n(t)]
    band_rows = list(range(pa1, na0))
    col = dict(zip(band_rows, band))
    lats = sorted({int(q[lat]) for q in sites if float(q[lat]).is_integer()})
    tiles = []
    for av in band_rows:
        for lv in range(lats[0] - 1, lats[-1] + 1):
            corners = [at(av, lv), at(av, lv + 1), at(av + 1, lv), at(av + 1, lv + 1)]
            inside = [q for q in corners if q in sites]
            if len(inside) < 2 or (span == 'keep_outside' and not any(q in strip for q in inside)):
                continue
            c = [0.0, 0.0]
            c[ax] = sg * (av + .5)
            c[lat] = lv + .5
            basis = ci.colour_basis(c[0], c[1], col[av])
            if len(inside) >= 3:
                tiles.append(ci.Tile(ci.pauli((q, basis) for q in inside), tuple(c)))
                continue
            x, y = inside
            along_outward = x[lat] == y[lat]          # edge parallel to the outward axis = 'vertical' in the seam frame
            face = 'Z' if along_outward else ('X' if x[ax] == y[ax] else None)
            if face is not None and basis == face:
                tiles.append(ci.Tile(ci.pauli([(x, basis), (y, basis)]), tuple(c)))
    all_t = k_p + k_n + tiles
    data = tuple(sorted(sites))
    lx, lz = ci.auto_css_logicals(data, all_t)
    us, vs = [q[0] for q in sites], [q[1] for q in sites]
    return ci.Code(name, data, tuple(sorted(all_t, key=tile_key)), lx, lz, (min(us), max(us), min(vs), max(vs)))


def facing_slots(code: ci.Code, side: str, *, of_p: bool) -> list[ci.Tile]:
    """The facing 2-body slots of P (side s, outward) or of N (opposite side, inward), by geometry only."""
    ax, sg = {'N': (1, 1), 'S': (1, -1), 'E': (0, 1), 'W': (0, -1)}[side]
    a = [sg * q[ax] for q in code.data]
    if of_p:
        edge = max(a)
        return [t for t in code.tiles if t.measure is not None and len(t.pauli) == 2 and sg * t.measure[ax] > edge]
    edge = min(a)
    return [t for t in code.tiles if t.measure is not None and len(t.pauli) == 2 and sg * t.measure[ax] < edge]


def merge_certificate(m: ci.Code, p: ci.Code, n: ci.Code, band: Sequence[str], side: str, span: str = 'overlap') -> dict[str, Any]:
    """STRUCTURAL merge check (not the signed merge / split instrument certificate, which needs the production):
    M must equal the native construction for (P, N, band, side) tile for tile, keep every non-facing tile of P and
    N (tracking-only included), have k = 1 and commuting tiles."""
    exp = merged_code_oriented(p, n, band, side, span=span)
    chk = ci.code_check(m)
    keep = set(p.tiles) - set(facing_slots(p, side, of_p=True)) | set(n.tiles) - set(facing_slots(n, side, of_p=False))
    probs = []
    if set(m.tiles) != set(exp.tiles):
        probs.append(f'tiles differ from the construction (missing {len(set(exp.tiles) - set(m.tiles))}, extra {len(set(m.tiles) - set(exp.tiles))})')
    if set(m.data) != set(exp.data):
        probs.append('data differ from the construction')
    if not keep <= set(m.tiles):
        probs.append(f'{len(keep - set(m.tiles))} kept tiles of P / N missing')
    if chk['k'] != 1 or chk['noncommuting_pairs']:
        probs.append(f'k {chk["k"]}, {chk["noncommuting_pairs"]} non-commuting pairs')
    return {'ok': not probs, 'problems': probs, 'scope': 'structural (stabilizer group construction), not a signed instrument certificate'}


def split(m: ci.Code, p: ci.Code, n: ci.Code, side: str = 'N', *, restore=None) -> dict[str, Any]:
    """The split procedure applied to M: strip data measured out (removed with every tile touching them), the facing
    slots of P and N re-measured (taken from the declared original geometry; ``restore`` replaces that step for the
    negative controls), the rest partitioned by support.  The result must equal P and N exactly: data, tiles
    (tracking-only generators included) and logical supports."""
    strip = set(m.data) - set(p.data) - set(n.data)
    left = [t for t in m.tiles if not any(q in strip for q, _ in t.pauli)]
    slots = set(facing_slots(p, side, of_p=True)) | set(facing_slots(n, side, of_p=False))
    if restore is not None:
        slots = set(restore(slots))
    restored = set(left) | slots
    pd, nd = set(p.data), set(n.data)
    rp = {t for t in restored if all(q in pd for q, _ in t.pauli)}
    rn = {t for t in restored if all(q in nd for q, _ in t.pauli)}
    stray = restored - rp - rn
    data_left = set(m.data) - strip
    out = {'p_data_equal': data_left & pd == pd, 'n_data_equal': data_left & nd == nd, 'data_partition_exact': data_left == pd | nd,
           'p_tiles_equal': rp == set(p.tiles), 'n_tiles_equal': rn == set(n.tiles), 'stray_tiles': len(stray),
           'p_tracking_only_kept': all(t in rp for t in p.tiles if t.measure is None),
           'p_missing': len(set(p.tiles) - rp), 'p_extra': len(rp - set(p.tiles)),
           'n_missing': len(set(n.tiles) - rn), 'n_extra': len(rn - set(n.tiles)),
           'logical_supports_inside': all(q in data_left for L in (p.logical_x, p.logical_z, n.logical_x, n.logical_z) if L for q, _ in L)}
    out['restored'] = all(out[k] for k in ('p_data_equal', 'n_data_equal', 'data_partition_exact', 'p_tiles_equal', 'n_tiles_equal',
                                            'p_tracking_only_kept', 'logical_supports_inside')) and not stray
    return out


# ── grafted representatives with four neighbours (S4) ─────────────────────

NEIGHBOUR_SIZE = 15
GAPS = (1, 2)
OFFSETS = (0, -1, 1)          # lateral slot offset of the neighbour relative to the W_c range (recorded per case)
MAX_SEAM_RETRIES = 4
MERGE_ROUNDS = 15
R_END = 2
REQUIRED = 15
_HSWAP = {'X': 'Z', 'Z': 'X', 'Y': 'Y'}


def hadamard(code: ci.Code, name: str | None = None) -> ci.Code:
    """X <-> Z on every qubit of the code (tiles, tracking-only generators, logicals swapped)."""
    f = lambda p: None if p is None else ci.pauli((q, _HSWAP[b]) for q, b in p)
    tiles = tuple(sorted((ci.Tile(f(t.pauli), t.measure) for t in code.tiles), key=tile_key))
    return ci.Code(name or code.name + '^H', code.data, tiles, f(code.logical_z), f(code.logical_x), code.rect)


def neighbour_bases(d: int) -> dict[str, Any]:
    """beta_s^N, fixed before the winner is known: per side the majority of the corners' beta_s^P (W_c side tables,
    grafted sides cast no vote), a tie decided by c0 (then the first corner with a pure type)."""
    from cultiv._construction import _surface_finish as sf
    from cultiv._outer import CELLS
    from cultiv._outer import _four_geometry as fg
    corners = [c for dd, c in CELLS if dd == d]
    votes = {s: [fg.side_table(sf.actual_input_code(d, c))[s]['beta'] for c in corners] for s in SIDES}
    out = {}
    for s in SIDES:
        n_x, n_z = votes[s].count('X'), votes[s].count('Z')
        if n_x != n_z:
            out[s] = 'X' if n_x > n_z else 'Z'
        else:
            out[s] = next(b for b in votes[s] if b in ('X', 'Z'))
    return {'beta_N': out, 'votes': {s: list(v) for s, v in votes.items()}, 'rule': 'majority of the corner types; tie -> c0 (first pure corner)'}


def facing_type(code: ci.Code, side: str) -> str | None:
    """Basis of the facing 2-body slots of side s; 'grafted' when the side's outermost data include a non-integer
    (grafted colour-code) key or a facing tile touches one; 'mixed' / None otherwise."""
    ax, sg = {'N': (1, 1), 'S': (1, -1), 'E': (0, 1), 'W': (0, -1)}[side]
    edge = max(sg * q[ax] for q in code.data)
    near = [q for q in code.data if sg * q[ax] >= edge - 1 and not (float(q[0]).is_integer() and float(q[1]).is_integer())]
    if near or not float(edge).is_integer():
        return 'grafted'
    bases = sorted({t.basis for t in facing_slots(code, side, of_p=True)})
    return bases[0] if len(bases) == 1 else ('mixed' if bases else None)


def neighbour(p: ci.Code, side: str, basis: str, gap: int, lateral: tuple[int, int], colouring: str = 'A') -> ci.Code | None:
    """The d15 rect neighbour on ``side`` of P at ``gap`` empty rows, lateral range ``lateral`` (top frame), whose
    facing (bottom in the top frame) slots have type ``basis``, with the given bulk colouring; built in the top frame
    and mapped back (None when that colouring has no such neighbour)."""
    pt = transform_code(p, _FWD[side])
    top = max(q[1] for q in pt.data)
    if top != int(top):
        raise ci.ToolError(f'side {side}: non-integer facing edge {top} (protruding graft)')
    v0 = int(top) + gap + 1
    sides = {'X': 'standard', 'Z': 'exchanged'}[basis]
    n = ci.rect_code(lateral[0], lateral[0] + NEIGHBOUR_SIZE - 1, v0, v0 + NEIGHBOUR_SIZE - 1, colouring, sides, name=f'N_{side}')
    if facing_type(n, 'S') == basis and ci.code_check(n)['k'] == 1:
        return transform_code(n, _INV[side], f'N_{side}')
    return None


def _span_product(m: ci.Code, cands: dict[str, tuple]) -> list[str]:
    sp = ci.Space(m.data)
    b = ci.GF2Basis()
    for t in m.tiles:
        b.add(sp.vec(t.pauli), 0)
    return [k for k, p in cands.items() if b.reduce(sp.vec(p))[0] == 0]


def frame_rows(prior: list | None, p0: ci.Code, h: bool, m: ci.Code) -> list:
    """Extension rows of the merged code M for the realisation model: every S_act generator mapped through P's padding
    rows (``prior``; identity rows of P's tiles when None) into the frame of M (X <-> Z when ``h``); a P tile that M
    no longer contains (a facing slot replaced by band tiles) gets no row, so its production measurement is removed."""
    sw = (lambda p: ci.pauli((q, _HSWAP[b]) for q, b in p)) if h else (lambda p: p)
    rows = prior if prior is not None else [{'kind': 'measured' if t.measure is not None else 'tracking', 'input': t.pauli,
                                             'output': t.pauli, 'added': []} for t in p0.tiles]
    tiles = {t.pauli for t in m.tiles}
    out = []
    for r in rows:
        if r['kind'] not in ('measured', 'tracking'):
            continue
        o = sw(r['output'])
        if o in tiles:
            out.append({'kind': r['kind'], 'input': sw(r['input']), 'output': o,
                        'added': [(q, _HSWAP[b] if h else b) for q, b in r['added']]})
    return out


def seam_case(p0: ci.Code, d: int, c: int, side: str, beta_n: str, *, gaps=GAPS, instrument: bool = True,
              window: bool = False, prior: list | None = None, realisation_negatives: bool = False,
              n_fixed: ci.Code | None = None) -> dict[str, Any]:
    """One (d, c, s) case on the padded patch P0 (physical coordinates): beta_s^P, the map (direct when the facing
    types match, else BA: the frame P^H), the neighbour, the native seam over the gap / band family (first with
    D1), direct vs rho_s construction, K kept / split restored, Pi_s (the unique logical product in the seam span,
    named in the ORIGINAL frame), P1 (static exact distance of M >= 15) and the signed instrument (strip reset,
    15 merge rounds, strip measurement, r_end 2) in the work frame (top frame; X/Z relabelled when the facing type is
    Z, so the existing ZZ instrument tooling applies)."""
    from cultiv._outer import _four_geometry as fg
    row: dict[str, Any] = {'d': d, 'c': c, 'side': side, 'beta_P': facing_type(p0, side), 'beta_N': beta_n}
    if row['beta_P'] == 'grafted':
        # plan-33: the grafted side goes to TCMS (``_four_seam``); G_ext is a historical diagnostic only
        return grafted_seam_case(d, c, p0, beta_n, gaps=gaps, instrument=instrument, window=window, side=side, prior=prior, n_code=n_fixed)
    if row['beta_P'] not in ('X', 'Z'):
        row.update(status='construction_invalid', reason=f'facing boundary of P is {row["beta_P"]}')
        return row
    row['map'] = 'direct' if row['beta_P'] == beta_n else 'BA'
    p1 = p0 if row['map'] == 'direct' else hadamard(p0, 'P^H')
    relabel = beta_n == 'Z'
    g = (lambda x: hadamard(x)) if relabel else (lambda x: x)
    lat = transform_code(ci.rect_code(0, 14, 0, 14), _FWD[side]).rect
    tried = []
    import itertools
    if n_fixed is not None:
        # plan-33 §A1b: the neighbour is fixed by the common layout L_d; only the span and the band colouring are chosen
        top_p = max(q[1] for q in transform_code(p0, _FWD[side]).data if float(q[1]).is_integer())
        gap_f = int(min(q[1] for q in transform_code(n_fixed, _FWD[side]).data) - top_p - 1)
        family = [(None, span, None, gap_f, band) for span in SPANS for band in itertools.product(sfi.BAND_COLOURINGS, repeat=gap_f + 1)]
    else:
        family = [(off, span, ncol, gap, band) for off in OFFSETS for span in SPANS for ncol in ('A', 'B') for gap in gaps
                  for band in itertools.product(sfi.BAND_COLOURINGS, repeat=gap + 1)]
    for off, span, ncol, gap, band in family:
        n = n_fixed if n_fixed is not None else neighbour(p0, side, beta_n, gap, (lat[0] + off, lat[1] + off), ncol)
        if n is None:
            continue
        pw_, nw = g(p1), g(n)
        if True:
            m = merged_code_oriented(pw_, nw, band, side, span=span)
            chk = ci.code_check(m)
            tried.append({'offset': off, 'span': span, 'n_colouring': ncol, 'gap': gap, 'band': list(band), 'k': chk['k'],
                          'noncommuting_pairs': chk['noncommuting_pairs']})
            if chk['k'] != 1 or chk['noncommuting_pairs']:
                continue
            row['offset'], row['span'], row['n_colouring'] = off, span, ncol
            cands = {f'{a}_P{b}_N': ci.pauli(list(getattr(pw_, f'logical_{a.lower()}')) + list(getattr(nw, f'logical_{b.lower()}')))
                     for a in 'XZ' for b in 'XZ'}
            in_span = _span_product(m, cands)
            row.update(gap=gap, band=list(band), tried=tried, k=chk['k'])
            row['pi_work'] = in_span
            # Pi in the original frame: undo the relabel, then (BA) the frame on P
            def orig(name):
                a, b = name[0], name[3]
                if relabel:
                    a, b = _HSWAP[a], _HSWAP[b]
                if row['map'] == 'BA':
                    a = _HSWAP[a]
                return f'{a}_P {b}_N'
            row['pi'] = [orig(x) for x in in_span]
            row['pi_mixed'] = any(x.split()[0][0] != x.split()[1][0] for x in row['pi'])
            md = merged_code_direct(pw_, nw, band, side, span=span)
            row['oriented_equals_direct'] = (m.data, m.tiles) == (md.data, md.tiles)
            row['strip_sites'] = [list(q) for q in sorted(set(m.data) - set(pw_.data) - set(nw.data))]
            row['seam_centres'] = [list(t.measure) for t in m.tiles if t.measure is not None and t not in set(pw_.tiles) | set(nw.tiles)]
            mc = merge_certificate(m, pw_, nw, band, side, span=span)
            sp_ = split(m, pw_, nw, side)
            row['merge_certificate'] = {k: mc[k] for k in ('ok', 'problems')}
            row['split'] = {k: sp_[k] for k in ('restored', 'p_missing', 'p_extra', 'n_missing', 'n_extra', 'stray_tiles')}
            spm = ci.Space(m.data)
            vecs = [spm.vec(u.pauli) for u in m.tiles]
            row['g_c_commute'] = all(spm.commute(spm.vec(t.pauli), v) for t in m.tiles if t.measure is None for v in vecs)
            sd = fg.static_distance(m)
            row['p1'] = sd
            row['p1_ok'] = all(sd[b]['status'] == 'exact' and (sd[b]['value'] or 0) >= REQUIRED for b in 'XZ')
            # D1: commuting, k = 1 and exactly one logical product in the seam span -- Z_P Z_N in the work frame
            row['d1'] = in_span == ['Z_PZ_N'] and row['g_c_commute']
            # review F30: the merge round as a gate circuit (production closures of P in its frame, primitives for N,
            # the band and every re-measured tile; plan-21 D2), required for acceptance
            from cultiv._outer import _four_geometry as fg
            h_eff = (row['map'] == 'BA') != relabel
            rows_m = frame_rows(prior, p0, h_eff, m)
            # review F37: a greedy failure goes to the complete schedule search (``fg.realise``), never a failure by itself
            rz = fg.realise(d, c, {'code': m, 'extension': rows_m, 'h_frame': h_eff})
            row['realisation'] = {k: rz.get(k) for k in ('ok', 'problems', 'n_primitives', 'n_kept_production_flows', 'n_bad_edges',
                                                         'layer_conflicts', 'closure_extensions', 'digest', 'path', 'search_status', 'search')}
            if realisation_negatives:
                row['realisation_negatives'] = {v: not fg.realisation(d, c, {'code': m, 'extension': rows_m, 'h_frame': h_eff}, variant=v)['ok']
                                                for v in ('artificial_edge', 'closure_gate_missing')}
            if instrument:
                row['instrument'] = instrument_case(pw_, nw, m, side, window=window, span=span, ba=row['map'] == 'BA', relabel=relabel)
            row['status'] = 'evaluated'
            return row
    row.update(status='no_seam', tried=tried, reason='no span / neighbour colouring / gap / band with k = 1 and commuting tiles (finite family)')
    # diagnostic: the non-commuting pairs of the attempt with the fewest
    best = min(tried, key=lambda t: (t['noncommuting_pairs'], abs(t['k'] - 1)))
    n = n_fixed if n_fixed is not None else neighbour(p0, side, beta_n, best['gap'], (lat[0] + best['offset'], lat[1] + best['offset']),
                                                      best['n_colouring'])
    m = merged_code_oriented(g(p1), g(n), tuple(best['band']), side, span=best['span'])
    spm = ci.Space(m.data)
    vs = [(t, spm.vec(t.pauli)) for t in m.tiles]
    js = lambda t: {'centre': None if t.measure is None else list(t.measure), 'basis': t.basis, 'support': [list(q) for q, _ in t.pauli]}
    row['best_attempt'] = dict(best, p_rect=list(p0.rect), n_rect=list(n.rect), noncommuting_examples=[
        {'a': js(a), 'b': js(b)} for i, (a, va) in enumerate(vs) for b, vb in vs[i + 1:] if not spm.commute(va, vb)][:4])
    return row


def neighbour_at(side: str, basis: str, facing: int, lateral: tuple[int, int], colouring: str) -> ci.Code | None:
    """The d15 rect neighbour on ``side`` whose facing data row lies at outward coordinate ``facing`` (physical), with
    facing slots of type ``basis``; built in the top frame and mapped back."""
    ax, sg = {'N': (1, 1), 'S': (1, -1), 'E': (0, 1), 'W': (0, -1)}[side]
    # both physical lateral ends are mapped to the top frame: on S (u = -x) and E (u = -y) the lateral axis is
    # reversed, so the top-frame u range is NOT ``lateral`` itself (plan-26 V1: the neighbour was displaced by its
    # own width on S / E sides)
    ends = []
    for l in (lateral[0], lateral[1]):
        q = [0, 0]
        q[ax], q[1 - ax] = facing, l
        ends.append(_FWD[side](*q))
    v0 = int(ends[0][1])
    u0 = int(min(e[0] for e in ends))
    sides = {'X': 'standard', 'Z': 'exchanged'}[basis]
    n = ci.rect_code(u0, u0 + NEIGHBOUR_SIZE - 1, v0, v0 + NEIGHBOUR_SIZE - 1, colouring, sides, name=f'N_{side}')
    if facing_type(n, 'S') != basis or ci.code_check(n)['k'] != 1:
        return None
    return transform_code(n, _INV[side], f'N_{side}')


def _compose(prior: list | None, rows: list, ba: bool) -> list:
    """Extension rows of the merge composed with the padding rows of P (input = the S_act generator, added = every
    added qubit), in the frame of the merge (BA: letters swapped on the padding rows)."""
    if not prior:
        return rows
    sw = (lambda p: ci.pauli((q, _HSWAP[b]) for q, b in p)) if ba else (lambda p: p)
    by_out = {sw(r['output']): r for r in prior if r['kind'] == 'measured'}
    out = []
    for r in rows:
        pr_ = by_out.get(r['input'])
        if pr_ is None:
            out.append(r)
            continue
        out.append(dict(r, input=sw(pr_['input']), added=[(q, _HSWAP[b] if ba else b) for q, b in pr_['added']] + list(r['added'])))
    return out


def grafted_seam_case(d: int, c: int, p0: ci.Code, beta_n: str, *, gaps=GAPS, instrument: bool = True, window: bool = False,
                      side: str | None = None, prior: list | None = None, method: str = 'tcms', cand: str | None = None,
                      n_code: ci.Code | None = None) -> dict[str, Any]:
    """The (d, c, s) case of the grafted side.  plan-33 (rev 6): by default (and on every representative / stored path)
    the TCMS family (``_four_seam.tcms_case`` on this patch, candidate ``cand`` -- default the first declared --, the
    neighbour of the common layout when ``n_code`` is given).  ``method='gext'``: the plan-24 G_ext family, a HISTORICAL
    diagnostic only (never evidence, never a family-exhaustion argument); ``method='plan21'``: the plan-21 family, also
    historical.
    plan-21 R3 (historical): the (d, c, s) case of the grafted side, enumerated (no early exclusion).
    plan-21 R3: the (d, c, s) case of the grafted side, enumerated (no early exclusion).  beta_s^P is the D1 type;
    direct when it equals beta_s^N, else BA (P^H, the production round in the H frame).  Family: offset x neighbour
    colouring x gap x band colouring per cell row x completion order; the merged code by ``merge_grafted``; D1 (k = 1,
    commuting, exactly one logical product in the span, named in the original frame), the hardware realisation of
    the merge round (production closure in the frame, closure extension, primitives), P1, then the signed instrument.
    No member passing: ``finite_family_failure`` with the family size and the best member's reason."""
    import itertools
    from cultiv._outer import _four_geometry as fg
    side = fg.grafted_side(p0) or side
    if method == 'tcms':
        from cultiv._outer import _four_seam as fs
        return fs.tcms_case(d, c, side, cand or fs.CANDIDATES[0], n_code=n_code, heavy=instrument, window=window,
                            gp={'code': p0, 'extension': prior})
    if method == 'gext':
        # plan-24 (historical diagnostic only since plan-33): the native extension family G_ext
        return gext_case(d, c, p0, beta_n, side, prior=prior, gaps=gaps, instrument=instrument, window=window)
    if method != 'plan21':
        raise ValueError(method)
    bc = fg.boundary_classification(p0)[side]
    row: dict[str, Any] = {'d': d, 'c': c, 'side': side, 'beta_P': bc['beta'], 'beta_N': beta_n, 'grafted': True}
    if bc['beta'] not in ('X', 'Z'):
        row.update(status='construction_invalid', reason=f'D1 beta {bc["beta"]}',
                   classification={k: bc[k] for k in ('slot_bases', 'n_slots', 'edge', 'logical_along', 'max_protrusion', 'grafted')})
        return row
    ba = bc['beta'] != beta_n
    row['map'] = 'BA' if ba else 'direct'
    p1 = hadamard(p0, 'P^H') if ba else p0
    ax, sg = {'N': (1, 1), 'S': (1, -1), 'E': (0, 1), 'W': (0, -1)}[side]
    e = bc['edge']
    first = int(e + sg * (int(bc['max_protrusion']) + 1))
    lat = transform_code(ci.rect_code(0, 14, 0, 14), _FWD[side]).rect
    lat_phys = sorted({int(q[1 - ax]) for q in ci.rect_code(0, 14, 0, 14).data})
    tried, n_family = [], 0
    for gap in gaps:
        n_edge = first + sg * gap
        cell_rows = list(range(min(e, n_edge), max(e, n_edge)))
        for off, ncol, band_t, order in itertools.product(OFFSETS, ('A', 'B'), itertools.product(sfi.BAND_COLOURINGS, repeat=len(cell_rows)),
                                                           fg.GRAFT_ORDERS):
            n_family += 1
            n = neighbour_at(side, beta_n, n_edge, (lat_phys[0] + off, lat_phys[-1] + off), ncol)
            if n is None:
                continue
            band = dict(zip(cell_rows, band_t))
            # adaptive holes (as for the grafted padding): strip qubits around an uncompletable boundary tile, without
            # X and Z cover, or without a closure-extension realisation become holes; every exclusion recorded
            excl: set = set()
            for _attempt in range(MAX_SEAM_RETRIES + 1):
                mg = fg.merge_grafted(d, c, p1, n, gap, band, order=order, h=ba, exclude=frozenset(excl), side=side)
                t = {'gap': gap, 'offset': off, 'n_colouring': ncol, 'band': list(band_t), 'order': order, 'status': mg['status'],
                     'k': mg.get('k'), 'noncommuting_pairs': mg.get('noncommuting_pairs'), 'reason': mg.get('reason'),
                     'excluded': sorted(excl)}
                rz, in_span = None, []
                if mg['status'] == 'constructed':
                    m = mg['code']
                    cands = {f'{a}_P{b}_N': ci.pauli(list(getattr(p1, f'logical_{a.lower()}')) + list(getattr(n, f'logical_{b.lower()}')))
                             for a in 'XZ' for b in 'XZ'}
                    in_span = _span_product(m, cands)
                    t['pi_work'] = in_span
                    if len(in_span) == 1:
                        rz = fg.realisation(d, c, {'code': m, 'extension': _compose(prior, mg['extension'], ba), 'h_frame': ba})
                        t['realisation'] = {k: rz[k] for k in ('ok', 'problems', 'n_primitives', 'closure_extensions', 'extension_failures')}
                        t['structure'] = mg['structure']
                        if rz['ok'] and mg['structure']['ok']:
                            break
                        new = {tuple(f['qubit']) for f in rz['extension_failures']}
                    else:
                        new = set(mg.get('uncovered') or [])
                else:
                    new = set(mg.get('uncovered') or []) | set(mg.get('blocked') or [])
                if not new - excl:
                    break
                excl |= new
            tried.append(t)
            if rz is None or not rz['ok'] or not mg['structure']['ok']:
                continue
            sd = fg.static_distance(m)
            t['p1'] = sd
            p1_ok = all(sd[b]['status'] == 'exact' and (sd[b]['value'] or 0) >= REQUIRED for b in 'XZ')
            a_, b_ = in_span[0][0], in_span[0][3]
            row.update(gap=gap, offset=off, n_colouring=ncol, band=list(band_t), order=order, k=1, pi_work=in_span,
                       pi=[f'{_HSWAP[a_] if ba else a_}_P {b_}_N'], realisation=t['realisation'], p1=sd, p1_ok=p1_ok,
                       strip=mg['strip'], holes=mg['holes'], n_family=n_family, tried=tried[-5:], excluded=sorted(excl),
                       grafted_structure=mg['structure'])
            row['pi_mixed'] = row['pi'][0][0] != row['pi'][0][4]
            row['d1'] = True
            if instrument and p1_ok:
                relabel = in_span[0] != 'Z_PZ_N'
                g = hadamard if relabel else (lambda x: x)
                row['instrument'] = instrument_case(g(p1), g(n), g(m), side, window=window, ba=ba, relabel=relabel, strip_keys=mg['strip'])
            row['status'] = 'evaluated'
            return row
    best = min(tried, key=lambda t: (t['status'] != 'constructed', t.get('noncommuting_pairs') or 0, abs((t.get('k') or 9) - 1)), default=None)
    row.update(status='finite_family_failure', n_family=n_family, n_constructed=sum(1 for t in tried if t['status'] == 'constructed'),
               best=best, reason='no member passes construction, D1 and the hardware realisation (finite family; never an impossibility)')
    return row


def gext_modes(d: int, c: int, p0: ci.Code, beta_n: str, side: str, *, gaps=GAPS) -> list[tuple]:
    """Every G_ext construction mode of the grafted side, in a deterministic order: (delta, lateral, e3, gap, offset,
    neighbour colouring, band)."""
    import itertools
    from cultiv._outer import _four_geometry as fg
    bc = fg.boundary_classification(p0)[side]
    e = bc['edge']
    sg = {'N': 1, 'S': -1, 'E': 1, 'W': -1}[side]
    out = []
    for delta, lateral, e3, gap in itertools.product(fg.GEXT_DELTAS, fg.GEXT_LATERAL, (False, True), gaps):
        n_edge = int(e + sg * (int(bc['max_protrusion']) + 1)) + sg * gap
        cell_rows = list(range(min(e, n_edge), max(e, n_edge)))       # the cell rows between P's edge and N
        for off, ncol in itertools.product(OFFSETS, ('A', 'B')):
            for band_t in itertools.product(sfi.BAND_COLOURINGS, repeat=len(cell_rows)):
                out.append((delta, lateral, e3, gap, off, ncol, tuple(zip(cell_rows, band_t))))
    return out


def _ckpt_key(d, c, p0, beta_n, side, prior, modes) -> dict[str, Any]:
    """The identity of one G_ext search (budgets excluded: a search stopped at a budget resumes with a larger one)."""
    from cultiv._outer import _store
    return {'d': d, 'c': c, 'side': side, 'beta_n': beta_n, 'p0': ci._sha(str((p0.data, p0.tiles))), 'prior': ci._sha(str(prior)),
            'modes': ci._sha(str(modes)), 'source': _store.source_fingerprint('four_interface')['combined']}


def ckpt_load(directory, key: dict[str, Any]) -> dict[str, Any] | None:
    """The stored progress of a G_ext search with exactly this key (source fingerprint included); a corrupt or
    foreign checkpoint is ignored (the search restarts from the first mode)."""
    import json
    from pathlib import Path
    from cultiv._outer import _store
    path = Path(directory) / f'gext-{_store.sha(key)[:20]}.json'
    try:
        obj = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if obj.get('key') != json.loads(json.dumps(key)) or _store.sha(obj.get('state')) != obj.get('state_sha256'):
        return None
    return obj['state']


def ckpt_save(directory, key: dict[str, Any], state: dict[str, Any]) -> None:
    """Atomic replace (temporary file, fsync, rename) of the progress record of one G_ext search."""
    import json
    import os
    from pathlib import Path
    from cultiv._outer import _store
    d_ = Path(directory)
    d_.mkdir(parents=True, exist_ok=True)
    path = d_ / f'gext-{_store.sha(key)[:20]}.json'
    state = json.loads(json.dumps(state, default=str))
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with open(tmp, 'w') as f:
        f.write(json.dumps({'key': key, 'state': state, 'state_sha256': _store.sha(state)}, default=str) + '\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


CLASS_BUDGET = 200000


def gext_case(d: int, c: int, p0: ci.Code, beta_n: str, side: str, *, prior: list | None = None, gaps=GAPS, instrument: bool = True,
              window: bool = True, budget: int = 20000, modes=None, member_budget: int = 2000, class_budget: int = CLASS_BUDGET,
              checkpoint_dir=None, until_done: bool = False) -> dict[str, Any]:
    """``checkpoint_dir``: the progress (next mode, position inside a mode -- E1 stream state or member / variant --,
    counts, rule totals, member summaries) is saved atomically under a writer lock and a later call with the same key
    resumes from it (review F36, plan-28 D4); the complete E1 class manifests are stored content-addressed under
    ``<checkpoint_dir>/e1``.  Budgets per call: ``class_budget`` visited E1 class-search nodes, ``member_budget``
    variants (structure, realisation, instrument), ``budget`` schedule-search nodes per member unit; a budget stop is
    'unresolved' (with ``budget_stop``).  ``until_done`` (needs ``checkpoint_dir``): the call is repeated unit by unit
    from the checkpoint until the search ends (the approved unlimited operating policy; every unit is durable)."""
    kw = dict(prior=prior, gaps=gaps, instrument=instrument, window=window, budget=budget, member_budget=member_budget,
              class_budget=class_budget)
    if checkpoint_dir is None:
        return _gext_case(d, c, p0, beta_n, side, modes=modes, **kw)
    from pathlib import Path
    from cultiv._outer import _store
    modes = gext_modes(d, c, p0, beta_n, side, gaps=gaps) if modes is None else modes
    key = _ckpt_key(d, c, p0, beta_n, side, prior, modes)
    units = 0
    while True:
        with _store.writer_lock(f'gext-{_store.sha(key)[:20]}', checkpoint_dir):
            state = ckpt_load(checkpoint_dir, key)
            row = _gext_case(d, c, p0, beta_n, side, modes=modes, resume=state, save=lambda st: ckpt_save(checkpoint_dir, key, st),
                             e1_store=Path(checkpoint_dir) / 'e1', **kw)
        units += 1
        if not (until_done and row.get('budget_stop')):
            return dict(row, units=units) if until_done else row


def _gext_case(d: int, c: int, p0: ci.Code, beta_n: str, side: str, *, prior: list | None = None, gaps=GAPS, instrument: bool = True,
               window: bool = True, budget: int = 20000, modes=None, member_budget: int = 2000, class_budget: int = CLASS_BUDGET,
               resume: dict | None = None, save=None, e1_store=None) -> dict[str, Any]:
    """plan-24 G_ext for one grafted (d, c, s): every mode (``gext_modes``) through construction (E1, (a), (b), D1), then
    for each passing member in order the complete realisation search (E2, (d)), the instrument (e) and P1 / merge window
    (f); the first member passing everything is adopted.  Status: 'evaluated' (adopted member with its tuple),
    'finite_family_failure' (every mode enumerated, every prune by a recorded E1 / K1-K3 rule, no truncation, no
    member accepted) or 'unresolved' (any truncation, budget or illegal manifest).  Never an impossibility."""
    from cultiv._outer import _four_geometry as fg
    bc = fg.boundary_classification(p0)[side]
    ba = bc['beta'] != beta_n
    p1 = hadamard(p0, 'P^H') if ba else p0
    ax = 1 if side in ('N', 'S') else 0
    lat_phys = sorted({int(q[1 - ax]) for q in ci.rect_code(0, 14, 0, 14).data})
    sg = {'N': 1, 'S': -1, 'E': 1, 'W': -1}[side]
    modes = gext_modes(d, c, p0, beta_n, side, gaps=gaps) if modes is None else modes
    counts = {'modes': len(modes), 'modes_visited': 0, 'neighbour_missing': 0, 'invalid': 0, 'a_fixed_noncommuting': 0,
              'e1_unsolvable': 0, 'e1_truncated': 0, 'classes_total': 0, 'classes_evaluated': 0, 'a_rank_disagreement': 0, 'variants': 0,
              'members_evaluated': 0, 'ok_a': 0, 'ok_d1': 0, 'ok_b': 0, 'realisation_accepted': 0,
              'realisation_unresolved': 0, 'p1_ok': 0, 'instrument_ok': 0}
    row: dict[str, Any] = {'d': d, 'c': c, 'side': side, 'grafted': True, 'family': 'G_ext', 'beta_P': bc['beta'],
                           'beta_N': beta_n, 'map': 'BA' if ba else 'direct', 'construction': counts}
    unresolved, members, best = False, [], None
    e1_rules: dict[str, int] = {}
    k_rules = {'K1': 0, 'K2': 0, 'K3': 0}
    unsolvable_tiles: dict[str, int] = {}
    fixed_groups: dict[str, int] = {}
    fixed_examples: list = []
    k_hist: dict[str, int] = {}                          # k of the commuting classes (diagnostic for (a))
    row['e1_rules'], row['k_rules'], row['unsolvable_tiles'], row['commuting_class_k'] = e1_rules, k_rules, unsolvable_tiles, k_hist
    row['fixed_noncommuting'] = {'by_groups': fixed_groups, 'examples': fixed_examples}

    for k_ in ('classes_noncommuting', 'classes_commuting', 'k_gt1_beta_ok', 'k_gt1_beta_zero', 'k1_beta_zero', 'k_crosschecked',
               'k_crosscheck_disagree'):
        counts[k_] = 0
    mode_reason: list = []                               # V4 not_applicable: the exclusion reason of every mode, in order
    e1_manifests: list = []                              # per enumerated mode: its E1 class manifest record (plan-28 D3)
    v4_target = None                                     # (k, mode index, class index): first evaluable k > 1 member
    start, pos, pending = 0, None, None
    if resume and resume.get('adopted_row'):
        return dict(resume['adopted_row'], resumed_from={'adopted': True})
    if resume:
        # resume (review F36, plan-26 S3b): every tally of the finished part is restored; the search continues at the
        # stored position -- next mode, or (mode, class, variant) inside a mode, with the truncated schedule manifest
        # of that variant
        start, unresolved, members = int(resume['next_mode']), bool(resume['unresolved']), list(resume['members'])
        counts.update(resume['counts'])
        for dst, k_ in ((e1_rules, 'e1_rules'), (k_rules, 'k_rules'), (unsolvable_tiles, 'unsolvable_tiles'), (fixed_groups, 'fixed_groups'),
                        (k_hist, 'k_hist')):
            dst.update(resume.get(k_) or {})
        fixed_examples.extend(resume['fixed_examples'])
        mode_reason.extend(resume.get('mode_reason') or [])
        v4_target = tuple(resume['v4_target']) if resume.get('v4_target') else None
        e1_manifests.extend(resume.get('e1_manifests') or [])
        best = (tuple(resume['best'][0]), resume['best'][1]) if resume.get('best') else None
        pos, pending = resume.get('pos'), resume.get('pending_schedule')
        row['resumed_from'] = {'mode': start, 'pos': pos, 'pending_schedule': pending is not None}
        # ``unresolved`` in a checkpoint is a genuine one (truncated E1, rank disagreement, illegal manifest); a budget
        # stop is never stored as such, it is lifted by resuming with a larger budget

    def snapshot(next_mode, at=None, sched=None):
        return {'next_mode': next_mode, 'pos': at, 'pending_schedule': sched, 'unresolved': unresolved, 'members': members,
                'counts': counts, 'e1_rules': e1_rules, 'k_rules': k_rules, 'unsolvable_tiles': unsolvable_tiles,
                'fixed_groups': fixed_groups, 'k_hist': k_hist, 'fixed_examples': fixed_examples, 'mode_reason': mode_reason,
                'v4_target': list(v4_target) if v4_target else None, 'best': list(best) if best else None,
                'e1_manifests': e1_manifests}

    def checkpoint(next_mode, at=None, sched=None):
        if save is not None:
            save(snapshot(next_mode, at, sched))

    def build_mode(mode):
        delta, lateral, e3, gap, off, ncol, band = mode
        n_edge = int(bc['edge'] + sg * (int(bc['max_protrusion']) + 1)) + sg * gap
        n = neighbour_at(side, beta_n, n_edge, (lat_phys[0] + off, lat_phys[-1] + off), ncol)
        if n is None:
            return n, None
        return n, fg.gext_construct(d, c, p1, n, side, gap, dict(band), delta=delta, lateral=lateral, e3=e3, lazy=True)

    def class_pass(mi, mode, r, total, leaves):
        """(a) / D1 per class (group functions) from the complete E1 class stream: the commuting classes are its
        leaves (with k by rank), the non-commuting ones its pruned intervals (V3); the k cross-check (V2) on every class
        of the mode's minimal k and on a deterministic side-wide sample; returns the classes with k = 1 in order."""
        nonlocal v4_target, best
        commuting = []
        for cidx, k in leaves:
            cls = r['class_at'](cidx)
            commuting.append((cidx, cls, r['class_solution'](cls), True, k))
        counts['classes_evaluated'] += total
        counts['classes_noncommuting'] += total - len(commuting)
        counts['classes_commuting'] += len(commuting)
        kmin = min((x[4] for x in commuting), default=None)
        first_idx = counts['classes_commuting'] - len(commuting)
        for j, (cidx, cls, sol0, comm, k) in enumerate(commuting):
            k_hist[str(k)] = k_hist.get(str(k), 0) + 1
            sample = (first_idx + j) % 8 == 0 and counts.get('k_sampled', 0) < 64
            if k == kmin or sample:
                # V2: the full ``code_check`` on every minimal-k class of the mode and on a deterministic side-wide
                # sample (every 8th commuting class, at most 64)
                counts['k_sampled'] = counts.get('k_sampled', 0) + int(sample)
                counts['k_crosschecked'] += 1
                if r['build_member'](sol0)['k'] != k:
                    counts['k_crosscheck_disagree'] += 1
        beta_any = {}
        for cidx, cls, sol0, comm, k in commuting:
            beta_any[cidx] = next(r['variants'](cls, {}), None) is not None
            if k != 1:
                counts['k_gt1_beta_ok' if beta_any[cidx] else 'k_gt1_beta_zero'] += 1
                if beta_any[cidx] and (v4_target is None or k < v4_target[0]):
                    v4_target = (k, mi, cidx)
            elif not beta_any[cidx]:
                counts['k1_beta_zero'] += 1
            if best is None or (0, abs(k - 1)) < best[0]:
                cover = {q: set() for q in r['strip']}
                for t in list(r['fixed']) + fg.complete_tiles(r['boundary'], sol0):
                    for q, b in t.pauli:
                        if q in cover:
                            cover[q].add(b)
                best = ((0, abs(k - 1)), {'mode': mode, 'k': k, 'noncommuting_pairs': 0, 'n_strip': len(r['strip']),
                                          'holes': r['holes'], 'adaptive_holes': r.get('adaptive_holes'), 'beta_variants': beta_any[cidx],
                                          'uncovered': sorted(q for q, bs in cover.items() if not {'X', 'Z'} <= bs)})
        if not commuting:
            reason = 'classes_all_noncommuting'
        elif not any(beta_any.values()):
            reason = 'beta_zero_variants'
        elif not any(k == 1 and beta_any[cidx] for cidx, _, _, _, k in commuting):
            reason = 'classes_a_fail'
        else:
            reason = 'members_evaluated'
        return [(cidx, cls, sol0) for cidx, cls, sol0, comm, k in commuting if k == 1 and beta_any[cidx]], reason

    def store_manifest(mi, man, probs):
        """The complete E1 class manifest of mode ``mi`` (plan-28 D3): content-addressed immutable file under
        ``e1_store`` (with a checkpoint directory) or inline in the row; its verification result is kept."""
        rec_ = {'mode_index': mi, 'digest': man['digest'], 'total': man['total'], 'leaves': man['counts']['leaves'],
                'pruned_weight': man['counts']['pruned_weight'], 'problems': probs}
        if e1_store is None:
            return dict(rec_, store='inline', manifest=man)
        import os
        from pathlib import Path
        dd = Path(e1_store)
        dd.mkdir(parents=True, exist_ok=True)
        path = dd / f'{man["digest"]}.json'
        if not path.exists():
            tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
            with open(tmp, 'w') as f:
                f.write(json.dumps(man, sort_keys=True) + '\n')
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        return dict(rec_, store='file')

    budget_stop = False
    nodes_left = class_budget                            # visited E1 class-search nodes allowed in this call
    members_this_call = 0
    for mi in range(start, len(modes)):
        mode = modes[mi]
        rpos = pos if (pos is not None and int(pos['mode']) == mi) else None
        stage = (rpos or {}).get('stage')
        n, r = build_mode(mode)
        sstate = None
        if rpos is None:
            if nodes_left <= 0:
                # node budget used up: stop BEFORE any tally of this mode, the checkpoint resumes at this mode
                budget_stop = True
                checkpoint(mi)
                break
            counts['modes_visited'] += 1
            if n is None:
                counts['neighbour_missing'] += 1
                mode_reason.append('neighbour_missing')
                checkpoint(mi + 1)
                continue
            if r['status'] != 'enumerated':
                counts['invalid'] += 1
                mode_reason.append(f'invalid: {r.get("reason")}')
                checkpoint(mi + 1)
                continue
            if r.get('adaptive_holes'):
                counts['modes_with_adaptive_holes'] = counts.get('modes_with_adaptive_holes', 0) + 1
            fnc = r['fixed_noncommuting']
            if fnc['count']:
                # (a) decided for the whole mode: E1 never touches the fixed tiles (``fg.fixed_noncommuting``)
                counts['a_fixed_noncommuting'] += 1
                for k_, v_ in fnc['by_groups'].items():
                    fixed_groups[k_] = fixed_groups.get(k_, 0) + v_
                if len(fixed_examples) < 4:
                    fixed_examples.append({'mode': mode, 'count': fnc['count'], 'examples': fnc['examples'][:3]})
                mode_reason.append('fixed_noncommuting')
                checkpoint(mi + 1)
                continue
            for k_, v_ in (r['e1'].get('prunes') or {}).items():
                e1_rules[k_] = e1_rules.get(k_, 0) + v_
            if r['e1'].get('unsolvable'):
                counts['e1_unsolvable'] += 1
                ut = str((r['e1'].get('unsolvable_tile') or {}).get('centre'))
                unsolvable_tiles[ut] = unsolvable_tiles.get(ut, 0) + 1
                mode_reason.append('e1_unsolvable')
                checkpoint(mi + 1)
                continue
            stage = 'classes'
        elif stage == 'classes':
            sstate = rpos['stream']
        if stage == 'classes':
            # plan-28 D3 / D4: every class of the mode by the lazy stream (no class-count cutoff); a node-budget stop
            # inside the mode saves the stream state (next class number, intervals) and a later call continues there
            res = r['class_stream'](budget=max(nodes_left, 0), resume=sstate)
            nodes_left -= res['nodes_used']
            if res['status'] == 'budget_stop':
                budget_stop = True
                checkpoint(mi, {'mode': mi, 'stage': 'classes', 'stream': res['state']})
                break
            man = res['manifest']
            mprobs = r['check_e1_manifest'](man)          # the independent verifier, before any use of the classes
            e1_manifests.append(store_manifest(mi, man, mprobs))
            if mprobs:
                counts['e1_manifest_illegal'] = counts.get('e1_manifest_illegal', 0) + 1
                unresolved = True
                mode_reason.append('e1_manifest_illegal')
                checkpoint(mi + 1)
                continue
            counts['classes_total'] += man['total']
            k1, reason = class_pass(mi, mode, r, man['total'], res['leaves'])
            mode_reason.append(reason)
            k1_idx = [cidx for cidx, _, _ in k1]
            mpos = None
        else:
            # resuming inside the member stage of this mode: its class pass was tallied before the stop; the k = 1
            # classes are taken from the checkpoint
            k1_idx = [int(x) for x in rpos['k1']]
            k1 = [(cidx, r['class_at'](cidx), r['class_solution'](r['class_at'](cidx))) for cidx in k1_idx]
            mpos = rpos
        cands = {f'{a}_P{b}_N': ci.pauli(list(getattr(p1, f'logical_{a.lower()}')) + list(getattr(n, f'logical_{b.lower()}')))
                 for a in 'XZ' for b in 'XZ'}
        stop = False
        for cidx, cls, sol0 in k1:
            here = mpos is not None and int(mpos['class']) == cidx
            if mpos is not None and cidx < int(mpos['class']):
                continue
            gm = r['build_member'](sol0)
            if not here:
                if not gm['ok_a']:                       # the full check must agree with the rank (tool consistency)
                    counts['a_rank_disagreement'] += 1
                    unresolved = True
                    continue
                counts['ok_a'] += 1
            in_span = _span_product(gm['code'], cands)
            if len(in_span) != 1:
                continue
            if not here:
                counts['ok_d1'] += 1
            e1v: dict[str, int] = {}
            for vidx, sol in enumerate(r['variants'](cls, e1v)):
                if here and vidx < int(mpos['variant']):
                    continue
                at = {'mode': mi, 'stage': 'members', 'k1': k1_idx, 'class': cidx, 'variant': vidx}
                sched = pending if (here and vidx == int(mpos['variant'])) else None
                if members_this_call >= member_budget:
                    budget_stop = stop = True
                    checkpoint(mi, at, sched)
                    break
                members_this_call += 1
                counts['members_evaluated'] += 1
                counts['variants'] += 1
                mem = r['build_member'](sol)
                if not mem['structure']['ok']:
                    continue
                counts['ok_b'] += 1
                gpl = {'code': mem['code'], 'extension': _compose(prior, mem['extension'], ba), 'h_frame': ba}
                rs = fg.realisation_search(d, c, gpl, budget=budget, resume=sched)
                man = rs.get('manifest') or {}
                if rs['status'] == 'unresolved' and man.get('truncated'):
                    # the schedule search of this variant stopped at its budget: the position and the truncated
                    # manifest are saved, a later call resumes this very search (review F36)
                    counts['members_evaluated'] -= 1
                    counts['variants'] -= 1
                    counts['ok_b'] -= 1
                    budget_stop = stop = True
                    checkpoint(mi, at, man)
                    break
                rec = {'mode': mode, 'solution': mem['solution'], 'realisation': {k: rs.get(k) for k in ('status', 'path', 'digest', 'assignment')},
                       'manifest': man or None}
                members.append(rec)
                for k_, v_ in (man.get('prunes') or {}).items():
                    k_rules[k_] = k_rules.get(k_, 0) + v_
                if rs['status'] == 'unresolved':
                    unresolved = True
                    counts['realisation_unresolved'] += 1
                if rs['status'] != 'accepted':
                    continue
                counts['realisation_accepted'] += 1
                m = mem['code']
                sd = fg.static_distance(m)
                rec['p1'] = sd
                if not all(sd[b]['status'] == 'exact' and (sd[b]['value'] or 0) >= REQUIRED for b in 'XZ'):
                    continue
                counts['p1_ok'] += 1
                relabel = in_span[0] != 'Z_PZ_N'
                g = hadamard if relabel else (lambda x: x)
                ins = instrument_case(g(p1), g(n), g(m), side, window=window, ba=ba, relabel=relabel, strip_keys=r['strip']) if instrument else {}
                rec['instrument_ok'] = bool(ins.get('ok') and ins.get('window_all_pass'))
                if instrument and not rec['instrument_ok']:
                    continue
                counts['instrument_ok'] += 1
                a_, b_ = in_span[0][0], in_span[0][3]
                row.update(status='evaluated', mode=mode, solution=mem['solution'], d1=True, k=1, pi_work=in_span,
                           pi=[f'{_HSWAP[a_] if ba else a_}_P {b_}_N'], p1=sd, p1_ok=True, strip=r['strip'], holes=r['holes'],
                           connection_cells=r['connection_cells'], grafted_structure=mem['structure'],
                           realisation={'ok': True, 'path': rs['path'], 'digest': rs['digest'], 'assignment': rs.get('assignment'),
                                        'manifest': man or None},
                           instrument=ins, members_tried=len(members), members=members, e1_manifests=e1_manifests,
                           e1_manifest_store='inline' if e1_store is None else 'file',
                           member_tuple={'mode': list(mode), 'solution': [[i, [list(q) for q in qs]] for i, qs in mem['solution']],
                                         **_sigma_rho(rs)})
                row['pi_mixed'] = row['pi'][0][0] != row['pi'][0][4]
                if save is not None:
                    # a finished (adopted) search is stored as such: a later call returns it, never re-evaluates it
                    save(dict(snapshot(mi, at), adopted_row=json.loads(json.dumps(row, default=str))))
                return row
            e1_rules['E1-beta-conflict'] = e1_rules.get('E1-beta-conflict', 0) + e1v.get('E1-beta-conflict', 0)
            if stop:
                break
        if stop:
            break
        pos = None
        checkpoint(mi + 1)
    row.update(status='unresolved' if (unresolved or budget_stop) else 'finite_family_failure', members=members, n_members=len(members),
               budget_stop=budget_stop, best_construction=best[1] if best else None, member_budget=member_budget, class_budget=class_budget,
               e1_manifests=e1_manifests, e1_manifest_store='inline' if e1_store is None else 'file',
               mode_reason_counts={x: mode_reason.count(x) for x in sorted(set(mode_reason))}, mode_reason=mode_reason,
               v4_target={'k': v4_target[0], 'mode_index': v4_target[1], 'class_index': v4_target[2]} if v4_target else None,
               reason=('budget / truncation in the search (not a failure)' if (unresolved or budget_stop) else
                        'every G_ext mode, solution and schedule explored with only recorded rules; none passes (finite family; never an impossibility)'))
    return row


def _sigma_rho(rs: dict) -> dict[str, Any]:
    """The sigma and rho parts of an accepted schedule (variable index -> value index; None on the greedy path,
    whose round is the search's first leaf)."""
    a = rs.get('assignment')
    if a is None:
        return {'sigma': None, 'rho': None}
    kinds = [v.get('kind') for v in rs.get('variables') or []]
    return {'sigma': {str(k): v for k, v in a.items() if kinds[int(k)] != 'rho'},
            'rho': {str(k): v for k, v in a.items() if kinds[int(k)] == 'rho'}}


def gext_reconstruct(d: int, c: int, p0: ci.Code, beta_n: str, side: str, member_tuple: dict, *, prior: list | None = None) -> dict[str, Any]:
    """The merged code, its structural certificate and the round-circuit digest rebuilt from a stored member tuple alone
    (mode, E1 solution, sigma assignment): byte identity with the stored values is required by the judge."""
    from cultiv._construction import _packed_realisation as pr
    from cultiv._outer import _four_geometry as fg
    bc = fg.boundary_classification(p0)[side]
    ba = bc['beta'] != beta_n
    p1 = hadamard(p0, 'P^H') if ba else p0
    delta, lateral, e3, gap, off, ncol, band = member_tuple['mode']
    band = tuple(tuple(x) for x in band)
    ax = 1 if side in ('N', 'S') else 0
    sg = {'N': 1, 'S': -1, 'E': 1, 'W': -1}[side]
    lat_phys = sorted({int(q[1 - ax]) for q in ci.rect_code(0, 14, 0, 14).data})
    n_edge = int(bc['edge'] + sg * (int(bc['max_protrusion']) + 1)) + sg * gap
    n = neighbour_at(side, beta_n, n_edge, (lat_phys[0] + off, lat_phys[-1] + off), ncol)
    if n is None:
        return {'ok': False, 'reason': 'neighbour not reconstructible'}
    mode = (delta, lateral, e3, gap, off, ncol, band)
    if mode not in set(gext_modes(d, c, p0, beta_n, side)):
        return {'ok': False, 'reason': 'mode outside the declared G_ext modes'}
    r = fg.gext_construct(d, c, p1, n, side, gap, dict(band), delta=delta, lateral=lateral, e3=e3, lazy=True)
    want = tuple((int(i), tuple(tuple(q) for q in qs)) for i, qs in member_tuple['solution'])
    if r.get('status') != 'enumerated' or r['fixed_noncommuting']['count']:
        return {'ok': False, 'reason': f'mode does not construct ({r.get("status")}: {r.get("reason")}; '
                                      f'fixed noncommuting {(r.get("fixed_noncommuting") or {}).get("count")})'}
    # an E1 solution is exactly: one completion per boundary tile, strip qubits within the radius, beta consistent,
    # commuting with every fixed tile and with each other (independent check, ``fg.e1_check_solution``)
    if [i for i, _ in want] != list(range(len(r['boundary']))) or fg.e1_check_solution(r['boundary'], r['fixed'], r['strip'], want):
        return {'ok': False, 'reason': 'E1 solution not reproduced'}
    mem = r['build_member'](want)
    gpl = {'code': mem['code'], 'extension': _compose(prior, mem['extension'], ba), 'h_frame': ba}
    if member_tuple.get('sigma') or member_tuple.get('rho'):
        # the search space is re-derived exactly as in ``realisation_search`` (same deterministic variable order)
        sp_ = fg.search_space(d, c, gpl)
        assign = {int(k): int(v) for part in ('sigma', 'rho') for k, v in (member_tuple.get(part) or {}).items()}
        digest = ci._sha(str(fg._sched_build(sp_['units'], sp_['variables'], assign)))
    else:
        digest = fg.realisation(d, c, gpl)['digest']
    return {'ok': True, 'code_digest': ci._sha(str((mem['code'].data, mem['code'].tiles))), 'structure': mem['structure'], 'digest': digest}


# ── plan-26 S3d: independent review of the G_ext verdict (V1-V8) ─────────────────────────────────────────────────
#
# Each item is 'pass' / 'defect' (a tool or rule error: the side cannot be a verified failure) / 'family_limit' (a
# property of the approved family, recorded) / 'not_applicable' (with its reason).  A side is a verified family
# failure only with 100 % mode coverage (every mode either evaluated with every class failing (a), or excluded by a
# reason linked to defect-free review items), no defect, V4 applied or a linked not_applicable, and no truncation.

REASON_LINKS = {'neighbour_missing': ('V6',), 'invalid': ('V6', 'V7'), 'fixed_noncommuting': ('V5', 'V7'), 'e1_unsolvable': ('V7',),
                'classes_all_noncommuting': ('V3',), 'beta_zero_variants': ('V3',), 'classes_a_fail': ('V2', 'V3', 'V8')}


def _group_rref(code: ci.Code) -> tuple:
    sp = ci.Space(code.data)
    piv: dict[int, int] = {}
    for t in code.tiles:
        v = sp.vec(t.pauli)
        while v and (v.bit_length() - 1) in piv:
            v ^= piv[v.bit_length() - 1]
        if v:
            piv[v.bit_length() - 1] = v
    for b in sorted(piv):
        for b2 in piv:
            if b2 != b and (piv[b2] >> b) & 1:
                piv[b2] ^= piv[b]
    return tuple(sorted(code.data)), tuple(sorted(piv.values()))


def same_group(a: ci.Code, b: ci.Code) -> bool:
    return _group_rref(a) == _group_rref(b)


def _nullspace(rows: list[int], nbits: int) -> list[int]:
    """Basis of {v : popcount(r & v) even for every row r} over GF(2)^nbits."""
    piv: dict[int, int] = {}
    for r in rows:
        while r and (r.bit_length() - 1) in piv:
            r ^= piv[r.bit_length() - 1]
        if r:
            piv[r.bit_length() - 1] = r
    for b in sorted(piv):
        for b2 in list(piv):
            if b2 != b and (piv[b2] >> b) & 1:
                piv[b2] ^= piv[b]
    free = [i for i in range(nbits) if i not in piv]
    out = []
    for f in free:
        v = 1 << f
        for b, r in piv.items():
            if (r >> f) & 1:
                v |= 1 << b
        out.append(v)
    return out


def logical_quotient(code: ci.Code, keep: list) -> dict[str, Any]:
    """V4: the logical operators of ``code`` beyond the kept logical pair(s) ``keep`` (Pauli tuples, e.g. the input
    patch's X_L, Z_L): a basis of C / (S + span(keep)) with C the centraliser of the stabiliser group S.  Its size is
    2 (k - n_keep_pairs); each element gets a small-support representative by greedy descent over the stabilisers and
    the kept operators (no minimality claimed)."""
    sp = ci.Space(code.data)
    n = sp.n
    svecs = [sp.vec(t.pauli) for t in code.tiles]
    swap = lambda v: ((v & ((1 << n) - 1)) << n) | (v >> n)
    cent = _nullspace([swap(v) for v in svecs], 2 * n)
    piv: dict[int, int] = {}
    for v in svecs:
        _gf2_put(piv, v)
    rank_s = len(piv)
    k = n - rank_s
    kvecs = [sp.vec(p) for p in keep if all(q in sp.idx for q, _ in p)]
    in_c = [kv for kv in kvecs if all(sp.commute(kv, s) for s in svecs)]
    keep_ok = len(in_c) == len(keep)
    n_kept = sum(1 for kv in in_c if _gf2_put(piv, kv))     # independent kept logicals modulo S
    extra = [v for v in cent if _gf2_put(piv, v)]
    gens = svecs + in_c
    reps = []
    for v in extra:
        w = v
        improved = True
        while improved:
            improved = False
            for g in gens:
                if bin(w ^ g).count('1') < bin(w).count('1'):
                    w ^= g
                    improved = True
        sup = sorted({sp.qubits[i % n] for i in range(2 * n) if (w >> i) & 1})
        reps.append({'support': [list(q) for q in sup], 'weight': len(sup)})
    return {'k': k, 'n_keep': len(keep), 'n_keep_independent_in_centraliser': n_kept, 'keep_in_centraliser': keep_ok,
            'dim_extra': len(extra), 'expected': 2 * k - n_kept, 'logical_qubits_beyond_kept': (2 * k - n_kept) / 2,
            'representatives': reps, 'method': 'greedy descent over stabilisers and kept operators'}


def _gf2_put(piv: dict[int, int], v: int) -> bool:
    while v:
        b = v.bit_length() - 1
        if b not in piv:
            piv[b] = v
            return True
        v ^= piv[b]
    return False


def _regions(support: list, r: dict[str, Any], bc: dict[str, Any], side: str) -> dict[str, int]:
    """Region of each support qubit: graft protrusion, strip lateral end, next to a production-ancilla hole, N removed
    band, beyond radius 2 of every boundary tile, else interior."""
    ax = 1 if side in ('N', 'S') else 0
    lat = 1 - ax
    graft = {tuple(q) for q in bc.get('graft_data') or []}
    strip = {tuple(q) for q in r['strip']}
    holes = {tuple(q) for q in r['holes']}
    lats = [q[lat] for q in strip] or [0]
    bq = [q for t in r['boundary'] for q, _ in t.pauli]
    out: dict[str, int] = {}
    for q in map(tuple, support):
        if q in graft:
            reg = 'graft_protrusion'
        elif q in strip and q[lat] in (min(lats), max(lats)):
            reg = 'strip_lateral_end'
        elif any(abs(q[0] - h[0]) <= 1 and abs(q[1] - h[1]) <= 1 for h in holes):
            reg = 'production_ancilla_hole'
        elif q in strip:
            reg = 'strip_interior'
        elif not any(abs(q[0] - x[0]) <= 2 and abs(q[1] - x[1]) <= 2 for x in bq):
            reg = 'beyond_radius_2'
        else:
            reg = 'near_boundary'
        out[reg] = out.get(reg, 0) + 1
    return out


def _side_context(d: int, c: int, side: str, th: int = 0, tg: int = 0):
    from cultiv._outer import _four_geometry as fg
    gp = fg.candidate_patch(d, c, th, tg)
    bn = neighbour_bases(d)['beta_N'][side]
    bc = fg.boundary_classification(gp['code'])[side]
    p1 = hadamard(gp['code'], 'P^H') if bc['beta'] != bn else gp['code']
    return gp, bn, bc, p1


def _mode_build(d, c, side, bn, bc, p1, mode, *, adaptive=True, lazy=True):
    from cultiv._outer import _four_geometry as fg
    delta, lateral, e3, gap, off, ncol, band = mode
    sg = {'N': 1, 'S': -1, 'E': 1, 'W': -1}[side]
    ax = 1 if side in ('N', 'S') else 0
    lat_phys = sorted({int(q[1 - ax]) for q in ci.rect_code(0, 14, 0, 14).data})
    n_edge = int(bc['edge'] + sg * (int(bc['max_protrusion']) + 1)) + sg * gap
    n = neighbour_at(side, bn, n_edge, (lat_phys[0] + off, lat_phys[-1] + off), ncol)
    if n is None:
        return None, None
    return n, fg.gext_construct(d, c, p1, n, side, gap, dict(band), delta=delta, lateral=lateral, e3=e3, lazy=lazy, adaptive=adaptive)


def v1_regular(d: int, c: int, side: str, *, max_modes: int | None = None) -> dict[str, Any]:
    """V1: ``gext_construct`` on a regular side must give a member with k = 1, commuting tiles and the structural
    certificate, and one member with the same stabiliser group as the native seam (``seam_case`` parameters rebuilt
    through ``merged_code_oriented``)."""
    gp, bn, bc, p1 = _side_context(d, c, side)
    nat = seam_case(gp['code'], d, c, side, bn, instrument=False, window=False, prior=gp['extension'])
    native = None
    if nat.get('status') == 'evaluated':
        lat = transform_code(ci.rect_code(0, 14, 0, 14), _FWD[side]).rect
        n0 = neighbour(gp['code'], side, bn, nat['gap'], (lat[0] + nat['offset'], lat[1] + nat['offset']), nat['n_colouring'])
        g = hadamard if bn == 'Z' else (lambda x: x)
        native = g(merged_code_oriented(g(p1), g(n0), tuple(nat['band']), side, span=nat['span']))
    found_positive = found_native = None
    seen = 0
    diag: dict[str, Any] = {'outcomes': {}, 'min_k': None, 'example_fixed': None}
    for mi, mode in enumerate(gext_modes(d, c, gp['code'], bn, side)):
        if max_modes is not None and mi >= max_modes:
            break
        n, r = _mode_build(d, c, side, bn, bc, p1, mode)
        why = ('neighbour_missing' if r is None else f'invalid: {r.get("reason")}' if r['status'] != 'enumerated' else
               'fixed_noncommuting' if r['fixed_noncommuting']['count'] else 'e1_truncated' if r['e1'].get('truncated') else
               'no_class' if not r['classes'] else 'classes')
        diag['outcomes'][why] = diag['outcomes'].get(why, 0) + 1
        if why == 'fixed_noncommuting' and diag['example_fixed'] is None:
            fixed = r['fixed']
            band_t = [t for t in fixed if t not in set(p1.tiles) and t not in set(n.tiles)]
            diag['example_fixed'] = {'mode': list(mode), 'by_groups': r['fixed_noncommuting']['by_groups'],
                                     'examples': r['fixed_noncommuting']['examples'][:3],
                                     'band_tiles': [[t.basis, None if t.measure is None else list(t.measure), [list(q) for q, _ in t.pauli]]
                                                    for t in band_t][:12],
                                     'p_tiles_near': [[t.basis, None if t.measure is None else list(t.measure), [list(q) for q, _ in t.pauli]]
                                                      for t in p1.tiles if t.measure is not None
                                                      and abs(t.measure[1 if side in 'NS' else 0] - bc['edge']) <= 1.5][:12]}
            if native is not None:
                diag['native'] = {'removed_p_tiles': [[t.basis, list(t.measure) if t.measure is not None else None] for t in p1.tiles
                                                      if t not in set(native.tiles)][:12],
                                  'band_tiles': [[t.basis, None if t.measure is None else list(t.measure), [list(q) for q, _ in t.pauli]]
                                                 for t in native.tiles if t not in set(p1.tiles)
                                                 and not all(q in set(n.data) for q, _ in t.pauli)][:12]}
        if why != 'classes':
            continue
        for cls in r['classes']:
            sol0 = r['class_solution'](cls)
            if not r['class_commutes'](sol0):
                continue
            k_ = r['class_k'](sol0)
            diag['min_k'] = k_ if diag['min_k'] is None else min(diag['min_k'], k_)
            if k_ != 1:
                continue
            for sol in r['variants'](cls, {}):
                seen += 1
                mem = r['build_member'](sol)
                if mem['ok_a'] and mem['structure']['ok'] and found_positive is None:
                    found_positive = {'mode': list(mode), 'mode_index': mi}
                if native is not None and found_native is None and mem['ok_a'] and same_group(mem['code'], native):
                    found_native = {'mode': list(mode), 'mode_index': mi, 'structure_ok': mem['structure']['ok']}
                break                                    # one variant per class suffices for the group comparison
            if found_positive and (found_native or native is None):
                break
        if found_positive and (found_native or native is None):
            break
    status = 'pass' if (found_positive and found_native) else 'defect'
    return {'status': status, 'native': {k: nat.get(k) for k in ('status', 'offset', 'span', 'n_colouring', 'gap', 'band')},
            'positive_member': found_positive, 'native_group_member': found_native, 'variants_seen': seen, 'diagnostics': diag}


def gext_review(d: int, c: int, side: str, row: dict[str, Any], *, sample: int = 16, th: int = 0, tg: int = 0,
                checkpoint_dir=None) -> dict[str, Any]:
    """V2-V8 and E1 for one grafted side on the candidate patch (th, tg) from its G_ext row (``gext_case`` with the mode
    reason table) and the verdict: 'verified_family_failure' / 'unverified_failure' / 'unresolved' / 'accepted'."""
    from cultiv._outer import _four_geometry as fg
    gp, bn, bc, p1 = _side_context(d, c, side, th, tg)
    modes = gext_modes(d, c, gp['code'], bn, side)
    cnt = row.get('construction') or {}
    reasons = list(row.get('mode_reason') or [])
    items: dict[str, Any] = {}
    # V2 k cross-check
    if not cnt.get('classes_evaluated'):
        items['V2'] = {'status': 'not_applicable', 'reason': 'no class on this side', 'links': 'V4 not_applicable table'}
    else:
        bad = cnt.get('k_crosscheck_disagree', 0) or not cnt.get('k_crosschecked')
        items['V2'] = {'status': 'defect' if bad else 'pass', 'checked': cnt.get('k_crosschecked'), 'disagree': cnt.get('k_crosscheck_disagree')}
    # V3 commuting / beta split
    tot = cnt.get('classes_commuting', 0) + cnt.get('classes_noncommuting', 0)
    items['V3'] = {'status': 'pass' if tot == cnt.get('classes_evaluated', 0) else 'defect',
                   **{k: cnt.get(k) for k in ('classes_commuting', 'classes_noncommuting', 'k_gt1_beta_ok', 'k_gt1_beta_zero', 'k1_beta_zero')},
                   'k_of_commuting_classes': row.get('commuting_class_k')}
    # V5 fixed-set anticommutation: recomputed independently, no E1 tile involved, cause strip qubits localised and
    # checked against the approved adaptive-hole rule (uncovered strip qubits)
    v5 = {'modes': 0, 'pairs_recomputed_equal': 0, 'boundary_tile_involved': 0, 'cause_qubits_holeable': 0, 'cause_qubit_examples': []}
    for mi, mode in enumerate(modes):
        if mi >= len(reasons) or reasons[mi] != 'fixed_noncommuting':
            continue
        n, r = _mode_build(d, c, side, bn, bc, p1, mode)
        v5['modes'] += 1
        fixed = r['fixed']
        sp = ci.Space(tuple(sorted({q for t in fixed for q, _ in t.pauli})))
        vs = [sp.vec(t.pauli) for t in fixed]
        pairs = [(i, j) for i in range(len(fixed)) for j in range(i) if not sp.commute(vs[i], vs[j])]
        v5['pairs_recomputed_equal'] += int(len(pairs) == r['fixed_noncommuting']['count'])
        bset = {t.pauli for t in r['boundary']}
        v5['boundary_tile_involved'] += int(any(fixed[i].pauli in bset or fixed[j].pauli in bset for i, j in pairs))
        strip = {tuple(q) for q in r['strip']}
        cause = sorted({q for i, j in pairs for q, _ in fixed[i].pauli if q in strip and q in {x for x, _ in fixed[j].pauli}})
        unc = set(map(tuple, fg._potential_uncovered(r)))
        v5['cause_qubits_holeable'] += int(bool(set(cause) & unc))
        if len(v5['cause_qubit_examples']) < 4:
            v5['cause_qubit_examples'].append({'mode_index': mi, 'pairs': len(pairs), 'cause_strip_qubits': [list(q) for q in cause[:6]]})
    v5_bad = v5['pairs_recomputed_equal'] != v5['modes'] or v5['boundary_tile_involved'] or v5['cause_qubits_holeable']
    items['V5'] = dict(v5, status='not_applicable' if not v5['modes'] else ('defect' if v5_bad else 'family_limit'),
                       rule='approved adaptive holes = uncovered strip qubits / unrealisable completions; an anticommuting '
                            'fixed pair with covered strip qubits is not holed by that rule')
    # V6 rule agreement: the invalid reasons, and the band rule against the native seam on the matched regular side
    inval = {}
    for x in reasons:
        if x.startswith('invalid') or x == 'neighbour_missing':
            inval[x] = inval.get(x, 0) + 1
    approved = ('invalid: no strip site left', 'invalid: neighbour not beyond the strip', 'invalid: strip reaches the neighbour',
                'invalid: adaptive holes did not converge', 'neighbour_missing')
    items['V6'] = {'status': 'defect' if any(k not in approved for k in inval) else 'pass', 'invalid_reasons': inval,
                   'band_rule': 'one tile per centre (have_centres), weight-2 faces by region rule, N facing tiles removed '
                                'where they face the strip; checked against the native seam by V1 (same group member)'}
    # V7 reduction soundness (plan-28 D1): per exclusion-reason category (every reason key of the side's mode table;
    # 'invalid' split by its sub-reason) the first mode in mode order whose unreduced E1 (no adaptive holes, no
    # fixed-set shortcut, every E1 solution, full code_check) has at most V7_LIMIT solutions is compared with the
    # reduced verdict; larger modes are recorded as skipped; a category without a comparable mode is not_evaluated
    items['V7'] = v7_review(d, c, side, reasons, modes, bn, bc, p1)
    # E1: every stored class manifest of the side re-verified by the independent verifier on the rebuilt mode
    items['E1'] = e1_manifest_review(d, c, side, row, modes, bn, bc, p1, checkpoint_dir=checkpoint_dir)
    # V8 group equivalence of the variants of a class (deterministic sample of classes)
    v8 = {'classes_checked': 0, 'variants_checked': 0, 'mismatch': 0}
    for mi, x in enumerate(reasons):
        if x not in ('classes_a_fail', 'beta_zero_variants', 'members_evaluated') or v8['classes_checked'] >= sample:
            continue
        n, r = _mode_build(d, c, side, bn, bc, p1, modes[mi])
        for cls in [r['class_at'](i) for i in range(min(2, r['n_classes']))]:
            sol0 = r['class_solution'](cls)
            g0 = _group_rref(r['build_member'](sol0)['code'])
            v8['classes_checked'] += 1
            for vi, sol in enumerate(r['variants'](cls, {})):
                if vi >= 4:
                    break
                v8['variants_checked'] += 1
                v8['mismatch'] += int(_group_rref(r['build_member'](sol)['code']) != g0)
    items['V8'] = dict(v8, status='not_applicable' if not v8['classes_checked'] else ('defect' if v8['mismatch'] else 'pass'))
    # V4 conditional
    tgt = row.get('v4_target')
    if tgt:
        mode = modes[tgt['mode_index']]
        n, r = _mode_build(d, c, side, bn, bc, p1, mode)
        cls = r['class_at'](tgt['class_index'])
        sol = next(r['variants'](cls, {}))
        mem = r['build_member'](sol)
        lq = logical_quotient(mem['code'], [p1.logical_x, p1.logical_z])
        regions: dict[str, int] = {}
        for rep_ in lq['representatives']:
            for k_, v_ in _regions(rep_['support'], r, bc, side).items():
                regions[k_] = regions.get(k_, 0) + v_
        ok = lq['dim_extra'] == lq['expected'] and mem['k'] == tgt['k']
        items['V4'] = {'status': 'applied' if ok else 'defect', 'k': mem['k'], 'quotient': lq, 'regions': regions,
                       'mode_index': tgt['mode_index'], 'class_index': tgt['class_index']}
    else:
        items['V4'] = v4_reason_table(reasons, items, len(modes))
    return items | {'verdict': review_verdict(row, items, len(modes))}


def v4_reason_table(reasons: list, items: dict[str, Any], n_modes: int) -> dict[str, Any]:
    """V4 not_applicable: every mode by its exclusion reason, each reason linked to its review items (REASON_LINKS);
    the mode coverage must be complete and no linked item defective."""
    table: dict[str, dict] = {}
    for x in reasons:
        key = x.split(':')[0]
        t = table.setdefault(key, {'modes': 0, 'links': list(REASON_LINKS.get(key, ()))})
        t['modes'] += 1
    unlinked = [k for k, t in table.items() if not t['links']]
    linked_defect = [k for k, t in table.items() if any((items.get(v) or {}).get('status') == 'defect' for v in t['links'])]
    cover = sum(t['modes'] for t in table.values()) == n_modes
    return {'status': 'not_applicable', 'table': table, 'mode_coverage_complete': cover, 'unlinked': unlinked, 'linked_defect': linked_defect}


V7_LIMIT = 4096

# plan-28 D2: the states each review item may have for a verified family failure (anything missing or else is refused)
ALLOWED_ITEM_STATES = {'V2': ('pass', 'not_applicable'), 'V3': ('pass',), 'V4': ('applied', 'not_applicable'),
                       'V5': ('family_limit', 'not_applicable'), 'V6': ('pass',), 'V7': ('pass',), 'V8': ('pass', 'not_applicable'),
                       'E1': ('pass', 'not_applicable')}
LINKED_STATE = {'V5': 'family_limit'}                    # a reason's linked item must be substantive: V5 family_limit, others pass


def v7_category(reason: str) -> str:
    """The V7 category of a mode reason: 'invalid' keeps its sub-reason, every other reason its key."""
    return reason if reason.startswith('invalid') else reason.split(':')[0]


def v7_status(entries: dict[str, dict], required: list) -> dict[str, Any]:
    """plan-28 D1 (pure): ``entries`` category -> {'status': agree / mismatch / not_evaluated / not_applicable / trivial,
    ...}; ``required`` = every category of the side's mode table.  'defect' with a mismatch, 'incomplete' with a missing
    or not_evaluated category (an unevaluated comparison never passes), 'pass' only when every required category agrees
    (trivial = neighbour missing; not_applicable = members_evaluated, outside the comparison)."""
    missing = [k for k in required if k not in entries]
    st = {k: (entries.get(k) or {}).get('status') for k in required}
    mism = [k for k, v in st.items() if v == 'mismatch']
    open_ = [k for k, v in st.items() if v not in ('agree', 'trivial', 'not_applicable', 'mismatch')]
    status = 'defect' if mism else ('incomplete' if (missing or open_) else 'pass')
    return {'status': status, 'missing_categories': missing, 'not_evaluated': open_, 'mismatch_categories': mism,
            'compared': sum(1 for v in st.values() if v in ('agree', 'mismatch'))}


def v7_review(d: int, c: int, side: str, reasons: list, modes: list, bn: str, bc: dict, p1: ci.Code, *, limit: int = V7_LIMIT) -> dict[str, Any]:
    """V7 per category (plan-28 D1).  A sanity check on samples, never a proof of the reduction."""
    from cultiv._outer import _four_geometry as fg
    required = sorted({v7_category(x) for x in reasons})
    entries: dict[str, dict] = {}
    for cat in required:
        if cat == 'members_evaluated':
            entries[cat] = {'status': 'not_applicable', 'reason': 'members evaluated by the full pipeline (no exclusion to compare)'}
            continue
        if cat == 'neighbour_missing':
            entries[cat] = {'status': 'trivial', 'reason': 'no neighbour in this mode: no member in either pipeline'}
            continue
        skipped = []
        for mi, x in enumerate(reasons):
            if v7_category(x) != cat:
                continue
            n, r_un = _mode_build(d, c, side, bn, bc, p1, modes[mi], adaptive=False)
            if r_un is None:
                entries[cat] = {'status': 'agree', 'mode_index': mi, 'unreduced': 'neighbour missing', 'skipped': skipped}
                break
            if r_un['status'] != 'enumerated' or 'build_member' not in r_un:
                un_pass, un_k, n_sol = [], {}, 0
            else:
                e1 = fg.e1_solutions(r_un['boundary'], r_un['fixed'], r_un['strip'], limit=limit)
                if e1['truncated']:
                    skipped.append(mi)
                    continue
                un_k, un_pass = {}, []
                for sol in e1['solutions']:
                    mem = r_un['build_member'](sol)
                    k_ = mem['k'] if not mem['noncommuting_pairs'] else 'noncommuting'
                    un_k[str(k_)] = un_k.get(str(k_), 0) + 1
                    if mem['ok_a']:
                        un_pass.append(sol)
                n_sol = len(e1['solutions'])
            entries[cat] = {'status': 'agree' if not un_pass else 'mismatch', 'mode_index': mi, 'unreduced_solutions': n_sol,
                            'unreduced_k': un_k, 'unreduced_a_pass': len(un_pass), 'skipped': skipped}
            break
        else:
            entries[cat] = {'status': 'not_evaluated', 'skipped': skipped,
                            'reason': f'every mode of this category has more than {limit} unreduced E1 solutions'}
    out = v7_status(entries, required)
    return dict(out, categories=entries, required=required, limit=limit,
                note='sample sanity check of the reduction per category, not a proof')


def e1_manifest_review(d: int, c: int, side: str, row: dict[str, Any], modes: list, bn: str, bc: dict, p1: ci.Code, *,
                       checkpoint_dir=None) -> dict[str, Any]:
    """Item E1 (plan-28 D3): every mode whose classes were enumerated has a stored class manifest; each is re-verified
    by ``check_e1_manifest`` on the rebuilt mode.  'pass' only when every one is present and legal."""
    import json as _json
    from pathlib import Path
    reasons = list(row.get('mode_reason') or [])
    need = [mi for mi, x in enumerate(reasons) if x in ('classes_all_noncommuting', 'beta_zero_variants', 'classes_a_fail',
                                                        'members_evaluated', 'e1_manifest_illegal')]
    recs = {int(m['mode_index']): m for m in row.get('e1_manifests') or []}
    probs, checked = [], 0
    store = Path(checkpoint_dir if checkpoint_dir is not None else gext_checkpoint_dir()) / 'e1'
    for mi in need:
        m = recs.get(mi)
        if m is None:
            probs.append(f'mode {mi}: no class manifest')
            continue
        man = m.get('manifest')
        if man is None:
            path = store / f'{m.get("digest")}.json'
            try:
                man = _json.loads(path.read_text())
            except (OSError, ValueError):
                probs.append(f'mode {mi}: stored class manifest {str(m.get("digest"))[:12]} missing')
                continue
        n, r = _mode_build(d, c, side, bn, bc, p1, modes[mi])
        if r is None or r.get('check_e1_manifest') is None:
            probs.append(f'mode {mi}: the mode no longer enumerates classes')
            continue
        pr_ = r['check_e1_manifest'](man)
        checked += 1
        if pr_:
            probs.append(f'mode {mi}: {pr_[0]}')
    if not need:
        return {'status': 'not_applicable', 'reason': 'no mode enumerated classes', 'checked': 0}
    return {'status': 'pass' if not probs else 'illegal_or_missing', 'checked': checked, 'required': len(need), 'problems': probs[:20],
            'n_problems': len(probs)}


def review_verdict(row: dict[str, Any], items: dict[str, Any], n_modes: int) -> dict[str, Any]:
    """The per-side gate (plan-26 S3f, plan-28 D2).  'accepted' for an adopted member; 'unresolved' for any open search
    (status other than finite_family_failure, budget stop, truncated E1, rank disagreement, unresolved realisation,
    an illegal / missing E1 manifest); otherwise 'verified_family_failure' only when every item is present with an
    allowed state, every reason of the mode table is linked and its linked items are substantive (V5 family_limit,
    others pass; a V7 link needs that category to agree), and the mode table is complete -- else 'unverified_failure'."""
    if row.get('status') == 'evaluated':
        return {'status': 'accepted'}
    cnt = row.get('construction') or {}
    reasons = list(row.get('mode_reason') or [])
    open_ = []
    if row.get('status') != 'finite_family_failure':
        open_.append(f'search status {row.get("status")}')
    if row.get('budget_stop'):
        open_.append('budget stop')
    if cnt.get('e1_truncated') or any(x.startswith('e1_truncated') for x in reasons):
        open_.append('truncated E1')
    if cnt.get('a_rank_disagreement'):
        open_.append('rank / full check disagreement')
    if cnt.get('realisation_unresolved'):
        open_.append('unresolved realisation search')
    if cnt.get('e1_manifest_illegal') or any(x == 'e1_manifest_illegal' for x in reasons):
        open_.append('illegal E1 manifest')
    e1 = items.get('E1')
    if isinstance(e1, dict) and e1.get('status') not in ('pass', 'not_applicable'):
        open_.append(f'E1 manifests {e1.get("status")}')
    if open_:
        return {'status': 'unresolved', 'why': open_, 'reason': row.get('reason')}
    probs = []
    for v, ok in ALLOWED_ITEM_STATES.items():
        st = (items.get(v) or {}).get('status') if isinstance(items.get(v), dict) else None
        if st is None:
            probs.append(f'review item {v} missing')
        elif st not in ok:
            probs.append(f'review item {v}: state {st!r} not allowed')
    if len(reasons) != n_modes:
        probs.append(f'mode reason table covers {len(reasons)} of {n_modes} modes')
    v7 = items.get('V7') or {}
    for x in sorted(set(reasons)):
        key = x.split(':')[0]
        if key not in REASON_LINKS:
            probs.append(f'mode reason {x!r} is not linked to a review item')
            continue
        for v in REASON_LINKS[key]:
            st = (items.get(v) or {}).get('status')
            if st != LINKED_STATE.get(v, 'pass'):
                probs.append(f'mode reason {key} linked to {v} in state {st!r}')
            if v == 'V7' and ((v7.get('categories') or {}).get(v7_category(x)) or {}).get('status') not in ('agree', 'trivial'):
                probs.append(f'mode reason {x!r}: its V7 category was not compared ({((v7.get("categories") or {}).get(v7_category(x)) or {}).get("status")})')
    v4 = items.get('V4') or {}
    if v4.get('status') == 'not_applicable' and (not v4.get('mode_coverage_complete') or v4.get('unlinked') or v4.get('linked_defect')):
        probs.append('V4 not_applicable without a complete linked reason table')
    return {'status': 'unverified_failure' if probs else 'verified_family_failure', 'problems': probs}


def instrument_case(pw_: ci.Code, nw: ci.Code, m: ci.Code, side: str, *, window: bool = False, span: str = 'overlap',
                    ba: bool = False, relabel: bool = False, strip_keys=None) -> dict[str, Any]:
    """The signed ZZ instrument in the work frame (top frame): ``interface_program`` (N Choi at t0, P Choi at B_prep,
    strip RX, MERGE_ROUNDS merge rounds, strip MX, R_END rounds), the tracked group vs the declared instrument,
    every window observable decided exactly, the m relation re-derived, the split correction by GF(2); optionally the
    noisy merge-window distances (P2, ``pw.window_distances``)."""
    from cultiv._construction import _pheno_window as pw
    from cultiv._outer import _four_geometry as fg
    pt_full, nt, mt_full = (transform_code(x, _FWD[side], x.name) for x in (pw_, nw, m))
    # tracking-only generators (g_c) are prepared with P at B_prep (stabilizers of the state) but never measured
    pt, mt = fg.measured_code(pt_full), fg.measured_code(mt_full)
    strip = _strip_sites(pt, nt, span) if strip_keys is None else tuple(sorted(_map_q(q, _FWD[side]) for q in strip_keys))
    spec = sfi.interface_program(pt, nt, mt, strip, merge_rounds=MERGE_ROUNDS, r_end=R_END, p_prep=pt_full)
    built = sfi.build_interface_window(spec, noise=None)
    ci_ = sfi.instrument_certificate(built, pt, nt, strip)
    out = {'certificate': {k: v for k, v in ci_.items() if k not in ('m_records', 'O4_records')}, 'ok': ci_['ok'],
           'exact_observables': sfi.exact_observables(built), 'm_formula': sfi.m_formula_check(built, pt, nt, mt),
           'split_gf2': sfi.split_correction_gf2(pt, nt, mt, strip, sites=ci_['split_correction_strip_sites']),
           'n_records': built['n_records'], 'n_detectors': len(built['detectors']), 'strip': len(strip)}
    # the declared group, mapped to the original frame (BA unframe on P u R_P, relabel undone) and decided exactly on
    # the physical circuit with the B_H1 / B_H2 layers (independent of the CSS tracker)
    from cultiv._outer import _four_frame as ff
    work_gens = [('Z_RP_ZP', pw.ref_pauli(sfi.REF_P, 'Z', pt.logical_z)), ('Z_RN_ZN', pw.ref_pauli(sfi.REF_N, 'Z', nt.logical_z)),
                 ('X_RP_X_RN_XP_XN', ((sfi.REF_P, 'X'), (sfi.REF_N, 'X')) + tuple((q, 'X') for q, _ in pt.logical_x)
                  + tuple((q, 'X') for q, _ in nt.logical_x)),
                 ('Z_RP_Z_RN', ((sfi.REF_P, 'Z'), (sfi.REF_N, 'Z')))]
    out['independent_group'] = ff.independent_group(built, work_gens, p_data=pt_full.data, ref_p=sfi.REF_P, ba=ba, relabel=relabel)
    if ba:
        # BA negatives on the actual window: each must be rejected by the independent original-frame check
        out['ba_negatives'] = {v: not ff.independent_group(built, work_gens, p_data=pt_full.data, ref_p=sfi.REF_P, ba=ba, relabel=relabel,
                                                           variant=v)['ok']
                               for v in ('h1_missing', 'h2_missing', 'r_p_frame_missing', 'unframe_sign_error')}
    out['ok'] = bool(out['ok'] and out['exact_observables']['ok'] and out['m_formula']['ok'] and out['split_gf2'].get('given_sites_solve', False)
                     and out['independent_group']['ok'] and all((out.get('ba_negatives') or {'-': True}).values()))
    if window:
        bn = sfi.build_interface_window(spec, noise=pw.NOISE_P)
        try:
            dd = pw.window_distances(bn, required=REQUIRED, search=False)
            out['window'] = {str(o): {kk: v.get(kk) for kk in ('status', 'value', 'L', 'U', 'passes', 'method')}
                             for o, v in dd.get('observables', {}).items()}
            out['window_all_pass'] = bool(dd.get('all_pass'))
        except pw.ToolMismatch as ex:
            out['window'] = {'status': 'tool_failure', 'reason': str(ex)[:200]}
            out['window_all_pass'] = False
    return out


def theta_vectors(d: int, c: int) -> list[dict[str, int]]:
    """theta in {0, 1, 2} on every pure side (the grafted side 0), in the approved objective order: fewest added
    rows first, then lexicographic in N, S, E, W."""
    import itertools
    from cultiv._construction import _surface_finish as sf
    from cultiv._outer import _four_geometry as fg
    pure = [s for s in SIDES if fg.side_table(sf.actual_input_code(d, c))[s]['beta'] in ('X', 'Z')]
    vecs = [dict(zip(SIDES, (t[pure.index(s)] if s in pure else 0 for s in SIDES))) for t in itertools.product((0, 1, 2), repeat=len(pure))]
    return sorted(vecs, key=lambda v: (sum(v.values()), [v[s] for s in SIDES]))


def seam_family(d: int, c: int, theta: dict[str, int]) -> dict[str, Any]:
    """D1 / P1 of every non-grafted side on the G_pad of ``theta`` (no instrument), with the static distance of G_pad."""
    from cultiv._construction import _surface_finish as sf
    from cultiv._outer import _four_geometry as fg
    gp = fg.g_pad(sf.actual_input_code(d, c), theta)
    if gp['status'] != 'constructed':
        return {'status': gp['status'], 'reason': gp.get('reason')}
    bn = neighbour_bases(d)['beta_N']
    rows = {}
    for s in SIDES:
        r = seam_case(gp['code'], d, c, s, bn[s], instrument=False)
        rows[s] = {k: r.get(k) for k in ('status', 'beta_P', 'map', 'offset', 'span', 'n_colouring', 'gap', 'band', 'pi', 'd1', 'p1_ok')}
    return {'status': 'constructed', 'static': fg.static_distance(gp['code']), 'sides': rows,
            'seams_ok': [s for s, r in rows.items() if r.get('d1') and r.get('p1_ok')]}


def representative(d: int, c: int, theta: int | dict, *, instrument: bool = True, window: bool = False,
                   grafted: int | None = None, sides=SIDES, realisation_negatives: bool = False) -> dict[str, Any]:
    """The four (d, c, s) cases of one corner on its G_pad (uniform theta on the pure sides, or a theta vector; with
    ``grafted`` the accepted grafted-side member of that theta_g pads the grafted side first), plus the layout of
    the four neighbours together (data / strip / ancilla collisions)."""
    from cultiv._construction import _surface_finish as sf
    from cultiv._outer import _four_geometry as fg
    s_act = sf.actual_input_code(d, c)
    pure = [s for s in SIDES if fg.side_table(s_act)[s]['beta'] in ('X', 'Z')]
    gp = fg.g_pad(s_act, dict(theta) if isinstance(theta, dict) else {s: (theta if s in pure else 0) for s in SIDES})
    if gp['status'] != 'constructed':
        return {'status': gp['status'], 'reason': gp.get('reason')}
    gside = fg.grafted_side(gp['code'])
    p, prior = gp['code'], None
    if grafted:
        cand = fg.grafted_candidate(d, c, gp, grafted)
        if not cand['accepted']:
            return {'status': 'grafted_padding_not_accepted', 'grafted_candidate': cand}
        gp2 = fg._pad_grafted_excl(d, c, gp, grafted, cand['order'], [tuple(q) for q in cand['excluded']])
        p, prior = gp2['code'], gp2['extension']
    prior = prior if prior is not None else gp['extension']
    bn = neighbour_bases(d)['beta_N']
    cases = {}
    # review F32: every side is seamed on the SAME patch p (with the same signed extension rows)
    neg_side = next((s for s in sides if s != gside), None)
    for s in sides:
        if s == gside and grafted:
            cases[s] = grafted_seam_case(d, c, p, bn[s], instrument=instrument, window=window, side=s, prior=prior)
        else:
            cases[s] = seam_case(p, d, c, s, bn[s], instrument=instrument, window=window, prior=prior,
                                 realisation_negatives=realisation_negatives and s == neg_side)
        cases[s]['input_patch_digest'] = ci._sha(str((p.data, p.tiles)))
    return {'status': 'evaluated', 'theta': theta, 'grafted': grafted, 'beta_N': bn, 'cases': cases,
            'input_patch_digest': ci._sha(str((p.data, p.tiles)))}


CASE_FIELDS = ('beta_P', 'beta_N', 'map', 'pi', 'offset', 'span', 'n_colouring', 'gap', 'band', 'status')


def case_payload(d: int, c: int, side: str, theta: dict[str, int], theta_g: int = 0, *, window: bool = True,
                 checkpoint_dir=None) -> dict[str, Any]:
    """The stored (d, c, s) row (kind four_interface): the seam case on the candidate patch (theta, theta_g) with its
    instrument (and merge-window distances when ``window``); the construction kind is recomputed (``construction_kind``),
    a grafted side goes through G_ext (resumable with ``checkpoint_dir``) and is stored with its status (never hidden)."""
    from cultiv._outer import _four_geometry as fg
    gp = fg.candidate_patch(d, c, theta, theta_g)
    kind = construction_kind(d, c, side)
    base = {'d': d, 'c': c, 'side': side, 'theta': dict(theta), 'theta_g': theta_g, 'grafted': kind == 'grafted'}
    if gp['status'] != 'constructed':
        return dict(base, status=gp['status'], reason=gp.get('reason'))
    bn = neighbour_bases(d)['beta_N'][side]
    if kind == 'grafted':
        # plan-33: TCMS (G_ext historical only; ``checkpoint_dir`` is kept for the historical call signature)
        row = grafted_seam_case(d, c, gp['code'], bn, instrument=True, window=window, side=fg.grafted_side(gp['code']) or side,
                                prior=gp['extension'])
    else:
        row = seam_case(gp['code'], d, c, side, bn, instrument=True, window=window, prior=gp['extension'])
    row.pop('tried', None)
    row.pop('best_attempt', None)
    return dict(row, **base)


def case_node(st, d: int, c: int, side: str) -> dict[str, Any]:
    """The stored (d, c, s) row on the patch of the selected common footprint (kind four_patch, key {d, footprint:
    common}); a grafted side's G_ext search is resumable (checkpoints under the lock directory).  The node never
    asserts a scientific outcome: a row without a selected footprint is stored with that status."""
    from cultiv._outer import _four_geometry as fg
    from cultiv._construction import _surface_finish as sf
    key = {'d': d, 'c': c, 'side': side}
    if st.get('four_interface', key) is not None:
        return {'resumed': True}
    fp = st.get('four_patch', {'d': d, 'footprint': 'common'})
    if fp is None:
        raise RuntimeError(f'd{d}: common footprint record not current; run test_four_footprint first')
    if fp.get('selected') is None:
        payload = dict(key, status='no_common_footprint', grafted=construction_kind(d, c, side) == 'grafted',
                       reason='no (theta, theta_g) accepted at all four corners (finite family)')
    else:
        th, tg = (int(x) for x in fp['selected'].split('/'))
        s_act = sf.actual_input_code(d, c)
        pure = [s for s in SIDES if fg.side_table(s_act)[s]['beta'] in ('X', 'Z')]
        theta = {s: (th if s in pure else 0) for s in SIDES}
        payload = case_payload(d, c, side, theta, tg, window=True, checkpoint_dir=gext_checkpoint_dir())
    st.put('four_interface', key, payload)
    return {'status': payload.get('status')}


def gext_checkpoint_dir():
    """The worktree's G_ext checkpoint directory (also from an execution snapshot, whose ``assets`` link points to the
    worktree code root)."""
    from cultiv._outer import REPO_ROOT
    return REPO_ROOT / 'code' / '.outer_locks' / 'gext'


def patch_state(gp: dict[str, Any]) -> str:
    """plan-28 F2: the state of a candidate patch that does not construct (G_pad rule or grafted-padding status)."""
    st = str(gp.get('status'))
    if st == 'construction_invalid':
        return 'construction_rejected'
    if st.startswith('grafted_') and st[len('grafted_'):] in ('construction_rejected', 'padding_family_failure', 'padding_unresolved',
                                                              'padding_unverified'):
        return st[len('grafted_'):]
    return 'padding_unverified'


def _decisive(p: dict[str, Any]) -> bool:
    return p.get('state') in ('construction_rejected', 'padding_family_failure') or \
        (p.get('state') == 'evaluated' and p.get('verdict') == 'verified_family_failure')


def side_verdict(patches: list) -> dict[str, Any]:
    """plan-28 D5 / F4 (pure): the side verdict from its candidate patches in objective order (key, info) with info
    'state' (evaluated / construction_rejected / padding_family_failure / padding_unresolved / padding_unverified /
    not_evaluated) and, for an evaluated patch, its review 'verdict'.  (1) a patch whose G_ext adopted a member ->
    'accepted_candidate_on_patch' (that construction is judged by its own evidence -- four_case / case_ok -- even when an
    earlier patch is open; its minimality is 'established' only when every earlier patch is decisively a failure, else
    'undetermined'); (2) any unresolved patch or padding -> 'unresolved'; (3) any unverified patch, padding, missing
    review or unevaluated candidate -> 'unverified_failure'; (4) else 'verified_family_failure' of the listed set only."""
    keys = [k for k, _ in patches]
    acc = [k for k, p in patches if p.get('state') == 'evaluated' and p.get('verdict') == 'accepted']
    if acc:
        first = acc[0]
        earlier = [(k, p) for k, p in patches[:keys.index(first)]]
        open_ = [k for k, p in earlier if not _decisive(p)]
        return {'status': 'accepted_candidate_on_patch', 'patch': first, 'minimality': 'undetermined' if open_ else 'established',
                'open_earlier_patches': open_, 'family_failure_claim': False,
                'certification': 'only through four_case / case_ok of that construction (its own evidence)'}
    unres = [k for k, p in patches if p.get('state') == 'padding_unresolved' or (p.get('state') == 'evaluated' and p.get('verdict') == 'unresolved')]
    if unres:
        return {'status': 'unresolved', 'patches': unres, 'family_failure_claim': False}
    unver = [k for k, p in patches if not _decisive(p)]
    if unver:
        return {'status': 'unverified_failure', 'patches': unver, 'family_failure_claim': False}
    return {'status': 'verified_family_failure', 'patches': keys, 'family_failure_claim': True,
            'scope': 'the listed candidate patches of the current family only, never an impossibility'}


_VOLATILE_ROW_KEYS = ('resumed_from', 'units')


def review_cached(name: str, key: dict[str, Any], compute, directory=None, evidence=()) -> Any:
    """A deterministic review result stored durably (atomic write) under ``<gext checkpoint dir>/review`` keyed by its
    exact inputs (the search row digest without the per-call resume fields, the patch, the source fingerprint, and the
    CURRENT sha256 of every external evidence file the review reads -- code-review F39: a deleted, altered or replaced
    E1 manifest changes the key, so the review, with its manifest re-verification, is recomputed): a generator unit
    stopped and resumed does not recompute the reviews it already finished.  A corrupt or foreign entry is ignored."""
    import hashlib
    import os
    from cultiv._outer import _store
    dd = Path(directory) if directory is not None else gext_checkpoint_dir() / 'review'
    ev = {}
    for p in map(Path, evidence):
        try:
            ev[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        except OSError:
            ev[p.name] = 'missing'
    key = json.loads(json.dumps(dict(key, source=_store.source_fingerprint('four_interface')['combined'], evidence=ev), default=str))
    path = dd / f'{name}-{_store.sha(key)[:24]}.json'
    try:
        obj = json.loads(path.read_text())
        if obj.get('key') == key and _store.sha(obj.get('value')) == obj.get('value_sha256'):
            return obj['value']
    except (OSError, ValueError):
        pass
    value = json.loads(json.dumps(compute(), default=str))
    dd.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with open(tmp, 'w') as f:
        f.write(json.dumps({'key': key, 'value': value, 'value_sha256': _store.sha(value)}) + '\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return value


def evaluated_patches(d: int, c: int, side: str, *, review: bool = True) -> dict[str, Any]:
    """plan-27 S4c / plan-28 D5: the evaluated patch set of one grafted side.  Every candidate patch (theta, theta_g) of
    the objective order (``candidate_keys``) is listed with its state: a constructing patch gets the resumable G_ext
    search run to its end (``until_done``) and its own review V2-V8 / E1 with the verdict; a patch that does not
    construct carries its construction / grafted-padding state (``patch_state``).  The side verdict is
    ``side_verdict`` (a diagnosis of the listed candidates, never of every conceivable patch)."""
    from cultiv._outer import _four_geometry as fg
    bn = neighbour_bases(d)['beta_N'][side]
    rows: dict[str, Any] = {}
    full: dict[str, Any] = {}
    for th, tg in fg.candidate_keys():
        key = f'{th}/{tg}'
        gp = fg.candidate_patch(d, c, th, tg)
        if gp['status'] != 'constructed':
            rows[key] = {'state': patch_state(gp), 'patch_status': gp['status'], 'orders': gp.get('orders'), 'order_rules': gp.get('order_rules')}
            continue
        r = gext_case(d, c, gp['code'], bn, side, prior=gp['extension'], instrument=True, window=True, checkpoint_dir=gext_checkpoint_dir(),
                      until_done=True)
        cnt = r.get('construction') or {}
        info = {'state': 'evaluated', 'status': r['status'], 'classes': cnt.get('classes_evaluated'),
                'classes_commuting': cnt.get('classes_commuting'), 'k_of_commuting_classes': r.get('commuting_class_k'),
                'ok_a': cnt.get('ok_a'), 'mode_reason_counts': r.get('mode_reason_counts'), 'patch_digest': ci._sha(str((gp['code'].data, gp['code'].tiles)))}
        if review:
            from cultiv._outer import _store
            rkey = {'d': d, 'c': c, 'side': side, 'th': th, 'tg': tg, 'patch': info['patch_digest'],
                    'row': _store.sha({k: v for k, v in json.loads(json.dumps(r, default=str)).items() if k not in _VOLATILE_ROW_KEYS})}
            files = sorted({gext_checkpoint_dir() / 'e1' / f'{m["digest"]}.json' for m in r.get('e1_manifests') or [] if m.get('store') == 'file'})
            rv = review_cached('review', rkey, lambda: gext_review(d, c, side, r, th=th, tg=tg, checkpoint_dir=gext_checkpoint_dir()),
                               evidence=files)
            info['review'] = json.loads(json.dumps(rv, default=str))
            info['items'] = {x: (rv.get(x) or {}).get('status') for x in ('V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'E1')}
            info['verdict'] = rv['verdict']['status']
        rows[key] = info
        full[key] = r
    order = [f'{th}/{tg}' for th, tg in fg.candidate_keys()]
    agg = side_verdict([(k, rows[k]) for k in order])
    return {'evaluated': [k for k in order if rows[k]['state'] == 'evaluated'],
            'not_constructible': [k for k in order if rows[k]['state'] != 'evaluated'],
            'not_evaluated': [], 'any_accepted': agg['status'] == 'accepted_candidate_on_patch', 'rows': rows, 'aggregate': agg,
            '_full_rows': full}


ARCHIVE_NAMES = ('gext_review_d3.json', 'gext_review_d5.json', 'gext_review_pack.md')


def review_archive_dir():
    from cultiv._outer import REPO_ROOT
    return REPO_ROOT / 'code' / '.outer_locks' / 'gext_review_archive'


def _file_fingerprint(path) -> str | None:
    """The source fingerprint a review output states (record inputs, or the pack's numbers block)."""
    import re
    try:
        text = Path(path).read_text()
    except OSError:
        return None
    if path.name.endswith('.json'):
        try:
            return (json.loads(text).get('inputs') or {}).get('source_fingerprint')
        except ValueError:
            return None
    m = re.search(r'"current_source_fingerprint": "([0-9a-f]+)"', text)
    return m.group(1) if m else None


def archive_review_outputs(paths, *, archive_dir=None) -> list[dict[str, Any]]:
    """plan-28 R0 / F3: before a review output is replaced, its bytes are copied to
    ``<archive_dir>/<name>-<sha256[:16]>`` (sha256 verified after the copy); an existing archive name with the same bytes
    is kept, with different bytes refused (RuntimeError).  Each archived (name, sha256) gets one entry in the
    append-only ``index.json`` (name, sha256, stated source fingerprint, actual archive time in KST, non_current); the
    index is rewritten atomically only with its earlier entries unchanged as a prefix.  Archived bytes are never
    modified."""
    import datetime
    import hashlib
    import os
    ad = Path(archive_dir) if archive_dir is not None else review_archive_dir()
    ad.mkdir(parents=True, exist_ok=True)
    idx_path = ad / 'index.json'
    try:
        index = json.loads(idx_path.read_text()) if idx_path.exists() else {'entries': []}
    except ValueError:
        raise RuntimeError('archive index unreadable (refusing to rewrite it)')
    before = json.loads(json.dumps(index['entries']))
    out = []
    for p in map(Path, paths):
        if not p.exists():
            continue
        b = p.read_bytes()
        h = hashlib.sha256(b).hexdigest()
        dst = ad / f'{p.name}-{h[:16]}'
        if dst.exists():
            if dst.read_bytes() != b:
                raise RuntimeError(f'archive collision: {dst.name} holds different bytes')
        else:
            tmp = dst.with_name(f'.{dst.name}.{os.getpid()}.tmp')
            with open(tmp, 'wb') as f:
                f.write(b)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, dst)
        if hashlib.sha256(dst.read_bytes()).hexdigest() != h:
            raise RuntimeError(f'archive copy {dst.name} does not verify')
        if not any(e['name'] == p.name and e['sha256'] == h for e in index['entries']):
            now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat()
            index['entries'].append({'name': p.name, 'sha256': h, 'archive_file': dst.name, 'source_fingerprint': _file_fingerprint(p),
                                     'archived_at_kst': now, 'non_current': True})
        out.append({'name': p.name, 'sha256': h, 'archive_file': dst.name})
    if index['entries'][:len(before)] != before:
        raise RuntimeError('archive index is append-only')
    tmp = idx_path.with_name(f'.index.json.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(index, indent=1, sort_keys=True) + '\n')
    os.replace(tmp, idx_path)
    return out


def archive_problems(archive_dir=None) -> list[str]:
    """Every index entry's archived file exists and has the stated sha256."""
    import hashlib
    ad = Path(archive_dir) if archive_dir is not None else review_archive_dir()
    idx = ad / 'index.json'
    if not idx.exists():
        return []
    probs = []
    for e in json.loads(idx.read_text()).get('entries') or []:
        f = ad / e.get('archive_file', '')
        if not f.exists():
            probs.append(f'archived {e.get("archive_file")} missing')
        elif hashlib.sha256(f.read_bytes()).hexdigest() != e.get('sha256'):
            probs.append(f'archived {e.get("archive_file")} sha256 differs from the index')
    return probs


def gext_review_archive_entry() -> dict[str, Any]:
    """Generator node (S7): archive the current review outputs before any regeneration."""
    from cultiv._outer import REPO_ROOT
    docs = REPO_ROOT / 'code' / 'docs' / 'outer'
    res = archive_review_outputs([docs / n for n in ARCHIVE_NAMES])
    probs = archive_problems()
    if probs:
        raise RuntimeError(f'archive does not verify: {probs[:3]}')
    return {'archived': res}


PACK_REFS = {
    'a': [('_four_geometry', 'search_space'), ('_four_geometry', 'round_circuit'), ('_four_geometry', 'scheduled_rc'), ('_four_geometry', '_sched_k2')],
    'b': [('_four_geometry', 'e1_oracle'), ('_four_geometry', 'e1_solutions'), ('_four_geometry', 'schedule_search'), ('_four_interface', 'v7_review'),
          ('_four_geometry', 'e1_class_stream'), ('_four_geometry', 'check_e1_manifest')],
    'c': [('_four_geometry', 'schedule_search'), ('_four_geometry', 'e1_class_stream'), ('_four_interface', '_gext_case'), ('_four_interface', 'ckpt_save'),
          ('_four_geometry', 'realise')],
    'd': [('_four_geometry', 'check_manifest'), ('_four_geometry', '_coverage_digest'), ('_four_geometry', 'check_e1_manifest')],
    'e': [('_four_interface', 'v4_reason_table'), ('_four_interface', 'review_verdict'), ('_four_interface', 'v7_status')],
    'f': [('_four_interface', 'gext_review_entry'), ('_four_interface', '_ckpt_key'), ('_four_interface', 'archive_review_outputs')],
    'g': [('_four_interface', 'review_verdict'), ('_four_interface', 'gext_review'), ('_four_interface', 'side_verdict'),
          ('_four_geometry', 'select_footprint'), ('_four_geometry', 'padding_status')],
    'h': [('_four_interface', 'gext_review'), ('_four_interface', 'v1_regular')],
}
PACK_TESTS = {
    'a': ['_four_geometry_test.py::test_realisation_search_rho_real', '_four_geometry_test.py::test_realisation_search_real'],
    'b': ['_four_geometry_test.py::test_grafted_extension_toy', '_four_geometry_test.py::test_realisation_search_rho_real',
          '_four_geometry_test.py::test_e1_class_stream', '_four_interface_test.py::test_gext_v7_coverage'],
    'c': ['_four_geometry_test.py::test_gext_resume_midway', '_four_interface_test.py::test_gext_checkpoint_resume',
          '_four_geometry_test.py::test_padding_candidate_status'],
    'd': ['_four_geometry_test.py::test_grafted_extension_toy', '_four_geometry_test.py::test_e1_class_stream'],
    'e': ['_four_geometry_test.py::test_gext_verdict_review', '_four_run_test.py::test_gext_review_d3', '_four_run_test.py::test_gext_review_d5'],
    'f': ['_four_run_test.py::test_gext_review_d3', '_four_run_test.py::test_gext_review_d5', '_four_run_test.py::test_gext_review_archive',
          '_four_interface_test.py::test_gext_review_archive_fixture'],
    'g': ['_four_geometry_test.py::test_gext_verdict_review', '_four_interface_test.py::test_side_verdict_aggregation',
          '_four_geometry_test.py::test_padding_candidate_status'],
    'h': ['_four_interface_test.py::test_gext_v1_regular_d3', '_four_run_test.py::test_gext_review_d3'],
}


def pack_ref(module: str, name: str) -> str:
    """``path:line`` of a function of this package (computed from the source, never typed by hand)."""
    import importlib
    import inspect
    from cultiv._outer import REPO_ROOT
    obj = getattr(importlib.import_module(f'cultiv._outer.{module}'), name)
    path = Path(inspect.getsourcefile(obj)).resolve()
    rel = f'code/src/cultiv/_outer/{path.name}'
    return f'{rel}:{inspect.getsourcelines(obj)[1]}'


def review_pack_numbers(docs_dir=None) -> dict[str, Any]:
    """The numbers of the review pack, extracted from the stored review records ``gext_review_d<d>.json``: per side
    the mode reason table, class tallies, V item statuses, the verdict with its evaluated patch set; per record the
    input fingerprint and whether it is current."""
    from cultiv._outer import REPO_ROOT
    from cultiv._outer import _store
    docs = Path(docs_dir) if docs_dir else REPO_ROOT / 'code' / 'docs' / 'outer'
    cur = _store.source_fingerprint('four_interface')['combined']
    out: dict[str, Any] = {'current_source_fingerprint': cur, 'records': {}}
    for d in (3, 5):
        path = docs / f'gext_review_d{d}.json'
        if not path.exists():
            out['records'][f'd{d}'] = {'present': False}
            continue
        rec = json.loads(path.read_text())
        fp = (rec.get('inputs') or {}).get('source_fingerprint')
        sides = {}
        for k, v in rec.get('sides', {}).items():
            row = v.get('row') or {}
            rv = v.get('review') or {}
            cnt = row.get('construction') or {}
            vd = (rec.get('verdicts') or {}).get(k, {})
            sides[k] = {'modes': cnt.get('modes'), 'mode_reason_counts': row.get('mode_reason_counts'),
                        'classes': cnt.get('classes_evaluated'), 'classes_commuting': cnt.get('classes_commuting'),
                        'classes_noncommuting': cnt.get('classes_noncommuting'), 'k_of_commuting_classes': row.get('commuting_class_k'),
                        'items': {x: (rv.get(x) or {}).get('status') for x in ('V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'E1')},
                        'v7_categories': {cat: e.get('status') for cat, e in ((rv.get('V7') or {}).get('categories') or {}).items()},
                        'verdict': vd.get('status'), 'minimality': vd.get('minimality'), 'theta0_verdict': vd.get('theta0_verdict'),
                        'patch_states': vd.get('patch_states'),
                        'patch_items': {pk: pr.get('items') for pk, pr in ((v.get('patches') or {}).get('rows') or {}).items()},
                        'evaluated_patch_set': vd.get('evaluated_patch_set'),
                        'not_constructible_patches': vd.get('not_constructible_patches')}
        out['records'][f'd{d}'] = {'present': True, 'source_fingerprint': fp, 'current': fp == cur, 'sides': sides,
                                   'v1': {k: v.get('status') for k, v in (rec.get('v1') or {}).items()}}
    return out


PACK_TEXT = {
    'a': 'sigma / rho domains and static exclusions. sigma: per (extended tile, added qubit) the pair-ancilla subsets of size 1-2 with an '
         'allowed edge (unit diagonal of G_hw or a production edge), CX direction by the tile basis, absolute slot after an operation '
         'of the first ancilla; excluded edges are counted (`excluded`). Centre-primitive values: an extended tile is by construction a '
         'changed tile whose centre primitive fails the edge rule (`round_circuit`: ext = changed tiles without prim_ok), so its values '
         'are excluded statically and recorded (`centre_primitive`). rho: per connection cell (primitive on a kept production ancilla) '
         'the ancilla among kept production ancillas with unit edges to every cell qubit (others excluded, `rho_excluded_ancillas`), the '
         'anchor, sub-layer 1..K_max (K_max = number of cells) and reset/none; the greedy position is the first value.',
    'b': 'Oracle independence. E1: `e1_oracle` enumerates beta and y exhaustively with the full non-linear commutation check and shares '
         'only `complete_tiles` and the Space arithmetic with `e1_solutions` (no GF(2) solve, no kernel). Schedules: the unpruned '
         '`schedule_search(prune=False)` shares the circuit builder `_sched_build`, the flow check `_flow_holds` and the acceptance '
         'function with the pruned search, not K1/K2/K3 nor the light cone. V7: the unreduced pipeline shares the band/strip '
         'construction (`_gext_construct`) and `e1_solutions` with the reduced one, not the adaptive holes, the fixed-set shortcut, the '
         'classes or the rank k (it uses the full `code_check`). V7 is a sample sanity check per reason category (one comparable mode '
         'per category, V7_LIMIT = 4096 unreduced solutions; larger modes skipped, a category without a comparable mode is '
         'not_evaluated and V7 incomplete), never a proof of the reduction. E1 classes: `e1_class_stream` enumerates every class '
         '(lazy depth-first search, anticommuting-prefix pruning, interval manifest); `check_e1_manifest` re-derives the domain, the '
         'exact cover of [0, total), each pruned interval from its prefix and its anticommuting pair, each leaf\'s commutation and k, '
         'the counts and the digest. Shared with the search: only `complete_tiles`, `Space` and `e1_tile_space`.',
    'c': 'Resume coverage checked: the toy schedule space truncated at each of its 16 node budgets and resumed; the E1 class stream '
         'stopped at many node budgets inside a mode and resumed (same manifest); G_ext stopped by the node budget at mode level and '
         'inside a mode, and by the member budget (variant level), on a regular d3 side and resumed; an adopted search returned from '
         'its checkpoint; a corrupt checkpoint ignored; a held lock refusing a writer; the padding schedule search runs in units '
         '(`realise`, truncated manifests saved atomically and resumed). Not checked: a schedule-level stop inside a real G_ext member '
         '(real members take the greedy path) and a process killed during the atomic write.',
    'd': 'Manifest verifier (`check_manifest`): actual domain sizes; every prune re-derived (K1 layer conflict, K2 missing reset, K3 closed '
         'cone and failing flow); stated counts against the evidence; pruned weight; prefix-free branches and complete distinct leaves; '
         'coverage against the space; the coverage digest; a stop at the first acceptance only for an accepted claim; '
         'finite_family_failure only with full coverage. Rejected negatives: open-cone K3, out-of-list prune, forged coverage, dropped '
         'evidence, counts without evidence, forged domain sizes, forged digest, K1 relabelled K3, an omitted leaf offset by a leaf equal '
         'to a full-length pruned branch, a leaf outside the actual domains (code-review F36). Padding family failure needs a complete '
         'legal search manifest on EVERY try, each kept in full (`realise` writes it content-addressed; code-review F40).',
    'e': 'Per side, every mode is in exactly one reason (`mode_reason`); reasons link to review items: invalid -> V6, V7; '
         'fixed_noncommuting -> V5, V7; e1_unsolvable -> V7; classes_all_noncommuting / beta_zero_variants -> V3; classes_a_fail -> V2, '
         'V3, V8. The sums per side equal the mode count (numbers below). Gate (`review_verdict`, plan-28 D2): every item present '
         'with an allowed state (V2 pass/not_applicable, V3 pass, V4 applied or a complete linked not_applicable table, V5 '
         'family_limit/not_applicable, V6 pass, V7 pass, V8 pass/not_applicable, E1 pass/not_applicable); a reason\'s linked items '
         'must be substantive (V5 family_limit, others pass) and a V7-linked reason needs its own category compared; any open '
         'search (status, budget stop, truncated E1, rank disagreement, unresolved realisation, illegal/missing E1 manifest) is '
         'unresolved.',
    'f': 'Inputs: the source fingerprint of the four_interface kind (sources of `_four_interface` and `_four_geometry`), the S_act '
         'digests, the production chunk (`code3_round_chunk` units) and the neighbour bases / size are stored in each record; a record '
         'whose fingerprint differs from the current one is NOT current (e.g. the db2d3f8cd5... reports) and is never used as evidence.',
    'g': 'Status vocabulary. pass: the item\'s check holds. defect: a tool or rule error; the side cannot be a verified failure. '
         'family_limit: a recorded property of the approved family (not a tool error). not_applicable: the item has nothing to check, '
         'with its reason (V4 then carries the linked reason table). applied: V4 computed on an evaluable k > 1 member. '
         'verified_family_failure: 100 % mode coverage, no defect, V4 applied or linked, no truncation -- a failure of the listed '
         'candidate family only, never an impossibility. unverified_failure: a failure whose review has a gap or defect. unresolved: '
         'budget / truncation / illegal manifest. Certification (인증) is only an accepted case passing case_ok with its instrument, '
         'never a review status. Side verdict (`side_verdict`, plan-28 D5) over every candidate patch in objective order: an adopted '
         'member on any patch -> accepted_candidate_on_patch (judged by its own evidence; minimality established only when every '
         'earlier patch is decisively a failure, else undetermined); any unresolved patch or padding -> unresolved; any unverified '
         'patch / padding / missing review -> unverified_failure; else verified_family_failure of the listed set. Padding states '
         '(`padding_status`): construction_rejected, padding_family_failure (complete legal schedule search), padding_unresolved, '
         'padding_unverified (retry limit, missing evidence). Footprint (`select_footprint`): selection, construction_certified (own '
         'checks only) and minimality (established / undetermined) are separate fields.',
    'h': 'V1-V8 were written and run by the implementer. They are an internal review, not an independent approval; the independent '
         'Codex code_review checks the points (a)-(g) against the cited source.',
}


def render_review_pack(docs_dir=None, *, write: bool = True) -> str:
    """``code/docs/outer/gext_review_pack.md``: sections (a)-(h) with file:line references computed from the source, the test
    nodes, and the numbers block extracted from the stored review records (``review_pack_numbers``)."""
    import os
    from cultiv._outer import REPO_ROOT
    nums = review_pack_numbers(docs_dir)
    lines = ['# G_ext verdict review pack (plan-27 S4d)', '',
             'Generated by `_four_interface.render_review_pack`; the numbers block is extracted from the stored review records and '
             'checked by `test_gext_review_pack`. V1-V8 are an internal review (see (h)).', '']
    for k in 'abcdefgh':
        lines += [f'## ({k})', '', PACK_TEXT[k], '', 'Source: ' + ', '.join(f'`{pack_ref(m, f)}` ({f})' for m, f in PACK_REFS[k]),
                  'Tests: ' + ', '.join(f'`code/src/cultiv/_outer/{t}`' for t in PACK_TESTS[k]), '']
    lines += ['## Numbers', '', '```json pack-numbers', json.dumps(nums, indent=1, sort_keys=True, default=str), '```', '']
    text = '\n'.join(lines)
    if write:
        path = (Path(docs_dir) if docs_dir else REPO_ROOT / 'code' / 'docs' / 'outer') / 'gext_review_pack.md'
        if path.exists() and path.read_text() != text:
            archive_review_outputs([path])               # plan-28 F3
        tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
        tmp.write_text(text)
        os.replace(tmp, path)
    return text


def gext_review_entry(d: int) -> dict[str, Any]:
    """plan-26 S3d/S3e generator: for every grafted side of dcolor d, the resumable G_ext search on the theta-0 patch
    and its review V2-V8 with the per-side verdict; for d3 also V1 on the six regular sides of c0 / c1.  Written to
    ``code/docs/outer/gext_review_d<d>.json`` (atomic replace).  Never asserts an outcome."""
    import os
    from cultiv._outer import CELLS, REPO_ROOT
    from cultiv._outer import _four_geometry as fg
    from cultiv._construction import _surface_finish as sf
    from cultiv._outer import _store
    out: dict[str, Any] = {'d': d, 'sides': {}, 'v1': {},
                           'inputs': {'source_fingerprint': _store.source_fingerprint('four_interface')['combined'],
                                      's_act': {c: ci._sha(str((sf.actual_input_code(d, c).data, sf.actual_input_code(d, c).tiles)))
                                                for dd, c in CELLS if dd == d},
                                      'production_chunk': {c: ci._sha(str(fg._chunk_view(d, c, False)['units'])) for dd, c in CELLS if dd == d},
                                      'neighbours': {'beta_N': neighbour_bases(d), 'size': NEIGHBOUR_SIZE}}}
    for dd, c in CELLS:
        if dd != d:
            continue
        side = fg.grafted_side(sf.actual_input_code(d, c))
        patches = evaluated_patches(d, c, side)
        full = patches.pop('_full_rows')
        row0 = full.get('0/0')
        p0 = patches['rows'].get('0/0') or {}
        out['sides'][f'c{c}/{side}'] = {'row': json.loads(json.dumps(row0, default=str)) if row0 is not None else None,
                                        'review': p0.get('review'), 'patches': patches}
    if d == 3:
        for c in (0, 1):
            g = fg.grafted_side(sf.actual_input_code(d, c))
            for s in SIDES:
                if s != g:
                    out['v1'][f'c{c}/{s}'] = review_cached('v1', {'d': d, 'c': c, 'side': s}, lambda: v1_regular(d, c, s))
    out['verdicts'] = {}
    for k, v in out['sides'].items():
        agg = v['patches']['aggregate']
        out['verdicts'][k] = dict(agg, theta0_verdict=((v.get('review') or {}).get('verdict') or {}).get('status'),
                                  evaluated_patch_set=v['patches']['evaluated'], not_constructible_patches=v['patches']['not_constructible'],
                                  not_evaluated_patches=v['patches']['not_evaluated'],
                                  patch_states={pk: (pr.get('verdict') if pr['state'] == 'evaluated' else pr['state'])
                                                for pk, pr in v['patches']['rows'].items()},
                                  scope='diagnosis of the current candidate family (the listed patches), never of every conceivable patch')
    path = REPO_ROOT / 'code' / 'docs' / 'outer' / f'gext_review_d{d}.json'
    archive_review_outputs([path])                       # plan-28 F3: the previous bytes are kept before the replace
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(out, indent=1, default=str) + '\n')
    os.replace(tmp, path)
    render_review_pack()
    return {'verdicts': {k: v['status'] for k, v in out['verdicts'].items()}, 'v1': {k: v['status'] for k, v in out['v1'].items()}}


def case_entry(d: int, c: int, side: str) -> dict[str, Any]:
    """plan-33 S5: the final (d, c, s) row (5) from the common layout (4) and its evaluation (3)
    (``_four_seam.final_entry``); the pre-layout ``case_node`` path is historical."""
    from cultiv._outer import _four_seam as fs
    return fs.final_entry(d, c, side)


def case_ok(row: dict[str, Any], context: dict[str, Any] | None = None) -> bool:
    ins = row.get('instrument') or {}
    # the native rho_s / direct, merge certificate and split checks belong to the regular-side seam; the grafted-side
    # seam has its own construction (``merge_grafted``) and is never let through by their absence alone
    # (review F34: the grafted flag alone never passes: the grafted seam must carry its own certificate -- K kept, seam
    # complete, split restored -- and the regular certificates must be absent from it, never mixed)
    if row.get('grafted'):
        gs = row.get('grafted_structure') or {}
        structural = bool(gs.get('k_kept') and gs.get('seam_complete') and gs.get('split_restored') and gs.get('ok'))
        if row.get('family') == 'TCMS':
            # plan-33 A3: a TCMS row also needs its three gate-path certificates (rebuilt round circuit, program
            # flow certificate, 1:1 mechanism ledger of the window correspondence); a missing one fails closed
            from cultiv._outer import _four_seam as fs
            # plan-33 rev 22 P42: the window certificate is judged against the CURRENT input context, rebuilt from the
            # current source and the row's design tuple (a stored context digest is informational only)
            if structural and context is None:
                context = fs.expected_window_context_for_row(row)
            structural = structural and not fs.gate_certificates_ok(row, context)
    else:
        structural = bool(row.get('oriented_equals_direct') and (row.get('split') or {}).get('restored')
                          and (row.get('merge_certificate') or {}).get('ok')) and 'grafted_structure' not in row
    if 'layout_digest' in row:
        # plan-33 P21: a (5) row of the common layout carries the re-verification of its evaluation context against the
        # selected L_d; missing or failing -> rejected
        structural = structural and bool((row.get('final_context_reverification') or {}).get('ok'))
        # plan-33 rev 27: the final (5) row (regular and TCMS) also needs a verified production-window correspondence
        # (fail-closed; the verifier is not implemented yet, so no final row is accepted); evaluation rows are unchanged
        from cultiv._outer import _four_seam as fs
        structural = structural and not fs.production_correspondence_problems(row)
    return bool(row.get('status') == 'evaluated' and row.get('d1') and row.get('p1_ok') and structural
                and (row.get('realisation') or {}).get('ok') and ins.get('ok') and ins.get('window_all_pass', False))


def construction_kind(d: int, c: int, side: str) -> str:
    """'grafted' when ``side`` is the corner's grafted side (D1 recomputed on S_act), else 'regular' -- recomputed by
    the judge, never taken from a stored flag."""
    from cultiv._construction import _surface_finish as sf
    from cultiv._outer import _four_geometry as fg
    return 'grafted' if fg.grafted_side(sf.actual_input_code(d, c)) == side else 'regular'


def interface_problems(payload: dict[str, Any], store=None) -> list[str]:
    """Judge of a stored (d, c, s) row: the seam construction is recomputed from (theta, offset, span, colouring, gap,
    band) -- data, tiles, D1 and Pi must match -- and every check field must pass (D1, P1, rho_s = direct, K /
    split, instrument with the independent original-frame group, merge window >= 15).  plan-33: a G_ext row is a
    historical diagnostic and never accepted; a row of the common layout (``layout``) must name the current layout
    of its d selecting this candidate (``_four_seam.layout_problems``, fail-closed), its neighbour is rebuilt from
    the layout candidate and the grafted (TCMS) design from its tuple alone."""
    from cultiv._construction import _surface_finish as sf
    from cultiv._outer import _four_geometry as fg
    d, c, s = payload['d'], payload['c'], payload['side']
    kind = construction_kind(d, c, s)
    if bool(payload.get('grafted')) != (kind == 'grafted'):
        return [f'construction kind {kind} differs from the stored grafted flag {payload.get("grafted")}']
    if payload.get('family') == 'G_ext':
        return ['G_ext row: historical diagnostic (plan-33 §E), never four-sided evidence']
    if payload.get('status') != 'evaluated':
        return [f'case {payload.get("status")}: {payload.get("reason")}']
    if payload.get('layout') is not None:
        return _layout_row_problems(payload, kind, store)
    theta = {k: v for k, v in payload['theta'].items() if k in SIDES}
    gp = fg.candidate_patch(d, c, theta, payload.get('theta_g') or 0)
    if gp['status'] != 'constructed':
        return ['G_pad no longer constructs']
    bn = neighbour_bases(d)['beta_N'][s]
    probs = []
    if kind == 'grafted' and payload.get('family') == 'G_ext':
        # plan-24: the adopted G_ext member rebuilt from its stored tuple alone (byte identity of M's digest, the
        # structural certificate and the round-circuit digest)
        tup = payload.get('member_tuple')
        if not tup:
            return probs + ['G_ext row without its member tuple']
        rb = gext_reconstruct(d, c, gp['code'], bn, s, tup, prior=gp['extension'])
        if not rb['ok']:
            probs.append(f'member tuple not reconstructible: {rb.get("reason")}')
        else:
            if rb['structure'] != payload.get('grafted_structure'):
                probs.append('grafted structural certificate differs from the reconstruction')
            if rb['digest'] != (payload.get('realisation') or {}).get('digest'):
                probs.append('round circuit digest differs from the reconstruction')
        if not case_ok(payload):
            probs.append('checks failing (grafted, G_ext)')
        return probs
    if kind == 'grafted':
        # the grafted seam recomputed from its stored member (gap, offset, colouring, band, order, exclusions)
        bc = fg.boundary_classification(gp['code'])[s]
        ba = bc['beta'] != bn
        p1 = hadamard(gp['code'], 'P^H') if ba else gp['code']
        e = bc['edge']
        sg = {'N': 1, 'S': -1, 'E': 1, 'W': -1}[s]
        n_edge = int(e + sg * (int(bc['max_protrusion']) + 1)) + sg * payload['gap']
        ax = 1 if s in ('N', 'S') else 0
        lat_phys = sorted({int(q[1 - ax]) for q in ci.rect_code(0, 14, 0, 14).data})
        n = neighbour_at(s, bn, n_edge, (lat_phys[0] + payload['offset'], lat_phys[-1] + payload['offset']), payload['n_colouring'])
        cell_rows = list(range(min(e, n_edge), max(e, n_edge)))
        mg = fg.merge_grafted(d, c, p1, n, payload['gap'], dict(zip(cell_rows, payload['band'])), order=payload['order'], h=ba,
                              exclude=frozenset(tuple(q) for q in payload.get('excluded') or []), side=s) if n is not None else None
        if mg is None or mg['status'] != 'constructed':
            probs.append('grafted seam not reconstructible from the stored member')
        elif mg['structure'] != payload.get('grafted_structure'):
            probs.append('grafted structural certificate differs from the recomputation')
        if not case_ok(payload):
            probs.append('checks failing (grafted)')
        return probs
    if bn != payload.get('beta_N') or facing_type(gp['code'], s) != payload.get('beta_P'):
        probs.append('beta_P / beta_N differ from the recomputation')
    lat = transform_code(ci.rect_code(0, 14, 0, 14), _FWD[s]).rect
    n = neighbour(gp['code'], s, bn, payload['gap'], (lat[0] + payload['offset'], lat[1] + payload['offset']), payload['n_colouring'])
    if n is None:
        return probs + ['neighbour not reconstructible']
    p1 = gp['code'] if payload['map'] == 'direct' else hadamard(gp['code'], 'P^H')
    g = hadamard if bn == 'Z' else (lambda x: x)
    m = merged_code_oriented(g(p1), g(n), tuple(payload['band']), s, span=payload['span'])
    chk = ci.code_check(m)
    if chk['k'] != 1 or chk['noncommuting_pairs']:
        probs.append(f'recomputed seam: k {chk["k"]}, {chk["noncommuting_pairs"]} non-commuting pairs')
    if not case_ok(payload):
        bad = [k for k in ('d1', 'p1_ok', 'oriented_equals_direct') if not payload.get(k)]
        ins = payload.get('instrument') or {}
        bad += [] if ins.get('ok') else ['instrument']
        bad += [] if ins.get('window_all_pass') else ['merge window']
        probs.append(f'checks failing: {bad}')
    return probs


def _layout_row_problems(payload: dict[str, Any], kind: str, store=None) -> list[str]:
    """plan-33 R3 / R11: a row of the common layout L_d (regular: seam_case with the layout neighbour fixed; grafted:
    TCMS from its design tuple)."""
    from cultiv._outer import _four_geometry as fg
    from cultiv._outer import _four_seam as fs
    d, c, s = payload['d'], payload['c'], payload['side']
    probs = fs.layout_problems(payload, store)
    lc = fs.layout_neighbour(d, s, payload['layout']['cand'])
    if lc['status'] != 'valid' or lc.get('n_digest') != payload['layout'].get('n_digest'):
        return probs + ['layout neighbour not reproduced from the layout candidate']
    if not payload.get('seam_workspace_in_reservation'):
        probs.append('seam workspace outside Res_s u R_d')
    probs += fs.production_correspondence_problems(payload)          # rev 27 (reported; case_ok also requires it)
    if kind == 'grafted':
        if payload.get('family') != 'TCMS':
            return probs + [f'grafted row of family {payload.get("family")} (TCMS required)']
        rb = fs.tcms_reconstruct(d, c, s, payload.get('design_tuple') or {}, n_code=lc['n'])
        if not rb['ok']:
            probs.append(f'TCMS design not reconstructible: {rb.get("reason")}')
        elif rb['code_digest'] != payload.get('code_digest'):
            probs.append('TCMS merged code differs from the reconstruction')
        if not case_ok(payload):
            probs.append('checks failing (grafted, TCMS)')
        return probs
    if not payload.get('band') or not payload.get('span') or not isinstance(payload.get('theta'), dict):
        return probs + ['regular layout row without its seam parameters (band / span / theta)']
    gp = fg.candidate_patch(d, c, {k: v for k, v in payload['theta'].items() if k in SIDES}, payload.get('theta_g') or 0)
    bn = lc['beta_N']
    if facing_type(gp['code'], s) != payload.get('beta_P') or bn != payload.get('beta_N'):
        probs.append('beta_P / beta_N differ from the recomputation')
    p1 = gp['code'] if payload.get('map') == 'direct' else hadamard(gp['code'], 'P^H')
    g = hadamard if bn == 'Z' else (lambda x: x)
    m = merged_code_oriented(g(p1), g(lc['n']), tuple(payload['band']), s, span=payload['span'])
    chk = ci.code_check(m)
    if chk['k'] != 1 or chk['noncommuting_pairs']:
        probs.append(f'recomputed seam: k {chk["k"]}, {chk["noncommuting_pairs"]} non-commuting pairs')
    if not case_ok(payload):
        probs.append('checks failing (regular)')
    return probs


def placed(p_size: int, gap: int, side: str, e_v_star: int = 1) -> tuple[ci.Code, ci.Code]:
    """A standard rect P at the origin and the draft-type neighbour on ``side`` (the N case is the draft geometry,
    the other sides are its rho_s^-1 images)."""
    p = ci.rect_code(0, p_size - 1, 0, p_size - 1, 'A', 'standard', name='P')
    n = ci.rect_code(0, p_size - 1, p_size + gap, 2 * p_size + gap - 1, 'A', 'standard', name='N')
    if side == 'N':
        return p, n
    g = _INV[side]
    return transform_code(p, g, 'P'), transform_code(n, g, 'N')


def fixtures(size: int = 5) -> dict[str, Any]:
    """Matched-input byte regression (N side, draft geometry), rho_s vs direct on every side, K kept / split
    restored, D1 of the oriented merged code, and negatives (K interior tile changed, split restoration missing,
    a seam tile deleted)."""
    pos, neg, rows = {}, {}, {}
    p, n = placed(size, 1, 'N')
    band = ('A',) * len(sfi.seam_region(p, n)['band_cell_rows'])
    draft = sfi.merged_code(p, n, band)
    mine = merged_code_oriented(p, n, band, 'N')
    pos['matched_input_byte_identical'] = (mine.data, mine.tiles, mine.logical_x, mine.logical_z, mine.rect) == \
        (draft.data, draft.tiles, draft.logical_x, draft.logical_z, draft.rect)
    import itertools
    for s in SIDES:
        ps, ns = placed(size, 1, s)
        # band colouring family (as the draft's typed_seam_family): the first band with k = 1 and commuting tiles;
        # the rotated patches carry the other checkerboard parity on E / W, so the band is a per-side choice
        tried = []
        mo = None
        for b in itertools.product(sfi.BAND_COLOURINGS, repeat=len(band)):
            cand = merged_code_oriented(ps, ns, b, s)
            c = ci.code_check(cand)
            tried.append({'band': list(b), 'k': c['k'], 'noncommuting_pairs': c['noncommuting_pairs']})
            if c['k'] == 1 and c['noncommuting_pairs'] == 0:
                mo, band_s = cand, b
                break
        if mo is None:
            mo, band_s = merged_code_oriented(ps, ns, band, s), band
        md = merged_code_direct(ps, ns, band_s, s)
        chk = ci.code_check(mo)
        sp = split(mo, ps, ns, s)
        rows[s] = {'band': list(band_s), 'tried': tried, 'oriented_equals_direct': (mo.data, mo.tiles) == (md.data, md.tiles), 'k': chk['k'],
                   'noncommuting_pairs': chk['noncommuting_pairs'], 'split': sp}
        pos[f'{s}_oriented_equals_direct'] = rows[s]['oriented_equals_direct']
        pos[f'{s}_merged_k1_commuting'] = chk['k'] == 1 and chk['noncommuting_pairs'] == 0
        pos[f'{s}_split_restores'] = sp['restored']
    # negatives: the split procedure itself must reject a corrupted merged code
    def code_with(tiles=None, data=None):
        return ci.Code('M', tuple(sorted(data if data is not None else mine.data)), tuple(tiles if tiles is not None else mine.tiles),
                       mine.logical_x, mine.logical_z, mine.rect)
    t0 = next(t for t in mine.tiles if len(t.pauli) == 4 and t in set(p.tiles))
    flipped = ci.Tile(ci.pauli((q, 'X' if b == 'Z' else 'Z') for q, b in t0.pauli), t0.measure)
    neg['k_interior_tile_changed'] = not split(code_with(tiles=[x if x != t0 else flipped for x in mine.tiles]), p, n)['restored']
    neg['k_interior_tile_missing'] = not split(code_with(tiles=[x for x in mine.tiles if x != t0]), p, n)['restored']
    # the restoration step itself: one facing slot not re-measured, or re-measured in the other basis
    slot0 = facing_slots(p, 'N', of_p=True)[0]
    other = ci.Tile(ci.pauli((q, 'X' if b == 'Z' else 'Z') for q, b in slot0.pauli), slot0.measure)
    neg['restored_facing_slot_missing'] = not split(mine, p, n, restore=lambda s: s - {slot0})['restored']
    neg['restored_facing_slot_altered'] = not split(mine, p, n, restore=lambda s: (s - {slot0}) | {other})['restored']
    pos['genuine_merge_certified'] = merge_certificate(mine, p, n, band, 'N')['ok']
    d0 = next(q for q in mine.data if q in set(p.data))
    neg['data_qubit_missing'] = not split(code_with(data=[q for q in mine.data if q != d0]), p, n)['restored']
    seam = next(t for t in mine.tiles if t not in set(p.tiles) and t not in set(n.tiles))
    neg['seam_tile_deleted'] = not merge_certificate(code_with(tiles=[x for x in mine.tiles if x != seam]), p, n, band, 'N')['ok']
    neg['matched_input_detects_rebuild'] = not merge_certificate(sfi.merged_code(p, n, ('B',) * len(band)), p, n, band, 'N')['ok']
    # tracking-only generators (measure None): sorted, transformed and kept through merge and split (review F25)
    track = ci.Tile(ci.pauli([((0, 0), 'Z'), ((1, 0), 'Z'), ((2, 0), 'Z'), ((3, 0), 'Z')]), None)
    pt = ci.Code('P', p.data, p.tiles + (track,), p.logical_x, p.logical_z, p.rect)
    try:
        mt = merged_code_oriented(pt, n, band, 'N')
        for s in ('E', 'W', 'S'):
            transform_code(pt, _INV[s])
        pos['tracking_only_kept_through_merge'] = track in set(mt.tiles)
        pos['tracking_only_kept_through_split'] = split(mt, pt, n)['p_tracking_only_kept'] and split(mt, pt, n)['restored']
        neg['tracking_only_lost_detected'] = not split(ci.Code('M', mt.data, tuple(x for x in mt.tiles if x != track), None, None, mt.rect),
                                                       pt, n)['restored']
    except TypeError as ex:
        pos['tracking_only_kept_through_merge'] = False
        rows['tracking_only_error'] = str(ex)
    return {'positives': pos, 'negatives': neg, 'rows': rows, 'misses': [k for k, v in {**pos, **neg}.items() if not v]}
