"""IF-3: fixed upper neighbour N_T, typed seam family, ZZ-instrument certification, connected windows
(plan-26 R8, sections 3 and 8).

Geometry
--------
``N_T = rect_code(0, 14, v_N, v_N + 14, 'A', 'standard')`` with ``v_N = 16 + e_v*`` (decided by the common
finished height only, before the winner is known).  For a finished patch ``O_c`` with rectangle
``[o_u, o_u + 14 + e_u*] x [o_v, o_v + 14 + e_v*]`` the gap is ``gap_c = v_N - (o_v + 14 + e_v*) - 1`` and the
seam strip is ``R_seam = [max(o_u, 0), min(o_u + 14 + e_u*, 14)] x [o_v + 14 + e_v* + 1, v_N - 1]``.

Typed seam family
-----------------
The merged code ``M_c`` is built on the union of the three site sets by the rules of ``rect_code``
extended to the union region: 4-body tiles on every cell with four data corners, 3-body tiles on cells
with exactly three (concave corners), two-body boundary slots on outside cells adjacent to an edge of
the region (vertical edge -> Z type, horizontal edge -> X type; active iff the slot colour equals the
type).  Cell rows inside P keep P's colouring, rows inside N_T keep A, every cell row of the band (gap+1
rows) takes a colouring from {A, B} (enumerated, ``2^(gap+1)``).  D1: all tiles commute, k(M) = 1,
Z_P Z_N in the span of M's tiles; P1(M): exact static distances >= 15.  Empty padding is never declared a
boundary: every strip site is data.  A failure inside this family is a family result, not a theorem.

Instrument certification (separate from identity certification)
----------------------------------------------------------------
Two reference qubits R_P, R_N (Choi harness of P and N_T).  After the strip RX, ``d_merge`` rounds of M_c,
the strip MX and ``r_end`` rounds of P and N_T, the tracked group restricted to the references and the
logicals must be exactly ``<Z_RP Z_P, Z_RN Z_N, X_RP X_RN X_P X_N, (-1)^m Z_RP Z_RN>`` with reference-pair
entropy 1 bit (no X_RP X_P, no Z_RP, no Z_RN alone), where ``m`` is the record relation of Z_P Z_N at the
first merge round (seam Z tiles' first records xor the input-stabilizer records that complete the product)
and the post-split Z frame correction is a function of the strip MX records.  The window observables are
O1 = Z_RP Z_P, O2 = Z_RN Z_N, O3 = X_RP X_RN X_P X_N (terminal noiseless MPPs) and O4 = terminal MPP(Z_RP Z_RN)
whose record relation is exactly m_corrected (Z_RP Z_RN is never measured at preparation).

TimeMap
-------
``TimeMap`` carries, at every production boundary, the completed N_T rounds, the current layer phase
(0..5 of the six-layer memory round), the pending (unfinished round) flag and the cumulative wait layers
including failed previous attempts.  N_T rounds are never restarted or rounded at B_prep.
"""

from __future__ import annotations

import dataclasses
import itertools
from typing import Any, Iterable, Sequence

from cultiv._construction import _common_interface as ci
from cultiv._construction import _packed_certification as cert
from cultiv._construction import _pheno_window as pw

DSURFACE = 15
NT_U = (0, 14)
D_MERGE = 15                        # initial candidate (user Q2); never itself an acceptance
R_END = 2
N_T_LAYERS_PER_ROUND = 6            # RX/RZ, CX x4, MX/MZ (make_surface_code_idle_chunk)
INTERFACE_POSTSELECTION_ALLOWED = False
REF_P, REF_N = pw.REF_P, pw.REF_N
BAND_COLOURINGS = ('A', 'B')


class FixedNeighbourViolation(RuntimeError):
    """N_T was changed after the winner was known (forbidden)."""


class InterfacePostselectionRejected(RuntimeError):
    """A request to discard shots on an interface observable (forbidden by the user's decision)."""


# ── geometry ──────────────────────────────────────────────────────────────

def neighbour_code(e_v_star: int, *, name: str = 'N_T') -> ci.Code:
    v_n = 16 + e_v_star
    return ci.rect_code(NT_U[0], NT_U[1], v_n, v_n + 14, 'A', 'standard', name=name)


def v_n_of(e_v_star: int) -> int:
    return 16 + e_v_star


def gap_of(o_v: int, e_v_star: int) -> int:
    return v_n_of(e_v_star) - (o_v + 14 + e_v_star) - 1


def seam_region(p: ci.Code, n: ci.Code) -> dict[str, Any]:
    pu0, pu1, pv0, pv1 = p.rect
    nu0, nu1, nv0, nv1 = n.rect
    u0, u1 = max(pu0, nu0), min(pu1, nu1)
    rows = list(range(pv1 + 1, nv0))
    sites = tuple((u, v) for u in range(u0, u1 + 1) for v in rows)
    return {'u': [u0, u1], 'rows': rows, 'gap': len(rows), 'sites': sites,
            'band_cell_rows': list(range(pv1, nv0))}


def fixed_neighbour_check(declared: ci.Code, used: ci.Code) -> dict[str, Any]:
    """The N_T used after the winner is known must be the declared one (tiles, data, logicals)."""
    same = (declared.tile_paulis == used.tile_paulis and declared.data == used.data
            and declared.logical_x == used.logical_x and declared.logical_z == used.logical_z)
    return {'ok': same, 'status': 'fixed' if same else 'fixed_neighbour_violation'}


# ── merged (typed seam) code ───────────────────────────────────────────────

def code_colouring(code: ci.Code) -> str:
    for t in code.tiles:
        if len(t.pauli) == 4 and t.measure is not None:
            return 'A' if t.basis == ci.colour_basis(t.measure[0], t.measure[1], 'A') else 'B'
    raise ci.ToolError('no bulk tile to read the colouring from')


def merged_code(p: ci.Code, n: ci.Code, band: Sequence[str], *, name: str = 'M') -> ci.Code:
    """Typed seam merged code of P (below) and N (above) with one colouring per band cell row."""
    reg = seam_region(p, n)
    if len(band) != len(reg['band_cell_rows']):
        raise ValueError(f'band needs {len(reg["band_cell_rows"])} colourings')
    sites = set(p.data) | set(n.data) | set(reg['sites'])
    col_p, col_n = code_colouring(p), code_colouring(n)
    pv1, nv0 = p.rect[3], n.rect[2]
    band_col = dict(zip(reg['band_cell_rows'], band))

    def colouring_of_cell(v: int) -> str:
        if v < pv1:
            return col_p
        if v >= nv0:
            return col_n
        return band_col[v]

    us = sorted({u for u, _ in sites})
    vs = sorted({v for _, v in sites})
    tiles = []
    for u in range(us[0] - 1, us[-1] + 1):
        for v in range(vs[0] - 1, vs[-1] + 1):
            corners = [(u, v), (u + 1, v), (u, v + 1), (u + 1, v + 1)]
            inside = [q for q in corners if q in sites]
            if len(inside) < 2:
                continue
            centre = (u + .5, v + .5)
            basis = ci.colour_basis(centre[0], centre[1], colouring_of_cell(v))
            if len(inside) >= 3:
                tiles.append(ci.Tile(ci.pauli((q, basis) for q in inside), centre))
                continue
            a, b = inside
            if a[0] == b[0]:            # vertical edge -> Z-type face (L/R)
                face_t = 'Z'
            elif a[1] == b[1]:          # horizontal edge -> X-type face (T/B)
                face_t = 'X'
            else:
                continue                # diagonal pair: not an edge
            if basis == face_t:
                tiles.append(ci.Tile(ci.pauli([(a, basis), (b, basis)]), centre))
    data = tuple(sorted(sites))
    lx, lz = ci.auto_css_logicals(data, tiles)
    rect = (us[0], us[-1], vs[0], vs[-1])
    return ci.Code(name, data, tuple(sorted(tiles, key=lambda t: (t.measure, t.pauli))), lx, lz, rect)


def zz_in_span(m: ci.Code, p: ci.Code, n: ci.Code) -> bool:
    sp = ci.Space(m.data)
    basis = ci.GF2Basis()
    for t in m.tiles:
        if t.basis == 'Z':
            basis.add(sp.vec(t.pauli), 0)
    zz = ci.pauli(list(p.logical_z) + list(n.logical_z))
    return basis.reduce(sp.vec(zz))[0] == 0


def seam_d1(m: ci.Code, p: ci.Code, n: ci.Code, *, required: int = 15) -> dict[str, Any]:
    chk = ci.code_check(m)
    row: dict[str, Any] = {'check': chk, 'zz_in_span': zz_in_span(m, p, n) if chk['noncommuting_pairs'] == 0 else False}
    row['d1'] = chk['noncommuting_pairs'] == 0 and chk['k'] == 1 and not chk['logical_problems'] and row['zz_in_span']
    if row['d1']:
        d = ci.code_distances(m, brute=False, stim_cross=False)
        row['p1'] = {k: {kk: d[k].get(kk) for kk in ('status', 'value')} for k in 'XZ'}
        row['p1_ok'] = all(d[k].get('status') == 'exact' and d[k].get('value', 0) >= required for k in 'XZ')
    else:
        row['p1'] = None
        row['p1_ok'] = False
    return row


def typed_seam_family(p: ci.Code, n: ci.Code, *, required: int = 15) -> dict[str, Any]:
    """Every band colouring assignment with its D1 / P1(M) status; family-limited result."""
    reg = seam_region(p, n)
    rows = []
    for band in itertools.product(BAND_COLOURINGS, repeat=len(reg['band_cell_rows'])):
        m = merged_code(p, n, band)
        row = {'band': list(band), **seam_d1(m, p, n, required=required)}
        rows.append(row)
    ok = [r for r in rows if r['d1'] and r['p1_ok']]
    return {'gap': reg['gap'], 'band_cell_rows': reg['band_cell_rows'], 'n_enumerated': len(rows), 'rows': rows,
            'n_d1': sum(1 for r in rows if r['d1']), 'n_pass': len(ok),
            'selected_band': ok[0]['band'] if ok else None,
            'scope': 'typed seam family only (band colourings); non-existence here is not a theorem'}


def union_code(*codes: ci.Code, name: str = 'union') -> ci.Code:
    tiles = tuple(t for c in codes for t in c.tiles)
    data = tuple(sorted({q for c in codes for q in c.data}))
    return ci.Code(name, data, tiles, None, None)


# ── TimeMap ───────────────────────────────────────────────────────────────

@dataclasses.dataclass(frozen=True)
class TimeMap:
    """N_T memory state at a production boundary (layers counted from t = 0 = IC start)."""
    layers: int                      # layers elapsed (this attempt + cumulative wait of failed attempts)
    wait_layers_failed_attempts: int  # layers spent in previous failed attempts (N_T kept running)

    @property
    def completed_rounds(self) -> int:
        return self.layers // N_T_LAYERS_PER_ROUND

    @property
    def phase(self) -> int:
        return self.layers % N_T_LAYERS_PER_ROUND

    @property
    def pending_round(self) -> bool:
        return self.phase != 0

    def advanced(self, layers: int) -> 'TimeMap':
        return TimeMap(self.layers + layers, self.wait_layers_failed_attempts)

    def after_failed_attempt(self, attempt_layers: int) -> 'TimeMap':
        return TimeMap(self.layers + attempt_layers, self.wait_layers_failed_attempts + attempt_layers)

    def json(self) -> dict[str, Any]:
        return {'layers': self.layers, 'completed_rounds': self.completed_rounds, 'phase': self.phase,
                'pending_round': self.pending_round, 'wait_layers_failed_attempts': self.wait_layers_failed_attempts,
                'layers_per_round': N_T_LAYERS_PER_ROUND}


def time_map_consistent(expected: TimeMap, got: TimeMap) -> bool:
    """A TimeMap used at a boundary must carry the production's layer count, phase and cumulative wait
    exactly (a restarted memory resets the phase; a rounded one drops the pending layers)."""
    return (got.layers == expected.layers and got.phase == expected.phase and got.completed_rounds == expected.completed_rounds
            and got.wait_layers_failed_attempts == expected.wait_layers_failed_attempts)


def time_map_from_layers(prefix_layers: int, failed_attempts: int = 0, attempt_layers: int | None = None) -> TimeMap:
    tm = TimeMap(0, 0)
    for _ in range(failed_attempts):
        tm = tm.after_failed_attempt(prefix_layers if attempt_layers is None else attempt_layers)
    return tm.advanced(prefix_layers)


# ── windows ───────────────────────────────────────────────────────────────

def interface_stages(p: ci.Code, n: ci.Code, m: ci.Code, strip: Sequence[tuple], *, merge_rounds: int = D_MERGE,
                     r_end: int = R_END, r_pre: int = 0, gap_basis: str = 'X',
                     variant: str | None = None) -> list[dict[str, Any]]:
    """Strip RX -> merge_rounds of M -> strip MX -> r_end rounds of P and N (variants = negatives)."""
    both = union_code(p, n, name='P+N')
    stages: list[dict[str, Any]] = []
    stages += pw.rounds_stages(both, r_pre, tag='pre') if r_pre else []
    reset = ci.stage_r([(q, gap_basis) for q in sorted(strip)])
    reset['code'] = m
    stages.append(reset)
    stages += pw.rounds_stages(m, merge_rounds, tag='merge')
    if variant == 'extra_zp':
        st = ci.stage_m([p.logical_z])
        st['code'] = m
        stages.append(st)
    split = ci.stage_m([ci.pauli([(q, gap_basis)]) for q in sorted(strip)])
    split['code'] = both
    stages.append(split)
    stages += pw.rounds_stages(both, r_end, tag='post')
    return stages


def terminal_observables(p: ci.Code, n: ci.Code) -> list[tuple[str, tuple]]:
    o1 = pw.ref_pauli(REF_P, 'Z', p.logical_z)
    o2 = pw.ref_pauli(REF_N, 'Z', n.logical_z)
    o3 = ((REF_P, 'X'), (REF_N, 'X')) + tuple((q, 'X') for q, _ in p.logical_x) + tuple((q, 'X') for q, _ in n.logical_x)
    o4 = ((REF_P, 'Z'), (REF_N, 'Z'))
    return [('O1_ZRP_ZP', o1), ('O2_ZRN_ZN', o2), ('O3_XRP_XRN_XP_XN', o3), ('O4_ZRP_ZRN', o4)]


def interface_program(p: ci.Code, n: ci.Code, m: ci.Code, strip: Sequence[tuple], *, time_map: TimeMap | None = None,
                      pre_block: Sequence[dict[str, Any]] = (), block_layers: Sequence[int] | None = None,
                      merge_rounds: int = D_MERGE, r_end: int = R_END, gap_basis: str = 'X', variant: str | None = None,
                      p_prep: ci.Code | None = None, model: str = 'D-glob') -> dict[str, Any]:
    """C_full-style program in the production event order (``_surface_finish_timeline``): N_T Choi at t=0,
    its completed memory rounds before B_prep (TimeMap), block Choi at B_prep, the block stages and the N_T
    rounds ordered by their completion layer (the pending N_T round completes where production completes
    it; no N_T round is attached to a block round), then IF-3.  ``model`` selects the diagnostic slice
    scope (D-glob / D-code); noiseless certificates (instrument, m relation) do not depend on it.
    p_prep: the block input code prepared at B_prep (defaults to p)."""
    from cultiv._construction import _surface_finish_timeline as sft
    tm = time_map or TimeMap(0, 0)
    p_in = p_prep if p_prep is not None else p
    pre_block = list(pre_block)
    if pre_block and block_layers is None:
        raise ci.ToolError('block stage layer counts are required (production timeline)')
    spec = sft.c_full_program(p, n, m, strip, p_prep=p_in, block_stages=pre_block, block_layers=list(block_layers or []),
                              phase=tm.phase, n_wait=tm.completed_rounds, model=model, merge_rounds=merge_rounds,
                              r_end=r_end, variant=variant, gap_basis=gap_basis)
    spec['time_map'] = tm.json()
    return spec


def build_interface_window(spec: dict[str, Any], **kw) -> dict[str, Any]:
    return pw.build_window(spec['program'], final_codes=spec['final_codes'], terminal=spec['terminal'],
                           probes=spec['probes'], **kw)


# ── instrument certification ──────────────────────────────────────────────

def ref_entropy(st: cert.CssState) -> int:
    """Entropy (bits) of the reduced state on the reference qubits: #refs - rank of the subgroup of the
    tracked group supported only on the references (restricted rank per CSS sector)."""
    n_ref = bin(st.protected).count('1')
    rank = 0
    for b in 'XZ':
        masks = [row[0] for row in st.gens[b].values()]
        r, _ = cert._restricted_rank(masks, st.protected)
        rank += r
    return n_ref - rank


def instrument_certificate(built: dict[str, Any], p: ci.Code, n: ci.Code, strip: Sequence[tuple]) -> dict[str, Any]:
    """Tracked group at tau_B restricted to references + logicals vs the declared ZZ instrument."""
    st: cert.CssState = built['state_tau']
    rel = lambda pauli: pw.relation(built, pauli)
    zp, zn = p.logical_z, n.logical_z
    xp, xn = p.logical_x, n.logical_x
    want = {
        'Z_RP_ZP': rel(pw.ref_pauli(REF_P, 'Z', zp)),
        'Z_RN_ZN': rel(pw.ref_pauli(REF_N, 'Z', zn)),
        'X_RP_X_RN_XP_XN': rel(((REF_P, 'X'), (REF_N, 'X')) + tuple((q, 'X') for q, _ in xp) + tuple((q, 'X') for q, _ in xn)),
        'Z_RP_Z_RN': rel(((REF_P, 'Z'), (REF_N, 'Z'))),
    }
    forbid = {
        'X_RP_XP': rel(pw.ref_pauli(REF_P, 'X', xp)),
        'X_RN_XN': rel(pw.ref_pauli(REF_N, 'X', xn)),
        'Z_RP': rel(((REF_P, 'Z'),)),
        'Z_RN': rel(((REF_N, 'Z'),)),
        'X_RP_X_RN': rel(((REF_P, 'X'), (REF_N, 'X'))),
    }
    ent = ref_entropy(st)
    strip_set = set(strip)
    strip_records = {r['record'] for r in built['recmeta'] if r['phase'] == 'body' and len(r['pauli']) == 1
                     and r['pauli'][0][0] in strip_set}
    m_rel = built['probes'].get('m_relation', {})
    # post-split frame correction (D2): the ZZ merge leaves X_P X_N attached to the strip -- the X logical of
    # the merged code is X_P X_strip-column X_N -- so the strip MX records enter the relation of
    # O3 = X_RP X_RN X_P X_N.  Z_RP Z_P (O1) commutes with every strip operation and carries none of them.
    o3_recs = set(want['X_RP_X_RN_XP_XN'].get('records', []))
    split_corr = sorted(o3_recs & strip_records)
    o1_strip = sorted(set(want['Z_RP_ZP'].get('records', [])) & strip_records)
    o4 = next((t for t in built['terminal'] if t['label'].startswith('O4')), None)
    ok = (all(v['in_group'] for v in want.values()) and not any(v['in_group'] for v in forbid.values()) and ent == 1
          and m_rel.get('in_group', False) and o4 is not None and o4.get('kind') == 'deterministic'
          and set(o4.get('records', [])) - {o4['record']} == set(want['Z_RP_Z_RN'].get('records', [])))
    return {'memberships': {k: v['in_group'] for k, v in want.items()}, 'forbidden': {k: v['in_group'] for k, v in forbid.items()},
            'reference_pair_entropy_bits': ent, 'm_records': m_rel.get('records'), 'm_in_group_at_first_merge_round': m_rel.get('in_group'),
            'O4_records': o4.get('records') if o4 else None, 'split_correction_records_from_strip_MX': split_corr,
            'split_correction_observable': 'O3_XRP_XRN_XP_XN', 'O1_strip_records': o1_strip,
            'split_correction_strip_sites': sorted({built['recmeta'][r]['pauli'][0][0] for r in split_corr}),
            'declared_instrument': '<Z_RP Z_P, Z_RN Z_N, X_RP X_RN X_P X_N, (-1)^m Z_RP Z_RN>, S(R_P R_N) = 1 bit',
            'ok': bool(ok)}


def split_correction_gf2(p: ci.Code, n: ci.Code, m: ci.Code, strip: Sequence[tuple],
                         sites: Iterable[tuple] | None = None) -> dict[str, Any]:
    """Independent GF(2) derivation of the post-split X frame correction.

    S (strip sites) is a valid correction iff there is a product T of X tiles of P and N (their stabilizers,
    re-measured after the split) such that L = X_P X_N T X_S commutes with every Z tile of the merged code M.
    L is then an X logical of M that survives the merge rounds; at the split X_P X_N = L * T * X_S, so the frame
    correction is the parity of the strip MX outcomes on S (T's value comes from the post-split tile records).
    Linear algebra over the Z tiles of M: H_Z(lx + S) must lie in span{H_Z t : t an X tile of P or N}.  Reports
    whether such an S exists, whether the empty set already works (no correction needed) and -- for ``sites``
    (the strip sites of the tracker's O3 relation) -- whether that set is a valid correction."""
    strip = sorted(strip)
    strip_set = set(strip)
    zt = [set(t.support) for t in m.tiles if t.basis == 'Z']
    lx = {q for q, _ in p.logical_x} ^ {q for q, _ in n.logical_x}

    def syndrome(xs: set) -> int:
        v = 0
        for i, sup in enumerate(zt):
            if len(sup & xs) % 2:
                v |= 1 << i
        return v
    span = ci.GF2Basis()
    for code in (p, n):
        for t in code.tiles:
            if t.basis == 'X':
                span.add(syndrome(set(t.support)), 0)

    def valid(sel: set) -> bool:
        return span.reduce(syndrome(lx ^ set(sel)))[0] == 0
    # existence: the strip sites extend the span; reduce H_Z lx against span + strip columns
    ext = ci.GF2Basis()
    for code in (p, n):
        for t in code.tiles:
            if t.basis == 'X':
                ext.add(syndrome(set(t.support)), 0)
    for s in strip:
        ext.add(syndrome({s}), 0)
    out: dict[str, Any] = {'n_strip': len(strip), 'n_equations': len(zt), 'consistent': ext.reduce(syndrome(lx))[0] == 0,
                           'empty_set_solves': valid(set()),
                           'rule': 'H_Z(lx + S) in span{H_Z t: t X tile of P or N}'}
    if sites is not None:
        sel = set(sites)
        out['given_sites'] = sorted(sel)
        out['given_sites_in_strip'] = sel <= strip_set
        out['given_sites_solve'] = bool(sel <= strip_set and valid(sel))
    return out


def exact_observables(built: dict[str, Any]) -> dict[str, Any]:
    """O1-O4 (every declared window observable) decided exactly: the record relation of the observable is a
    deterministic parity-0 flow ``1 -> 1 xor rec[R]`` of the noiseless window circuit (``_exact_flow``); the
    opposite sign is then exactly rejected; stim's probabilistic ``has_flow`` is a cross-check."""
    import stim
    from cultiv._construction import _exact_flow as ef
    circ = built['circuit']
    one = stim.PauliString(circ.num_qubits)
    rows = {}
    labels = {k: row['label'] for k, row in enumerate(built['terminal'])}
    for k, v in sorted(built['observables'].items()):
        cc = ef.cross_check(circ, one, one, cert._bits(v))
        rows[labels.get(k, str(k))] = {'exact': cc['exact']['status'], 'cross_check_agrees': cc['agree']}
    return {'rows': rows, 'ok': bool(rows) and all(r['exact'] == 'holds' and r['cross_check_agrees'] for r in rows.values())}


def m_formula_check(built: dict[str, Any], p: ci.Code, n: ci.Code, m: ci.Code) -> dict[str, Any]:
    """Independent derivation of m: the first-round records of the band Z tiles whose product with input
    Z stabilizers (valued by their preparation records) equals Z_P Z_N; the tracker's m relation must
    equal this set modulo the detector span (deterministic parity 0)."""
    sp = ci.Space(m.data)
    zz = sp.vec(ci.pauli(list(p.logical_z) + list(n.logical_z)))
    first = {}
    for r in built['recmeta']:
        if r['phase'] == 'body' and ci.p_basis(r['pauli']) == 'Z' and r['pauli'] not in first:
            first[r['pauli']] = r['record']
    prep_rec = {}
    for r in built['recmeta']:
        if r['phase'] == 'prep' and ci.p_basis(r['pauli']) == 'Z' and all(q in sp.idx for q, _ in r['pauli']):
            prep_rec.setdefault(r['pauli'], r['record'])
    basis = ci.GF2Basis()
    keys = []
    for t in m.tiles:
        if t.basis != 'Z':
            continue
        rec = first.get(t.pauli)
        if rec is None:
            rec = prep_rec.get(t.pauli)
        if rec is None:
            continue
        keys.append(rec)
        basis.add(sp.vec(t.pauli), 1 << (len(keys) - 1))
    r, combo = basis.reduce(zz)
    if r:
        return {'ok': False, 'reason': 'Z_P Z_N not in the span of valued Z tiles'}
    recs = {keys[i] for i in cert._bits(combo)}
    tracker = set(built['probes'].get('m_relation', {}).get('records', []))
    span = ci.GF2Basis()
    for d in built['detectors']:
        span.add(d['records'], 0)
    diff = 0
    for x in recs ^ tracker:
        diff ^= 1 << x
    in_span = span.reduce(diff)[0] == 0
    return {'ok': in_span, 'independent_records': sorted(recs), 'tracker_records': sorted(tracker),
            'difference_in_detector_span': in_span}


# ── negatives / toys ──────────────────────────────────────────────────────

def toy_patches(size: int = 3, gap: int = 1, *, p_col: str = 'A', p_sides: str = 'standard') -> tuple[ci.Code, ci.Code]:
    p = ci.rect_code(0, size - 1, 0, size - 1, p_col, p_sides, name='P')
    n = ci.rect_code(0, size - 1, size + gap, 2 * size + gap - 1, 'A', 'standard', name='N')
    return p, n


def toy_instrument(size: int = 3, gap: int = 1, *, merge_rounds: int = 2, variant: str | None = None,
                   gap_basis: str = 'X', band: Sequence[str] | None = None, time_map: TimeMap | None = None,
                   noise: float | None = None) -> dict[str, Any]:
    p, n = toy_patches(size, gap)
    reg = seam_region(p, n)
    fam = typed_seam_family(p, n, required=size)
    band = list(band) if band is not None else fam['selected_band']
    if band is None:
        return {'status': 'no_seam', 'family': fam}
    m = merged_code(p, n, band)
    spec = interface_program(p, n, m, reg['sites'], merge_rounds=merge_rounds, r_end=1, gap_basis=gap_basis,
                             variant=variant, time_map=time_map)
    built = build_interface_window(spec, noise=noise)
    cert_i = instrument_certificate(built, p, n, reg['sites'])
    out = {'status': 'ok', 'family': {k: v for k, v in fam.items() if k != 'rows'}, 'band': band, 'certificate': cert_i,
           'm_formula': m_formula_check(built, p, n, m), 'built': built, 'p': p, 'n': n, 'm': m, 'strip': reg['sites'],
           'spec': spec, 'exact_observables': exact_observables(built),
           'split_gf2': split_correction_gf2(p, n, m, reg['sites'], sites=cert_i['split_correction_strip_sites'])}
    return out


def toy_timemap_consistency() -> dict[str, Any]:
    """TimeMap from the production layer count equals the N_T rounds/phase used by the window."""
    from cultiv._construction import _surface_finish_circuit as sfc
    prod = sfc.toy_production_stream(prefix_layers=14)
    tm = prod['time_map_b_prep']
    expect = time_map_from_layers(14)
    win = toy_instrument(time_map=expect, merge_rounds=1)
    n_wait = sum(1 for s in win['spec']['program'] if s['kind'] == 'body' and s['label'] == 'N_wait')
    rounds_in_window = sum(1 for it in win['spec']['program'] if it['kind'] == 'body' and it['label'] == 'N_wait'
                           for st in it['stages'])
    # the pending N_T round (phase 2 at B_prep) completes 4 layers after B_prep -- before the merge -- as one
    # N_T event of the production timeline (no block stages in this toy)
    pending = sum(1 for st in win['spec']['stages'] if st.get('tag') == 'event' or st.get('tag') == 'N_T')
    tl = win['spec']['timeline']
    ok = (tm['completed_rounds'] == expect.completed_rounds == 2 and tm['phase'] == expect.phase == 2
          and rounds_in_window == 2 and pending == 1 and tl['merge_wait'] == 4 and tl['n_t_rounds'] == 1
          and prod['nt_measurement_layers_before_b_prep'] == 2 and prod['nt_layers_before_b_prep'] == 14)
    return {'ok': ok, 'production': {k: prod[k] for k in ('nt_layers_before_b_prep', 'nt_measurement_layers_before_b_prep')},
            'time_map': tm, 'window_wait_rounds': rounds_in_window, 'window_pending_round': pending, 'n_wait_bodies': n_wait,
            'timeline': tl}


def toy_crossing_errors() -> dict[str, Any]:
    """Errors crossing B_conv (last block slice before the join + first join slice) and early N_T memory
    errors (before B_prep) are detected (never a silent logical flip)."""
    tm = time_map_from_layers(13)
    win = toy_instrument(time_map=tm, merge_rounds=2, noise=None)
    built = win['built']
    p, n = win['p'], win['n']
    slices = built['slices']
    early = next(s['index'] for s in slices if s['why'].startswith('after round N_wait'))
    qn = sorted(n.data)[4]
    r_early = pw.injection_response(built, {early: [(qn, 'X')]})
    # crossing: block data error in the slice right before the strip reset and a strip-adjacent error after it
    reset_slice = next(s['index'] for s in slices if s['why'].startswith('after reset stage body'))
    qp = (1, p.rect[3])
    qs = win['strip'][0]
    r_cross = pw.injection_response(built, {reset_slice - 1: [(qp, 'Z')], reset_slice: [(qs, 'Z')]})
    ok = bool(r_early['detectors_fired']) and bool(r_cross['detectors_fired'])
    return {'ok': ok, 'early_neighbour_error': r_early, 'crossing_error': r_cross}


def postselection_request(observable_label: str) -> None:
    """Interface observables never define a discard mask (user answer 10)."""
    if not INTERFACE_POSTSELECTION_ALLOWED:
        raise InterfacePostselectionRejected(f'postselection on {observable_label} is not allowed')


def toy_negatives() -> dict[str, Any]:
    """The eight negative controls of plan-26 section 8 on the 3x3 gap-1 toy."""
    out: dict[str, Any] = {}
    pos = toy_instrument(3, 1, merge_rounds=1)          # one merge round keeps the branch enumeration small
    out['positive'] = {'certificate_ok': pos['certificate']['ok'], 'm_formula_ok': pos['m_formula']['ok']}
    p, n, m = pos['p'], pos['n'], pos['m']
    # 1. seam product != ZZ: drop one band Z tile
    reg = seam_region(p, n)
    band_z = [t for t in m.tiles if t.basis == 'Z' and any(q in set(reg['sites']) for q in t.support)]
    m_bad = ci.Code('M-missing-band-Z', m.data, tuple(t for t in m.tiles if t is not band_z[0]), m.logical_x, m.logical_z, m.rect)
    out['seam_product_not_zz'] = {'rejected': not seam_d1(m_bad, p, n, required=3)['d1']}
    # 2. XX merge (gap prepared in Z): instrument group must not contain Z_RP Z_RN
    xx = toy_instrument(3, 1, merge_rounds=1, gap_basis='Z')
    out['xx_merge'] = {'rejected': not xx['certificate']['ok'], 'Z_RP_Z_RN': xx['certificate']['memberships']['Z_RP_Z_RN']}
    # 3. extra Z_P measurement: entropy 0 / Z_RP alone in the group
    ez = toy_instrument(3, 1, merge_rounds=1, variant='extra_zp')
    out['extra_zp'] = {'rejected': not ez['certificate']['ok'], 'entropy': ez['certificate']['reference_pair_entropy_bits']}
    # 4. split correction omitted: O3 (X_RP X_RN X_P X_N) without its strip MX records is not deterministic --
    #    the same parity predicate as the genuine relation is evaluated on every branch (exhaustive branch
    #    enumeration on the 2x2 gap-1 toy); the genuine relation has parity 0 on every branch, the tampered
    #    one has parity 1 on at least one branch, and the correction set itself must be non-empty
    small = toy_instrument(2, 1, merge_rounds=1)
    built = small['built']
    o3 = next(t for t in built['terminal'] if t['label'].startswith('O3'))
    strip_recs = set(small['certificate']['split_correction_records_from_strip_MX'])
    cert_branches = pw.enumerate_branches(built['circuit'])
    parity = lambda rec, recs: sum(rec[r] for r in recs) % 2
    genuine_bad = sum(1 for rec in cert_branches if parity(rec, o3['records']))
    tampered = [r for r in o3['records'] if r not in strip_recs]
    bad = sum(1 for rec in cert_branches if parity(rec, tampered))
    gf2 = split_correction_gf2(small['p'], small['n'], small['m'], small['strip'],
                               sites=small['certificate']['split_correction_strip_sites'])
    out['split_correction_omitted'] = {'rejected': genuine_bad == 0 and bad > 0 and len(strip_recs) > 0,
                                       'branches': len(cert_branches), 'genuine_nonzero_parities': genuine_bad,
                                       'tampered_nonzero_parities': bad, 'strip_records': sorted(strip_recs),
                                       'gf2_independent': gf2}
    # 5. m sign wrong: the genuine O4 relation has parity 0 on every branch; the relation with its constant
    #    flipped has parity 1 on every branch (rejected on all of them)
    o4 = next(t for t in built['terminal'] if t['label'].startswith('O4'))
    genuine4 = sum(1 for rec in cert_branches if parity(rec, o4['records']))
    bad4 = sum(1 for rec in cert_branches if (1 + parity(rec, o4['records'])) % 2 == 1)
    out['m_sign_wrong'] = {'rejected': genuine4 == 0 and bad4 == len(cert_branches) and len(cert_branches) > 0,
                           'branches': len(cert_branches), 'flipped_parity_one_on': bad4}
    # 6. colouring mismatch: band colouring B against A patches -> k != 1 or non-commuting
    mb = merged_code(p, n, ['B'] * len(reg['band_cell_rows']))
    d1b = seam_d1(mb, p, n, required=3)
    out['colouring_mismatch'] = {'rejected': not d1b['d1'], 'k': d1b['check']['k'], 'noncommuting': d1b['check']['noncommuting_pairs']}
    # 7. N_T moved after the winner
    n_moved = ci.rect_code(0, 2, 5, 7, 'A', 'standard', name='N-moved')
    out['neighbour_moved'] = {'rejected': fixed_neighbour_check(n, n_moved)['status'] == 'fixed_neighbour_violation',
                              'same_allowed': fixed_neighbour_check(n, n)['ok']}
    # 8. postselection insertion
    try:
        postselection_request('O4_ZRP_ZRN')
        out['postselection'] = {'rejected': False}
    except InterfacePostselectionRejected:
        out['postselection'] = {'rejected': True}
    out['all_rejected'] = all(v.get('rejected') for k, v in out.items() if k != 'positive')
    out['positive_ok'] = out['positive']['certificate_ok'] and out['positive']['m_formula_ok']
    return out


def toy_branches(size: int = 2, gap: int = 1) -> dict[str, Any]:
    """Branch certificate of the toy instrument (2x2 patches: <= 12 independent outcomes, exhaustive): every
    detector / observable parity 0 on all branches."""
    t = toy_instrument(size, gap, merge_rounds=1)
    return pw.branch_certificate(t['built'])


def coverage_row(d: int, c: int, status: dict[str, Any]) -> dict[str, Any]:
    keys = ('geometry', 'D1', 'P1_M', 'instrument', 'P2_C_full', 'decoder')
    return {'cell': f'd{d}/c{c}', **{k: status.get(k, 'not_reached') for k in keys}}
