"""Surface finish of the winner-specific grafted output (plan-26 R1, R2, R3; sections 1, 2, 4).

Input contract (R1)
-------------------
``W_c = _packed_contract.winner_code(d, c)`` (post-Escape matchable code at corner c, (u, v) keys) with
its data D_G, tiles T_G, actual ancillas A_G, bounding box and ``corner_type(c)``.  The actual Escape
output group is ``S_act = <S_tile, g_c>``: ``escape_output_record`` (H_esc: code1a tiles + reference pair
prepared noiselessly, the unmodified Y-production Escape body, output extraction on data(W_c)) is reused
only as the *support / record-candidate* extractor; it tracks no phase.  The signed adapter below
completes every extra generator relation as ``g = (-1)^(b xor a.r)`` (r = the input-tile records of the
harness-free code1 prefix plus the body records; a = all-ones on the listed records): b is decided by the
signed ``has_flow(1 -> (-1)^b g, measurements = r)`` on that circuit, the opposite sign must fail, and two
TableauSimulator seeds cross-check the parity.  The production mapping (Pi_c) re-derives the same
relation on the connected IC->Escape circuit: the input-tile records are replaced by the compiler's actual
latest IC records of those code1a tiles (``open_flows`` at the Escape start) and the body records are
offset; the signed flow must hold there too.  H_conv (conversion-only Choi harness) prepares S_act with
the reference pair; it is recorded separately from H_esc.  The production body is a Y-production proxy:
the preservation certificate is a conditional identity for arbitrary logical input and certifies nothing
about the upstream T preparation fidelity.

Conversion family (R2)
----------------------
Target rectangles ``T_c(e, o) = [o_u, o_u + 14 + e_u] x [o_v, o_v + 14 + e_v]`` of the winner type with
``e in {0,1,2}^2`` and ``o_u in {-e_u..0}``, ``o_v in {-e_v..0}`` (36), conversion
``CONV(e, o, nu, r_conv) = reg(S_act, A_G, T_c, c, nu)`` (unmodified ``_packed_normalisation.reg``, 20
variants) followed by ``r_conv in {2, 15}`` tile rounds per step: 1440 candidates per winner (D0 formula,
D1 after validity, D2 after stage-list deduplication).  Common finished dimensions ``(15 + e_u, 15 + e_v)``
in the objective order ``(W*H + (W+1)(H+1), W + H, W)``.  A bundle ``B(d, (W, H))`` maps every winner to a
chain (conversion, normalisation, seam); it is adopted only when all four chains are certified.

Witness transfer (F3)
---------------------
A verified < 15 witness of a segment window eliminates a chain only after re-injection into that chain's
actual connected body (``transfer_verified``: every detector silent, the target observable flipped).
Otherwise it is screening information and the chain stays unresolved.  Dimension status: ``adopted``,
``failed`` (every chain verified failed) or ``unresolved``; minimality holds only when every smaller
dimension is ``failed``, otherwise ``minimality_undetermined``.
"""

from __future__ import annotations

import functools
import itertools
from typing import Any, Iterable, Sequence

import stim

from cultiv import _ic_packing as geo
from cultiv import _packed_contract as pc
from cultiv._construction import _common_interface as ci
from cultiv._construction import _packed_certification as cert
from cultiv._construction import _packed_normalisation as pn
from cultiv._construction import _packed_realisation as pr
from cultiv._construction import _pheno_window as pw

DCOLORS = (3, 5)
CORNERS = (0, 1, 2, 3)
DSURFACE = 15
E_RANGE = (0, 1, 2)
R_CONV = (2, 15)
REQUIRED = 15
REG_VARIANTS = pn.REG_VARIANTS
Y_PROXY_LABEL = ('production Escape body = Y-production proxy; preservation = conditional identity for arbitrary '
                 'logical input (Choi); upstream T preparation fidelity is not certified')


# ── dimensions ────────────────────────────────────────────────────────────

def dimension_objective(wh: tuple[int, int]) -> tuple[int, int, int]:
    w, h = wh
    return (w * h + (w + 1) * (h + 1), w + h, w)


DIMENSIONS = tuple(sorted(((15 + eu, 15 + ev) for eu in E_RANGE for ev in E_RANGE), key=dimension_objective))


def origins(e: tuple[int, int]) -> list[tuple[int, int]]:
    eu, ev = e
    return [(ou, ov) for ou in range(-eu, 1) for ov in range(-ev, 1)]


# ── input contract (R1) ───────────────────────────────────────────────────

@functools.lru_cache(maxsize=None)
def winner_input(d: int, c: int) -> dict[str, Any]:
    w = pc.winner_code(d, c)
    anc = pc.winner_ancillas(d, c)
    us = [q[0] for q in w.data]
    vs = [q[1] for q in w.data]
    chk = ci.code_check(w)
    return {'dcolor': d, 'corner': c, 'n_data': len(w.data), 'n_tiles': len(w.tiles), 'n_ancillas': len(anc),
            'bbox': [min(us), max(us), min(vs), max(vs)], 'corner_type': list(pc.corner_type(c)),
            'k_tile': chk['k'], 'rank_tile': chk['rank'], 'y_proxy': Y_PROXY_LABEL}


def _pk(items: Sequence) -> tuple:
    """JSON Pauli entries ``[[u, v], b]`` (extractor form) or ``[u, v, b]`` (``ci.pj`` form) -> Pauli tuple."""
    out = []
    for e in items:
        if len(e) == 2 and isinstance(e[0], (list, tuple)):
            out.append((ci.qk(list(e[0])), e[1]))
        else:
            out.append((ci.qk(list(e[:-1])), e[-1]))
    return ci.pauli(out)


@functools.lru_cache(maxsize=None)
def _harness_free_prefix_body(d: int, c: int) -> dict[str, Any]:
    """code1a tile MPPs (records 0..m1-1) then the Escape body (annotations stripped), one measurement per
    instruction; the same circuit ``escape_output_record`` solves its record candidates on."""
    from cultiv._construction._color_code import make_color_code
    body = pr.escape_body(d, c)
    comp = body['compiler']
    q2i = dict(comp.q2i)
    n = len(q2i) + 1
    qt = lambda q: geo.corner_linear(c, q)
    code1 = make_color_code(d, obs_location='all').with_transformed_coords(qt)
    tiles = [t.to_data_pauli_string() for t in code1.tiles if t.to_data_pauli_string().qubits]
    prefix = stim.Circuit()
    for pm in tiles:
        tg = []
        for k, (q, b) in enumerate(sorted(pm.qubits.items(), key=lambda x: (x[0].real, x[0].imag))):
            if k:
                tg.append(stim.target_combiner())
            tg.append({'X': stim.target_x, 'Y': stim.target_y, 'Z': stim.target_z}[b](q2i[q]))
        prefix.append('MPP', tg)
        prefix.append('TICK')
    body_c = stim.Circuit()
    for inst in list(comp.circuit)[body['harness']['instructions']:]:
        if not isinstance(inst, stim.CircuitRepeatBlock) and inst.name in ('DETECTOR', 'OBSERVABLE_INCLUDE', 'QUBIT_COORDS', 'SHIFT_COORDS'):
            continue
        body_c.append(inst)
    bn = pr.split_measurements(prefix + body_c)
    names: list[Any] = [None] * n
    for z, i in q2i.items():
        names[i] = pr._to_key(c, z)
    names[n - 1] = cert.REF
    return {'circuit': bn, 'm1': len(tiles), 'n': n, 'names': names, 'q2i': q2i, 'code1_tiles': tiles}


def signed_relation(circ: stim.Circuit, n: int, g: stim.PauliString, records: Sequence[int], *, seeds=(0, 1)) -> dict[str, Any]:
    """b of ``g = (-1)^(b xor sum(records))``.  Certificate: the exact backward propagation
    (``_exact_flow``; the opposite sign is then exactly rejected).  Cross-checks only: stim's probabilistic
    signed ``has_flow`` of both signs and TableauSimulator seeds."""
    from cultiv._construction import _exact_flow as ef
    one = stim.PauliString(n)
    recs = sorted(records)
    ex = ef.exact_flow(circ, one, g, recs)
    f0 = bool(circ.has_flow(stim.Flow(input=one, output=g, measurements=recs), unsigned=False))
    f1 = bool(circ.has_flow(stim.Flow(input=one, output=-g, measurements=recs), unsigned=False))
    cross_flow = (f0 == ex['holds']) and (f1 == ex['opposite_holds'])
    if ex['status'] == 'no_flow':
        return {'b': None, 'exact': ex['status'], 'has_flow_b': False, 'opposite_sign_rejected': False, 'tableau_cross': False,
                'has_flow_cross_check_agrees': cross_flow, 'reason': ex['reason'] or 'no flow'}
    b = 0 if ex['holds'] else 1
    cross = True
    exps = []
    for s in seeds:
        sim = stim.TableauSimulator(seed=s)
        sim.do_circuit(circ.without_noise())
        rec = sim.current_measurement_record()
        par = sum(rec[r] for r in recs) % 2
        e = sim.peek_observable_expectation(g)
        exps.append(int(e))
        if e != (-1) ** (b ^ par):
            cross = False
    # 'has_flow_b' / 'opposite_sign_rejected' are the EXACT results (the opposite sign of an exact flow is
    # never a flow); the probabilistic stim result and the seeds are labelled cross-checks
    return {'b': b, 'exact': ex['status'], 'method': 'exact_backward_propagation', 'has_flow_b': True,
            'opposite_sign_rejected': True, 'has_flow_cross_check_agrees': cross_flow, 'tableau_cross': cross,
            'tableau_expectations': exps, 'cross_check_label': 'stim has_flow (256 randomized trials) and tableau seeds: cross-checks only'}


@functools.lru_cache(maxsize=None)
def signed_extra_generators(d: int, c: int) -> dict[str, Any]:
    """H_esc support/record candidates (existing extractor) completed with the signed constant b."""
    rec = pr.escape_output_record(d, c)
    hf = _harness_free_prefix_body(d, c)
    bn, n, m1, names = hf['circuit'], hf['n'], hf['m1'], hf['names']
    idx = {k: i for i, k in enumerate(names) if k is not None}
    rows = []
    for g in rec['c']['extra_generator_records']:
        p = _pk(g['pauli'])
        ps = stim.PauliString(n)
        for q, b in p:
            ps[idx[q]] = b
        if g['body_records'] is None:
            rows.append({'pauli': ci.pj(p), 'status': 'no_record_candidate'})
            continue
        r_in = list(g['input_tile_records'] or [])
        r_body = [m + m1 for m in g['body_records']]
        rel = signed_relation(bn, n, ps, r_in + r_body)
        rows.append({'pauli': ci.pj(p), 'weight': len(p), 'basis': ci.p_basis(p), 'input_tile_records': r_in,
                     'body_records': list(g['body_records']), 'records_prefix_numbering': sorted(r_in + r_body),
                     'a': 'all-ones on the listed records', **rel,
                     'status': 'signed' if (rel['b'] is not None and rel['tableau_cross']
                                            and rel.get('has_flow_cross_check_agrees')) else 'unsigned'})
    return {'dcolor': d, 'corner': c, 'k_tile': rec['c']['k_tile'], 'k_act': rec['a']['k_act'],
            'S_act_equals_S_tile': rec['S_act_equals_S_tile'], 'n_extra': len(rows), 'generators': rows,
            'm1_input_tiles': m1, 'harness': 'H_esc (code1a tiles + reference pair, Escape body; support/record extractor)',
            'all_signed': all(r.get('status') == 'signed' for r in rows)}


@functools.lru_cache(maxsize=None)
def actual_input_code(d: int, c: int) -> ci.Code:
    """S_act as a code: W_c tiles plus every signed extra generator as a (centre-less) tile."""
    w = pc.winner_code(d, c)
    sg = signed_extra_generators(d, c)
    extra = tuple(ci.Tile(_pk(g['pauli'])) for g in sg['generators'] if g.get('status') == 'signed')
    if len(extra) != sg['n_extra']:
        raise ci.ToolError('an extra generator could not be signed')
    return ci.Code(f'S_act[d{d},c{c}]', w.data, w.tiles + extra, w.logical_x, w.logical_z, w.rect)


def harness_consistency(prep_tiles: Sequence[tuple], required_start: Sequence[tuple], qubits: Iterable[Any]) -> dict[str, Any]:
    """Every operator the body expects at its start must lie in the span of the prepared tiles."""
    sp = ci.Space(set(qubits) | {q for p in list(prep_tiles) + list(required_start) for q, _ in p})
    basis = ci.GF2Basis()
    for p in prep_tiles:
        basis.add(sp.vec(p), 0)
    missing = sum(1 for p in required_start if basis.reduce(sp.vec(p))[0])
    return {'required': len(required_start), 'missing': missing, 'consistent': missing == 0}


def harness_swap_check(d: int, c: int) -> dict[str, Any]:
    """Preparing the Escape input with the OUTPUT code W_c (swapped harness) is rejected; code1a passes."""
    hf = _harness_free_prefix_body(d, c)
    w = pc.winner_code(d, c)
    code1 = [ci.pauli((pr._to_key(c, q), b) for q, b in pm.qubits.items()) for pm in hf['code1_tiles']]
    good = harness_consistency(code1, code1, [q for p in code1 for q, _ in p])
    bad = harness_consistency([t.pauli for t in w.tiles], code1, set(w.data) | {q for p in code1 for q, _ in p})
    return {'code1a_harness_consistent': good['consistent'], 'swapped_harness_rejected': not bad['consistent'],
            'missing_when_swapped': bad['missing'], 'ok': good['consistent'] and not bad['consistent']}


# ── production (connected IC -> Escape) mapping ────────────────────────────

@functools.lru_cache(maxsize=None)
def connected_body(d: int, c: int) -> dict[str, Any]:
    """IC chunks (corner frame) + Escape chunks compiled as one chunk flow (no terminal harness)."""
    import gen
    import cultiv
    from cultiv._construction._escape_stage import make_color_code_to_big_matchable_code_escape_chunks
    from cultiv._construction._integration import flow_to_extra_coords
    qt = lambda q: geo.corner_linear(c, q)
    make = cultiv.make_inject_and_cultivate_chunks_d3 if d == 3 else cultiv.make_inject_and_cultivate_chunks_d5
    ic = [ch.with_transformed_coords(qt) for ch in make(style='unitary')]
    esc = make_color_code_to_big_matchable_code_escape_chunks(dcolor=d, dsurface=DSURFACE, basis='Y', r_growing=d,
                                                               r_end=5, qubit_transform=qt)
    comp = gen.ChunkCompiler(flow_to_extra_coords_func=flow_to_extra_coords)
    comp.append(ic[0].mpp_init_chunk())
    n_init = comp.num_measurements
    for ch in ic:
        comp.append(ch)
    n_ic = comp.num_measurements
    ic_flows = {k: v for k, v in comp.open_flows.items() if v != 'discard' and v.obs_key is None}
    for ch in esc:
        comp.append(ch)
    ctrl = comp.copy()
    ctrl.append(esc[-1].mpp_end_chunk())
    ref = cultiv.make_end2end_cultivation_circuit(dcolor=d, dsurface=DSURFACE, basis='Y', r_growing=d, r_end=5,
                                                  inject_style='unitary', qubit_transform=qt, _skip_layer_optimization=True)
    positive = str(ctrl.finish_circuit()) == str(ref)
    body = stim.Circuit()
    for inst in comp.circuit.flattened():
        if inst.name in ('DETECTOR', 'OBSERVABLE_INCLUDE', 'QUBIT_COORDS', 'SHIFT_COORDS'):
            continue
        body.append(inst)
    return {'compiler': comp, 'n_init': n_init, 'n_ic': n_ic, 'ic_open_flows': ic_flows, 'q2i': dict(comp.q2i),
            'circuit': pr.split_measurements(body), 'positive_control_identical': positive,
            'n_body_records': comp.num_measurements}


@functools.lru_cache(maxsize=None)
def production_generator_map(d: int, c: int) -> dict[str, Any]:
    """Every signed extra generator re-derived on the connected production circuit: (i) the H_esc relation
    with its input-tile records mapped to the compiler's actual IC records and the body records offset
    (``has_flow`` must hold with the same b); (ii) an independent solve on the production circuit."""
    cb = connected_body(d, c)
    sg = signed_extra_generators(d, c)
    hf = _harness_free_prefix_body(d, c)
    circ = cb['circuit']
    q2i = cb['q2i']
    n = circ.num_qubits
    i2k = {i: pr._to_key(c, z) for z, i in q2i.items()}
    k2i = {k: i for i, k in i2k.items()}
    # code1a tile -> actual IC records (compiler open flows at the Escape start)
    tile_recs = []
    for pm in hf['code1_tiles']:
        flow = cb['ic_open_flows'].get(pm)
        if flow is None:
            tile_recs.append(None)
        else:
            tile_recs.append(list(flow.measurement_indices))
    rows = []
    for g in sg['generators']:
        p = _pk(g['pauli'])
        ps = stim.PauliString(n)
        for q, b in p:
            ps[k2i[q]] = b
        mapped: set[int] = set()
        ok_map = True
        for r in g.get('input_tile_records', []):
            if tile_recs[r] is None:
                ok_map = False
                break
            mapped ^= set(tile_recs[r])
        for r in g.get('body_records', []):
            mapped ^= {r + cb['n_ic']}
        row: dict[str, Any] = {'pauli': g['pauli'], 'b_h_esc': g.get('b')}
        if ok_map and g.get('b') is not None:
            from cultiv._construction import _exact_flow as ef
            one = stim.PauliString(n)
            target = ps if g['b'] == 0 else -ps
            row['mapped_records'] = sorted(mapped)
            cc = ef.cross_check(circ, one, target, sorted(mapped))
            # exact decision (certificate); the stim has_flow pair is a cross-check that must agree
            row['has_flow_mapped'] = bool(cc['exact']['holds'])
            row['mapped_sign_flipped_rejected'] = not cc['exact']['opposite_holds']
            row['mapped_cross_check_agrees'] = cc['agree']
        else:
            row['has_flow_mapped'] = False
            row['mapped_sign_flipped_rejected'] = False
        sol = pr._solve_ps(circ, stim.PauliString(n), ps)
        if sol is None:
            row.update(solved=False)
        else:
            rel = signed_relation(circ, n, ps, sol, seeds=(0,))
            row.update(solved=True, production_records=sol, b_production=rel['b'],
                       production_signed=bool(rel['b'] is not None and rel['has_flow_b'] and rel['opposite_sign_rejected']
                                              and rel.get('has_flow_cross_check_agrees') and rel.get('tableau_cross')))
        row['ok'] = bool(row.get('has_flow_mapped') and row.get('mapped_sign_flipped_rejected') and row.get('production_signed')
                         and row.get('mapped_cross_check_agrees'))
        rows.append(row)
    return {'generators': rows, 'n_ic_records': cb['n_ic'], 'n_init_records': cb['n_init'],
            'positive_control_identical': cb['positive_control_identical'],
            'ok': all(r['ok'] for r in rows) and cb['positive_control_identical']}


# ── R1 negatives / toys ───────────────────────────────────────────────────

def signed_adapter_toys() -> dict[str, Any]:
    """(1) sign-only flipped toy -> b = 1 and b = 0 rejected; (2) a relation using an input tile record and a
    body record holds on every record branch; (3) external entanglement detected; (4) k_tile = 2 toy where
    the body fixes an extra stabilizer; (5) type-table mismatch rejected."""
    out: dict[str, Any] = {}
    # (1) prefix: Z0Z1 (record 0); body: Z1Z2 (record 1) then X on qubit 2 -> Z0Z2 = (-1)^(1 xor r0 xor r1)
    c1 = stim.Circuit('MPP Z0*Z1\nTICK\nMPP Z1*Z2\nTICK\nX 2\nTICK')
    g = stim.PauliString('Z_Z')
    r1 = signed_relation(c1, 3, g, [0, 1])
    out['sign_flipped_toy'] = {**r1, 'ok': r1['b'] == 1 and r1['opposite_sign_rejected'] and r1['tableau_cross']}
    # (2) without the X and with random input-tile outcomes (|+++> input): b = 0; branch enumeration
    #     (4 branches: both records random) confirms the relation on every branch
    c2 = stim.Circuit('RX 0 1 2\nTICK\nMPP Z0*Z1\nTICK\nMPP Z1*Z2\nTICK')
    r2 = signed_relation(c2, 3, g, [0, 1])
    branches = pw.enumerate_branches(c2)
    good = 0
    for rec in branches:
        sim = stim.TableauSimulator(seed=0)
        sim.set_num_qubits(3)
        sim.h(0, 1, 2)
        # replay the branch by postselection
        sim.postselect_observable(stim.PauliString('ZZ_'), desired_value=rec[0])
        sim.postselect_observable(stim.PauliString('_ZZ'), desired_value=rec[1])
        if sim.peek_observable_expectation(g) == (-1) ** (r2['b'] ^ (rec[0] ^ rec[1])):
            good += 1
    nontrivial = sum(1 for rec in branches if rec[0] or rec[1])
    out['input_record_branches'] = {'b': r2['b'], 'branches': len(branches), 'relation_holds_on': good,
                                    'nontrivial_branches': nontrivial,
                                    'ok': r2['b'] == 0 and len(branches) == 4 and good == 4 and nontrivial == 3}
    # (3) external entanglement (existing extractor regression)
    c3 = stim.Circuit('MPP Z0*Z1\nMPP X3*X0*X1\nMPP Z3*Z0\nR 2\nCX 0 2')
    rec3 = cert.output_extraction(c3, 4, [0, 1], 3, [stim.PauliString('ZZ__')], stim.PauliString('XX__'), stim.PauliString('Z___'))
    out['external_entanglement'] = {'entangled_outside': rec3['d']['entangled_outside_qubits'], 'pair_valid': rec3['e']['valid'],
                                    'ok': rec3['d']['entangled_outside_qubits'] == [2] and not rec3['e']['valid']}
    # (4) k_tile = 2 code; the body fixes X1X2 -> k_act = 1, S_act != S_tile, the adapter signs it (b = 0)
    c4 = stim.Circuit('MPP Z1*Z2\nMPP X3*X0\nMPP Z3*Z0\nMPP X1*X2')
    rec4 = cert.output_extraction(c4, 4, [0, 1, 2], 3, [stim.PauliString('_ZZ_')], stim.PauliString('X___'), stim.PauliString('Z___'))
    extra = rec4.pop('_extra')
    c4b = pr.split_measurements(stim.Circuit('MPP Z1*Z2\nMPP X1*X2'))
    r4 = signed_relation(c4b, 4, stim.PauliString('_XX_'), [1])
    out['k_tile_2_toy'] = {'k_tile': rec4['c']['k_tile'], 'k_act': rec4['a']['k_act'], 'n_extra': len(extra), 'b': r4['b'],
                           'ok': rec4['c']['k_tile'] == 2 and rec4['a']['k_act'] == 1 and len(extra) == 1 and r4['b'] == 0}
    # (5) type table mismatch
    table = {c: list(pc.corner_type(c)) for c in CORNERS}
    forged = dict(table)
    forged[1] = ['A', 'standard']
    out['type_table'] = {'computed': {str(k): v for k, v in table.items()}, 'forged_rejected': forged != table,
                         'ok': forged != table and table[0] == ['A', 'standard']}
    out['ok'] = all(v['ok'] for v in out.values() if isinstance(v, dict))
    return out


# ── conversion family (R2) ────────────────────────────────────────────────

def target_rect(c: int, e: tuple[int, int], o: tuple[int, int]) -> ci.Code:
    col, side = pc.corner_type(c)
    eu, ev = e
    ou, ov = o
    return ci.rect_code(ou, ou + 14 + eu, ov, ov + 14 + ev, col, side, name=f'T_c{c}[e{eu}{ev},o{ou}{ov}]')


def conversion_ids(d: int, c: int) -> list[tuple]:
    out = []
    for eu in E_RANGE:
        for ev in E_RANGE:
            for o in origins((eu, ev)):
                for nu in REG_VARIANTS:
                    for r in R_CONV:
                        out.append(((eu, ev), o, nu, r))
    return out


def cid_str(cid: tuple) -> str:
    e, o, (order, width, (rho, sigma)), r = cid
    return f'e{e[0]}{e[1]}|o{o[0]},{o[1]}|REG:{order},{width},{rho}{sigma}|r{r}'


def cid_parse(s: str) -> tuple:
    es, os_, regp, rs = s.split('|')
    e = (int(es[1]), int(es[2]))
    ou, ov = os_[1:].split(',')
    order, width, rsig = regp[4:].split(',')
    rho, sigma = (rsig[:2], rsig[2:]) if rsig.startswith('nb') else (rsig[0], rsig[1:])
    return (e, (int(ou), int(ov)), (order, width, (rho, sigma)), int(rs[1:]))


def candidate_counts(d: int, c: int) -> dict[str, Any]:
    """D0 formula count, D1 after construction validity, D2 after stage-list deduplication (r_conv = 2)."""
    ids = conversion_ids(d, c)
    d0 = len(ids)
    sigs: set[str] = set()
    d1 = 0
    for cid in ids:
        if cid[3] != R_CONV[0]:
            continue
        seg = conversion_segment(d, c, cid)
        if seg.get('invalid'):
            continue
        d1 += 1
        sigs.add(pn.stages_sha(seg['stages']))
    return {'D0_formula': d0, 'D0_expected': 36 * len(REG_VARIANTS) * len(R_CONV), 'D1_valid_r2': d1,
            'D2_distinct_r2': len(sigs), 'formula': '36 rectangles x 20 REG variants x 2 r_conv'}


def conversion_segment(d: int, c: int, cid: tuple) -> dict[str, Any]:
    e, o, nu, r = cid
    base = actual_input_code(d, c)
    target = target_rect(c, e, o)
    try:
        seg = pn.reg(base, pc.winner_ancillas(d, c), target, c, nu, name='CONV')
    except (ci.ToolError, ValueError) as ex:
        return {'cid': cid_str(cid), 'invalid': f'{type(ex).__name__}: {str(ex)[:200]}', 'target': target}
    # the signed extra generators (no ancilla centre) are tracked stabilizers of the actual state, never
    # measured by a physical round: they are removed from every step code before the explicit rounds
    for step in seg['steps']:
        code = step['code']
        kept = tuple(t for t in code.tiles if t.measure is not None)
        if len(kept) != len(code.tiles):
            step['code'] = ci.Code(code.name, code.data, kept, code.logical_x, code.logical_z, code.rect)
    stages = cert.scand_from_steps(seg['steps'], r_mid=r, r_end=r)
    # centre map: the winner's own centres take precedence for a tile shared with the target (R14), then
    # every step code; occupancy / unit-edge violations of the centre-ancilla compilation (R14)
    codes = [base] + [s['code'] for s in seg['steps']]
    centres = segment_centres(codes)
    viol = pr.resource_violations(base.data, stages, centres)
    by_kind = _count(v['kind'] for v in viol)
    prod_edges = pc.winner_round_edges(d, c)
    non_unit = [v for v in viol if v['kind'] == 'non_unit_edge']
    outside_prod = [v for v in non_unit if frozenset(tuple(x) for x in v['edge']) not in prod_edges]
    out = {'cid': cid_str(cid), 'steps': seg['steps'], 'stages': stages, 'target': target, 'base': base,
           'resets': seg['resets'], 'removes': seg['removes'], 'n_steps': len(seg['steps']),
           'schedule': cert.schedule_meta(stages), 'codes': codes, 'centres': centres,
           'occupancy': {'violations_by_kind': by_kind, 'n_violations': len(viol),
                         'non_unit_edges_outside_production_rounds': len(outside_prod),
                         'examples': viol[:3]}}
    blocking = [v for v in viol if v['kind'] in ('ancilla_is_live_data', 'ancilla_reused_in_stage')] + outside_prod
    if blocking:
        out['invalid'] = f'R14 occupancy: {_count(v["kind"] for v in blocking)}'
    return out


def segment_centres(codes: Sequence[ci.Code]) -> dict[tuple, Any]:
    """Tile pauli -> ancilla centre; the first code listing a tile wins (base winner first)."""
    out: dict[tuple, Any] = {}
    for code in codes:
        for t in code.tiles:
            if t.measure is not None:
                out.setdefault(t.pauli, t.measure)
    return out


def segment_program(base: ci.Code, stages: Sequence[dict[str, Any]], target: ci.Code) -> dict[str, Any]:
    """C_pre window program of a conversion-only chain: H_conv at B_prep + body; terminal X_R X_T, Z_R Z_T."""
    prog = [pw.prep(base, [(cert.REF, base.logical_x, base.logical_z)], 'H_conv@B_prep'), pw.body(list(stages), 'conv')]
    term = [('X', pw.ref_pauli(cert.REF, 'X', target.logical_x)), ('Z', pw.ref_pauli(cert.REF, 'Z', target.logical_z))]
    return {'program': prog, 'final_codes': [target], 'terminal': term}


def identity_certificate(base: ci.Code, stages: Sequence[dict[str, Any]], target: ci.Code) -> dict[str, Any]:
    """Ideal conditional identity (CssState Choi, G_tool (i)-(vii), m1/m2/m3) on the noiseless window."""
    try:
        built = cert.run_window(base, stages, target, noise=None)
        rec = pn.window_record(cert.analyse_window(built, None, verify=False, with_m3=True))
    except (ci.ToolError, cert.ToolMismatch, ValueError) as ex:
        return {'status': 'tool_failure', 'reason': str(ex)[:300]}
    rec.pop('d_win', None)
    rec['identity'] = rec.get('status') == 'ok' and rec.get('classification') == 'identity'
    return rec


def evaluate_conversion(d: int, c: int, cid: tuple, *, required: int = REQUIRED, with_identity: bool | None = None,
                        transfer_from: dict[str, Any] | None = None) -> dict[str, Any]:
    """One conversion candidate: segment window (syndrome closure), status, witness; identity certificate
    for candidates whose protection passes (a verified failure eliminates the chain regardless)."""
    import time
    t0 = time.time()
    seg = conversion_segment(d, c, cid)
    row: dict[str, Any] = {'cid': seg['cid'], 'e': list(cid[0]), 'o': list(cid[1]), 'r_conv': cid[3]}
    if seg.get('invalid'):
        row.update(status='construction_invalid', reason=seg['invalid'], occupancy=seg.get('occupancy'))
        return row
    base, stages, target = seg['base'], seg['stages'], seg['target']
    row.update(n_steps=seg['n_steps'], schedule=seg['schedule'], n_resets=len(seg['resets']), n_removes=len(seg['removes']),
               target_rect=list(target.rect), occupancy=seg['occupancy'])
    spec = segment_program(base, stages, target)
    if transfer_from is not None and transfer_from.get('witness'):
        # the witness of the same (e, o, nu) at r_conv = 2 re-injected into this window (actual connected body)
        built = pw.build_window(spec['program'], final_codes=spec['final_codes'], terminal=spec['terminal'], noise=None)
        mechs = pw.witness_mechanisms(transfer_from['witness'])
        ver = pw.verify_witness(built, mechs, transfer_from['observable'])
        row['transfer'] = {'from': transfer_from['cid'], 'observable': transfer_from['observable'], **ver}
        if ver['verified']:
            row.update(status='failed', protection='failed', elimination='transfer_verified',
                       witness=transfer_from['witness'], witness_observable=transfer_from['observable'],
                       witness_weight=ver['weight'], seconds=round(time.time() - t0, 1))
            return row
    ev = pw.evaluate(spec['program'], final_codes=spec['final_codes'], terminal=spec['terminal'], required=required,
                     both_endpoints=True, search=False)
    row['window'] = {k: v for k, v in ev.items() if k not in ('summary',)}
    row['window_summary'] = {k: v for k, v in ev.get('summary', {}).items() if k != 'distances'}
    st = ev.get('status')
    if st == 'information_loss':
        row.update(status='failed', protection='information_loss', elimination='information_loss')
    elif st != 'ok':
        row.update(status='tool_failure', reason=ev.get('reason'))
    else:
        obs = ev['observables']
        failed = [k for k, v in obs.items() if v.get('status') == 'failed' or (v.get('status') == 'exact' and not v.get('passes'))]
        if failed:
            k = min(failed, key=lambda kk: obs[kk].get('value') if obs[kk].get('value') is not None else 10 ** 6)
            row.update(status='failed', protection='failed', elimination='verified_witness_same_window',
                       witness=obs[k]['witness'], witness_observable=k, witness_weight=obs[k].get('value'))
        elif ev['all_pass']:
            row.update(status='pass_protection', protection='pass')
        else:
            row.update(status='unresolved', protection='unresolved')
    if with_identity is None:
        with_identity = row['status'] == 'pass_protection'
    if with_identity:
        row['identity'] = identity_certificate(base, stages, target)
        if row['status'] == 'pass_protection':
            row['status'] = 'pass' if row['identity'].get('identity') else ('failed' if row['identity'].get('status') != 'tool_failure' else 'tool_failure')
            if row['status'] == 'failed':
                row['elimination'] = 'non_identity'
    else:
        row['identity'] = 'not_evaluated:protection_not_passed'
    row['seconds'] = round(time.time() - t0, 1)
    return row


PARALLEL_WORKERS = 16


def parallel_map(fn, jobs: Sequence[tuple]) -> list[Any]:
    """``[fn(j) for j in jobs]`` in fresh spawned processes (results in job order; every job is a
    deterministic function of its arguments and the sources)."""
    import concurrent.futures
    import multiprocessing
    import os
    n = min(PARALLEL_WORKERS, os.cpu_count() or 1, len(jobs))
    if n <= 1:
        return [fn(j) for j in jobs]
    chunk = max(1, len(jobs) // (4 * n))
    with concurrent.futures.ProcessPoolExecutor(max_workers=n, mp_context=multiprocessing.get_context('spawn')) as ex:
        return list(ex.map(fn, jobs, chunksize=chunk))


def _conversion_job(job: tuple) -> dict[str, Any]:
    d, c, cid_s, transfer = job
    return evaluate_conversion(d, c, cid_parse(cid_s), transfer_from=transfer)


def evaluate_cell_conversions(d: int, c: int, *, limit: int | None = None) -> dict[str, Any]:
    """Every conversion candidate of a cell: r_conv = 2 windows in parallel, then r_conv = 15 by witness
    transfer (re-injection) where r_conv = 2 failed and by a full window otherwise."""
    import time
    t0 = time.time()
    ids = conversion_ids(d, c)
    ids2 = [cid for cid in ids if cid[3] == R_CONV[0]]
    if limit is not None:
        ids2 = ids2[:limit]
    jobs = [(d, c, cid_str(cid), None) for cid in ids2]
    rows2 = parallel_map(_conversion_job, jobs)
    by = {r['cid']: r for r in rows2}
    jobs15 = []
    for cid in ids2:
        r2 = by[cid_str(cid)]
        cid15 = (cid[0], cid[1], cid[2], R_CONV[1])
        transfer = None
        if r2.get('status') == 'failed' and r2.get('witness'):
            transfer = {'cid': r2['cid'], 'witness': r2['witness'], 'observable': r2['witness_observable']}
        jobs15.append((d, c, cid_str(cid15), transfer))
    rows15 = parallel_map(_conversion_job, jobs15)
    rows = rows2 + rows15
    counts = candidate_counts(d, c)
    table = dimension_table(rows)
    return {'cell': {'dcolor': d, 'corner': c, 'winner_type': list(pc.corner_type(c))}, 'candidates': rows,
            'counts': counts, 'n_evaluated': len(rows), 'dimension_table': table,
            'status_counts': _count(r['status'] for r in rows), 'seconds': round(time.time() - t0, 1),
            'endpoint_assumption': pw.ENDPOINT_ASSUMPTION, 'required': REQUIRED, 'y_proxy': Y_PROXY_LABEL,
            'limit': limit}


def _count(xs) -> dict:
    out: dict = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return dict(sorted(out.items()))


def dimension_table(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Per finished dimension: candidate statuses of this winner (survivors = pass)."""
    out = {}
    for w, h in DIMENSIONS:
        rs = [r for r in rows if tuple(r.get('e', (-1, -1))) == (w - 15, h - 15)]
        cnt = _count(r['status'] for r in rs)
        survivors = [r['cid'] for r in rs if r['status'] == 'pass']
        failed_all = bool(rs) and all(r['status'] in ('failed', 'construction_invalid') for r in rs)
        status = 'survivors' if survivors else ('failed' if failed_all else ('unresolved' if rs else 'not_evaluated'))
        out[f'{w}x{h}'] = {'W': w, 'H': h, 'n': len(rs), 'status_counts': cnt, 'survivors': survivors, 'status': status}
    return out


# ── bundles / common size / minimality ────────────────────────────────────

def dimension_status(per_winner: dict[int, str]) -> str:
    """adopted iff every winner has a certified chain; failed iff some winner is failed (every chain of that
    winner verified failed); unresolved otherwise."""
    vals = [per_winner.get(c, 'unresolved') for c in CORNERS]
    if all(v == 'adopted' for v in vals):
        return 'adopted'
    if any(v == 'failed' for v in vals):
        return 'failed'
    return 'unresolved'


def common_size_table(per_dim: dict[str, dict[int, str]]) -> dict[str, Any]:
    """per_dim: '{W}x{H}' -> {corner: adopted|failed|unresolved}.  Minimality in the objective order."""
    rows = []
    adopted = None
    for w, h in DIMENSIONS:
        key = f'{w}x{h}'
        st = dimension_status(per_dim.get(key, {}))
        rows.append({'dimension': key, 'W': w, 'H': h, 'objective': list(dimension_objective((w, h))),
                     'per_winner': {str(c): per_dim.get(key, {}).get(c, 'unresolved') for c in CORNERS}, 'status': st})
        if st == 'adopted' and adopted is None:
            adopted = key
    if adopted is None:
        minimality = 'none_adopted'
    else:
        smaller = [r for r in rows if r['dimension'] != adopted and dimension_objective((r['W'], r['H'])) < dimension_objective(tuple(int(x) for x in adopted.split('x')))]
        minimality = 'minimal_within_family' if all(r['status'] == 'failed' for r in smaller) else 'minimality_undetermined'
    return {'rows': rows, 'common_size_adopted': adopted, 'minimality': minimality,
            'scope': 'family/domain-limited (36 rectangles x REG x r_conv, ROT family, typed seams); not a general minimum'}


def verify_common_size_table(table: dict[str, Any]) -> list[str]:
    """Re-derive every row status and the minimality claim from the per-winner statuses."""
    probs = []
    per = {r['dimension']: {int(k): v for k, v in r['per_winner'].items()} for r in table['rows']}
    fresh = common_size_table(per)
    for a, b in zip(fresh['rows'], table['rows']):
        if a['status'] != b['status']:
            probs.append(f"{b['dimension']}: status {b['status']} != derived {a['status']}")
    if fresh['common_size_adopted'] != table.get('common_size_adopted'):
        probs.append('common_size_adopted differs from the derivation')
    if fresh['minimality'] != table.get('minimality'):
        probs.append(f"minimality {table.get('minimality')} != derived {fresh['minimality']}")
    return probs


def bundle_negatives() -> dict[str, Any]:
    """n1 dimension mismatch, n2 same dimension / different origins allowed, n3 N_T moved after the winner,
    n4 an unresolved dimension written as failed in a minimality claim is rejected."""
    from cultiv._construction import _surface_finish_interface as sfi
    out: dict[str, Any] = {}
    # n1: winners at different dimensions never form an adopted bundle
    per = {'15x15': {0: 'adopted', 1: 'adopted', 2: 'adopted', 3: 'unresolved'},
           '15x16': {0: 'unresolved', 1: 'unresolved', 2: 'unresolved', 3: 'adopted'}}
    t1 = common_size_table(per)
    out['n1_dimension_mismatch'] = {'rejected': t1['common_size_adopted'] is None}
    # n2: same dimension, different origins -> allowed (adopted)
    chains = {0: {'origin': (0, 0)}, 1: {'origin': (-1, 0)}, 2: {'origin': (0, -1)}, 3: {'origin': (-1, -1)}}
    per2 = {'16x16': {c: 'adopted' for c in CORNERS}}
    t2 = common_size_table(per2)
    out['n2_origins_differ_allowed'] = {'allowed': t2['common_size_adopted'] == '16x16' and len({v['origin'] for v in chains.values()}) == 4}
    # n3: N_T moved after the winner
    n = sfi.neighbour_code(1)
    moved = ci.rect_code(0, 14, 18, 32, 'A', 'standard', name='N_T')
    out['n3_neighbour_moved'] = {'rejected': sfi.fixed_neighbour_check(n, moved)['status'] == 'fixed_neighbour_violation'}
    # n4: forged minimality (an unresolved smaller dimension written as failed)
    per4 = {'15x15': {c: 'unresolved' for c in CORNERS}, '15x16': {c: 'adopted' for c in CORNERS}}
    t4 = common_size_table(per4)
    forged = dict(t4)
    forged['rows'] = [dict(r, status='failed') if r['dimension'] == '15x15' else r for r in t4['rows']]
    forged['minimality'] = 'minimal_within_family'
    out['n4_forged_minimality'] = {'genuine': t4['minimality'], 'rejected': bool(verify_common_size_table(forged))}
    out['all_ok'] = (out['n1_dimension_mismatch']['rejected'] and out['n2_origins_differ_allowed']['allowed']
                     and out['n3_neighbour_moved']['rejected'] and out['n4_forged_minimality']['rejected']
                     and t4['minimality'] == 'minimality_undetermined')
    return out


# ── R3 fixtures ───────────────────────────────────────────────────────────

def certificate_fixtures() -> dict[str, Any]:
    """Classification fixtures (H, M(Z), CE2, restoration), tool failures, Y sign, branch toy, error response."""
    from cultiv._construction import _packed_normalisation_run_test as gen_
    out: dict[str, Any] = {}
    g = gen_.gate_fixtures()
    out['gate_fixtures'] = {'checks': g['checks'], 'all_ok': g['all_ok']}
    # Y sign: identity channel 3x3 (all tiles re-measured): signed Y flow holds, flipped fails
    std = ci.typed_code(3, 3, 'A', 'standard')
    fl = cert.logical_flows(std, [ci.stage_m([t.pauli for t in std.tiles])], std)
    out['y_sign'] = {'has_flow': fl['flows']['Y']['has_flow'], 'flipped_rejected': not fl['flows']['Y']['has_flow_sign_flipped'],
                     'ok': fl['flows']['Y']['has_flow'] and not fl['flows']['Y']['has_flow_sign_flipped']}
    # branch certificate toy: 2x2 memory window, every branch; a forged relation fails on some branch
    two = ci.rect_code(0, 1, 0, 1, 'A', 'standard', name='2x2')
    prog = [pw.prep(two, [(cert.REF, two.logical_x, two.logical_z)], 'p'), pw.body(pw.rounds_stages(two, 1), 'b')]
    term = [('X', pw.ref_pauli(cert.REF, 'X', two.logical_x)), ('Z', pw.ref_pauli(cert.REF, 'Z', two.logical_z))]
    built = pw.build_window(prog, final_codes=[two], terminal=term, noise=None)
    bc = pw.branch_certificate(built)
    branches = pw.enumerate_branches(built['circuit'])
    recs = cert._bits(built['observables'][0])
    forged_bad = sum(1 for rec in branches if sum(rec[r] for r in recs[1:]) % 2)
    out['branch_toy'] = {'certificate': bc, 'forged_relation_fails_on': forged_bad,
                         'ok': bc['ok'] and bc['branches'] >= 2 and forged_bad > 0}
    # error response: a single X on a data qubit of the 3x3 fires exactly the Z tiles containing it (first round)
    prog3 = [pw.prep(std, [(cert.REF, std.logical_x, std.logical_z)], 'p'), pw.body(pw.rounds_stages(std, 1), 'b')]
    term3 = [('X', pw.ref_pauli(cert.REF, 'X', std.logical_x)), ('Z', pw.ref_pauli(cert.REF, 'Z', std.logical_z))]
    b3 = pw.build_window(prog3, final_codes=[std], terminal=term3, noise=None)
    q = (1, 1)
    resp = pw.injection_response(b3, {0: [(q, 'X')]})
    z_tiles = {t.pauli for t in std.tiles if t.basis == 'Z' and q in t.support}
    fired_paulis = {b3['recmeta'][r]['pauli'] for i in resp['detectors_fired'] for r in cert._bits(b3['detectors'][i]['records'])
                    if b3['recmeta'][r]['phase'] == 'body'}
    out['error_response'] = {'fired': resp['detectors_fired'], 'expected_tiles': len(z_tiles),
                             'ok': fired_paulis == z_tiles and not resp['observables_flipped']}
    out['ok'] = g['all_ok'] and out['y_sign']['ok'] and out['branch_toy']['ok'] and out['error_response']['ok']
    return out


# ── R15-style junction with the signed extra generators (used by the circuit module) ─────

@functools.lru_cache(maxsize=None)
def junction_generators(d: int, c: int) -> dict[str, Any]:
    """Generators that initialise a conversion tracker on the connected body: W_c tiles with their actual
    latest records (compiler open flows) and every extra generator with its production records (signed)."""
    cb = connected_body(d, c)
    comp = cb['compiler']
    tiles = []
    for key, flow in comp.open_flows.items():
        if flow == 'discard' or flow.obs_key is not None:
            continue
        p = ci.pauli((pr._to_key(c, q), b) for q, b in flow.end.qubits.items())
        tiles.append({'pauli': p, 'records': list(flow.measurement_indices), 'sign': bool(flow.sign)})
    pm = production_generator_map(d, c)
    extra = []
    for g in pm['generators']:
        if not g['ok']:
            raise ci.ToolError(f'unsigned production generator: {g}')
        extra.append({'pauli': _pk(g['pauli']), 'records': list(g['production_records']), 'b': g['b_production']})
    return {'tiles': tiles, 'extra': extra, 'n_body_records': cb['n_body_records'], 'q2i': cb['q2i']}
