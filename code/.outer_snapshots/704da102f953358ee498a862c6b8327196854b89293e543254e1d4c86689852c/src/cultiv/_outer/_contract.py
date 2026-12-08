"""R2 production correction contract with a symbolic REF_NT (plan-08, registered fork ``production_symbolic_refs``).

Fork (``build_production_symbolic``): a copy of the draft ``build_production`` whose physical stream is unchanged
(the noiseless / noisy circuits and annotations must equal the draft byte for byte).  It differs in three places:

(i)   mirror tracker: the draft tracker (the only one that emits detectors) is kept; every tracker update of the
      builder (``measure``, ``single_measure``, ``reset`` and the four explicit ``_add_gen``) is also applied to a
      mirror ``CssState(order + [REF_NT], protected=[REF_PROD, REF_NT])``.  Both number records identically
      (checked on every call); the mirror never emits anything, so protected-generator merges in the mirror cannot
      change a detector.
(ii)  symbolic REF_NT coupling: before the first operation (before ``add_fixed``, i.e. before the first N_T
      round) the mirror holds X_REFNT X_N and Z_REFNT Z_N with the symbolic records S_BX = SYM_BASE - 2 and
      S_BZ = SYM_BASE - 1.  They stand for the harness records h_BX / h_BZ of the same layer (t = 0); global
      records stay below S_BX (checked).
(iii) state copies: the mirror is copied at ``B_conv``, at ``merge`` (B_if, IF-3 built) and at ``end`` (B_out).

Tracker v2 (``production_contract_v2``): the draft keys (``zz_records``, ``z_ref_out_records``, ``z_in``,
``b_prep_layer``) are kept; added are ``x_in`` and the mirror relations ``bif_x_records`` / ``bif_z_records``
(REF_PROD X_out / Z_out at B_if), ``x_ref_out_records``, ``o1_records`` (REF_PROD Z_out at B_out), ``o2_records``
(REF_NT Z_N), ``o3_records`` (REF_PROD REF_NT X_out X_N).  Production records only; the symbols are kept apart in
``syms`` (not a ``*_records`` key: the retry map sigma_k never touches them, they do not depend on k).  An
unavailable relation is listed in ``unavailable`` and its key omitted.

Contract (``contract_v2``): every relation is (b, harness-numbered record mask) = the harness frame at B_prep of
X_A X_in / Z_A Z_in (C_L['X'] / C_L['Z']) xor sigma(production records) xor h_index[symbol]; Y, O4 and O_Y are
composed with the stim product phase.  Each must be ``relations_equivalent`` to the derived relation of the
certificate on the same harnessed circuit:
  B_if   X, Z (REF_PROD), Y = X Z
  B_out  O1 = REF_PROD Z . Z_out, O2 = REF_NT Z . Z_N, O3 = REF_PROD X . REF_NT X . X_out X_N, ZZ = Z_P Z_N,
         O4 = O1 O2 ZZ, O_Y = O1 O2 O3
A missing relation is ``production_contract_unavailable`` (a failure); without IF-3 section 2 is
``not_applicable`` and the contract is not ok.

``certificate_v2`` = ``_connection.certificate`` and ``contract_v2``.  Final-entry negative controls (the contract
fixed, ``final_entry_negatives``): logical X and Z inserted at B_conv, declared sign flipped, O2 record tampered,
REF_NT coupling tampered, O3 X_N record deleted, O_Y sign forged.  A tampered record is always an informative one
(not determined on its own), so a rejection is caused by the tampering.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any, Sequence

import stim

from cultiv import _ic_packing as geo
from cultiv import _packed_contract as pc
from cultiv._construction import _common_interface as ci
from cultiv._construction import _exact_flow as ef
from cultiv._construction import _packed_certification as cert
from cultiv._construction import _packed_realisation as pr
from cultiv._construction import _pheno_window as pw
from cultiv._construction import _surface_finish_circuit as sfc
from cultiv._construction import _surface_finish_interface as sfi
from cultiv._outer import _connection as cn

FORK = 'production_symbolic_refs'
REF_NT = ('R', 'nt')                   # tracker-only reference key of the N_T logical (mirror tracker only)
S_BX = sfc.SYM_BASE - 2
S_BZ = sfc.SYM_BASE - 1
SYMBOLS = {S_BX: 'h_BX', S_BZ: 'h_BZ'}
NEGATIVES = ('logical_xz_inserted_at_b_conv', 'declared_sign_flipped', 'o2_record_tampered', 'ref_nt_coupling_tampered',
             'o3_xn_record_deleted', 'o_y_sign_forged')
SECTION1 = ('X', 'Z', 'Y')
SECTION2 = ('O1', 'O2', 'O3', 'ZZ', 'O4', 'O_Y')
RELATIONS = ('bif_x', 'bif_z', 'x_ref_out', 'o1', 'o2', 'o3')


class ContractUnavailable(RuntimeError):
    """The mirror tracker cannot express a relation (never converted into a pass)."""


# ── fork: mirror tracker ──────────────────────────────────────────────────

class MirroredState:
    """Tracker handed to the builder: updates go to the draft tracker (whose returns drive the detectors) and to the
    mirror; reads (``idx``, ``pmask``, ``relation``, ``n_rec`` ...) are the draft tracker's."""

    def __init__(self, primary: cert.CssState, mirror: cert.CssState):
        self.primary = primary
        self.mirror = mirror
        self.calls = {'measure': 0, 'single_measure': 0, 'reset': 0, '_add_gen': 0}

    def __getattr__(self, name: str) -> Any:
        return getattr(self.primary, name)

    def _same(self, a: dict[str, Any], b: dict[str, Any]) -> None:
        if a['record'] != b['record'] or self.primary.n_rec != self.mirror.n_rec:
            raise ci.ToolError('mirror tracker record ids diverged from the draft tracker')

    def measure(self, p: tuple) -> dict[str, Any]:
        self.calls['measure'] += 1
        a = self.primary.measure(p)
        self._same(a, self.mirror.measure(p))
        return a

    def single_measure(self, q: Any, b: str) -> dict[str, Any]:
        self.calls['single_measure'] += 1
        a = self.primary.single_measure(q, b)
        self._same(a, self.mirror.single_measure(q, b))
        return a

    def reset(self, q: Any, b: str) -> None:
        self.calls['reset'] += 1
        self.primary.reset(q, b)
        self.mirror.reset(q, b)

    def _add_gen(self, b: str, m: int, recs: int, tile: bool = True) -> int:
        self.calls['_add_gen'] += 1
        self.mirror._add_gen(b, m, recs, tile)
        return self.primary._add_gen(b, m, recs, tile)


def build_production_symbolic(d: int, c: int, chain: dict[str, Any] | None = None, *, harness: bool = False,
                              merge_rounds: int = sfi.D_MERGE, maintenance_rounds: int = sfc.MAINTENANCE_ROUNDS,
                              noise: bool = True, variant: str | None = None, inject: Sequence[tuple] = (),
                              interface: bool = True) -> dict[str, Any]:
    """Fork of ``_surface_finish_circuit.build_production`` (see the module docstring; lines marked FORK differ)."""
    from cultiv._construction import _surface_finish as sf
    chain = chain or sfc.default_chain(d, c)
    comp = sfc.chain_components(d, c, chain)
    conv, norm, nt, seam, strip = comp['conv'], comp['norm'], comp['nt'], comp['seam'], comp['strip']
    base, target, final = conv['base'], conv['target'], norm['final']
    s = sfc.production_sampler(d)
    fx = sfc.fixed_stream(d, c)
    q2i: dict[Any, int] = {pc.key(q): i for q, i in s.master_q2i.items()}
    coords: dict[int, complex] = {i: q for q, i in s.master_q2i.items()}
    codes = list(conv['codes']) + [st_['code'] for st_ in norm['steps']] + [final, nt]
    if seam.get('status') == 'ok':
        codes.append(seam['merged'])
    centres = sfc.tile_centres(codes)
    keys: set = set(base.data) | cert.stage_qubits(conv['stages']) | cert.stage_qubits(norm['stages']) | set(final.data)
    keys |= set(nt.data) | set(strip) | set(centres.values())
    for k in sorted(keys, key=str):
        if k not in q2i:
            q2i[k] = len(q2i)
            coords[q2i[k]] = geo.physical(float(k[0]), float(k[1]))
    order = sorted(keys) + [sfc.REF_PROD]
    st = cert.CssState(order, protected=[sfc.REF_PROD])
    st.n_rec = sfc.SYM_BASE
    # FORK (i)/(ii): mirror tracker with REF_NT, Bell-paired with the N_T logical before any operation
    mir = cert.CssState(order + [REF_NT], protected=[sfc.REF_PROD, REF_NT])
    mir.n_rec = sfc.SYM_BASE
    mir._add_gen('X', mir.mask([REF_NT] + [q for q, _ in nt.logical_x]), 1 << S_BX, tile=False)
    mir._add_gen('Z', mir.mask([REF_NT] + [q for q, _ in nt.logical_z]), 1 << S_BZ, tile=False)
    trk = MirroredState(st, mir)
    nt_mem = sfc.NeighbourMemory(nt, q2i, trk, corner=c)                      # FORK: trk
    prod = sfc.Production(q2i, coords, nt_mem, corner=c)
    prod.inject = {}
    for lbl, off, k, bb in inject:
        prod.inject.setdefault(lbl, []).append((off, q2i[k], bb))
    gmap = prod.add_fixed(fx['stream'], 'IC+reset+Escape')
    seg_fixed = prod.segments.pop()
    a, b_ = seg_fixed['layers']
    prod.segments += [{'label': 'IC_prefix', 'layers': [a, a + fx['n_ic_layers']], 'kind': 'fixed'},
                      {'label': 'loser_reset', 'layers': [a + fx['n_ic_layers'], a + fx['n_ic_layers'] + 1], 'kind': 'fixed'},
                      {'label': 'Escape_suffix', 'layers': [a + fx['n_ic_layers'] + 1, b_], 'kind': 'fixed'}]
    for row in prod.segments[-3:]:
        row['records'] = [None, None]
    prod.mark('B_prep')
    cb = sf.connected_body(d, c)
    n_ic = cb['n_ic']
    meas_pos = s.e2e_ic_meas_positions[c]
    if len(meas_pos) != n_ic or fx['n_merged_meas'] + fx['n_suffix_meas'] != len(gmap):
        raise ci.ToolError('fixed-stream record counts differ from the compiler numbering')

    def g_of(j: int) -> int:
        return gmap[meas_pos[j]] if j < n_ic else gmap[fx['n_merged_meas'] + (j - n_ic)]

    jg = sf.junction_generators(d, c)
    const_records = 0
    const_rec = None
    if any(g['b'] == 1 for g in jg['extra']):
        cq = len(q2i)
        q2i[('const', c)] = cq
        coords[cq] = geo.physical(-6.0, -6.0)
        cs = sfc.Stream()
        cs.append_block([sfc.Op('R', [cq], [], 'fixed'), sfc.Op('X', [cq], [], 'fixed')])
        cs.append_block([sfc.Op('M', [cq], [], 'fixed')])
        cmap = prod.add_fixed(cs, 'classical_constant')
        const_rec = cmap[0]
        const_records = 1
    input_generators: list[tuple[tuple, int]] = []
    for t in jg['tiles']:
        p = t['pauli']
        if not all(q in st.idx for q, _ in p):
            continue
        recs = 0
        for m in t['records']:
            recs ^= 1 << g_of(m)
        trk._add_gen(ci.p_basis(p), st.pmask(p)[1], recs)                     # FORK: trk
        input_generators.append((p, recs))
    for g in jg['extra']:
        recs = 0
        for m in g['records']:
            recs ^= 1 << g_of(m)
        if g['b'] == 1:
            recs ^= 1 << const_rec
        trk._add_gen(ci.p_basis(g['pauli']), st.pmask(g['pauli'])[1], recs)   # FORK: trk
        input_generators.append((g['pauli'], recs))
    yflow, y_frame_c = sfc.compiler_y_frame(d, c)
    y_end = ci.pauli((pr._to_key(c, q), b) for q, b in yflow.end.qubits.items())
    lx_in = ci.pauli((q, 'X') for q, b in y_end if b in 'XY')
    lz_in = ci.pauli((q, 'Z') for q, b in y_end if b in 'ZY')
    rp = lambda bb, lp: ((sfc.REF_PROD, bb),) + tuple((q, bb) for q, _ in lp)
    trk._add_gen('X', st.pmask(rp('X', lx_in))[1], 0, tile=False)            # FORK: trk
    trk._add_gen('Z', st.pmask(rp('Z', lz_in))[1], 0, tile=False)            # FORK: trk
    y_frame = 0
    for m in y_frame_c:
        y_frame ^= 1 << g_of(m)
    stage_events: list[dict[str, Any]] = []

    def add_stage_layers(stages: Sequence[dict[str, Any]], label: str, sched: sfc.Scheduler) -> None:
        layers: list[list[sfc.Op]] = []
        start = prod.stream.n_layers()
        for stg in stages:
            layers += sched.stage_layers(stg)
            stage_events.append({'layer': start + len(layers), 'label': label,
                                 'kind': 'reset' if stg['type'] == 'R' else ('round' if stg.get('round') is not None else 'measure')})
        prod.add_layers(layers, label)

    sched = sfc.Scheduler(q2i, trk, centres, corner=c)                        # FORK: trk
    add_stage_layers(conv['stages'], 'conversion', sched)
    if norm['stages']:
        add_stage_layers(norm['stages'], 'normalisation', sched)
    prod.mark('B_conv')
    mirror_states = {'B_conv': mir.copy()}                                     # FORK (iii)
    interface_built = False
    if seam.get('status') == 'ok' and interface:
        m = seam['merged']
        wait = (-nt_mem.layers_done) % sfi.N_T_LAYERS_PER_ROUND
        if wait:
            prod.add_layers([[] for _ in range(wait)], 'merge_wait')
        nt_mem.stop()
        prod.mark('merge', {'merge_wait_layers': wait})
        mirror_states['B_if'] = mir.copy()                                     # FORK (iii)
        stages = sfi.interface_stages(final, nt, m, strip, merge_rounds=merge_rounds, r_end=sfi.R_END)
        groups = [('strip_reset', [s_ for s_ in stages if s_['type'] == 'R']),
                  ('merge', [s_ for s_ in stages if s_.get('tag') == 'merge']),
                  ('split', [s_ for s_ in stages if s_['type'] == 'M' and s_.get('tag') is None]),
                  ('post', [s_ for s_ in stages if s_.get('tag') == 'post'])]
        for lbl, grp in groups:
            if grp:
                add_stage_layers(grp, lbl, sched)
        interface_built = True
        both = sfi.union_code(final, nt, name='O+N')
        add_stage_layers(pw.rounds_stages(both, maintenance_rounds, tag='maintenance'), 'maintenance', sched)
    else:
        nt_mem.stop()
        mirror_states['B_if'] = mirror_states['B_conv']                       # FORK (iii): B_if = B_conv
        add_stage_layers(pw.rounds_stages(final, maintenance_rounds, tag='maintenance'), 'maintenance_block', sched)
    prod.mark('end')
    mirror_states['B_out'] = mir.copy()                                        # FORK (iii)
    stream = prod.stream
    harness_rows: list[dict[str, Any]] = []
    if harness:
        if interface_built:
            zz = ci.pauli(list(final.logical_z) + list(nt.logical_z))
            rel = st.relation('Z', st.pmask(zz)[1])
            if rel is None:
                raise ci.ToolError('Z_P Z_N is not tracked after the merge')
            j = st.n_rec
            st.n_rec += 1
            recs = rel[0] ^ (1 << j)
            op = sfc.Op('MPP', sfc._mpp_targets(zz, q2i), [], 'fixed', syms=[j])
            obs = sfc.Op('OBSERVABLE_INCLUDE', [('sym', r) for r in cert._bits(recs)], [0.0], 'ann')
            stream.append_block([op, obs], prod.symmap)
            harness_rows.append({'kind': 'ZZ', 'pauli': ci.pj(zz), 'observable': 'm_corrected xor MPP(Z_P Z_N)'})
            declared = 'ZZ merge outcome m (corrected by the tracked record relation); test MPP(Z_P Z_N) closes it'
        else:
            relx = st.relation('X', st.pmask(rp('X', final.logical_x))[1])
            relz = st.relation('Z', st.pmask(rp('Z', final.logical_z))[1])
            if relx is None or relz is None:
                raise ci.ToolError('output logical frame lost')
            xs = {q for q, _ in final.logical_x}
            zs = {q for q, _ in final.logical_z}
            yout = ci.pauli((q, 'Y' if q in xs and q in zs else ('X' if q in xs else 'Z')) for q in xs | zs)
            j = st.n_rec
            st.n_rec += 1
            recs = relx[0] ^ relz[0] ^ y_frame ^ (1 << j)
            op = sfc.Op('MPP', sfc._mpp_targets(yout, q2i), [], 'fixed', syms=[j])
            obs = sfc.Op('OBSERVABLE_INCLUDE', [('sym', r) for r in cert._bits(recs)], [0.0], 'ann')
            stream.append_block([op, obs], prod.symmap)
            harness_rows.append({'kind': 'Y', 'pauli': ci.pj(yout), 'observable': 'compiler Y frame xor conversion frames xor MPP(Y_out)'})
            declared = 'Y readout of the output (compiler frame; test-only destructive harness)'
    else:
        declared = 'none (production has no terminal readout)'
    nt_idx = {q2i[q] for q in nt.data} | {q2i[t.measure] for t in nt.tiles}
    n_fixed_layers = fx['n_layers']
    newq = sfc._new_qubits(stream)

    def seg_q(layer: int) -> set[int]:
        if layer < n_fixed_layers:
            return nt_idx
        return newq

    if not noise:
        noisy = sfc.strip_fixed_noise(stream)
    elif variant == 'suffix_only_noise':
        noisy = sfc.apply_noise(sfc.strip_fixed_noise(stream), sfc.NOISE_P, seg_q)
    elif variant == 'prefix_only_noise':
        noisy = stream
    else:
        noisy = sfc.apply_noise(stream, sfc.NOISE_P, seg_q)
    n_inj_out = sum(1 for block in noisy.blocks for op in block if op.tag == sfc.INJECT_TAG)
    if getattr(prod, 'injected', 0) != len(inject) or n_inj_out != len(inject):
        raise ci.ToolError(f'injections requested {len(inject)}, placed {getattr(prod, "injected", 0)}, emitted {n_inj_out}')
    circ = sfc.stream_to_circuit(noisy, coords)
    i2k = {i: k for k, i in q2i.items()}
    roles = {'E_fin': {q2i[q] for q in final.data} | {q2i[t.measure] for t in final.tiles},
             'E_peak': {q2i[q] for q in (set(base.data) | cert.stage_qubits(conv['stages']) | cert.stage_qubits(norm['stages']))}
                       | {q2i[centres[p]] for s_ in conv['stages'] + list(norm['stages']) if s_['type'] == 'M' for p in s_['paulis'] if len(p) > 1},
             'N_T': nt_idx, 'seam': {q2i[q] for q in strip},
             'interface_ancillas': ({q2i[t.measure] for t in seam['merged'].tiles} - nt_idx - {q2i[q] for q in final.data}
                                    - {q2i[t.measure] for t in final.tiles}) if interface_built else set()}
    return {'dcolor': d, 'corner': c, 'circuit': circ, 'stream': prod.stream, 'noisy': noisy, 'prod': prod, 'q2i': q2i, 'coords': coords, 'i2k': i2k,
            'state': st, 'boundaries': prod.boundaries, 'segments': prod.segments, 'chain': chain, 'components': comp,
            'gmap': gmap, 'g_of': g_of, 'n_ic': n_ic, 'n_merged_meas': fx['n_merged_meas'], 'n_suffix_meas': fx['n_suffix_meas'],
            'interface_built': interface_built, 'harness': harness_rows, 'declared_observable': declared,
            'const_records': const_records, 'roles': roles, 'n_fixed_layers': n_fixed_layers,
            'stage_events': stage_events, 'nt_completions': list(nt_mem.completions),
            'input_generators': input_generators, 'logical_in': {'X': lx_in, 'Z': lz_in}, 'ref_pauli': rp, 'y_frame': y_frame,
            'terminal_mpp_count': sfc.count_terminal_mpp(prod.stream), 'layer_conflicts': sfc.layer_conflicts(prod.stream.blocks),
            'fallbacks': sched.fallbacks, 'cx_orders': len(sched.cx_orders), 'fixed': {k: v for k, v in fx.items() if k != 'stream'},
            # FORK outputs
            'mirror_states': mirror_states, 'mirror_calls': dict(trk.calls),
            'mirror_lost': [x for x in mir.lost if x not in st.lost]}


# ── tracker v2 ────────────────────────────────────────────────────────────

def _split(rel: tuple[int, int] | None, symmap: dict[int, int], n_glob: int) -> tuple[list[int], list[str]]:
    """Mirror relation -> (global production records, symbol names); ContractUnavailable for an unbound id."""
    if rel is None:
        raise ContractUnavailable('operator not in the tracked group')
    recs, syms = [], []
    for r in cert._bits(rel[0]):
        if r in SYMBOLS:
            syms.append(SYMBOLS[r])
        elif r >= sfc.SYM_BASE:
            if r not in symmap:
                raise ContractUnavailable(f'tracker id {r} never emitted')
            recs.append(symmap[r])
        elif r < n_glob:
            recs.append(r)
        else:
            raise ContractUnavailable(f'record {r} outside the production stream')
    return sorted(recs), sorted(syms)


def production_contract_v2(built: dict[str, Any], bounds: dict[str, int]) -> dict[str, Any]:
    """Tracker v2 of a fork build (see the module docstring)."""
    q2i, prod = built['q2i'], built['prod']
    final, nt = built['components']['norm']['final'], built['components']['nt']
    ms = built['mirror_states']
    n_glob = prod.stream.n_meas
    if n_glob >= S_BX:
        raise ci.ToolError('global records reach the symbolic REF_NT ids')
    t: dict[str, Any] = dict(cn.production_contract(built, bounds) or {})
    t.update({'version': 2, 'fork': FORK, 'interface_built': bool(built['interface_built']),
              'x_in': sorted(q2i[q] for q, _ in built['logical_in']['X']),
              'z_in': sorted(q2i[q] for q, _ in built['logical_in']['Z']), 'b_prep_layer': bounds['B_prep'],
              'syms': {}, 'unavailable': {}, 'mirror_lost': [str(x) for x in built['mirror_lost']],
              'source': 'fork production_symbolic_refs: mirror tracker relations (B_if copy, B_out copy)'})
    RP = sfc.REF_PROD
    ox, oz = [q for q, _ in final.logical_x], [q for q, _ in final.logical_z]
    nx, nz = [q for q, _ in nt.logical_x], [q for q, _ in nt.logical_z]
    queries = {'bif_x': ('B_if', 'X', [RP] + ox), 'bif_z': ('B_if', 'Z', [RP] + oz),
               'x_ref_out': ('B_out', 'X', [RP] + ox), 'o1': ('B_out', 'Z', [RP] + oz),
               'o2': ('B_out', 'Z', [REF_NT] + nz), 'o3': ('B_out', 'X', [RP, REF_NT] + ox + nx)}
    for key, (state, b, qs) in queries.items():
        mst = ms[state]
        try:
            recs, syms = _split(mst.relation(b, mst.mask(qs)), prod.symmap, n_glob)
        except ContractUnavailable as ex:
            t['unavailable'][key] = str(ex)
            continue
        t[f'{key}_records'] = recs
        t['syms'][key] = syms
    return t


def production_spec_v2(d: int, c: int, chain: dict[str, Any] | None = None, *, built: dict[str, Any] | None = None) -> cn.Spec:
    """The connection Spec of the fork build with tracker v2 (physical layers identical to the draft spec)."""
    from cultiv._outer import _production as prd
    built = built or build_production_symbolic(d, c, chain, harness=False, noise=False)
    lay = prd.layered(built)
    spec = cn.production_spec(d, c, chain, layered=lay, built=built)
    return dataclasses.replace(spec, tracker=production_contract_v2(built, lay['boundaries']))


# ── contract ──────────────────────────────────────────────────────────────

def _phase(prod: stim.PauliString, want: stim.PauliString) -> int:
    if prod == want:
        return 0
    if prod == -want:
        return 1
    raise cn.CertificateError('composed product is not the wanted Pauli up to a sign')


def contract_v2(spec: cn.Spec, c1: dict[str, Any], forge: dict[str, Any] | None = None) -> dict[str, Any]:
    """Contract relations (from tracker v2) against the derived relations of certificate ``c1`` (same spec).
    ``forge`` exists for the final-entry negative controls only."""
    forge = forge or {}
    t = spec.tracker or {}
    out: dict[str, Any] = {'present': t.get('version') == 2, 'section1': {}, 'section2': {}, 'problems': []}
    probs = out['problems']
    if t.get('version') != 2:
        probs.append('production_contract_unavailable: tracker v2 (fork production_symbolic_refs) missing')
        out['ok'] = False
        return out
    it = c1['_internal']
    har, P = it['har'], it['P']
    sig, hidx, n, a = har['sigma'], har['h_index'], har['n'], har['ref_a']
    hmask = cn._mask(har['h_records'])
    inv_sigma = {g: j for j, g in enumerate(sig)}
    subst ={'h_BX': 'h_BX', 'h_BZ': 'h_BZ'}
    if forge.get('ref_nt_coupling_tampered'):
        subst = {'h_BX': 'h_BZ', 'h_BZ': 'h_BX'}
    recs = {k[:-len('_records')]: list(v) for k, v in t.items() if k.endswith('_records') and isinstance(v, list)}
    syms = {k: list(v) for k, v in (t.get('syms') or {}).items()}
    if forge.get('o3_xn_record_deleted'):
        syms['o3'] = [s for s in syms.get('o3', []) if s != 'h_BX']
    if forge.get('o2_record_tampered') is not None:
        recs['o2'] = sorted(set(recs.get('o2', [])) ^ {forge['o2_record_tampered']})
    why: dict[str, str] = dict(t.get('unavailable') or {})

    def rel(key: str) -> int | None:
        if key not in recs:
            why.setdefault(key, 'relation not in tracker v2')
            return None
        if any(r < 0 or r >= len(sig) for r in recs[key]):
            why[key] = 'record not mapped to the stream'
            return None
        return cn._mask(sig[r] for r in recs[key]) ^ cn._mask(hidx[subst[s]] for s in syms.get(key, []))

    px = cn.pauli(n, [(a, 'X')] + [(q, 'X') for q in t['x_in']])
    pz = cn.pauli(n, [(a, 'Z')] + [(q, 'Z') for q in t['z_in']])
    bx0, rx0 = cn.harness_frame(spec, har, t['b_prep_layer'], px, cn.C_L['X'])
    bz0, rz0 = cn.harness_frame(spec, har, t['b_prep_layer'], pz, cn.C_L['Z'])
    out['B_prep_frames'] = {'X': bx0, 'Z': bz0}
    decl: dict[str, tuple[int, int] | None] = {}

    def put(L: str, b: int | None, *masks: int | None) -> None:
        if b is None or any(m is None for m in masks):
            decl[L] = None
            return
        r = 0
        for m in masks:
            r ^= m
        decl[L] = (b ^ (1 if forge.get('declared_sign_flipped') == L else 0), r)

    def compose(L: str, parts: Sequence[str]) -> None:
        if any(decl.get(x) is None for x in parts):
            decl[L] = None
            return
        prod_p = P[parts[0]]
        b, r = decl[parts[0]]
        for x in parts[1:]:
            prod_p = prod_p * P[x]
            b ^= decl[x][0]
            r ^= decl[x][1]
        decl[L] = (b ^ _phase(prod_p, P[L]) ^ (1 if forge.get('o_y_sign_forged') and L == 'O_Y' else 0), r)

    if bx0 is None or bz0 is None:
        probs.append('production_contract_unavailable: harness X_A X_in / Z_A Z_in frame at B_prep not found')
    put('X', bx0, rx0, rel('bif_x'))
    put('Z', bz0, rz0, rel('bif_z'))
    compose('Y', ('X', 'Z'))

    def check(section: str, L: str, circ: stim.Circuit | None, derived_b: int | None, derived_mask: int | None) -> None:
        d = decl.get(L)
        if d is None:
            out[section][L] = {'status': 'production_contract_unavailable'}
            probs.append(f'{L}: production_contract_unavailable ({dict(sorted(why.items()))})')
            return
        if circ is None or derived_b is None or derived_mask is None:
            out[section][L] = {'status': 'derived_relation_missing'}
            probs.append(f'{L}: derived relation missing in the certificate')
            return
        eq = cn.relations_equivalent(circ, P[L], (derived_b, derived_mask), d)
        out[section][L] = {'status': 'equivalent' if eq['equivalent'] else 'differs', 'equivalent': eq, 'b_contract': d[0],
                           'r_H': sorted(nm for nm, i in hidx.items() if (d[1] >> i) & 1),
                           'r_prod': sorted(inv_sigma.get(g, -1) for g in cn._list(d[1] & ~hmask)),
                           'n_production_records': bin(d[1] & ~hmask).count('1')}
        if not eq['equivalent']:
            probs.append(f'{L}: contract differs from the derived relation ({eq["reason"]})')

    s1, m1 = c1['section1'], it['masks1']
    for L in SECTION1:
        check('section1', L, it['circuit1'], s1.get(L, {}).get('b'), m1.get(L))
    if spec.interface.get('built', True):
        put('O1', bz0, rz0, rel('o1'))
        put('O2', 0, rel('o2'))
        put('O3', bx0, rx0, rel('o3'))
        put('ZZ', 0, rel('zz'))
        compose('O4', ('O1', 'O2', 'ZZ'))
        compose('O_Y', ('O1', 'O2', 'O3'))
        s2, m2 = c1['section2'], it['masks2']
        for L in SECTION2:
            check('section2', L, it['circuit2'], s2.get(L, {}).get('b'), m2.get(L))
    else:
        out['section2'] = {'not_applicable': 'IF-3 not built'}
        probs.append('section 2 not_applicable (IF-3 not built): the B_out contract does not exist, contract not ok')
    out['unavailable'] = {k: why[k] for k in sorted(why)}
    out['ok'] = derive_contract_ok(out)
    return out


def derive_contract_ok(con: dict[str, Any]) -> bool:
    rows = [r for sec in ('section1', 'section2') for r in con.get(sec, {}).values() if isinstance(r, dict)]
    return bool(con.get('present') and not con.get('problems') and set(con.get('section1', {})) == set(SECTION1)
                and set(con.get('section2', {})) == set(SECTION2)
                and all(r.get('status') == 'equivalent' and (r.get('equivalent') or {}).get('equivalent') is True for r in rows))


def certificate_v2(spec: cn.Spec, *, base: dict[str, Any] | None = None, forge: dict[str, Any] | None = None,
                   cross: bool = True) -> dict[str, Any]:
    """Final entry: ``certificate`` (two sections, harness rows, composition) and ``contract_v2``.  ``base`` is the
    certificate of the same spec (reused for contract-only negative controls)."""
    c1 = base if base is not None else cn.certificate(spec, cross=cross)
    con = contract_v2(spec, c1, forge)
    out = dict(c1)
    out['production_contract_v2'] = con
    out['problems'] = list(c1['problems']) + [f'contract_v2: {p}' for p in con['problems']]
    out['ok'] = bool(c1['ok'] and con['ok'])
    return out


# ── final-entry negative controls ─────────────────────────────────────────

def insert_logical_xz(spec: cn.Spec) -> cn.Spec:
    """Logical X_out and Z_out appended to the last layer before B_conv (B_if without B_conv); boundaries,
    records, annotations and the tracker unchanged."""
    at = spec.boundaries.get('B_conv', spec.boundaries['B_if']) - 1
    layers = [list(L) for L in spec.layers]
    layers[at] = layers[at] + [stim.CircuitInstruction('X', [stim.GateTarget(q) for q in spec.out_x]),
                               stim.CircuitInstruction('Z', [stim.GateTarget(q) for q in spec.out_z])]
    return dataclasses.replace(spec, name=f'{spec.name}_logical_xz_at_b_conv', layers=layers)


def _informative(circ: stim.Circuit, sig: Sequence[int], recs: Sequence[int]) -> int | None:
    """A production record whose value is not fixed on its own (toggling it must change the relation)."""
    nq = circ.num_qubits
    for r in reversed(list(recs)):
        if 0 <= r < len(sig) and sig[r] < circ.num_measurements and ef.exact_sign_bit(circ, stim.PauliString(nq), [sig[r]]) is None:
            return r
    return None


def final_entry_negatives(spec: cn.Spec, base: dict[str, Any]) -> dict[str, Any]:
    """The six final-entry negative controls through ``certificate_v2`` with the contract (tracker v2) fixed.
    A rejection must come from the contract (``contract_v2:`` problem)."""
    rows: dict[str, Any] = {}

    def rejected(cv2: dict[str, Any]) -> bool:
        return (not cv2['ok']) and any(p.startswith('contract_v2:') for p in cv2['problems'])

    rows['logical_xz_inserted_at_b_conv'] = rejected(certificate_v2(insert_logical_xz(spec)))
    rows['declared_sign_flipped'] = rejected(certificate_v2(spec, base=base, forge={'declared_sign_flipped': 'X'}))
    t = spec.tracker or {}
    it = base['_internal']
    if spec.interface.get('built', True) and it.get('circuit2') is not None:
        sig = it['har']['sigma']
        cand = [r for r in t.get('o2_records', []) if r >= 0]
        r = _informative(it['circuit2'], sig, cand)
        if r is None:
            r = _informative(it['circuit2'], sig, [x for x in t.get('zz_records', []) + t.get('o3_records', []) if x >= 0])
        rows['o2_record_tampered'] = 'not_applicable_no_informative_record' if r is None else \
            rejected(certificate_v2(spec, base=base, forge={'o2_record_tampered': r}))
        rows['ref_nt_coupling_tampered'] = rejected(certificate_v2(spec, base=base, forge={'ref_nt_coupling_tampered': True}))
        rows['o3_xn_record_deleted'] = rejected(certificate_v2(spec, base=base, forge={'o3_xn_record_deleted': True})) \
            if 'h_BX' in (t.get('syms') or {}).get('o3', []) else 'not_applicable_no_x_n_record'
        rows['o_y_sign_forged'] = rejected(certificate_v2(spec, base=base, forge={'o_y_sign_forged': True}))
    else:
        for k in ('o2_record_tampered', 'ref_nt_coupling_tampered', 'o3_xn_record_deleted', 'o_y_sign_forged'):
            rows[k] = 'not_applicable_no_IF3'
    return {'rows': rows, 'misses': [k for k, v in rows.items() if v is False]}


# ── stored payloads ───────────────────────────────────────────────────────

CONNECTION_KIND = 'connection'
SELECTION_KIND = 'selection'
K_RANGE = tuple(range(7))


def payload(cv2: dict[str, Any], negatives: dict[str, Any] | None = None, chain: dict[str, Any] | None = None) -> dict[str, Any]:
    out = {'ok': cv2['ok'], 'problems': list(cv2['problems']), 'certificate_ok': not [p for p in cv2['problems'] if not p.startswith('contract_v2:')],
           'production_contract_v2': cn.public(cv2['production_contract_v2'])}
    if negatives is not None:
        out['contract_negatives'] = negatives
    if chain is not None:
        out['chain'] = dict(chain)
    return out


def contract_digest(p: dict[str, Any]) -> dict[str, Any]:
    """Content compared between a stored payload and its recomputation: verdicts, problems and, per relation, the
    status, contract sign, harness part and production records."""
    con = p.get('production_contract_v2') or {}
    rows = {sec: {L: ({k: r.get(k) for k in ('status', 'b_contract', 'r_H', 'r_prod')} if isinstance(r, dict) else r)
                  for L, r in sorted((con.get(sec) or {}).items())} for sec in ('section1', 'section2')}
    return {'ok': p.get('ok'), 'certificate_ok': p.get('certificate_ok'), 'contract_ok': con.get('ok'), 'rows': rows,
            'problems': sorted(p.get('problems') or [])}


def content_problems(tag: str, stored: dict[str, Any], fresh: dict[str, Any]) -> list[str]:
    """Stored contract vs the recomputation from the current circuit and tracker (catches content forged with its
    flags kept and re-hashed)."""
    a, b = contract_digest(stored), contract_digest(fresh)
    if a == b:
        return []
    where = next(k for k in a if a[k] != b[k])
    if where == 'rows':
        where = next(f'{sec} {L}' for sec in a['rows'] for L in set(a['rows'][sec]) | set(b['rows'][sec])
                     if a['rows'][sec].get(L) != b['rows'][sec].get(L))
    return [f'{tag}: stored contract differs from the recomputation at {where}']


def negatives_problems(tag: str, n: dict[str, Any] | None) -> list[str]:
    """Exactly the six final-entry negatives, each rejected (True); missing / empty / not applicable fail."""
    if not n:
        return [f'{tag}: final-entry negatives missing']
    rows = n.get('rows') or {}
    probs = []
    for x in NEGATIVES:
        v = rows.get(x)
        if x not in rows:
            probs.append(f'{tag}: final-entry negative {x} missing')
        elif isinstance(v, str):
            probs.append(f'{tag}: final-entry negative {x} not applicable ({v})')
        elif v is not True:
            probs.append(f'{tag}: final-entry negative {x} not rejected')
    extra = sorted(set(rows) - set(NEGATIVES))
    if extra:
        probs.append(f'{tag}: unexpected negative rows {extra}')
    if sorted(n.get('misses') or []) != sorted(k for k, v in rows.items() if v is False):
        probs.append(f'{tag}: stored negative misses differ from the rows')
    return probs


def connection_key(d: int, c: int, k: int) -> dict[str, int]:
    return {'d': d, 'c': c, 'attempts': k}


def selection_chain_ref(selection_digest: str) -> str:
    return f'selection:{selection_digest}'


def _chain_id(ch: dict[str, Any] | None) -> tuple:
    """Every chain field the production builder consumes (``chain_components``: cid -> conversion, rid ->
    normalisation, e_v_star -> N_T, band -> seam band)."""
    ch = ch or {}
    return (ch.get('cid'), ch.get('rid'), ch.get('e_v_star'), None if ch.get('band') is None else list(ch['band']))


def bundle_chain(bundle: dict[str, Any], c: int) -> tuple[dict[str, Any] | None, str | None]:
    """The buildable chain of corner c of a selection bundle, by the draft rule of ``chain_for_cell``
    (``_surface_finish_circuit.py``: e_v_star = (dimension height) - 15), or (None, reason)."""
    chains = bundle.get('chains') or {}
    ch = chains.get(c, chains.get(str(c)))
    if ch is None:
        return None, 'selected bundle has no chain for this corner'
    dim = dimension_wh(bundle.get('dimension'))
    if dim is None:
        return None, f"bundle dimension {bundle.get('dimension')!r} does not define e_v_star"
    if ch.get('dimension') is not None and dimension_wh(ch['dimension']) != dim:
        return None, f"chain dimension {ch.get('dimension')} differs from the bundle dimension {bundle.get('dimension')}"
    return {'cid': ch['cid'], 'rid': ch['rid'], 'band': ch.get('band'), 'e_v_star': dim[1] - 15, 'source': 'conditional_bundle'}, None


def dimension_wh(x: Any) -> tuple[int, int] | None:
    """Canonical (w, h) of a dimension: the bundle key 'WxH' (``conditional_bundle``) or the chain's [w, h]
    (``evaluate_chain`` stores ``list(dimension)``); None if malformed."""
    try:
        if isinstance(x, str):
            w, h = x.split('x')
        else:
            w, h = x
        return int(w), int(h)
    except (TypeError, ValueError):
        return None


def chain_cache_key(d: int, c: int, chain: dict[str, Any]) -> tuple:
    return (d, c, json.dumps({k: chain.get(k) for k in ('cid', 'rid', 'e_v_star', 'band')}, sort_keys=True, default=str))


def required_items(selections: dict[int, dict[str, Any] | None]) -> tuple[list[dict[str, Any]], list[str]]:
    """Every contract the acceptance needs: the evaluation chain all8 x k = 0..6 and the selected (C_full-conditional)
    chain of the CURRENT selection record of each dcolor x 4 corners x k.  ``selections``: d -> {'digest': upstream
    digest of the current selection record, 'payload': its payload} or None.  A missing selection / bundle / chain is
    a problem, never an empty requirement."""
    from cultiv._outer import CELLS, CORNERS, DCOLORS
    items = [{'chain_ref': 'evaluation', 'd': d, 'c': c, 'k': k, 'input_digests': {}, 'chain': None}
             for d, c in CELLS for k in K_RANGE]
    probs = []
    for d in DCOLORS:
        sel = selections.get(d)
        if sel is None:
            probs.append(f'd{d}: no current selection record: selected-chain contracts (4 corners x k = 0..6) not generated')
            continue
        sp = sel.get('payload') or {}
        bundle, sd = sp.get('bundle'), sp.get('selection_digest')
        if not bundle or not sd:
            probs.append(f'd{d}: the current selection has no C_full-conditional bundle: no selected chain to certify')
            continue
        for c in CORNERS:
            ch, why = bundle_chain(bundle, c)
            if ch is None:
                probs.append(f'd{d} c{c}: {why}')
                continue
            items += [{'chain_ref': selection_chain_ref(sd), 'd': d, 'c': c, 'k': k, 'input_digests': {'selection': sel['digest']},
                       'chain': ch} for k in K_RANGE]
    return items, probs


def evidence_problems(items: Sequence[dict[str, Any]], lookup, *, evaluation_chain=None, recompute=None) -> tuple[list[str], list[str]]:
    """(certificate problems, negative-control problems) of the required contracts.  ``lookup(item)`` returns the
    payload of the record with exactly the item's current identity or None; ``recompute(item, chain)`` the fresh
    payload from the current circuit and tracker of the REQUIRED chain (never the stored one)."""
    cert_p, neg_p = [], []
    for it in items:
        d, c, k = it['d'], it['c'], it['k']
        tag = f"d{d} c{c} k{k} [{it['chain_ref'][:24]}]"
        try:
            p = lookup(it)
        except Exception as ex:                         # an unverifiable record is never a pass
            p = None
            cert_p.append(f'{tag}: stored record does not verify: {type(ex).__name__}: {ex}')
        else:
            if p is None or 'production_contract_v2' not in p:
                cert_p.append(f'{tag}: REF_NT production contract (B_if X/Z/Y, B_out O1-O4 / ZZ / O_Y) not generated')
        if p is None or 'production_contract_v2' not in p:
            if k == 0:
                neg_p.append(f'{tag}: final-entry negatives not run')
            continue
        want = it['chain'] if it['chain'] is not None else (evaluation_chain(d, c) if evaluation_chain else None)
        if want is None or _chain_id(p.get('chain')) != _chain_id(want):
            cert_p.append(f'{tag}: stored chain differs from the required chain')
        cert_p += stored_problems(tag, p)
        if not p['ok']:
            cert_p.append(f'{tag}: certificate_v2 fails: {p["problems"][:3]}')
        if recompute is not None and want is not None:
            cert_p += content_problems(tag, p, recompute(it, want))
        if k == 0:
            neg_p += negatives_problems(tag, p.get('contract_negatives'))
    return cert_p, neg_p


SELECTION_INPUT_KIND = 'dimension'       # the selection of dcolor d is derived from the dimension records of d


def resolved_records(envs: Sequence[dict[str, Any]], fp_of) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """``_provenance.resolved_records`` (the one currency rule shared with the generator view)."""
    from cultiv._outer import _provenance as pv
    return pv.resolved_records(envs, fp_of)


def selection_input_digests(current: dict[str, dict[str, Any]], d: int) -> dict[str, str]:
    """The input digests the CURRENT selection of dcolor d must name: every current dimension record of d."""
    return {f"{SELECTION_INPUT_KIND}:{json.dumps(e['key'], sort_keys=True)}": dg for dg, e in sorted(current.items())
            if e['kind'] == SELECTION_INPUT_KIND and e['key'].get('d') == d}


def resolve_selections(envs: Sequence[dict[str, Any]], fp_of) -> tuple[dict[int, dict[str, Any] | None], list[str]]:
    """The selection of each dcolor whose identity is exactly the one expected now: current selection sources AND
    input digests equal to the current dimension records of d.  A selection derived from older dimension inputs is
    not current (kept on disk, not used); no current dimension input -> no selection."""
    from cultiv._outer import DCOLORS
    current, probs = resolved_records(envs, fp_of)
    out: dict[int, dict[str, Any] | None] = {}
    for d in DCOLORS:
        want = selection_input_digests(current, d)
        out[d] = None
        if not want:
            probs.append(f'd{d}: no current {SELECTION_INPUT_KIND} records: the current selection cannot be derived')
            continue
        hit = [(dg, e) for dg, e in current.items() if e['kind'] == SELECTION_KIND and e['key'] == {'d': d}
               and e['chain_ref'] == 'evaluation' and e['input_digests'] == want]
        if len(hit) == 1:
            out[d] = {'digest': hit[0][0], 'payload': hit[0][1]['payload']}
    return out, probs


def current_selections(store) -> tuple[dict[int, dict[str, Any] | None], list[str]]:
    """``resolve_selections`` over the verified records of the store with the current kind fingerprints."""
    return resolve_selections(store.records(), store.kind_fp)


def store_lookup(store):
    """Lookup by the exact current identity (kind fingerprint, input digests, chain_ref): a record of older sources
    or older inputs has another name and is not found (it stays on disk as superseded)."""
    def lookup(it: dict[str, Any]) -> dict[str, Any] | None:
        ident = store.identity(CONNECTION_KIND, connection_key(it['d'], it['c'], it['k']), it['input_digests'], it['chain_ref'])
        path = store.dir / store.name(ident)
        if not path.exists():
            return None
        return store.checked(path, ident)['payload']
    return lookup


def recompute_payload(d: int, c: int, k: int, chain: dict[str, Any], cache: dict | None = None) -> dict[str, Any]:
    """certificate_v2 payload of (d, c, chain) at retry k from the current fork build (no negatives)."""
    from cultiv._outer import _retry
    cache = {} if cache is None else cache
    key = chain_cache_key(d, c, chain)
    if key not in cache:
        built = build_production_symbolic(d, c, chain, harness=False, noise=False)
        cache[key] = (production_spec_v2(d, c, chain, built=built), frozenset(built['roles']['N_T']))
    spec, nt = cache[key]
    s, _ = _retry.retry_spec(spec, k, nt)
    return payload(certificate_v2(s), chain=chain)


def stored_problems(tag: str, p: dict[str, Any]) -> list[str]:
    """A stored contract payload re-derived from its own rows (no recomputation): the ok flags must follow from
    the rows and problems, so a forged flag (re-hashed after tampering) is rejected.  Forged CONTENT with consistent
    flags is caught only by ``content_problems`` (recomputation)."""
    probs = []
    con = p.get('production_contract_v2') or {}
    if bool(con.get('ok')) != derive_contract_ok(con):
        probs.append(f'{tag}: stored contract ok flag differs from its rows')
    if bool(p.get('ok')) != (bool(p.get('certificate_ok')) and derive_contract_ok(con) and not p.get('problems')):
        probs.append(f'{tag}: stored certificate_v2 ok flag differs from its parts')
    for sec in ('section1', 'section2'):
        for L, r in (con.get(sec) or {}).items():
            if isinstance(r, dict) and 'equivalent' in r and (r['status'] == 'equivalent') != bool(r['equivalent'].get('equivalent')):
                probs.append(f'{tag}: {sec} {L} status differs from its equivalence')
    neg = p.get('contract_negatives')
    if neg is not None and [k for k, v in neg.get('rows', {}).items() if v is False] != list(neg.get('misses', [])):
        probs.append(f'{tag}: stored negative misses differ from the rows')
    return probs


# ── toy fixtures ──────────────────────────────────────────────────────────

_TOY_CONTRACT = {     # hand-derived tracker v2 of the toy productions (cn.toy_spec): REF_PROD frames per body
    'identity': {'bif_x': [], 'bif_z': []},
    'teleport': {'bif_x': [1], 'bif_z': [2]},
    'y_double': {'bif_x': [1], 'bif_z': [1]},
}


def toy_spec_v2(kind: str) -> cn.Spec:
    """``_connection.toy_spec`` (IF-3 = MPP Z_out Z_N, N_T = qubit 2 idle) with its tracker v2: B_prep = B_open,
    O1 = REF_PROD Z_out (unchanged by IF-3), O2 = REF_NT Z_N = h_BZ, O3 = REF_PROD X_out xor h_BX."""
    s = cn.toy_spec(kind)
    tc = _TOY_CONTRACT[kind]
    t = dict(s.tracker)
    t.update({'version': 2, 'fork': 'toy', 'x_in': [0], 'z_in': [0], 'interface_built': True,
              'bif_x_records': list(tc['bif_x']), 'bif_z_records': list(tc['bif_z']), 'o1_records': list(tc['bif_z']),
              'o2_records': [], 'o3_records': list(tc['bif_x']),
              'syms': {'bif_x': [], 'bif_z': [], 'o1': [], 'o2': ['h_BZ'], 'o3': ['h_BX']}, 'unavailable': {}})
    return dataclasses.replace(s, tracker=t, boundaries={**s.boundaries, 'B_conv': s.boundaries['B_if']})


def toy_fixtures() -> dict[str, Any]:
    rows: dict[str, Any] = {}
    neg: dict[str, Any] = {}
    for kind in _TOY_CONTRACT:
        spec = toy_spec_v2(kind)
        base = cn.certificate(spec)
        cv2 = certificate_v2(spec, base=base)
        rows[kind] = {'ok': cv2['ok'], 'contract_ok': cv2['production_contract_v2']['ok'], 'problems': cv2['problems'][:5]}
        if kind != 'identity':
            continue
        n = final_entry_negatives(spec, base)
        neg = dict(n['rows'])
        # wrong contracts (each must be rejected): the X / Z REF_PROD frames swapped, O2 without the REF_NT symbol
        t = dict(spec.tracker)
        tp = toy_spec_v2('teleport')
        bad = dict(tp.tracker, bif_x_records=tp.tracker['bif_z_records'], bif_z_records=tp.tracker['bif_x_records'])
        neg['contract_x_z_frames_swapped'] = not certificate_v2(dataclasses.replace(tp, tracker=bad))['ok']
        bad = dict(t, syms={**t['syms'], 'o2': []})
        neg['contract_o2_without_ref_nt'] = not certificate_v2(dataclasses.replace(spec, tracker=bad), base=base)['ok']
        neg['tracker_v1_only'] = not certificate_v2(cn.toy_spec('identity'))['ok']
        # stored-payload forgery: a differing row with the ok flags kept (and re-hashed) must be rejected
        p = payload(cv2, n)
        p['production_contract_v2']['section2']['O3']['status'] = 'differs'
        neg['stored_flag_forgery'] = bool(stored_problems('toy', p))
        neg['stored_genuine_accepted'] = not stored_problems('toy', payload(cv2, n))
        # content forgery with every flag kept (b_contract / r_H / r_prod changed, re-hashed): only the recomputation
        # catches it
        fresh = payload(certificate_v2(spec))
        for name, (sec, L, field, val) in {
                'stored_b_contract_forgery': ('section1', 'X', 'b_contract', 1 ^ (cv2['production_contract_v2']['section1']['X']['b_contract'] or 0)),
                'stored_r_h_forgery': ('section2', 'O2', 'r_H', ['h_BX']),
                'stored_r_prod_forgery': ('section1', 'Z', 'r_prod', [0])}.items():
            f = payload(cv2, n)
            f['production_contract_v2'][sec][L][field] = val
            neg[name] = bool(content_problems('toy', f, fresh)) and not stored_problems('toy', f)
        neg['stored_genuine_matches_recomputation'] = not content_problems('toy', payload(cv2, n), fresh)
        neg['genuine_negatives_complete'] = not negatives_problems('toy', n)
    return {'rows': rows, 'negatives': neg, 'positives_ok': all(r['ok'] for r in rows.values()),
            'misses': [k for k, v in neg.items() if v is False]}


# ── fork faithfulness ─────────────────────────────────────────────────────

def fork_identity(d: int, c: int, chain: dict[str, Any] | None = None) -> dict[str, Any]:
    """Draft vs fork build (noisy production): stream ops, noisy circuit with annotations, noiseless circuit,
    boundaries / segments and the draft tracker's contract relations must be identical."""
    chain = chain or sfc.default_chain(d, c)
    dr = sfc.build_production(d, c, chain, harness=False, noise=True)
    fk = build_production_symbolic(d, c, chain, harness=False, noise=True)
    quiet = lambda b: str(sfc.stream_to_circuit(sfc.strip_fixed_noise(b['stream']), b['coords']))
    diffs = []
    if dr['stream'].blocks != fk['stream'].blocks:
        diffs.append('stream ops')
    if str(dr['circuit']) != str(fk['circuit']):
        diffs.append('noisy circuit / annotations')
    if quiet(dr) != quiet(fk):
        diffs.append('noiseless circuit')
    if dr['boundaries'] != fk['boundaries'] or dr['segments'] != fk['segments']:
        diffs.append('boundaries / segments')
    if dr['interface_built'] != fk['interface_built']:
        diffs.append('interface_built')
    from cultiv._outer import _production as prd
    bd = prd.layered(dr)['boundaries']
    if cn.production_contract(dr, bd) != cn.production_contract(fk, bd):
        diffs.append('draft tracker relations')
    return {'diffs': diffs, 'interface_built': fk['interface_built'], 'mirror_calls': fk['mirror_calls'],
            'mirror_lost': [str(x) for x in fk['mirror_lost']], 'n_records': fk['stream'].n_meas}
