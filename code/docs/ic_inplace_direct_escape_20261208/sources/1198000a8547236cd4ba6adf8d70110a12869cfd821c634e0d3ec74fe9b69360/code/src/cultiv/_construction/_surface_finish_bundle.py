"""Bundle search over common finished dimensions (plan-26 section 2, R2 / R8 / R9 integration).

For one dcolor and every finished dimension ``(W, H)`` in the objective order, every winner's chains
``(conversion candidate, normalisation candidate, typed seam)`` are evaluated in the order (rounds, peak
active qubits) until one chain is certified: C_pre (H_conv at B_prep -> conversion -> normalisation ->
syndrome-closure endpoint) exact / certified >= 15 for X and Z, the conditional identity certificate,
C_full (N_T Choi at t = 0, its memory through the actual production layer count, block Choi at B_prep,
conversion / normalisation and the N_T rounds in production event order, strip RX, d_merge rounds of the
merged code, strip MX, post rounds) for all six N_T phases, the ZZ-instrument certificate, the output-patch
properties and the occupancy rules.  C_full acceptance under the approved P2 is
``approved_p2_async_mapping_unresolved`` (``_surface_finish_timeline``): the D-glob / D-code values are
diagnostics, so no chain is certified (and none fails on C_full) until that mapping is decided.  A
dimension is ``adopted`` when all four winners have a certified chain (same N_T, same declared instrument),
``failed`` when some winner has every chain eliminated, else ``unresolved``.  Minimality holds only if every
smaller dimension is ``failed`` (``common_size_table``).

Chain elimination (E0-E3, every basis evaluated on the chain's ACTUAL target; defect D4)
---------------------------------------------------------------------------------------
E0 construction invalid (R14 conversion; no constructible normalisation of the actual target), E1 exact
information loss of the conversion (window terminal not deterministic AND the exact Choi identity
certificate says ``information_loss``; no later stage restores lost information -- data processing), E2 the
conversion's verified witness re-injected into this chain's actual C_pre body (identical prefix, no
detector, observable flipped), E3 a normalisation step below the static requirement (part of the actual
target's candidate filter), or a verified failure of the evaluated chain.  The representative-target ROT
summary and the former "propagation certificate" are not elimination bases (report only / removed).  A
chain without such evidence stays ``unresolved`` and never counts towards ``failed`` or minimality.
"""

from __future__ import annotations

import functools
import time
from typing import Any, Iterable, Sequence

from cultiv import _packed_contract as pc
from cultiv._construction import _common_interface as ci
from cultiv._construction import _packed_certification as cert
from cultiv._construction import _pheno_window as pw
from cultiv._construction import _surface_finish as sf
from cultiv._construction import _surface_finish_interface as sfi
from cultiv._construction import _surface_finish_normalise as sfn
from cultiv._construction import _surface_finish_output as sfo

REQUIRED = sf.REQUIRED
MAINTENANCE_ROUNDS = 2
PROGRESS_NAME = 'surface_finish_progress.jsonl'


def progress(event: str, **fields: Any) -> None:
    """Non-scientific progress line appended to ``surface_finish_progress.jsonl`` next to ``COLLAB_METRICS_FILE``
    (never inside the closed artifact inventory SF_DIR; never read by any judgement).  No-op without the
    environment variable."""
    import json
    import os
    from pathlib import Path
    path = os.environ.get('COLLAB_METRICS_FILE')
    if not path:
        return
    p = Path(path).with_name(PROGRESS_NAME)
    from cultiv import _surface_finish_artifacts as sfa
    if p.resolve().parent == sfa.SF_DIR.resolve():
        return
    line = json.dumps({'event': event, 'time': round(time.time(), 1), 'pid': os.getpid(), **fields}, default=str)
    with open(p, 'a') as f:
        f.write(line + '\n')


# ── inputs ────────────────────────────────────────────────────────────────

def cell_rows(d: int, c: int) -> list[dict[str, Any]]:
    from cultiv import _surface_finish_artifacts as sfa
    return list(sfa.read_data(sfa.cell_name(d, c))['candidates'])


def occupied_sites(nt: ci.Code, strip: Iterable[tuple]) -> set:
    """Sites reserved by the fixed neighbour and the seam strip (data, tile centres, boundary slot centres)."""
    out = set(nt.data) | {t.measure for t in nt.tiles if t.measure is not None} | set(strip)
    u0, u1, v0, v1 = nt.rect
    out |= {(u + .5, v + .5) for u in range(u0 - 1, u1 + 1) for v in range(v0 - 1, v1 + 1)}
    return out


def normalisation_candidates(d: int, c: int, target: ci.Code, nt: ci.Code, strip: Iterable[tuple], *,
                             p1: bool = True) -> dict[str, Any]:
    """c0 (standard): the identity (no normalisation).  Exchanged winners: every ROT candidate of the plan's
    domain that constructs (D1) and does not intersect N_T / gap / seam, ordered by (stages, new qubits).
    ``p1=False`` skips the per-step static distance filter (E3); callers then apply it per candidate
    (``candidate_p1``) only where it decides the chain."""
    col, side = pc.corner_type(c)
    if side == 'standard':
        return {'kind': 'identity', 'candidates': [{'rid': 'identity', 'stages': [], 'steps': [], 'final': target, 'n_new': 0}],
                'domain': {'D0': 1, 'D1_valid': 1}}
    occ = occupied_sites(nt, strip)
    rejections: dict[str, int] = {}
    per_variant: dict[str, dict[str, int]] = {}
    constructed = []
    for rid in sfn.rot_ids():
        seg = sfn.rot_segments(target, rid, occupied=occ)
        pv = per_variant.setdefault(','.join(rid[2]), {})
        pv[seg['status']] = pv.get(seg['status'], 0) + 1
        if seg['status'] != 'constructed':
            key = f"{seg['status']}:{str(seg.get('reason', ''))[:48]}"
            rejections[key] = rejections.get(key, 0) + 1
            continue
        constructed.append(seg)
    # D2: rotation ids with an identical operation list (stage SHA) are one candidate (``dedup_of``)
    kept, dedup_of = sfn.dedup_by_stage_sha(constructed)
    cands = []
    p1_failed: list[dict[str, Any]] = []
    for seg in kept:
        cand = {'rid': seg['rid'], 'stages': seg['stages'], 'steps': seg['steps'], 'final': seg['final'], 'n_new': seg['n_new'],
                'workspace': seg['workspace'], 'schedule': seg['schedule'], 'stage_sha': seg['stage_sha'], 'p1_steps': None}
        # P1 per step (exact static distances of every intermediate code): a step below the requirement is a
        # verified static failure of the deformation ("BR_E step distance < 15 -> deformation failed")
        p1r = candidate_p1(cand) if p1 else None
        if p1r is not None and not p1r['all_exact_ge_required']:
            p1_failed.append({'rid': seg['rid'], 'min_dX': min((r.get('dX') or 0) for r in p1r['rows']),
                              'min_dZ': min((r.get('dZ') or 0) for r in p1r['rows']), 'steps': len(p1r['rows'])})
            rejections['p1_step_distance_below_required'] = rejections.get('p1_step_distance_below_required', 0) + 1
            continue
        cands.append(cand)
    cands.sort(key=lambda x: (len(x['stages']), x['n_new'], x['rid']))
    return {'kind': 'ROT', 'candidates': cands,
            'domain': {'D0': len(sfn.rot_ids()), 'D0_formula': sfn.D0_FORMULA, 'D1_valid': len(constructed),
                       'D1_per_variant': per_variant, 'D2_distinct': len(kept), 'dedup_of': dedup_of,
                       'D2_p1_pass': len(cands) if p1 else None, 'p1_filter': 'applied' if p1 else 'deferred_per_candidate',
                       'rejections': rejections, 'p1_failed': p1_failed[:16], 'n_p1_failed': len(p1_failed)}}


# P1 (per-step exact static distances) cache keyed by the full stage SHA of the rotation (operation list,
# per-step codes, final code): equal keys <=> identical deformations, so the odd rule (and every other
# rotation-id component that changes the operations) is part of the key
_P1_CACHE: dict[str, dict[str, Any]] = {}


def p1_cache_key(norm: dict[str, Any]) -> str:
    return norm.get('stage_sha') or ('identity' if not norm.get('steps') else sfn.stage_sha(norm))


def candidate_p1(norm: dict[str, Any]) -> dict[str, Any]:
    """E3 for one normalisation candidate (identity: no steps, passes)."""
    if norm.get('p1_steps') is None:
        if not norm.get('steps'):
            norm['p1_steps'] = {'rows': [], 'all_exact_ge_required': True, 'required': REQUIRED}
        else:
            key = p1_cache_key(norm)
            if key not in _P1_CACHE:
                _P1_CACHE[key] = sfn.step_static_distances(norm['steps'], required=REQUIRED)
            norm['p1_steps'] = _P1_CACHE[key]
    return norm['p1_steps']


def seam_candidate(final: ci.Code, nt: ci.Code) -> dict[str, Any]:
    reg = sfi.seam_region(final, nt)
    fam = sfi.typed_seam_family(final, nt, required=REQUIRED)
    out = {'gap': reg['gap'], 'strip': reg['sites'], 'family': {k: v for k, v in fam.items() if k != 'rows'},
           'rows': [{'band': r['band'], 'd1': r['d1'], 'p1': r.get('p1'), 'p1_ok': r['p1_ok']} for r in fam['rows']]}
    if fam['selected_band'] is None:
        out['status'] = 'no_seam'
        return out
    out['status'] = 'ok'
    out['band'] = fam['selected_band']
    out['merged'] = sfi.merged_code(final, nt, fam['selected_band'])
    return out


# ── chain evaluation ─────────────────────────────────────────────────────

def _obs_digest(ev: dict[str, Any]) -> dict[str, Any]:
    return {k: {kk: v.get(kk) for kk in ('status', 'value', 'L', 'U', 'passes', 'method')} for k, v in ev.get('observables', {}).items()}


def chain_stages(conv: dict[str, Any], norm: dict[str, Any]) -> list[dict[str, Any]]:
    return list(conv['stages']) + list(norm['stages'])


def evaluate_chain(d: int, c: int, conv: dict[str, Any], norm: dict[str, Any], nt: ci.Code, seam: dict[str, Any],
                   time_map: sfi.TimeMap, *, dimension: tuple[int, int], required: int = REQUIRED,
                   merge_rounds: int = sfi.D_MERGE) -> dict[str, Any]:
    t0 = time.time()
    base, target = conv['base'], conv['target']
    final = norm['final']
    stages = chain_stages(conv, norm)
    out: dict[str, Any] = {'cid': conv['cid'], 'rid': norm['rid'], 'band': seam.get('band'), 'dimension': list(dimension),
                           'n_stages': len(stages), 'rounds': sum(1 for s in stages if s.get('round') is not None),
                           'final_rect': list(final.rect)}
    reasons: list[str] = []
    # C_pre
    prog = [pw.prep(base, [(cert.REF, base.logical_x, base.logical_z)], 'H_conv@B_prep'), pw.body(list(conv['stages']), 'conv')]
    if norm['stages']:
        prog.append(pw.body(list(norm['stages']), 'norm'))
    term = [('X', pw.ref_pauli(cert.REF, 'X', final.logical_x)), ('Z', pw.ref_pauli(cert.REF, 'Z', final.logical_z))]
    pre = pw.evaluate(prog, final_codes=[final], terminal=term, required=required, both_endpoints=True, search=False)
    out['C_pre'] = {'status': pre.get('status'), 'observables': _obs_digest(pre), 'all_pass': pre.get('all_pass'),
                    'logical_only': pre.get('logical_only'), 'noiseless_zero': pre.get('noiseless_zero'),
                    'summary': {k: v for k, v in pre.get('summary', {}).items() if k in ('n_records', 'n_detectors', 'n_end_detectors', 'n_slices')}}
    if pre.get('status') != 'ok':
        reasons.append(f"C_pre:{pre.get('status')}")
    elif not pre.get('all_pass'):
        reasons.append('C_pre:protection')
    # identity certificate (conversion + normalisation)
    try:
        built = cert.run_window(base, stages, final, noise=None)
        idr = cert.analyse_window(built, None, verify=False, with_m3=True)
        out['identity'] = {'status': idr.get('status'), 'classification': idr.get('classification'), 'C': idr.get('C'),
                           'S_R': idr.get('S_R'), 'G_tool_ok': idr.get('G_tool', {}).get('ok'),
                           'frames': {'X': cert._bits(built['observables'][0]) if 0 in built['observables'] else None,
                                      'Z': cert._bits(built['observables'][1]) if 1 in built['observables'] else None}}
    except (ci.ToolError, cert.ToolMismatch, ValueError) as ex:
        out['identity'] = {'status': 'tool_failure', 'reason': str(ex)[:200]}
    if out['identity'].get('classification') != 'identity':
        reasons.append(f"identity:{out['identity'].get('classification') or out['identity'].get('status')}")
    # output properties
    frame = out['identity'].get('frames') if out['identity'].get('classification') == 'identity' else None
    props = sfo.output_properties(final, expected_dimension=dimension, frame=frame)
    out['output'] = {k: props[k] for k in ('ok', 'problems', 'k', 'dimension', 'faces', 'zz_merge_sides', 'type', 'y_sign')}
    if not props['ok']:
        reasons.append('output:' + ';'.join(props['problems']))
    # C_full: production event order (``_surface_finish_timeline``) for all six N_T phases; the two diagnostic
    # slice models are computed and compared; the acceptance status under the approved P2 stays
    # ``approved_p2_async_mapping_unresolved`` (no diagnostic value certifies or fails the chain)
    if seam.get('status') == 'ok':
        from cultiv._construction import _surface_finish_timeline as sft
        m = seam['merged']
        codes = list(conv['codes']) + [s['code'] for s in norm.get('steps', [])] + [final]
        layers = sft.stage_layer_counts(stages, sf.segment_centres(codes))
        side = (cert.stage_qubits(stages) | set(base.data) | set(final.data)) - set(nt.data)
        diag = {}
        for ph in sft.PHASES:
            tm_ph = sfi.TimeMap(time_map.layers + ((ph - time_map.layers) % sfi.N_T_LAYERS_PER_ROUND), 0)
            specs = {mod: sfi.interface_program(final, nt, m, seam['strip'], time_map=tm_ph, pre_block=stages, block_layers=layers,
                                                merge_rounds=merge_rounds, r_end=sfi.R_END, p_prep=base, model=mod)
                     for mod in sft.MODELS}
            cmp_ = sft.compare_models(specs, required=required)
            diag[str(ph)] = {k: cmp_[k] for k in ('noiseless_identical', 'detector_map_identical', 'observable_map_identical',
                                                    'locations', 'distances', 'd_glob_le_d_code')}
            diag[str(ph)]['timeline'] = specs['D-glob']['timeline']
        out['C_full'] = {'status': 'evaluated', 'acceptance_status': sft.C_FULL_ACCEPTANCE_STATUS, 'diagnostics': diag,
                         'block_layers': layers, 'label': 'diagnostic models only; never acceptance or failure'}
        reasons.append(f'C_full:{sft.C_FULL_ACCEPTANCE_STATUS}')
        spec = sfi.interface_program(final, nt, m, seam['strip'], time_map=time_map, pre_block=stages, block_layers=layers,
                                     merge_rounds=merge_rounds, r_end=sfi.R_END, p_prep=base)
        try:
            built_f = sfi.build_interface_window(spec, noise=None)
            inst = sfi.instrument_certificate(built_f, final, nt, seam['strip'])
            mf = sfi.m_formula_check(built_f, final, nt, m)
            out['instrument'] = {k: v for k, v in inst.items() if k != 'O4_records'}
            out['m_formula'] = {k: v for k, v in mf.items() if k not in ('independent_records', 'tracker_records')}
            if not inst['ok'] or not mf['ok']:
                reasons.append('instrument')
        except (ci.ToolError, cert.ToolMismatch, ValueError) as ex:
            out['instrument'] = {'status': 'tool_failure', 'reason': str(ex)[:200]}
            reasons.append('instrument:tool_failure')
    else:
        out['C_full'] = {'status': 'no_seam'}
        reasons.append('seam:no_typed_seam')
    # occupancy: the chain's block qubits never touch the neighbour's sites
    chain_q = cert.stage_qubits(stages) | set(base.data) | set(final.data)
    nt_sites = occupied_sites(nt, ())
    clash = sorted(chain_q & nt_sites)
    out['occupancy'] = {'block_sites': len(chain_q), 'clash_with_neighbour': len(clash)}
    if clash:
        reasons.append('occupancy')
    # failure only from C_pre (verified witness / information loss), the identity certificate (exact
    # information loss only -- a non-identity unitary may be undone by a later stage of another chain but this
    # chain's own full composition is certified here), output, instrument, occupancy or a missing seam; the
    # unresolved C_full mapping never fails a chain and blocks certification
    failed_kinds = ('C_pre:information_loss', 'C_pre:protection', 'identity:information_loss', 'identity:non_identity_unitary',
                    'identity:output_mismatch', 'output:', 'instrument', 'occupancy', 'seam:no_typed_seam')
    hard_fail = any(any(r.startswith(k) for k in failed_kinds) for r in reasons) and not any('tool_failure' in r for r in reasons)
    if not reasons:
        out['status'] = 'certified'
    elif hard_fail and _verified_failure(out):
        out['status'] = 'failed'
    else:
        out['status'] = 'unresolved'
    out['reasons'] = reasons
    out['seconds'] = round(time.time() - t0, 1)
    return out


def _verified_failure(out: dict[str, Any]) -> bool:
    """A protection failure counts as failed only with a verified witness (status 'failed' of an observable)
    or an information-loss / non-identity classification; unresolved bounds never fail a chain."""
    obs = out.get('C_pre', {}).get('observables', {})          # C_full: diagnostics only (mapping unresolved)
    if any(v.get('status') == 'failed' for v in obs.values()):
        return True
    if out.get('C_pre', {}).get('status') == 'information_loss':
        return True
    if out.get('identity', {}).get('classification') in ('information_loss', 'non_identity_unitary', 'output_mismatch'):
        return True
    if out.get('C_full', {}).get('status') == 'no_seam' or out.get('occupancy', {}).get('clash_with_neighbour'):
        return True
    if out.get('output', {}).get('problems'):
        return True
    if out.get('instrument', {}).get('ok') is False:
        return True
    return False


# ── transfer of segment witnesses ────────────────────────────────────────

def transfer_reinject(row: dict[str, Any], conv: dict[str, Any], norm: dict[str, Any]) -> dict[str, Any]:
    """Re-inject the conversion segment's witness into the actual connected C_pre body of the chain."""
    base, final = conv['base'], norm['final']
    prog = [pw.prep(base, [(cert.REF, base.logical_x, base.logical_z)], 'H_conv@B_prep'), pw.body(list(conv['stages']), 'conv')]
    if norm['stages']:
        prog.append(pw.body(list(norm['stages']), 'norm'))
    term = [('X', pw.ref_pauli(cert.REF, 'X', final.logical_x)), ('Z', pw.ref_pauli(cert.REF, 'Z', final.logical_z))]
    built = pw.build_window(prog, final_codes=[final], terminal=term, noise=None)
    seg_prog = [pw.prep(base, [(cert.REF, base.logical_x, base.logical_z)], 'H_conv@B_prep'), pw.body(list(conv['stages']), 'conv')]
    seg_built = pw.build_window(seg_prog, final_codes=[conv['target']], terminal=[
        ('X', pw.ref_pauli(cert.REF, 'X', conv['target'].logical_x)), ('Z', pw.ref_pauli(cert.REF, 'Z', conv['target'].logical_z))], noise=None)
    n_seg_body = seg_built['n_tau']
    same_prefix = [r['pauli'] for r in built['recmeta'][:n_seg_body]] == [r['pauli'] for r in seg_built['recmeta'][:n_seg_body]]
    mechs = pw.witness_mechanisms(row['witness'])
    obs = row['witness_observable'] if isinstance(row.get('witness_observable'), int) else int(row['witness_observable'])
    ver = pw.verify_witness(built, mechs, obs)
    return {'cid': conv['cid'], 'rid': norm['rid'], 'prefix_identical': same_prefix, 'observable': obs, **ver,
            'transfer_verified': bool(same_prefix and ver['verified'])}


# ── bundle search ─────────────────────────────────────────────────────────

@functools.lru_cache(maxsize=None)
def prefix_time_map(d: int, c: int) -> sfi.TimeMap:
    from cultiv._construction import _surface_finish_circuit as sfc
    return sfi.time_map_from_layers(sfc.prefix_layers(d, c))


def rot_family_summary(d: int, c: int) -> dict[str, Any]:
    """REPORT ONLY: the normalisation family of the winner at the representative target (winner-type 15x15
    rectangle at origin (0, 0), N_T at e_v* = 0).  Defect D4: this representative is never used to decide a
    chain, a winner or a dimension; every elimination is evaluated on the chain's actual target."""
    col, side = pc.corner_type(c)
    if side == 'standard':
        return {'kind': 'identity', 'domain': {'D0': 1, 'D1_valid': 1, 'D1_p1_pass': 1}, 'use': 'report_only'}
    target = sf.target_rect(c, (0, 0), (0, 0))
    nt = sfi.neighbour_code(0)
    reg = sfi.seam_region(target, nt)
    nc = normalisation_candidates(d, c, target, nt, reg['sites'])
    occ = occupied_sites(nt, reg['sites'])
    legacy = sfn.legacy_comparison(target, occupied=occ)
    return {'kind': 'ROT', 'domain': nc['domain'], 'representative_target': list(target.rect), 'use': 'report_only',
            'legacy_384_comparison': {'use': legacy['use'], 'summary': legacy['summary'],
                                      'rows': [{k: r[k] for k in ('key', 'legacy', 'first', 'last', 'lost', 'gained', 'first_last_differ',
                                                                  'changed_path', 'first_reason', 'last_reason', 'legacy_reason')}
                                               for r in legacy['rows']]}}


ELIMINATION_BASES = ('E0_construction_invalid', 'E1_exact_information_loss_dpi', 'E2_direct_reinjection', 'E3_stage_p1',
                     'chain_verified_failure')


def _identity_info_loss(d: int, c: int, cid_s: str, cache: dict[str, Any]) -> dict[str, Any]:
    """E1 evidence: the exact (noiseless Choi) identity certificate of the conversion segment itself."""
    if cid_s not in cache:
        conv = sf.conversion_segment(d, c, sf.cid_parse(cid_s))
        idc = sf.identity_certificate(conv['base'], conv['stages'], conv['target'])
        cache[cid_s] = {'status': idc.get('status'), 'classification': idc.get('classification')}
    return cache[cid_s]


def winner_dimension_status(d: int, c: int, rows: Sequence[dict[str, Any]], nt: ci.Code, key: str, *,
                            dimension: tuple[int, int], norms_for, id_cache: dict[str, Any],
                            transfer_log: list[dict[str, Any]], log: list[dict[str, Any]],
                            seam_records: dict[str, Any], max_chains: int | None = None) -> dict[str, Any]:
    """One winner at one finished dimension.  Chains = (actual conversion row) x (normalisation candidates of
    that conversion's ACTUAL target) x typed seam.  A chain is eliminated only by E0 (construction invalid:
    R14 conversion, or no normalisation candidate of the actual target -- ROT construction / occupancy / stage
    P1 = E3), E1 (the conversion window lost logical information AND the exact identity certificate of that
    conversion is 'information_loss' -> no later stage can restore it, DPI), E2 (the verified conversion
    witness re-injected into this chain's actual C_pre body: no detector, observable flipped) or a verified
    failure of the evaluated chain.  The winner is 'failed' only when every chain is eliminated; the search
    stops at the first chain that is neither eliminated nor certified ('unresolved')."""
    win: dict[str, Any] = {'n_rows': len(rows), 'chains': [], 'eliminations': [], 'basis_counts': {}}
    counts = win['basis_counts']
    chains_evaluated = 0
    first_unresolved = None
    adopted = None

    def eliminate(basis: str, ev: dict[str, Any]) -> None:
        counts[basis] = counts.get(basis, 0) + 1
        ev['basis'] = basis
        ev['eliminated'] = True
        transfer_log.append(ev)
        win['eliminations'].append({k: ev[k] for k in ('cid', 'rid', 'basis')})

    order = sorted(rows, key=lambda r: (r['status'] != 'pass', r['status'] != 'failed', r.get('schedule', {}).get('n_meas', 0), r['cid']))
    for r in order:
        if first_unresolved is not None or adopted is not None:
            break
        if r['status'] == 'construction_invalid':
            eliminate('E0_construction_invalid', {'dimension': key, 'corner': c, 'cid': r['cid'], 'rid': None, 'reason': r.get('reason')})
            continue
        conv = sf.conversion_segment(d, c, sf.cid_parse(r['cid']))
        if conv.get('invalid'):
            eliminate('E0_construction_invalid', {'dimension': key, 'corner': c, 'cid': r['cid'], 'rid': None, 'reason': conv['invalid']})
            continue
        if r['status'] == 'failed' and r.get('elimination') == 'information_loss':
            idc = _identity_info_loss(d, c, r['cid'], id_cache)
            ev = {'dimension': key, 'corner': c, 'cid': r['cid'], 'rid': '*', 'identity_certificate': idc}
            if idc.get('classification') == 'information_loss':
                eliminate('E1_exact_information_loss_dpi', ev)          # independent of the normalisation
                continue
            ev['eliminated'] = False
            ev['reason'] = 'window information loss not confirmed by the exact identity certificate'
            transfer_log.append(ev)
            first_unresolved = ev
            break
        nc = norms_for(conv, nt, c)
        if not nc['candidates']:
            eliminate('E0_construction_invalid', {'dimension': key, 'corner': c, 'cid': r['cid'], 'rid': None,
                                                  'reason': 'no constructible normalisation of the actual target', 'domain': nc['domain'],
                                                  'target': list(conv['target'].rect)})
            continue
        if r['status'] == 'failed' and r.get('witness'):
            for norm in nc['candidates']:
                if max_chains is not None and chains_evaluated >= max_chains:
                    first_unresolved = {'cid': r['cid'], 'rid': norm['rid'], 'reason': 'chain budget'}
                    break
                tr = transfer_reinject(r, conv, norm)
                chains_evaluated += 1
                ev = {'dimension': key, 'corner': c, 'cid': r['cid'], 'rid': norm['rid'], 'witness_weight': r.get('witness_weight'),
                      'reinjection': {k: tr[k] for k in ('prefix_identical', 'observable', 'detectors_fired', 'observables_flipped',
                                                         'verified', 'weight', 'transfer_verified')}}
                if tr['transfer_verified']:
                    eliminate('E2_direct_reinjection', ev)
                    continue
                p1r = candidate_p1(norm)
                if not p1r['all_exact_ge_required']:
                    ev['p1_steps'] = {'min_dX': min((x.get('dX') or 0) for x in p1r['rows']),
                                      'min_dZ': min((x.get('dZ') or 0) for x in p1r['rows'])}
                    eliminate('E3_stage_p1', ev)
                    continue
                ev['eliminated'] = False
                ev['reason'] = 'witness not verified in the actual chain body and the normalisation passes P1'
                transfer_log.append(ev)
                first_unresolved = ev
                break
            continue
        if r['status'] in ('pass', 'failed') and r.get('elimination') in (None, 'non_identity'):
            # protection passed on the conversion window: evaluate every chain through it (a non-identity
            # conversion may be restored by its normalisation -- never eliminated from the conversion alone)
            for norm in nc['candidates']:
                if max_chains is not None and chains_evaluated >= max_chains:
                    first_unresolved = {'cid': r['cid'], 'rid': norm['rid'], 'reason': 'chain budget'}
                    break
                if not candidate_p1(norm)['all_exact_ge_required']:
                    eliminate('E3_stage_p1', {'dimension': key, 'corner': c, 'cid': r['cid'], 'rid': norm['rid']})
                    continue
                seam = seam_candidate(norm['final'], nt)
                seam_records.setdefault(f"c{c}/{key}/{str(norm['final'].rect)}", {k: v for k, v in seam.items() if k not in ('merged', 'strip')})
                ch = evaluate_chain(d, c, conv, norm, nt, seam, prefix_time_map(d, c), dimension=dimension)
                chains_evaluated += 1
                win['chains'].append(ch)
                log.append({'dimension': key, 'corner': c, **{k: ch[k] for k in ('cid', 'rid', 'status', 'reasons', 'seconds')}})
                if ch['status'] == 'certified':
                    adopted = ch
                    break
                if ch['status'] == 'failed':
                    eliminate('chain_verified_failure', {'dimension': key, 'corner': c, 'cid': ch['cid'], 'rid': ch['rid'],
                                                         'chain_failure': ch['reasons']})
                    continue
                first_unresolved = {'cid': ch['cid'], 'rid': ch['rid'], 'reason': ';'.join(ch['reasons'])}
                break
            continue
        first_unresolved = {'cid': r['cid'], 'rid': None, 'reason': f"conversion row status {r['status']}"}
    if adopted is not None:
        status = 'adopted'
    elif first_unresolved is not None:
        status = 'unresolved'
    else:
        status = 'failed' if rows else 'unresolved'
    win.update(status=status, first_unresolved=first_unresolved, chains_evaluated=chains_evaluated,
               reason={'adopted': 'certified chain', 'unresolved': 'a chain is neither eliminated nor certified',
                       'failed': 'every chain eliminated by E0-E3 on its actual target'}[status])
    win['adopted_chain'] = adopted
    return win


def _winner_job(job: tuple) -> dict[str, Any]:
    """One (winner, dimension) of the bundle search in a worker process (own caches)."""
    d, c, w, h, rows, max_chains = job
    t0 = time.time()
    key = f'{w}x{h}'
    nt = sfi.neighbour_code(h - 15)
    norm_cache: dict[tuple, dict[str, Any]] = {}
    norm_domains: dict[str, Any] = {}

    def norms_for(conv_seg, nt_code, c_):
        """Normalisation candidates of the conversion's ACTUAL target (cached per target; P1 deferred)."""
        tkey = (c_, conv_seg['target'].rect, nt_code.rect)
        if tkey not in norm_cache:
            reg = sfi.seam_region(conv_seg['target'], nt_code)
            norm_cache[tkey] = normalisation_candidates(d, c_, conv_seg['target'], nt_code, reg['sites'], p1=False)
            norm_domains[f'd{d}/c{c_}/{list(conv_seg["target"].rect)}/N{list(nt_code.rect)}'] = norm_cache[tkey]['domain']
        return norm_cache[tkey]
    transfer_log: list[dict[str, Any]] = []
    log: list[dict[str, Any]] = []
    seam_records: dict[str, Any] = {}
    win = winner_dimension_status(d, c, rows, nt, key, dimension=(w, h), norms_for=norms_for, id_cache={},
                                  transfer_log=transfer_log, log=log, seam_records=seam_records, max_chains=max_chains)
    win['row_status_counts'] = sf._count(r['status'] for r in rows)
    win['seconds'] = round(time.time() - t0, 1)
    progress('bundle_unit_done', dcolor=d, corner=c, dimension=key, status=win['status'], chains_evaluated=win['chains_evaluated'],
             seconds=win['seconds'])
    return {'win': win, 'transfer_log': transfer_log, 'log': log, 'seam_records': seam_records, 'norm_domains': norm_domains}


def bundle_search(d: int, *, dimensions: Sequence[tuple[int, int]] | None = None, max_chains_per_winner: int | None = None,
                  rows_by_c: dict[int, list[dict[str, Any]]] | None = None) -> dict[str, Any]:
    t_start = time.time()
    dims = list(dimensions) if dimensions is not None else list(sf.DIMENSIONS)
    rows_by_c = rows_by_c if rows_by_c is not None else {c: cell_rows(d, c) for c in sf.CORNERS}
    rot_summary = {c: rot_family_summary(d, c) for c in sf.CORNERS}
    log: list[dict[str, Any]] = []
    transfer_log: list[dict[str, Any]] = []
    per_dim: dict[str, dict[int, str]] = {}
    per_dim_detail: dict[str, Any] = {}
    adopted_bundle = None
    seam_records: dict[str, Any] = {}
    norm_domains: dict[str, Any] = {f'd{d}/c{c}/representative_report_only': rot_summary[c]['domain'] for c in sf.CORNERS}
    # every (winner, dimension) is independent (chains use only that winner's rows and that dimension's
    # N_T): evaluated in parallel worker processes, assembled in the objective order below
    jobs = [(d, c, w, h, [r for r in rows_by_c[c] if tuple(r.get('e', (-1, -1))) == (w - 15, h - 15)], max_chains_per_winner)
            for (w, h) in dims for c in sf.CORNERS]
    progress('bundle_start', dcolor=d, total_units=len(jobs))
    results ={(j[1], j[2], j[3]): res for j, res in zip(jobs, sf.parallel_map(_winner_job, jobs))}
    for (w, h) in dims:
        key = f'{w}x{h}'
        e = (w - 15, h - 15)
        nt = sfi.neighbour_code(e[1])
        per_winner: dict[int, str] = {}
        detail: dict[str, Any] = {}
        chains_adopted: dict[int, dict[str, Any]] = {}
        for c in sf.CORNERS:
            res = results[(c, w, h)]
            win = res['win']
            transfer_log += res['transfer_log']
            log += res['log']
            seam_records.update(res['seam_records'])
            norm_domains.update(res['norm_domains'])
            win['normalisation_family'] = rot_summary[c]['kind']
            if win['adopted_chain'] is not None:
                chains_adopted[c] = win['adopted_chain']
            per_winner[c] = win['status']
            detail[str(c)] = win
        per_dim[key] = per_winner
        per_dim_detail[key] = detail
        st = sf.dimension_status(per_winner)
        if st == 'adopted':
            adopted_bundle = {'dimension': key, 'e_v_star': e[1], 'neighbour': {'rect': list(nt.rect), 'name': nt.name},
                              'chains': {str(c): {'cid': ch['cid'], 'rid': ch['rid'], 'band': ch['band'], 'dimension': ch['dimension'],
                                                  'certified': ch['status'] == 'certified', 'final_rect': ch['final_rect']}
                                         for c, ch in chains_adopted.items()}}
            break
    table = sf.common_size_table(per_dim)
    coverage = [sfi.coverage_row(d, c, _coverage_status(per_dim_detail, c)) for c in sf.CORNERS]
    return {'dcolor': d, 'dimensions_evaluated': [f'{w}x{h}' for w, h in dims[:len(per_dim)]], 'per_dimension_status': per_dim,
            'per_dimension_detail': per_dim_detail, 'common_size_table': table, 'adopted_bundle': adopted_bundle,
            'bundle_search_log': log, 'witness_transfer_log': transfer_log, 'seam_records': seam_records,
            'normalisation_domains': norm_domains, 'rot_family': {str(c): v for c, v in rot_summary.items()}, 'coverage': coverage,
            'neighbour_rule': 'N_T = rect_code(0, 14, 16 + e_v*, 30 + e_v*, A, standard); fixed before the winner is known',
            'instrument': '<Z_RP Z_P, Z_RN Z_N, X_RP X_RN X_P X_N, (-1)^m Z_RP Z_RN>, S(R_P R_N) = 1 bit',
            'd_merge': sfi.D_MERGE, 'required': REQUIRED, 'endpoint_assumption': pw.ENDPOINT_ASSUMPTION,
            'elimination_bases': list(ELIMINATION_BASES), 'c_full_acceptance_status': 'approved_p2_async_mapping_unresolved',
            'scope': 'family/domain-limited (36 rectangles x REG x r_conv, ROT family, typed seams); not a general minimum',
            'seconds': round(time.time() - t_start, 1)}


def _coverage_status(per_dim_detail: dict[str, Any], c: int) -> dict[str, Any]:
    out = {'geometry': 'not_reached', 'D1': 'not_reached', 'P1_M': 'not_reached', 'instrument': 'not_reached',
           'P2_C_full': 'not_reached', 'decoder': 'not_reached'}
    for key, det in per_dim_detail.items():
        win = det.get(str(c), {})
        for ch in win.get('chains', []):
            out['geometry'] = 'ok'
            if ch.get('C_full', {}).get('status') not in ('no_seam', None):
                out['D1'] = 'ok'
                out['P1_M'] = 'ok'
            if 'instrument' in ch:
                out['instrument'] = 'ok' if ch['instrument'].get('ok') else 'failed'
            if ch.get('C_full', {}).get('observables'):
                out['P2_C_full'] = 'pass' if ch['C_full'].get('all_pass') else ('failed' if any(v.get('status') == 'failed' for v in ch['C_full']['observables'].values()) else 'unresolved')
    return out


# ── diagram ───────────────────────────────────────────────────────────────

def render_svg(d: int) -> str:
    """Layout per winner: the block rectangle (common dimension or 15x15 if none adopted), the fixed neighbour
    N_T, the seam strip and the per-winner status."""
    from cultiv import _surface_finish_artifacts as sfa
    data = sfa.read_data(sfa.bundle_name(d))
    ab = data.get('adopted_bundle')
    dim = ab['dimension'] if ab else '15x15'
    w, h = (int(x) for x in dim.split('x'))
    e_v = h - 15
    nt = sfi.neighbour_code(e_v)
    scale, pad = 9.0, 2.0
    lo_u, hi_u, lo_v, hi_v = -4.0, 18.0, -4.0, 34.0
    pw_ = (hi_u - lo_u + 2 * pad) * scale
    ph = (hi_v - lo_v + 2 * pad) * scale
    width, height = 4 * pw_, ph + 60
    X = lambda u, k: k * pw_ + (u - lo_u + pad) * scale
    Y = lambda v: 60 + (hi_v - v + pad) * scale
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" viewBox="0 0 {width:.0f} {height:.0f}" font-family="sans-serif" font-size="11">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="8" y="16">d={d} surface finish: block (blue), fixed neighbour N_T (green), seam strip (orange); common size {dim}; '
           f'minimality {data.get("common_size_table", {}).get("minimality")}</text>']
    statuses = data.get('per_dimension_status', {}).get(dim, {})
    for c in sf.CORNERS:
        ch = (ab or {}).get('chains', {}).get(str(c))
        rect = ch['final_rect'] if ch else [0, 14, 0, 14]
        u0, u1, v0, v1 = rect
        out.append(f'<text x="{c * pw_ + 8:.1f}" y="34">c{c}: {statuses.get(str(c), statuses.get(c, "?"))}'
                   f'{" " + ch["cid"] + " / " + ch["rid"] if ch else ""}</text>')
        out.append(f'<rect x="{X(u0 - .5, c):.1f}" y="{Y(v1 + .5):.1f}" width="{(u1 - u0 + 1) * scale:.1f}" height="{(v1 - v0 + 1) * scale:.1f}" fill="#dbe9ff" stroke="#1f77b4"/>')
        nu0, nu1, nv0, nv1 = nt.rect
        out.append(f'<rect x="{X(nu0 - .5, c):.1f}" y="{Y(nv1 + .5):.1f}" width="{(nu1 - nu0 + 1) * scale:.1f}" height="{(nv1 - nv0 + 1) * scale:.1f}" fill="#dfffdf" stroke="#2ca02c"/>')
        for v in range(v1 + 1, nv0):
            out.append(f'<rect x="{X(max(u0, nu0) - .5, c):.1f}" y="{Y(v + .5):.1f}" width="{(min(u1, nu1) - max(u0, nu0) + 1) * scale:.1f}" height="{scale:.1f}" fill="#ffe4b3" stroke="#ff7f0e"/>')
        wc = pc.winner_code(d, c)
        for q in wc.data:
            if not pc.is_int_site(q):
                out.append(f'<circle cx="{X(q[0], c):.1f}" cy="{Y(q[1]):.1f}" r="1.6" fill="#9467bd"/>')
    out.append('</svg>')
    return '\n'.join(out) + '\n'
