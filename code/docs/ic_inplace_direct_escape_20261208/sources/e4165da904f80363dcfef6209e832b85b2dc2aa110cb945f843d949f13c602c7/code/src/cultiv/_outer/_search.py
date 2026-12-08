"""R4 / R5 search fork (``_forks_v2.FORKS['winner_dimension_status_all']``) and the C_full-conditional bundle.

``winner_dimension_status_all`` walks a (winner, dimension) unit in exactly the draft's order
(``_surface_finish_bundle.winner_dimension_status``), with the same elimination bases E0-E3 and the same chain
evaluation, but never stops: every conversion row and every normalisation candidate is evaluated and recorded as
an ordered event.  Where the draft stops WITHOUT eliminating (information loss not confirmed by the exact identity
certificate, witness transfer not verified while the normalisation passes P1, a conversion row of another status)
the draft's decisive ``unresolved`` event is recorded first and the chains are then evaluated anyway (``origin``
names the branch); only E0-E3 or a verified chain failure removes a chain from evaluation.  The winner verdict is then replayed from the events with the draft's rule (the first decisive
event in draft order: a certified chain -> adopted, a chain / row neither eliminated nor certified -> unresolved;
no decisive event -> failed if rows exist).  Hence verdicts equal the draft's, and the enumeration is complete
(``stopped_at_first_unresolved`` is always False).

``conditional_candidates(unit)``: chains whose only open reason is the C_full acceptance status (C_pre,
identity, output, IF-3 instrument, occupancy and seam all pass).  ``conditional_bundle(units)``: the first
dimension in objective order where all four winners have such a chain; the first candidate in draft order per
winner is selected, every other candidate is recorded; the label is ``conditional_on_C_full_decision`` and it is
never an adoption.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Sequence

C_FULL_REASON = 'C_full:approved_p2_async_mapping_unresolved'
CONDITIONAL_LABEL = 'conditional_on_C_full_decision'
CORNERS = (0, 1, 2, 3)


def winner_dimension_status_all(d: int, c: int, rows: Sequence[dict[str, Any]], nt, key: str, *, dimension: tuple[int, int],
                                norms_for, id_cache: dict[str, Any], max_chains: int | None = None) -> dict[str, Any]:
    from cultiv._construction import _surface_finish as sf
    from cultiv._construction import _surface_finish_bundle as sfb
    win: dict[str, Any] = {'n_rows': len(rows), 'chains': [], 'eliminations': [], 'basis_counts': {}, 'events': []}
    counts = win['basis_counts']
    chains_evaluated = 0
    transfer_log: list[dict[str, Any]] = []
    seam_records: dict[str, Any] = {}
    budget_hit = False

    def event(kind: str, **kw) -> None:
        win['events'].append({'kind': kind, **kw})

    def eliminate(basis: str, ev: dict[str, Any]) -> None:
        counts[basis] = counts.get(basis, 0) + 1
        ev['basis'] = basis
        ev['eliminated'] = True
        transfer_log.append(ev)
        win['eliminations'].append({k: ev[k] for k in ('cid', 'rid', 'basis')})
        event('eliminated', cid=ev['cid'], rid=ev.get('rid'), basis=basis)

    def evaluate(conv, norm, r, origin: str) -> None:
        """Actual chain evaluation (E3 first, then C_pre / identity / output / instrument / C_full diagnostics).
        ``origin`` records why the chain is evaluated (draft path, or evidence after a non-eliminating branch)."""
        nonlocal chains_evaluated
        if not sfb.candidate_p1(norm)['all_exact_ge_required']:
            eliminate('E3_stage_p1', {'dimension': key, 'corner': c, 'cid': r['cid'], 'rid': norm['rid']})
            return
        seam = sfb.seam_candidate(norm['final'], nt)
        seam_records.setdefault(f"c{c}/{key}/{str(norm['final'].rect)}", {k: v for k, v in seam.items() if k not in ('merged', 'strip')})
        ch = sfb.evaluate_chain(d, c, conv, norm, nt, seam, sfb.prefix_time_map(d, c), dimension=dimension)
        ch['origin'] = origin
        chains_evaluated += 1
        win['chains'].append(ch)
        if ch['status'] == 'certified':
            event('certified', cid=ch['cid'], rid=ch['rid'])
        elif ch['status'] == 'failed':
            eliminate('chain_verified_failure', {'dimension': key, 'corner': c, 'cid': ch['cid'], 'rid': ch['rid'],
                                                 'chain_failure': ch['reasons']})
        else:
            event('unresolved', cid=ch['cid'], rid=ch['rid'], reason=';'.join(ch['reasons']))

    def budget(r, norm) -> bool:
        nonlocal budget_hit
        if max_chains is not None and chains_evaluated >= max_chains:
            budget_hit = True
            event('unresolved', cid=r['cid'], rid=norm['rid'], reason='chain budget')
            return True
        return False

    order = sorted(rows, key=lambda r: (r['status'] != 'pass', r['status'] != 'failed', r.get('schedule', {}).get('n_meas', 0), r['cid']))
    for r in order:
        if r['status'] == 'construction_invalid':
            eliminate('E0_construction_invalid', {'dimension': key, 'corner': c, 'cid': r['cid'], 'rid': None, 'reason': r.get('reason')})
            continue
        conv = sf.conversion_segment(d, c, sf.cid_parse(r['cid']))
        if conv.get('invalid'):
            eliminate('E0_construction_invalid', {'dimension': key, 'corner': c, 'cid': r['cid'], 'rid': None, 'reason': conv['invalid']})
            continue
        unconfirmed_loss = False
        if r['status'] == 'failed' and r.get('elimination') == 'information_loss':
            idc = sfb._identity_info_loss(d, c, r['cid'], id_cache)
            ev = {'dimension': key, 'corner': c, 'cid': r['cid'], 'rid': '*', 'identity_certificate': idc}
            if idc.get('classification') == 'information_loss':
                eliminate('E1_exact_information_loss_dpi', ev)
                continue
            ev['eliminated'] = False
            ev['reason'] = 'window information loss not confirmed by the exact identity certificate'
            transfer_log.append(ev)
            event('unresolved', cid=r['cid'], rid='*', reason=ev['reason'])     # the draft's decisive event
            unconfirmed_loss = True                                             # ... but the chains are still evaluated
        nc = norms_for(conv, nt, c)
        if not nc['candidates']:
            eliminate('E0_construction_invalid', {'dimension': key, 'corner': c, 'cid': r['cid'], 'rid': None,
                                                  'reason': 'no constructible normalisation of the actual target', 'domain': nc['domain'],
                                                  'target': list(conv['target'].rect)})
            continue
        if unconfirmed_loss:
            for norm in nc['candidates']:
                if budget(r, norm):
                    break
                evaluate(conv, norm, r, 'evidence_after_unconfirmed_information_loss')
            continue
        if r['status'] == 'failed' and r.get('witness'):
            for norm in nc['candidates']:
                if budget(r, norm):
                    break
                tr = sfb.transfer_reinject(r, conv, norm)
                chains_evaluated += 1
                ev = {'dimension': key, 'corner': c, 'cid': r['cid'], 'rid': norm['rid'], 'witness_weight': r.get('witness_weight'),
                      'reinjection': {k: tr[k] for k in ('prefix_identical', 'observable', 'detectors_fired', 'observables_flipped',
                                                         'verified', 'weight', 'transfer_verified')}}
                if tr['transfer_verified']:
                    eliminate('E2_direct_reinjection', ev)
                    continue
                p1r = sfb.candidate_p1(norm)
                if not p1r['all_exact_ge_required']:
                    ev['p1_steps'] = {'min_dX': min((x.get('dX') or 0) for x in p1r['rows']),
                                      'min_dZ': min((x.get('dZ') or 0) for x in p1r['rows'])}
                    eliminate('E3_stage_p1', ev)
                    continue
                ev['eliminated'] = False
                ev['reason'] = 'witness not verified in the actual chain body and the normalisation passes P1'
                transfer_log.append(ev)
                event('unresolved', cid=r['cid'], rid=norm['rid'], reason=ev['reason'])   # the draft's decisive event
                evaluate(conv, norm, r, 'evidence_after_unverified_witness_transfer')
            continue
        if r['status'] in ('pass', 'failed') and r.get('elimination') in (None, 'non_identity'):
            for norm in nc['candidates']:
                if budget(r, norm):
                    break
                evaluate(conv, norm, r, 'draft_path')
            continue
        event('unresolved', cid=r['cid'], rid=None, reason=f"conversion row status {r['status']}")   # the draft's decisive event
        for norm in nc['candidates']:
            if budget(r, norm):
                break
            evaluate(conv, norm, r, 'evidence_after_unresolved_conversion_row')
    verdict = replay_verdict(win['events'], bool(rows))
    win.update(status=verdict['status'], first_unresolved=verdict['first_unresolved'], chains_evaluated=chains_evaluated,
               reason={'adopted': 'certified chain', 'unresolved': 'a chain is neither eliminated nor certified',
                       'failed': 'every chain eliminated by E0-E3 on its actual target'}[verdict['status']],
               adopted_chain=next((ch for ch in win['chains'] if verdict['adopted'] and ch['cid'] == verdict['adopted']['cid']
                                   and ch['rid'] == verdict['adopted']['rid']), None),
               coverage={'stopped_at_first_unresolved': False, 'budget_hit': budget_hit, 'n_events': len(win['events'])})
    return {'win': win, 'transfer_log': transfer_log, 'seam_records': seam_records}


def replay_verdict(events: Sequence[dict[str, Any]], has_rows: bool) -> dict[str, Any]:
    """The draft's verdict: the first decisive event (certified / unresolved) in draft order decides."""
    for e in events:
        if e['kind'] == 'certified':
            return {'status': 'adopted', 'first_unresolved': None, 'adopted': {'cid': e['cid'], 'rid': e['rid']}}
        if e['kind'] == 'unresolved':
            return {'status': 'unresolved', 'first_unresolved': {k: e.get(k) for k in ('cid', 'rid', 'reason')}, 'adopted': None}
    return {'status': 'failed' if has_rows else 'unresolved', 'first_unresolved': None, 'adopted': None}


def unit_job(job: tuple) -> dict[str, Any]:
    """One (winner, dimension) unit in a worker process (own caches), like the draft's ``_winner_job``."""
    from cultiv._construction import _surface_finish as sf
    from cultiv._construction import _surface_finish_bundle as sfb
    from cultiv._construction import _surface_finish_interface as sfi
    d, c, w, h, rows, max_chains = job
    t0 = time.time()
    key = f'{w}x{h}'
    nt = sfi.neighbour_code(h - 15)
    norm_cache: dict[tuple, dict[str, Any]] = {}
    norm_domains: dict[str, Any] = {}

    def norms_for(conv_seg, nt_code, c_):
        tkey = (c_, conv_seg['target'].rect, nt_code.rect)
        if tkey not in norm_cache:
            reg = sfi.seam_region(conv_seg['target'], nt_code)
            norm_cache[tkey] = sfb.normalisation_candidates(d, c_, conv_seg['target'], nt_code, reg['sites'], p1=False)
            norm_domains[f'd{d}/c{c_}/{list(conv_seg["target"].rect)}/N{list(nt_code.rect)}'] = norm_cache[tkey]['domain']
        return norm_cache[tkey]
    res = winner_dimension_status_all(d, c, rows, nt, key, dimension=(w, h), norms_for=norms_for, id_cache={}, max_chains=max_chains)
    res['win']['row_status_counts'] = sf._count(r['status'] for r in rows)
    res['norm_domains'] = norm_domains
    res['seconds'] = round(time.time() - t0, 1)
    return res


# ── C_full-conditional candidates and bundle ──────────────────────────────

def conditional_candidates(win: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for ch in win.get('chains', []):
        if ch.get('status') == 'unresolved' and list(ch.get('reasons', [])) == [C_FULL_REASON]:
            out.append({'cid': ch['cid'], 'rid': ch['rid'], 'band': ch.get('band'), 'dimension': ch.get('dimension'),
                        'final_rect': ch.get('final_rect'), 'chain_digest': chain_digest(ch)})
    return out


def chain_digest(ch: dict[str, Any]) -> str:
    keep = {k: ch.get(k) for k in ('cid', 'rid', 'band', 'dimension', 'final_rect', 'C_pre', 'identity', 'output', 'instrument', 'reasons')}
    return hashlib.sha256(json.dumps(keep, sort_keys=True, default=str).encode()).hexdigest()


def conditional_bundle(units: dict[tuple[str, int], dict[str, Any]], dimensions: Sequence[tuple[int, int]]) -> dict[str, Any]:
    """units: (dimension key, corner) -> unit payload (``win``).  Never an adoption."""
    rows = []
    chosen = None
    for (w, h) in dimensions:
        key = f'{w}x{h}'
        per = {}
        for c in CORNERS:
            u = units.get((key, c))
            per[str(c)] = conditional_candidates(u['win']) if u is not None else None
        complete = all(v is not None for v in per.values())
        all_have = complete and all(per[str(c)] for c in CORNERS)
        rows.append({'dimension': key, 'complete': complete, 'candidates': per, 'all_winners_have_candidate': all_have})
        if all_have and chosen is None:
            chosen = {'dimension': key, 'chains': {c: per[c][0] for c in per}, 'other_candidates': {c: per[c][1:] for c in per}}
    digest = hashlib.sha256(json.dumps(chosen, sort_keys=True, default=str).encode()).hexdigest() if chosen else None
    return {'label': CONDITIONAL_LABEL, 'adopted': False, 'rows': rows, 'bundle': chosen, 'selection_digest': digest,
            'complete': all(r['complete'] for r in rows),
            'rule': 'first dimension in objective order where every winner has a chain passing all conditions except C_full; '
                    'first such chain in draft order per winner; not an adoption'}
