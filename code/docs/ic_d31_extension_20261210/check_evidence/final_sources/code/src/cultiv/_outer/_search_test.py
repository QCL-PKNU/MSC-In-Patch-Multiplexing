"""R4 search-fork acceptance (part of ``outer_cell_evidence_tool_mismatch_count``).

The draft unit and the fork run on the same synthetic dependencies (draft module attributes replaced through
``monkeypatch``; both read them at call time):

(i)   on a unit where the draft stops at its first unresolved chain, the fork evaluates the later chains;
(ii)  the winner verdict of both paths is the same (also for a certified-first and a failed unit);
(iii) on a unit the draft walks to the end, both chain lists are equal.

Also: fork registry entry with the frozen draft digest; conditional candidates are exactly the chains whose only
open reason is C_full; the conditional bundle is never an adoption, picks the first dimension in objective order
where every winner has a candidate and the first candidate per winner, and needs every unit.
"""

import hashlib
from pathlib import Path
from types import SimpleNamespace

from cultiv._outer import _forks_v2
from cultiv._outer import _metrics
from cultiv._outer import _search

C_FULL = _search.C_FULL_REASON


def _fakes(monkeypatch, script):
    from cultiv._construction import _surface_finish as sf
    from cultiv._construction import _surface_finish_bundle as sfb
    calls = []
    target = SimpleNamespace(rect=(0, 14, 0, 14))
    monkeypatch.setattr(sf, 'conversion_segment', lambda d, c, cid: {'base': None, 'target': target, 'stages': [], 'cid': cid})
    monkeypatch.setattr(sf, 'cid_parse', lambda s: s)
    monkeypatch.setattr(sfb, 'candidate_p1', lambda norm: {'all_exact_ge_required': True, 'rows': []})
    monkeypatch.setattr(sfb, 'seam_candidate', lambda final, nt: {'status': 'ok', 'band': 1})
    monkeypatch.setattr(sfb, 'prefix_time_map', lambda d, c: None)
    monkeypatch.setattr(sfb, '_identity_info_loss', lambda d, c, cid, cache: {'status': 'ok', 'classification': 'identity'})
    monkeypatch.setattr(sfb, 'transfer_reinject', lambda r, conv, norm: {
        'prefix_identical': True, 'observable': 0, 'detectors_fired': 1, 'observables_flipped': [], 'verified': False, 'weight': 9,
        'transfer_verified': False})

    def evaluate_chain(d, c, conv, norm, nt, seam, tm, *, dimension):
        calls.append((conv['cid'], norm['rid']))
        st, reasons = script[(conv['cid'], norm['rid'])]
        return {'cid': conv['cid'], 'rid': norm['rid'], 'status': st, 'reasons': reasons, 'band': 1, 'dimension': list(dimension),
                'final_rect': [0, 14, 0, 14], 'seconds': 0.0}
    monkeypatch.setattr(sfb, 'evaluate_chain', evaluate_chain)
    norms = {'candidates': [{'rid': 'n0', 'final': target}, {'rid': 'n1', 'final': target}], 'domain': {}}
    return calls, (lambda conv, nt, c: norms)


def _both(monkeypatch, rows, script):
    from cultiv._construction import _surface_finish_bundle as sfb
    calls, norms_for = _fakes(monkeypatch, script)
    draft = sfb.winner_dimension_status(3, 1, rows, None, '15x15', dimension=(15, 15), norms_for=norms_for, id_cache={},
                                        transfer_log=[], log=[], seam_records={})
    n_draft = len(calls)
    fork = _search.winner_dimension_status_all(3, 1, rows, None, '15x15', dimension=(15, 15), norms_for=norms_for, id_cache={})
    return draft, fork, calls[:n_draft], calls[n_draft:]


def test_search_fork(monkeypatch):
    probs, rep = [], {}
    rows = [{'cid': 'r1', 'status': 'pass'}, {'cid': 'r2', 'status': 'pass'}]
    stop = {('r1', 'n0'): ('unresolved', [C_FULL]), ('r1', 'n1'): ('failed', ['output:x']),
            ('r2', 'n0'): ('unresolved', ['instrument']), ('r2', 'n1'): ('unresolved', [C_FULL])}
    draft, fork, dc, fc = _both(monkeypatch, rows, stop)
    rep['stop'] = {'draft_calls': dc, 'fork_calls': fc, 'draft_status': draft['status'], 'fork_status': fork['win']['status']}
    if not (len(dc) == 1 and fc == [('r1', 'n0'), ('r1', 'n1'), ('r2', 'n0'), ('r2', 'n1')]):
        probs.append('(i) the fork does not evaluate the chains after the draft stopping point')
    if draft['status'] != fork['win']['status'] or draft['first_unresolved']['cid'] != fork['win']['first_unresolved']['cid']:
        probs.append('(ii) verdict differs from the draft on the stopping unit')
    if fork['win']['coverage']['stopped_at_first_unresolved']:
        probs.append('fork coverage reports a stop')
    cand = _search.conditional_candidates(fork['win'])
    if [(x['cid'], x['rid']) for x in cand] != [('r1', 'n0'), ('r2', 'n1')]:
        probs.append(f'conditional candidates {cand} are not exactly the C_full-only chains')
    monkeypatch.undo()
    full = {k: ('failed', ['output:x']) for k in stop}
    draft, fork, dc, fc = _both(monkeypatch, rows, full)
    rep['full'] = {'draft_calls': dc, 'fork_calls': fc, 'draft_status': draft['status'], 'fork_status': fork['win']['status']}
    if dc != fc:
        probs.append('(iii) chain lists differ on a unit the draft walks to the end')
    if not (draft['status'] == fork['win']['status'] == 'failed'):
        probs.append('(ii) verdict differs on the failed unit')
    if [ch['cid'] + ch['rid'] for ch in fork['win']['chains']] != [a + b for a, b in fc]:
        probs.append('fork chain records differ from the evaluated chains')
    monkeypatch.undo()
    cert = {**stop, ('r1', 'n0'): ('certified', [])}
    draft, fork, dc, fc = _both(monkeypatch, rows, cert)
    if draft['status'] != fork['win']['status'] or fork['win']['status'] != 'adopted':
        probs.append('(ii) verdict differs on the certified-first unit')
    monkeypatch.undo()
    # non-eliminating branches: information loss not confirmed / witness transfer not verified (P1 passes) /
    # conversion row of another status -> the draft stops there; the fork records the same verdict and still
    # evaluates every chain of the row (and of the later rows)
    # (draft order: pass rows, then failed rows by cid, then other statuses -> the stopping row comes first)
    later = {'cid': 'r2', 'status': 'failed'}
    all4 = [('r1', 'n0'), ('r1', 'n1'), ('r2', 'n0'), ('r2', 'n1')]
    for name, rows_b, want in (
            ('unconfirmed_information_loss', [{'cid': 'r1', 'status': 'failed', 'elimination': 'information_loss'}, later], all4),
            ('unverified_witness_transfer', [{'cid': 'r1', 'status': 'failed', 'witness': [[0]], 'witness_observable': 0}, later], all4),
            ('other_row_status', [{'cid': 'r1', 'status': 'unresolved'}], all4[:2])):
        draft, fork, dc, fc = _both(monkeypatch, rows_b, stop)
        rep[name] = {'draft_calls': dc, 'fork_calls': fc, 'draft': draft['status'], 'fork': fork['win']['status'],
                     'origins': [ch.get('origin') for ch in fork['win']['chains']]}
        if dc:
            probs.append(f'{name}: the synthetic draft evaluated chains (fixture does not exercise the stop)')
        if fc != want:
            probs.append(f'{name}: the fork does not evaluate the chains of the non-eliminated row and the later rows ({fc})')
        if draft['status'] != fork['win']['status'] or draft['first_unresolved']['cid'] != fork['win']['first_unresolved']['cid']:
            probs.append(f'{name}: verdict differs from the draft')
        if not all(o for o in rep[name]['origins']):
            probs.append(f'{name}: evaluated chains without an origin label')
        monkeypatch.undo()
    # registry: frozen draft digest
    reg = _forks_v2.FORKS['winner_dimension_status_all']
    p = Path(_search.__file__).resolve().parents[2] / reg['original_file']
    if hashlib.sha256(p.read_bytes()).hexdigest() != reg['original_sha256']:
        probs.append('fork original digest differs from the frozen draft')
    # bundle rule
    mk = lambda pairs: {'win': {'chains': [{'cid': a, 'rid': b, 'status': 'unresolved', 'reasons': [C_FULL]} for a, b in pairs]}}
    units = {('15x15', 0): mk([('a', 'x')]), ('15x15', 1): mk([]), ('15x15', 2): mk([('b', 'y')]), ('15x15', 3): mk([('c', 'z')]),
             ('15x16', 0): mk([('a', 'x'), ('a', 'w')]), ('15x16', 1): mk([('d', 'v')]), ('15x16', 2): mk([('b', 'y')]),
             ('15x16', 3): mk([('c', 'z')])}
    b = _search.conditional_bundle(units, [(15, 15), (15, 16)])
    rep['bundle'] = b
    if b['adopted'] or b['label'] != _search.CONDITIONAL_LABEL:
        probs.append('conditional bundle labelled as an adoption')
    if (b['bundle'] or {}).get('dimension') != '15x16' or b['bundle']['chains']['0']['rid'] != 'x' or len(b['bundle']['other_candidates']['0']) != 1:
        probs.append('conditional bundle rule (first dimension, first candidate, others recorded) violated')
    partial = _search.conditional_bundle({k: v for k, v in units.items() if k != ('15x15', 1)}, [(15, 15), (15, 16)])
    if partial['complete']:
        probs.append('a bundle over missing units reported complete')
    _metrics.record('outer_cell_evidence_tool_mismatch_count', 'search', probs, rep)
