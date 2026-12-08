"""plan-16/20 four-sided status helpers (R12): required-evidence lookup and the metric derivations used by the
four-sided acceptance tests.

* ``required(kind, scope, module, fn)``: every key of the scope must have exactly one current ``kind`` record, the
  owning module's judging function must exist and accept it; a missing module / record or a judging problem is a
  mismatch.  Only records the judge accepts count as ``accepted``; historical records are refused.
* ``negatives_problems(payload, names)``: the stored negative controls of a record must contain every required
  control, each rejected (True); missing / not-applicable / accepted controls are problems.
* ``collision_problems(payload)``: the stored collision list must be present and empty, and every required pair
  class (idle, intended merge) must have been checked.
Metrics are computed from these results, never from record presence alone.
"""

from __future__ import annotations

from typing import Any, Iterable

from cultiv._outer import _artifacts
from cultiv._outer import _store

PRODUCTION_NEGATIVES = ('logical_inserted', 'sign_flipped', 'g_c_sign_flipped', 'merge_record_tampered', 'reference_coupling_tampered',
                        'split_correction_deleted', 'h2_missing', 'o_y_forged', 'spectator_tampered', 'rehash_forgery')
PACKING_PAIR_CLASSES = ('idle', 'intended_merge')


def required(kind: str, scope: str, module: str, fn: str, store=None) -> tuple[list[str], dict[str, Any]]:
    """``store``: the view to read (default: the current v2 store); a judge that takes a ``store`` keyword gets it
    (plan-33 store-contract fixtures)."""
    import inspect
    st = store if store is not None else _store.current()
    stored = list(_store.payloads(st, kind))
    judge = _artifacts._problem_fn(module, fn)
    if judge is not None and store is not None and 'store' in inspect.signature(judge).parameters:
        base_judge = judge
        judge = lambda p: base_judge(p, store=st)
    probs: list[str] = []
    if judge is None:
        probs.append(f'{module}.{fn} not implemented')
    records: dict[str, Any] = {}
    accepted = 0
    for key in _artifacts._required_keys(scope):
        hits = [p for k, p in stored if all(k.get(f) == key[f] for f in key)]
        tag = ' '.join(f'{f}{v}' for f, v in key.items())
        if len(hits) != 1:
            probs.append(f'{tag}: {len(hits)} current {kind} records')
            continue
        _store.require_four_evidence(hits[0], f'{kind} {tag}')
        records[tag] = hits[0]
        if judge is not None:
            jp = judge(hits[0])
            probs += [f'{tag}: {x}' for x in jp]
            accepted += 0 if jp else 1
    return probs, {'kind': kind, 'n_required': len(_artifacts._required_keys(scope)), 'n_present': len(records), 'n_accepted': accepted,
                   'judge': f'{module}.{fn}', 'records': records}


def negatives_problems(tag: str, payload: dict[str, Any] | None, names: Iterable[str]) -> list[str]:
    if not payload or not isinstance(payload.get('negatives'), dict):
        return [f'{tag}: negative controls missing']
    rows = payload['negatives']
    out = []
    for x in names:
        v = rows.get(x)
        if x not in rows:
            out.append(f'{tag}: negative control {x} missing')
        elif v is not True:
            out.append(f'{tag}: negative control {x} {"not applicable" if isinstance(v, str) else "not rejected"}')
    return out


def collision_problems(tag: str, payload: dict[str, Any] | None) -> list[str]:
    if not payload or 'collisions' not in payload:
        return [f'{tag}: collision list missing']
    out = [f'{tag}: {c}' for c in payload['collisions']]
    checked = set(payload.get('pair_classes_checked') or [])
    out += [f'{tag}: pair class {c} not checked' for c in PACKING_PAIR_CLASSES if c not in checked]
    return out


def metric_fixtures() -> dict[str, bool]:
    """The metric derivations reject records that exist but are incomplete or failing."""
    good_neg = {'negatives': {x: True for x in PRODUCTION_NEGATIVES}}
    return {
        'negatives_genuine_accepted': not negatives_problems('t', good_neg, PRODUCTION_NEGATIVES),
        'negatives_missing_detected': bool(negatives_problems('t', {'negatives': {}}, PRODUCTION_NEGATIVES)),
        'negatives_one_absent_detected': bool(negatives_problems('t', {'negatives': {x: True for x in PRODUCTION_NEGATIVES[1:]}}, PRODUCTION_NEGATIVES)),
        'negatives_not_rejected_detected': bool(negatives_problems('t', {'negatives': dict(good_neg['negatives'], h2_missing=False)}, PRODUCTION_NEGATIVES)),
        'negatives_not_applicable_detected': bool(negatives_problems('t', {'negatives': dict(good_neg['negatives'], o_y_forged='n/a')}, PRODUCTION_NEGATIVES)),
        'collision_genuine_accepted': not collision_problems('t', {'collisions': [], 'pair_classes_checked': list(PACKING_PAIR_CLASSES)}),
        'collision_present_detected': bool(collision_problems('t', {'collisions': ['a x b'], 'pair_classes_checked': list(PACKING_PAIR_CLASSES)})),
        'collision_list_missing_detected': bool(collision_problems('t', {})),
        'merge_pairs_unchecked_detected': bool(collision_problems('t', {'collisions': [], 'pair_classes_checked': ['idle']})),
    }
