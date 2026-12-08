"""R9 / R10 acceptance.

* ``outer_packing_collision_count`` / ``outer_packing_equivalence_mismatch_count``: tool fixtures and, as
  evidence, a stored packing record per dcolor (winner 4 x 4 x retry pairs) whose collision list is present and
  empty and whose equivalence flags are explicitly true; missing records / fields are counted.
* ``outer_resource_ledger_mismatch_count``: closed form == series, analytic delta gradient == numeric, aggregate
  marginals == patterns, winner rule digest and winner-in-mask, and a stored IC-conditioned ledger per dcolor
  (label, digest, certified comparison rows only); a missing ledger is counted.
"""

from cultiv._outer import DCOLORS
from cultiv._outer import _metrics
from cultiv._outer import _packing
from cultiv._outer import _resources
from cultiv._outer import _store

EQUIV_FLAGS = ('projection_equal', 'cross_unit_mechanisms_zero', 'prefix_equal', 'r2_recomputed_equal')


def test_packing():
    fx = _packing.fixtures()
    coll = [f'packing fixture {k} failed' for k, v in fx.items() if not v]
    eq = []
    stored = {k.get('d'): p for k, p in _store.payloads(_store.current(), 'packing')}
    for d, p in stored.items():
        if 'collisions' not in p:
            coll.append(f'd{d}: collision list missing')
        coll += [f'd{d}: {x}' for x in p.get('collisions', [])]
        if p.get('undeclared_padding'):
            coll.append(f'd{d}: undeclared padding {p["undeclared_padding"]}')
        eq += [f'd{d}: {k} not established' for k in EQUIV_FLAGS if p.get(k) is not True]
        # separated R9 status lines, re-derived; the evaluation chain is tool evidence only (never complete /
        # conditional)
        rs = p.get('r9_status') or {}
        if rs.get('scope') == 'evaluation_chain_tool_only' and (rs.get('R9_complete') or rs.get('R9_conditional')):
            eq.append(f'd{d}: evaluation-chain packing marked complete / conditional')
        want_tool = not p.get('collisions') and p.get('cross_unit_gates') == 0 and not any((p.get('noise_support_outside_footprint') or {}).values()) \
            and not p.get('undeclared_padding') and p.get('prefix_equal') is True and p.get('projection_equal') is True
        if rs.get('packing_tool_verified') != want_tool:
            eq.append(f'd{d}: packing_tool_verified differs from its re-derivation')
    coll += [f'd{d}: actual packing evidence missing' for d in DCOLORS if d not in stored]
    eq += [f'd{d}: packing equivalence evidence missing' for d in DCOLORS if d not in stored]
    _metrics.record('outer_packing_collision_count', 'packing_collision', coll, {'fixtures': fx})
    _metrics.record('outer_packing_equivalence_mismatch_count', 'packing_equivalence', eq, {})


def test_resources():
    fx = _resources.fixtures()
    probs = [f'resource fixture {k} failed' for k in ('closed_equals_series', 'gradient_matches_numeric', 'toy_pi') if not fx[k]]
    agg = _resources.aggregate_marginal_problems()
    probs += agg['problems']
    win = _resources.winner_in_mask_check()
    if not win['winner_in_mask']:
        probs.append('production winner rule picked a winner outside the pass mask')
    digest = _resources.winner_rule_digest()
    from cultiv._outer import _cost
    stored = {k.get('d'): p for k, p in _store.payloads(_store.current(), 'resources')}
    for d, p in stored.items():
        # cumulative R / RX activation ledger (user answer 2026-11-09), uncertified rows only
        if p.get('label') != _cost.LABEL:
            probs.append(f'resources d{d}: label missing')
        if p.get('winner_rule_sha256') != digest:
            probs.append(f'resources d{d}: winner rule digest differs from the current sampler')
        probs += [f'resources d{d}: {x}' for x in _cost.ledger_problems(p)]
        probs += [f'resources d{d}: {x}' for x in p.get('problems', ['decomposition problems missing'])]
        if p.get('comparison_rows'):
            probs.append(f'resources d{d}: comparison rows while no configuration is certified')
        if not p.get('rows'):
            probs.append(f'resources d{d}: empty ledger')
        for var, per_c in (p.get('streams') or {}).items():
            for c, ks in per_c.items():
                for k, sc in ks.items():
                    if not sc.get('per_layer_equal_independent'):
                        probs.append(f'resources d{d} {var} c{c} k{k}: library activation differs from the independent scanner')
        for row in p.get('rows', []):
            v = row.get('values', {})
            if row.get('certified') or 'uncertified_configuration' not in row.get('label', ''):
                probs.append(f'resources d{d} {row.get("configuration")}: not labelled uncertified')
            for var in ('with_N', 'without_N'):
                r = v.get(var) or {}
                for other in ('E_series', 'E_direct'):
                    if r.get('E') is None or abs(r['E'] - r.get(other, float('nan'))) > 1e-6 * max(1.0, abs(r['E'])):
                        probs.append(f'resources d{d} noise {v.get("noise")} {var}: closed form != {other}')
                if not (r.get('interval') or {}).get('label', '').startswith('delta method'):
                    probs.append(f'resources d{d} noise {v.get("noise")} {var}: interval label missing')
            if sum(v.get('patterns', [])) != v.get('n'):
                probs.append(f'resources d{d} noise {v.get("noise")}: pattern total != n')
            # C_1 restricted to the IC qubits (without N_T) is the internal IC-only per-attempt cost
            c1 = set((p.get('C_1_IC_without_N') or {}).values())
            if c1 != {v.get('internal_C_per_attempt')}:
                probs.append(f'resources d{d} noise {v.get("noise")}: C_1(IC) {sorted(c1)} != internal C_per_attempt '
                             f'{v.get("internal_C_per_attempt")}')
    # an uncertified comparison row injected into a stored ledger is rejected
    forged = {'rows': [_cost.ledger_row('conditional', {'E': 1.0}, certified=False)], 'comparison_rows': [{'configuration': 'conditional'}]}
    if not _cost.ledger_problems(forged):
        probs.append('injected comparison row for a conditional (uncertified) configuration not rejected')
    probs += [f'd{d}: actual IC-conditioned ledger (areas, C_fail, L_fail, C_success(c, r)) missing' for d in DCOLORS if d not in stored]
    _metrics.record('outer_resource_ledger_mismatch_count', 'resources', probs,
                    {'fixtures': fx, 'aggregate_rows': agg['rows'], 'winner_rule_sha256': digest, 'winner_check': win, 'label': _resources.LABEL})
