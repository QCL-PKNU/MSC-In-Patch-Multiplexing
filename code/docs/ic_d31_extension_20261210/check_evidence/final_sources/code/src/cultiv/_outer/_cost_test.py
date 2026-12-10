"""R10 cost acceptance (part of ``outer_resource_ledger_mismatch_count``).

Tool part: hand fixture (library rule == independent scanner == hand values), the rejected first/last-touch rule
is detected, closed form == series == direct per-stream sum, analytic delta gradient == numeric, comparison rows
refused for uncertified configurations, comparison-type fields refused in ledger rows, an injected comparison row
of a conditional candidate is rejected.

Real-stream part (d3, d5; evaluation chain, k = 0 production stream): the first attempt's IC-only cumulative
activation C_1(IC) equals the internal ``C_per_attempt`` (same rule, completion boundary B_open), the library and
the independent scanner agree on the whole stream, and the stream uses no reset alias outside R / RX.
"""

import json

from cultiv._outer import DCOLORS
from cultiv._outer import _cost
from cultiv._outer import _metrics


def _internal_c(d: int) -> list[float]:
    from cultiv._outer import _resources
    agg = json.loads(_resources.AGGREGATE.read_text())
    return sorted({float(c['cost']['C_per_attempt']) for c in agg['cells'] if c.get('dcolor') == d})


def test_cost_fixtures():
    fx = _cost.fixtures()
    probs = [f'cost fixture {k} failed' for k, v in fx.items() if not v]
    _metrics.record('outer_resource_ledger_mismatch_count', 'cost_fixtures', probs, {'fixtures': fx})


def test_cost_real_baseline():
    from cultiv._outer import _production as prd
    probs, rep = [], {}
    for d in DCOLORS:
        built = prd.build(d, 0, prd.evaluation_chain(d, 0))
        lay = prd.layered(built)
        A = lay['boundaries']['B_open']
        nt = set(built['roles']['N_T'])
        layers = lay['layers']
        ic = {t.value for L in layers[:A] for inst in L for t in inst.targets_copy()
              if not (t.is_combiner or t.is_measurement_record_target)} - nt
        try:
            lib = _cost.activation_counts(layers, None)
        except ValueError as ex:
            probs.append(f'd{d}: reset alias outside R / RX in the stream ({ex})')
            continue
        ind = _cost.independent_activation(layers, None)
        c1 = sum(_cost.activation_counts(layers[:A], ic))
        want = _internal_c(d)
        rep[d] = {'C_1_IC': c1, 'internal_C_per_attempt': want, 'A': A, 'n_layers': len(layers), 'K_total': sum(lib)}
        if lib != ind:
            probs.append(f'd{d}: library activation differs from the independent scanner')
        if want != [float(c1)]:
            probs.append(f'd{d}: C_1(IC) {c1} != internal C_per_attempt {want}')
    _metrics.record('outer_resource_ledger_mismatch_count', 'cost_baseline', probs, rep)
