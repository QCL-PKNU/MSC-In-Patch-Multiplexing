"""plan-16/20 R4 / R1(2) / R7 / R8 acceptance: the four production (8 cells x 4 sides) with its section-1 identity
channel, section-2 instruments, contract negatives, the R1 contract part, policy, decoder and injection records.
Until S7 generates them every required record is missing and counted (never a placeholder pass).  The negative-
control metric is computed from each record's stored negatives (every required control rejected), never from
record presence."""

from cultiv._outer import _four_status as fs
from cultiv._outer import _metrics


def test_four_production_contract():
    probs, rep = fs.required('four_production', 'case', '_four_production', 'production_problems')
    recs = rep.pop('records')
    _metrics.record('four_production_contract_mismatch_count', 'four_production', probs, rep, assert_zero=False)
    neg = []
    for tag in [' '.join(f'{f}{v}' for f, v in k.items()) for k in fs._artifacts._required_keys('case')]:
        neg += fs.negatives_problems(tag, recs.get(tag), fs.PRODUCTION_NEGATIVES) if tag in recs else [f'{tag}: negative controls not run (record missing)']
    _metrics.record('four_production_negative_control_miss_count', 'four_production_negatives', neg, {'n_records': len(recs)}, assert_zero=False)
    assert not probs and not neg, (probs[:4], neg[:4])


def test_four_freeze_policy_decoder_injection():
    out = {}
    for metric, (kind, scope, fn) in {
            'outer_internal_freeze_mismatch_count': ('four_freeze', 'cell_k', 'freeze_problems'),
            'outer_preparation_policy_mismatch_count': ('four_policy', 'cell', 'policy_problems'),
            'outer_decoder_ledger_mismatch_count': ('four_decoder', 'cell', 'decoder_problems'),
            'outer_injection_p3_tool_mismatch_count': ('four_injection', 'cell', 'injection_problems')}.items():
        probs, rep = fs.required(kind, scope, '_four_production', fn)
        rep.pop('records')
        _metrics.record(metric, kind, probs, rep, assert_zero=False)
        out[kind] = probs
    assert not any(out.values()), {k: v[:2] for k, v in out.items()}


def test_metric_derivation_fixtures():
    """The negative-control and collision metrics reject records that exist but are incomplete or failing."""
    fx = fs.metric_fixtures()
    probs = [f'metric derivation fixture {k} failed' for k, v in fx.items() if not v]
    _metrics.record('four_production_negative_control_miss_count', 'metric_derivation_fixtures', probs, fx)
