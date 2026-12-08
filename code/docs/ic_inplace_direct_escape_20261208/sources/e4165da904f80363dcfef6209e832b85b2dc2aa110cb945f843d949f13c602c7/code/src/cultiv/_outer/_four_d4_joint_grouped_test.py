import itertools
import pytest
import json
import os
from pathlib import Path
from cultiv._outer import _metrics
from types import SimpleNamespace
from cultiv._outer import _four_d4_joint as joint, _four_d4_sat as sat, _four_d4_repair_search as repair
from cultiv._outer._four_d4_joint_grouped import GroupedCompletionModel
from cultiv._outer._four_d4_repair_search_test import rebuild


@pytest.mark.parametrize('old,p', [([1, 2], [1, 1, 2, 3]), ([1], [1, 3, 2, 3]), ([1, 1], [1, 3, 2, 3]), ([], [1, 3, 2, 3])])
def test_grouped_closure_against_original_and_exhaustive_span(old, p):
    z3 = sat.solver_module()
    a = [1, 1, 2, 3]
    xrows = [{'strip': 1, 'pn': 0}, {'strip': 0, 'pn': 1}]
    for witness in range(16):
        models = []
        for cls in (joint.JointModel, GroupedCompletionModel):
            m = cls.__new__(cls)
            ctx = z3.Context()
            b = SimpleNamespace(z3=z3, context=ctx, solver=z3.Solver(ctx=ctx),
                selected=[z3.Bool(f'z{i}', ctx) for i in range(4)])
            b.xor = lambda terms, b=b: sat.BooleanModel.xor(b, terms)
            m.boolean, m.alg = b, SimpleNamespace(a=a, b=p, strip=[0, 1])
            m.old_vectors, m.xrows = old, xrows
            m.z_columns = [sum(1 << j for j, v in enumerate([aa | pp << 2 for aa, pp in zip(a, p)]) if v >> i & 1) for i in range(4)]
            m.xselected = [z3.Bool(f'x{i}', ctx) for i in range(2)]
            m.strip_users = [[j for j, v in enumerate(a) if v >> i & 1] for i in range(2)]
            m.full_span_witnesses = []
            m.add_full_span_witness(witness)
            models.append(m)
        for zm in range(16):
            active = 0
            span = {0}
            for j in range(4):
                if zm >> j & 1:
                    active |= a[j]
                    v = a[j] | (p[j] << 2)
                    span |= {x ^ v for x in tuple(span)}
            for xm in range(4):
                hit = any((xm >> i & 1) and ((r['strip'] | r['pn'] << 2) & witness).bit_count() % 2
                          for i, r in enumerate(xrows))
                expected = hit or any((v ^ witness) & active == 0
                    and all((((v ^ witness) >> 2) & row).bit_count() % 2 == 0 for row in old)
                    for v in span)
                for m in models:
                    b = m.boolean
                    assumptions = [v == bool(zm >> j & 1) for j, v in enumerate(b.selected)]
                    assumptions += [v == bool(xm >> j & 1) for j, v in enumerate(m.xselected)]
                    assert (b.solver.check(*assumptions) == z3.sat) == expected
        assert len(models[1]._closure_groups()) == 3


def test_grouped_model_recovers_independently_verified_candidate():
    built = rebuild(3, 0, 'W', 'g3o0kB')
    model = GroupedCompletionModel(built['dom'], backend='finite_domain')
    for bit in range(8):
        model.add_full_span_witness(1 << bit)
    preferences, _ = repair.template_preferences(model, built)
    repair.limit_changes(model.boolean, preferences, 0)
    result = model.solve(timeout_seconds=30, iterations=4, minimum_distance=15)
    assert result['status'] == 'static_distance_candidate'
    assert result['selected'] == built['selected']
    assert all(r['status'] == 'exact' and r['value'] >= 15 for r in result['distances'].values())
    assert result['grouped_encoding']['grouped_columns'] <= result['grouped_encoding']['original_columns']

    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    report = {'candidate_status': result['status'], 'distances': result['distances'],
              'encoding': result['grouped_encoding'], 'full_span_constraints': len(result['full_span_witnesses']),
              'physical_acceptance': False}
    (folder/'grouped_encoding_verification.json').write_text(json.dumps(report, indent=2)+'\n')
    _metrics.record('four_d4_grouped_encoding_mismatch_count', 'known_candidate', [], report)
