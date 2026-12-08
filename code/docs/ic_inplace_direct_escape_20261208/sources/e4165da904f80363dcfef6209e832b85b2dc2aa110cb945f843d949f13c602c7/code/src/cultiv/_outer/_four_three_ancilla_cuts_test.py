"""Do not let cross-domain evidence reject an independently known good code."""
import copy
import json
import pytest
from cultiv._construction import _common_interface as ci
from cultiv._outer import _four_seam as fs, _four_d4_repair_search as repair
from cultiv._outer._four_d4_repair_search_test import rebuild
from cultiv._outer._four_three_ancilla_joint import ThreeCompletionModel
from cultiv._outer._four_three_ancilla_cuts import import_conditions


def test_regenerated_conditions_preserve_known_distance_and_reject_bad_bindings():
    built = rebuild(3, 0, 'W', 'g3o0kB')
    source = built['dom']
    target = dict(source, capacity=4, three_ancilla_diagnostic=True, three_primitives=[])
    model = ThreeCompletionModel(target, backend='finite_domain')
    state = {'domain_digest': fs.domain_digest(source), 'minimum_distance': 15,
             'inputs_digest': ci._sha(json.dumps([ci.code_json(source[k]) for k in ('pw', 'nw')])),
             'x_domain_digest': 'deliberately different X candidates',
             'full_span_witnesses': [1 << i for i in range(min(4, len(model.alg.strip)))],
             'distance_witnesses': [{'basis': 'Z', 'support': [q]} for q in model.alg.pn[:4]],
             'R_b_witnesses': [model.logical_x_witness],
             'status': 'solver_unsat_unverified'}
    for fault in ('domain', 'input', 'distance', 'full_vector', 'rb_vector', 'support', 'basis', 'duplicate', 'strip_order'):
        bad, dom = copy.deepcopy(state), dict(source)
        if fault == 'domain': bad['domain_digest'] = 'wrong'
        elif fault == 'input': bad['inputs_digest'] = 'wrong'
        elif fault == 'distance': bad['minimum_distance'] = 2
        elif fault == 'full_vector': bad['full_span_witnesses'].append(-1)
        elif fault == 'rb_vector': bad['R_b_witnesses'].append(1 << len(model.alg.pn))
        elif fault == 'support': bad['distance_witnesses'].append({'basis':'Z','support':[(10000,10000)]})
        elif fault == 'basis': bad['distance_witnesses'][0]['basis'] = 'Y'
        elif fault == 'duplicate': bad['distance_witnesses'][0]['support'] *= 2
        elif fault == 'strip_order': dom['strip'] = list(reversed(dom['strip']))
        before = (len(model.boolean.solver.assertions()), len(model.full_span_witnesses), len(model.distance_witnesses))
        with pytest.raises(ValueError): import_conditions(model, bad, source_domain=dom)
        assert before == (len(model.boolean.solver.assertions()), len(model.full_span_witnesses), len(model.distance_witnesses))
    proof = import_conditions(model, state, source_domain=source)
    assert proof['copied_search_restrictions'] == proof['copied_solver_clauses'] == 0
    assert import_conditions(model, state, source_domain=source)['regenerated'] == dict(R_b=0, full_span=0, distance=0)
    preferences, _ = repair.template_preferences(model, built)
    repair.limit_changes(model.boolean, preferences, 0)
    result = model.solve(timeout_seconds=30, iterations=4, minimum_distance=15)
    assert result['status'] == 'static_distance_candidate'
    assert {b:r['value'] for b,r in result['distances'].items()} == {'X':32, 'Z':15}
    assert not result['physical_acceptance']
