"""Diagnostic alternative: same two-ancilla primitive, up to three checks/site.

This does not change the adopted family. A candidate needs separate physical
review and full circuit verification; distance and input criteria stay fixed.
"""

import json
import os
from pathlib import Path

import pytest

from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs
from cultiv._outer import _four_d4 as d4, _four_d4_joint as joint
from cultiv._outer import _four_d4_candidate as candidate, _four_d4_repair_search as repair


@pytest.mark.parametrize('d,c,side,colour,source_c', [(5, 0, 'W', 'B', 0), (3, 2, 'N', 'A', 1)], ids=['d5', 'common'])
def test_template_capacity_proposal(tmp_path, d, c, side, colour, source_c):
    old = d4.augmented_domain(fs.seam_domain(d, c, side, f'g3o0k{colour}', 'D3'), 'D4b', include_rho=True)
    dom = dict(old, capacity=3)
    if d == 5:
        built = candidate.rebuild(REPO_ROOT/'code/docs/outer/d4_d5c0W_g3o0kB_rejected_local_candidate_20261118.json',
                                  d=5, c=0, side='W', cand='g3o0kB')
        path = REPO_ROOT/'.collab/checks/20261118-205800-375643/pytest-outer-diagnostic/d4_d5_native_repair_budget48.json'
    else:
        built = candidate.rebuild(REPO_ROOT/'code/docs/outer/d4_d3c1N_g3o0kA_distance_candidate_20261118.json',
                                  d=3, c=1, side='N', cand='g3o0kA')
        path = REPO_ROOT/'.collab/checks/20261118-204244-322476/pytest-outer-diagnostic/d4_d3c2N_g3o0kA_template_repair_budget64.json'
    state = json.loads(path.read_text())
    assert old['capacity'] == 2 and state['domain_digest'] == fs.domain_digest(old)
    # Capacity is the sole changed domain field. Algebra, complete-X-span and
    # short-error cuts remain necessary in the relaxed capacity family.
    state['domain_digest'] = fs.domain_digest(dom)
    model = joint.JointModel(dom, backend='finite_domain')
    model.seed_constraints(state, minimum_distance=15)
    prefs, anchor = repair.template_preferences(model, built)
    if d == 3:
        prefs = prefs[:len(model.boolean.selected)]
    reuse = repair.BudgetSolver(model.boolean)
    model.boolean.solver = reuse
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    tag = f'd{d}_template_capacity3'
    scope = {'proposal_only': True, 'adoption_authorized_by_this_test': False,
             'physical_acceptance': False, 'current_capacity': 2, 'diagnostic_capacity': 3,
             'distance_required': 15, 'primitive_ancillas': 2,
             'inputs_coordinates_and_P2_unchanged': True, 'template': anchor, 'history': []}
    for budget in (16, 64):
        reuse.activate(repair.change_bound(model.boolean, prefs, budget))
        result = model.solve(timeout_seconds=300, iterations=10, minimum_distance=15,
                             checkpoint=folder/f'{tag}_budget{budget}.json')
        scope['history'].append({'budget': budget, 'status': result['status']})
        (folder/f'{tag}_scope.json').write_text(json.dumps(scope, indent=2)+'\n')
        if result['status'] in ('static_distance_candidate', 'local_candidate_distance_unresolved'):
            break
    _metrics.record('four_d4_capacity_proposal_tool_mismatch_count', tag, [], dict(scope, result=result))
