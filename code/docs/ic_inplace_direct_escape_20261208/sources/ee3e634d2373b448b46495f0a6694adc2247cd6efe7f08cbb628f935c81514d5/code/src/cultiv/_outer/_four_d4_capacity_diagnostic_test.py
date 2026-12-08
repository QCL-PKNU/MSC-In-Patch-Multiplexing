"""Proposal-only capacity diagnostic; never a current-D4b acceptance result.

All physical coordinates, primitive supports, input codes and distance rules
are unchanged. Capacity 3 is outside the currently tested capacity-2 family;
any result requires separate review and complete physical verification before
adoption. Previous solver verdicts are not imported, only necessary cuts.
"""

import json
import os
from pathlib import Path
import pytest

from cultiv._outer import REPO_ROOT, _metrics
from cultiv._outer import _four_d4 as d4
from cultiv._outer import _four_d4_joint as joint
from cultiv._outer import _four_seam as fs


@pytest.mark.parametrize('d,c,side,cand,source', [
    (3, 2, 'N', 'g3o0kA', '20261118-120908-615001/d4_d3c2N_common_colour_A_reflected.json'),
    (5, 0, 'W', 'g3o0kB', '20261118-114828-004608/d4_d5c0W_no_coverage_continue.json'),
])
def test_proposal_capacity_three_diagnostic(tmp_path, d, c, side, cand, source):
    check, name = source.split('/')
    old = d4.augmented_domain(fs.seam_domain(d, c, side, cand, 'D3'), 'D4b', include_rho=True)
    assert old['capacity'] == 2
    state = json.loads((REPO_ROOT / '.collab/checks' / check / 'pytest-outer-diagnostic' / name).read_text())
    assert state['domain_digest'] == fs.domain_digest(old)
    dom = dict(old, capacity=3)
    model = joint.JointModel(dom, require_strip_x_coverage=False, backend='finite_domain')
    # The only modified input is the proposed capacity. The seed validator
    # still rechecks every input-code/X-domain identity and necessary cut.
    state['domain_digest'] = fs.domain_digest(dom)
    model.seed_constraints(state, minimum_distance=15)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    tag = f'd4_d{d}c{c}{side}_{cand}_capacity3_proposal'
    proposal = {'scope': 'proposal-only capacity diagnostic outside current capacity2 family',
                'current_capacity': 2, 'proposed_capacity': 3,
                'source_check': check, 'adoption_authorized_by_this_test': False,
                'physical_acceptance': False, 'distance_required': 15}
    (folder / (tag+'_scope.json')).write_text(json.dumps(proposal, indent=2)+'\n')
    result = model.solve(timeout_seconds=120, iterations=40, minimum_distance=15, checkpoint=folder / (tag+'.json'))
    _metrics.record('four_d4_capacity_proposal_tool_mismatch_count', tag, [], dict(proposal, result=result))


def test_d5_capacity_three_continuation_proposal(tmp_path):
    """Longer proposal analysis only; current physical family remains capacity2."""
    old = d4.augmented_domain(fs.seam_domain(5, 0, 'W', 'g3o0kB', 'D3'), 'D4b', include_rho=True)
    assert old['capacity'] == 2
    dom = dict(old, capacity=3)
    source = REPO_ROOT/'.collab/checks/20261118-131139-331896/pytest-outer-diagnostic/d4_d5c0W_g3o0kB_capacity3_proposal.json'
    state = json.loads(source.read_text())
    assert state['domain_digest'] == fs.domain_digest(dom)
    model = joint.JointModel(dom, require_strip_x_coverage=False, backend='finite_domain')
    model.seed_constraints(state, minimum_distance=15)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    tag = 'd4_d5c0W_capacity3_continuation_proposal'
    scope = {'scope': 'proposal-only continuation outside current capacity2 family',
             'current_capacity': 2, 'diagnostic_capacity': 3, 'source_check': '20261118-131139-331896',
             'adoption_authorized_by_this_test': False, 'physical_acceptance': False,
             'minimum_distance': 15}
    (folder/(tag+'_scope.json')).write_text(json.dumps(scope, indent=2)+'\n')
    result = model.solve(timeout_seconds=600, iterations=4, minimum_distance=15, checkpoint=folder/(tag+'.json'))
    _metrics.record('four_d4_capacity_proposal_tool_mismatch_count', tag, [], dict(scope, result=result))
