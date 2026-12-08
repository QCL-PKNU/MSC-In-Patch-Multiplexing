"""Capacity2 local Z repair around a concrete full-local-X obstruction.

Restrictions only order the search; every candidate uses unchanged exact
physical-domain, complete-span, split, and distance>=15 acceptance checks.
"""
import hashlib
import json
import os
from pathlib import Path
from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs
from cultiv._outer import _four_d4 as d4, _four_d4_local as local, _four_d4_repair_search as repair
from cultiv._outer._four_d4_joint_grouped import GroupedCompletionModel


def test_repair_d5_near_missing_local_x(tmp_path):
    path = REPO_ROOT/'.collab/checks/20261118-225606-552818/pytest-outer-diagnostic/d5_completion_seed.json'
    raw = path.read_bytes()
    seed = json.loads(raw)
    selected = next(h['selected'] for h in reversed(seed['history']) if h['solver']['status'] == 'sat')
    dom = d4.augmented_domain(fs.seam_domain(5, 0, 'W', 'g3o0kB', 'D3'), 'D4b', include_rho=True)
    assert dom['capacity'] == 2 and seed['domain_digest'] == fs.domain_digest(dom)
    missing = local.localise(dom, selected, timeout_seconds=30, iterations=100)
    assert missing['status'] == 'local_span_obstruction'
    witness = missing['witness']
    support = [tuple(q) for i, q in enumerate(witness['coordinates']) if witness['annihilator'] >> i & 1]
    assert support
    model = GroupedCompletionModel(dom, backend='finite_domain')
    model.seed_constraints(seed, minimum_distance=15)
    reused = repair.BudgetSolver(model.boolean)
    model.boolean.solver = reused
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    history = []
    for radius in (2, 4, 8):
        mutable = {j for j, tile in enumerate(dom['zc'])
                   if any(max(abs(q[0]-w[0]), abs(q[1]-w[1])) <= radius
                          for q in tile.support for w in support)}
        preferences = [(v, j in set(selected)) for j, v in enumerate(model.boolean.selected) if j not in mutable]
        reused.activate(repair.change_bound(model.boolean, preferences, 0))
        result = model.solve(timeout_seconds=180, iterations=12, minimum_distance=15,
                             checkpoint=folder/f'd5_local_repair_radius{radius}.json')
        history.append({'radius': radius, 'mutable_Z_count': len(mutable),
                        'fixed_Z_count': len(preferences), 'status': result['status'],
                        'history': result['history'], 'distances': result.get('distances'),
                        'grouped_encoding': result['grouped_encoding']})
        report = {'capacity': 2, 'minimum_distance': 15, 'physical_acceptance': False,
                  'restricted_search_only': True, 'source_sha256': hashlib.sha256(raw).hexdigest(),
                  'repair_centre_support': support, 'history': history}
        (folder/'d5_local_repair_summary.json').write_text(json.dumps(report, indent=2)+'\n')
        if result['status'] in ('static_distance_candidate', 'local_candidate_distance_unresolved'):
            break
    _metrics.record('four_d4_local_repair_tool_mismatch_count', 'd5', [], report)
