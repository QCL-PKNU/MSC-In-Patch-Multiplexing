"""Independent full local-X completion of fixed-Z search incumbents.

An obstruction annihilating ALL compatible local X checks is stronger than
one annihilating only the solver's current subset. Both are rechecked by the
same exact algebra; no extra physical primitive or capacity is introduced.
"""

import hashlib
import json
import os
from pathlib import Path

from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs
from cultiv._outer import _four_d4 as d4, _four_d4_joint as joint, _four_d4_local as local


def test_complete_d5_recent_incumbents(tmp_path):
    source = REPO_ROOT/'.collab/checks/20261118-224117-827964/pytest-outer-diagnostic/d5_resume_candidate.json'
    raw = source.read_bytes()
    seed = json.loads(raw)
    dom = d4.augmented_domain(fs.seam_domain(5, 0, 'W', 'g3o0kB', 'D3'), 'D4b', include_rho=True)
    model = joint.JointModel(dom, backend='finite_domain')
    model.seed_constraints(seed, minimum_distance=15)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    history = []
    candidates = [h['selected'] for h in seed['history'] if h['solver']['status'] == 'sat']
    assert candidates, 'no concrete Z incumbent to complete'
    for selected in candidates[-5:]:
        result = local.localise(dom, selected, timeout_seconds=30, iterations=100)
        row = {k: v for k, v in result.items() if k not in ('code', 'selected_x', 'fixed_x', 'algebra', 'strip')}
        row['selected'] = selected
        if result['status'] == 'local_span_obstruction':
            witness = result['witness']
            alg = model.alg
            mask = sum(1 << (alg.sidx[tuple(q)] if tuple(q) in alg.sidx else len(alg.strip)+alg.pidx[tuple(q)])
                       for i, q in enumerate(witness['coordinates']) if witness['annihilator'] >> i & 1)
            if mask not in model.full_span_witnesses:
                model.add_full_span_witness(mask)
            row['joint_witness'] = mask
        elif result['ok']:
            # Pin the complete independently checked realization, then use
            # the unchanged joint algebra/locality/distance acceptance path.
            keys = {(r['tile'].pauli, tuple(r['centres'])) for r in result['selected_x']}
            keys |= {(t.pauli, (() if t.measure is None else (fs._k(t.measure),))) for t in result['fixed_x']}
            b = model.boolean
            b.solver.add(*[v == (j in set(selected)) for j, v in enumerate(b.selected)])
            b.solver.add(*[v == ((r['tile'].pauli, tuple(r['centres'])) in keys)
                           for v, r in zip(model.xselected, model.xrows)])
            checked = model.solve(timeout_seconds=90, iterations=1, minimum_distance=15,
                                  checkpoint=folder/'d5_completed_candidate.json')
            row['distance_check_status'] = checked['status']
            history.append(row)
            break
        history.append(row)
    # Export only universally necessary obstruction cuts, never the fixed
    # candidate equalities or any other heuristic search constraint.
    exported = dict(seed, full_span_witnesses=model.full_span_witnesses,
                    distance_witnesses=model.distance_witnesses,
                    status='completion_diagnostic_only', physical_acceptance=False)
    (folder/'d5_completion_seed.json').write_text(json.dumps(exported, indent=2)+'\n')
    report = {'source_sha256': hashlib.sha256(raw).hexdigest(), 'history': history,
              'physical_acceptance': False, 'capacity': 2, 'minimum_distance': 15}
    (folder/'d5_completion_diagnostic.json').write_text(json.dumps(report, indent=2, default=str)+'\n')
    _metrics.record('four_d4_completion_tool_mismatch_count', 'd5', [], report)
