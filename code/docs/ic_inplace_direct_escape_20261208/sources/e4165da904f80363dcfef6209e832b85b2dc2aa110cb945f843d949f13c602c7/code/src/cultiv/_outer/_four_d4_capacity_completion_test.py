"""Proposal only: complete current Z incumbents with three checks per site.

Two-ancilla D4 gates, input codes, coordinates and distance15 remain fixed.
No relaxed-capacity result is adopted by this diagnostic.
"""

import hashlib
import json
import os
from pathlib import Path

import pytest

from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs
from cultiv._outer import _four_d4 as d4, _four_d4_local as local, _four_d4_joint as joint


@pytest.mark.parametrize('case', ['d5', 'common'])
def test_capacity_three_completes_current_incumbent(tmp_path, case):
    if case == 'd5':
        d, c, side, colour = 5, 0, 'W', 'B'
        source = '20261118-224117-827964/pytest-outer-diagnostic/d5_resume_candidate.json'
    else:
        d, c, side, colour = 3, 2, 'N', 'A'
        source = '20261118-215337-613518/pytest-outer-diagnostic/common_span_budget24_step0.json'
    path = REPO_ROOT/'.collab/checks'/source
    seed = json.loads(path.read_text())
    old = d4.augmented_domain(fs.seam_domain(d, c, side, f'g3o0k{colour}', 'D3'), 'D4b', include_rho=True)
    assert old['capacity'] == 2 and seed['domain_digest'] == fs.domain_digest(old)
    dom = dict(old, capacity=3)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    incumbents = [row['selected'] for row in seed['history'] if row['solver']['status'] == 'sat']
    assert incumbents
    history = []
    for number, selected in enumerate(reversed(incumbents[-4:])):
        completion = local.localise(dom, selected, timeout_seconds=30, iterations=100)
        row = {k: v for k, v in completion.items() if k not in ('code', 'selected_x', 'fixed_x', 'algebra', 'strip')}
        row['selected'] = selected
        if completion['ok']:
            model = joint.JointModel(dom, backend='finite_domain')
            model.seed_constraints(dict(seed, domain_digest=fs.domain_digest(dom)), minimum_distance=15)
            b = model.boolean
            keys = {(r['tile'].pauli, tuple(r['centres'])) for r in completion['selected_x']}
            keys |= {(t.pauli, (() if t.measure is None else (fs._k(t.measure),))) for t in completion['fixed_x']}
            b.solver.add(*[v == (j in set(selected)) for j, v in enumerate(b.selected)])
            b.solver.add(*[v == ((r['tile'].pauli, tuple(r['centres'])) in keys)
                           for v, r in zip(model.xselected, model.xrows)])
            checked = model.solve(timeout_seconds=90, iterations=1, minimum_distance=15,
                                 checkpoint=folder/f'{case}_capacity3_completed{number}.json')
            row['distance_check'] = checked['status']
            row['distances'] = checked.get('distances')
        history.append(row)
        report = {'proposal_only': True, 'physical_acceptance': False, 'adoption_authorized': False,
                  'current_capacity': 2, 'diagnostic_capacity': 3, 'ancillas_per_primitive': 2,
                  'minimum_distance': 15, 'source': source,
                  'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'history': history}
        (folder/f'{case}_capacity3_completion.json').write_text(json.dumps(report, indent=2, default=str)+'\n')
        if row.get('distance_check') == 'static_distance_candidate': break
    _metrics.record('four_d4_capacity_completion_tool_mismatch_count', case, [], report)
