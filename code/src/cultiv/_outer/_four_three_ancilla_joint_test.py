"""Positive and negative exact controls for three-ancilla joint diagnosis."""
import json
import os
from pathlib import Path
from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs, _four_d4 as d4
from cultiv._outer import _four_d4_repair_search as repair
from cultiv._outer._four_three_ancilla_joint import ThreeCompletionModel
from cultiv._outer._four_d4_repair_search_test import rebuild
from cultiv._outer._four_three_ancilla_diagnostic_test import augment


def test_joint_retains_known_d3_distance_candidate():
    built=rebuild(3,0,'W','g3o0kB')
    dom=dict(built['dom'],three_ancilla_diagnostic=True,three_primitives=[])
    model=ThreeCompletionModel(dom,backend='finite_domain')
    preferences,_=repair.template_preferences(model,built)
    repair.limit_changes(model.boolean,preferences,0)
    result=model.solve(timeout_seconds=30,iterations=4,minimum_distance=15)
    assert result['status']=='static_distance_candidate'
    assert {b:r['value'] for b,r in result['distances'].items()}=={'X':32,'Z':15}
    assert not result['physical_acceptance'] and not result['adoption_authorized']
    _metrics.record('four_three_ancilla_joint_control_mismatch_count','positive_d3',[],
                    {'status':result['status'],'distances':result['distances']})


def test_joint_rejects_real_three_ancilla_complete_distance_one():
    seed=json.loads((REPO_ROOT/'.collab/checks/20261118-224117-827964/pytest-outer-diagnostic/d5_resume_candidate.json').read_text())
    selected=next(h['selected'] for h in reversed(seed['history']) if h['solver']['status']=='sat')
    dom=augment(dict(d4.augmented_domain(fs.seam_domain(5,0,'W','g3o0kB','D3'),
                    'D4b',include_rho=True),capacity=4),selected)
    model=ThreeCompletionModel(dom,backend='finite_domain')
    for j,v in enumerate(model.boolean.selected):model.boolean.solver.add(v == (j in selected))
    assert any(r['kind']=='three_ancilla_diagnostic' and len(r['centres'])==3 for r in model.xrows)
    folder=Path(os.environ['COLLAB_METRICS_FILE']).parent
    result=model.solve(timeout_seconds=30,iterations=10,minimum_distance=15,
                       checkpoint=folder/'three_joint_pinned_distance1.json')
    assert any(h.get('distance_rejected',{}).get('basis')=='Z' for h in result['history'])
    assert result['history'][0]['distance_rejected']['basis']=='Z'
    assert result['history'][0]['new_projection_constraints']==0
    assert result['distances']['Z']['value']==1
    assert result['status']!='static_distance_candidate' and not result['physical_acceptance']
    assert result['selected_three_primitives']
    _metrics.record('four_three_ancilla_joint_control_mismatch_count','negative_d5',[],
                    {'status':result['status'],'distances':result['distances'],
                     'three_primitives':len(result['selected_three_primitives'])})
