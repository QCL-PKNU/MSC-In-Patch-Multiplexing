"""Common north-A diagnosis with all enumerated allowed three-site X paths."""
import hashlib
import json
import os
from pathlib import Path
from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs, _four_d4 as d4
from cultiv._outer import _four_three_ancilla as three, _four_d4_repair_search as repair
from cultiv._outer._four_three_ancilla_joint import ThreeCompletionModel
from cultiv._outer._four_three_ancilla_cuts import import_conditions


def run_common_north_a_three_ancilla_search(model_type=ThreeCompletionModel):
    source = REPO_ROOT/'.collab/checks/20261118-215337-613518/pytest-outer-diagnostic/common_span_budget24_step0.json'
    seed = json.loads(source.read_text())
    base = d4.augmented_domain(fs.seam_domain(3,2,'N','g3o0kA','D3'),'D4b',include_rho=True)
    dom = dict(base, capacity=4, three_ancilla_diagnostic=True)
    dom['three_primitives'] = three.enumerate_primitives(dom)
    selected = next(h['selected'] for h in reversed(seed['history']) if h['solver']['status']=='sat')
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    progress = {'stage':'enumerated','case':[3,2,'N','g3o0kA'], 'capacity':4,
        'three_primitives':len(dom['three_primitives']), 'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'physical_acceptance':False,'adoption_authorized':False,'history':[]}
    def save():
        (folder/'common_three_search_summary.json').write_text(json.dumps(progress,indent=2)+'\n')
    save()
    model = model_type(dom,backend='finite_domain')
    progress['model_class'] = type(model).__name__
    progress.update(stage='model built',X_candidates=len(model.xrows)); save()
    progress['regenerated_conditions'] = import_conditions(model,seed,source_domain=base)
    preferences = [(v,j in selected) for j,v in enumerate(model.boolean.selected)]
    reused = repair.BudgetSolver(model.boolean); model.boolean.solver = reused
    progress['stage']='bounded search'; save()
    for budget in (16,32):
        reused.activate(repair.change_bound(model.boolean,preferences,budget))
        result = model.solve(timeout_seconds=180,iterations=8,minimum_distance=15,
                             checkpoint=folder/f'common_three_budget{budget}.json')
        progress['history'].append({'Z_change_budget':budget,'status':result['status'],
            'solver_results':[h['solver']['status'] for h in result['history']],
            'distance_rejections':[h['distance_rejected'] for h in result['history'] if 'distance_rejected' in h]})
        save()
        if result['status'] in ('static_distance_candidate','local_candidate_distance_unresolved'):break
    progress['stage']='bounded diagnosis finished'; save()
    _metrics.record('four_three_ancilla_common_tool_mismatch_count','d3_common',[],progress)


def test_common_north_a_three_ancilla_search():
    run_common_north_a_three_ancilla_search()
