"""Counterexample-guided Z diagnosis with demand-built physical-X conditions."""
import hashlib
import json
import os
from pathlib import Path
import pytest
from cultiv._outer import REPO_ROOT, _metrics, _four_three_ancilla_local as local
from cultiv._outer import _four_d4_repair_search as repair
from cultiv._outer._four_three_ancilla_z_first_test import rebuild_d5_Z_first_domain
from cultiv._outer._four_three_ancilla_z_common_first_test import rebuild_common_Z_first_domain
from cultiv._outer._four_three_ancilla_z_lazy import LazyThreeZModel


@pytest.mark.parametrize('case',['d5','common_d3'])
def test_lazy_three_Z_diagnosis(case):
    if case=='d5':
        path=REPO_ROOT/'.collab/checks/20261119-085312-175270/pytest-outer-diagnostic/d5_Z_first.json'
        dom=rebuild_d5_Z_first_domain()
    else:
        path=REPO_ROOT/'.collab/checks/20261119-085649-904415/pytest-outer-diagnostic/common_Z_first.json'
        dom=rebuild_common_Z_first_domain()
    source=json.loads(path.read_text())
    assert dom['three_z_manifest_digest']==source['manifest_digest']
    folder=Path(os.environ['COLLAB_METRICS_FILE']).parent
    out={'source':str(path.relative_to(REPO_ROOT)),'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
         'manifest_digest':dom['three_z_manifest_digest'],'physical_acceptance':False,'adoption_authorized':False,
         'history':[],'stage':'building lazy model'}
    def save():
        (folder/f'{case}_lazy_three_Z_summary.json').write_text(json.dumps(out,indent=2)+'\n')
    save()
    model=LazyThreeZModel(dom);b,alg=model.boolean,model.alg
    for row in source['history']:
        for w in row.get('R_b_conditions_added',[]):
            if w not in b.witnesses:b.add_witness(w)
    # Recompute a few concrete all-local-span counterexamples, then rebuild
    # each condition in the target model; no old clauses or verdicts copied.
    for row in [h for h in source['history'] if h.get('locality',{}).get('status')=='local_span_obstruction'][:4]:
        complete=local.localise(dom,row['selected'],timeout_seconds=15,iterations=200)
        assert complete['status']=='local_span_obstruction'
        w=complete['witness']
        vector=sum(1<<(alg.sidx[tuple(q)] if tuple(q) in alg.sidx else len(alg.strip)+alg.pidx[tuple(q)])
                   for i,q in enumerate(w['coordinates']) if w['annihilator']>>i&1)
        if vector not in model.full_span_witnesses:model.add_full_span_witness(vector)
    if case=='d5':model.add_distance_witness('Z',[(.5,-1.5)])
    b.solver.add(b.z3.Or(*b.selected[dom['three_z_start']:]))
    anchor=list(map(tuple,source['anchors']))
    near=lambda q:min(max(abs(q[0]-g[0]),abs(q[1]-g[1])) for g in anchor)<=2
    # Recover the actual original root by stripping added rows from the
    # original input selection file, not from an unrelated timeout state.
    rootfile=(REPO_ROOT/'.collab/checks/20261118-224117-827964/pytest-outer-diagnostic/d5_resume_candidate.json'
              if case=='d5' else REPO_ROOT/'.collab/checks/20261118-215337-613518/pytest-outer-diagnostic/common_span_budget24_step0.json')
    root=json.loads(rootfile.read_text())
    preferred=next(h['selected'] for h in reversed(root['history']) if h['solver']['status']=='sat')
    fixed=0
    for j,tile in enumerate(dom['zc'][:dom['three_z_start']]):
        if not any(near(q) for q in tile.support | set(dom['centres_of'][j])):
            b.solver.add(b.selected[j] == (j in preferred));fixed+=1
    preferences=[(v,j in preferred) for j,v in enumerate(b.selected)]
    reused=repair.BudgetSolver(b);b.solver=reused
    out.update(stage='lazy counterexample search',X_candidates=len(model.xrows),
               initially_constructed_X=len(model.xselected.cache),fixed_Z_rows=fixed)
    save()
    for budget in (12,32):
        reused.activate(repair.change_bound(b,preferences,budget))
        result=model.solve(timeout_seconds=60,iterations=12,minimum_distance=15,
                           checkpoint=folder/f'{case}_lazy_three_Z_budget{budget}.json')
        out['history'].append({'budget':budget,'status':result['status'],
                              'constructed_X_conditions':result['constructed_X_conditions'],
                              'trials':result['history']})
        save()
        if result['status'] in ('static_distance_candidate','local_candidate_distance_unresolved'):break
    out['stage']='bounded lazy diagnosis finished';save()
    _metrics.record('four_three_Z_lazy_search_tool_mismatch_count',case,[],out)
