"""Bounded approved three-ancilla Z repair, never an acceptance shortcut."""
import hashlib
import json
import os
from pathlib import Path
import pytest
from cultiv._construction import _common_interface as ci
from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs, _four_d4 as d4
from cultiv._outer import _four_three_ancilla as three, _four_three_ancilla_z as zd
from cultiv._outer import _four_d4_repair_search as repair
from cultiv._outer._four_three_ancilla_z_search import ThreeZModel
from cultiv._outer._four_three_ancilla_cuts import import_conditions


@pytest.mark.parametrize('case',['d5','common_d3'])
def test_three_Z_local_repair(case):
    if case=='d5':
        args=(5,0,'W','g3o0kB')
        seed_path=REPO_ROOT/'.collab/checks/20261119-012317-049043/pytest-outer-diagnostic/three_joint_repair_budget32.json'
        seed_capacity=4
    else:
        args=(3,2,'N','g3o0kA')
        seed_path=REPO_ROOT/'.collab/checks/20261118-215337-613518/pytest-outer-diagnostic/common_span_budget24_step0.json'
        seed_capacity=2
    seed=json.loads(seed_path.read_text())
    base=d4.augmented_domain(fs.seam_domain(*args,'D3'),'D4b',include_rho=True)
    source=dict(base,capacity=seed_capacity)
    assert fs.domain_digest(source)==seed['domain_digest']
    selection_path = (REPO_ROOT/'.collab/checks/20261118-224117-827964/pytest-outer-diagnostic/d5_resume_candidate.json'
                      if case=='d5' else seed_path)
    selection_seed=json.loads(selection_path.read_text())
    selection_source=dict(base,capacity=2)
    assert fs.domain_digest(selection_source)==selection_seed['domain_digest']
    selected=next(h['selected'] for h in reversed(selection_seed['history']) if h['solver']['status']=='sat')
    base=dict(base,capacity=4,three_ancilla_diagnostic=True)
    folder=Path(os.environ['COLLAB_METRICS_FILE']).parent
    progress={'case':args,'scope':'finite local Z repair, diagnostic only; no impossibility claim',
        'selection_source':str(selection_path.relative_to(REPO_ROOT)),
        'selection_source_sha256':hashlib.sha256(selection_path.read_bytes()).hexdigest(),
        'source':str(seed_path.relative_to(REPO_ROOT)),'source_sha256':hashlib.sha256(seed_path.read_bytes()).hexdigest(),
        'physical_acceptance':False,'adoption_authorized':False,'history':[]}
    def save(stage):
        progress['stage']=stage
        (folder/f'{case}_three_Z_summary.json').write_text(json.dumps(progress,indent=2)+'\n')
    save('enumerating allowed paths')
    all_paths=three.enumerate_primitives(base)
    base['three_primitives']=all_paths
    # Explicit finite repair domain: unchanged coordinates, only the support
    # family near the actual graft. Keep every old row and freeze distant
    # choices during search; report that restriction rather than claim UNSAT.
    anchor=set(base['graft_data'])
    near=lambda q:min(max(abs(q[0]-g[0]),abs(q[1]-g[1])) for g in anchor)<=2
    old_supports={t.support for t in base['zc']}
    candidates=[p for p in all_paths if p.support not in old_supports
                and len(p.support)>=2 and any(near(q) for q in p.support | p.ancillas)]
    # Choose one legal path per (support, centre set); reversed/root schedules
    # are equivalent here but retained as exact primitive evidence.
    candidates.sort(key=lambda p:(min(max(abs(q[0]-g[0]),abs(q[1]-g[1]))
        for q in p.support for g in anchor),-len(p.support),p.path,p.supports))
    pool=[];seen=set()
    for p in candidates:
        key=(p.support,p.ancillas)
        if key not in seen:seen.add(key);pool.append(p)
    extra=pool[:512]
    assert extra
    dom=zd.augment_z(base,extra)
    progress.update(allowed_three_paths=len(all_paths),nearby_novel_Z_paths=len(pool),
                    selected_Z_domain_paths=len(extra),original_Z_rows=dom['three_z_start'],
                    domain_manifest=dom['three_z_manifest_digest'],path_limit=512,repair_radius=2)
    save('building target algebra and model')
    model=ThreeZModel(dom)
    progress['X_candidates']=len(model.xrows)
    progress['conditions']=import_conditions(model,seed,source_domain=source,append_only_z=True)
    b=model.boolean
    # Actual new-Z use is mandatory in this diagnosis.
    b.solver.add(b.z3.Or(*b.selected[dom['three_z_start']:]))
    fixed=[]
    for j,tile in enumerate(dom['zc'][:dom['three_z_start']]):
        if not any(near(q) for q in tile.support | set(dom['centres_of'][j])):
            b.solver.add(b.selected[j] == (j in selected));fixed.append(j)
    progress['frozen_distant_original_Z_rows']=len(fixed)
    preferences=[(v,j in selected) for j,v in enumerate(b.selected)]
    reused=repair.BudgetSolver(b);b.solver=reused
    save('bounded search with actual three-Z use')
    for budget in (8,24):
        reused.activate(repair.change_bound(b,preferences,budget))
        result=model.solve(timeout_seconds=120,iterations=6,minimum_distance=15,
                           checkpoint=folder/f'{case}_three_Z_budget{budget}.json')
        progress['history'].append({'budget':budget,'status':result['status'],
            'solver_results':[h['solver'] for h in result['history']],
            'selected_three_Z_count':sum(j>=dom['three_z_start'] for j in result.get('selected',[])),
            'distance_rejections':[h['distance_rejected'] for h in result['history'] if 'distance_rejected' in h]})
        save('bounded search')
        if result['status'] in ('static_distance_candidate','local_candidate_distance_unresolved'):break
    save('bounded diagnosis finished')
    _metrics.record('four_three_Z_diagnostic_tool_mismatch_count',case,[],progress)
