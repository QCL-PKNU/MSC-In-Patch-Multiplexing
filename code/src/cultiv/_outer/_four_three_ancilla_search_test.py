"""Bounded joint repair within the declared three-ancilla diagnostic subset."""
import hashlib
import json
import os
from pathlib import Path
from cultiv._construction import _common_interface as ci
from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs
from cultiv._outer import _four_d4 as d4, _four_d4_algebra as algebra, _four_d4_repair_search as repair
from cultiv._outer._four_three_ancilla_diagnostic_test import augment
from cultiv._outer._four_three_ancilla_joint import ThreeCompletionModel


def run_joint_repair(*, resume_path=None, budgets=(4,16), iterations=3, witness_sources=(), timeout_seconds=60, model_type=ThreeCompletionModel, enumerate_all=False):
    path=REPO_ROOT/'.collab/checks/20261119-001349-864970/pytest-outer-diagnostic/d5_three_ancilla_incumbents.json'
    evidence=json.loads(path.read_text())
    roots=[r for r in evidence['trials'] if r.get('fixed_verification',{}).get('status')=='rejected_distance']
    base=d4.augmented_domain(fs.seam_domain(5,0,'W','g3o0kB','D3'),'D4b',include_rho=True)
    primitives=set()
    if enumerate_all:
        from cultiv._outer import _four_three_ancilla as three
        primitives.update(three.enumerate_primitives(dict(base,capacity=4)))
    else:
        for r in roots:primitives.update(augment(dict(base,capacity=4),r['selected'])['three_primitives'])
    dom=dict(base,capacity=4,three_ancilla_diagnostic=True,
             three_primitives=sorted(primitives,key=lambda p:(p.path,p.supports)))
    folder=Path(os.environ['COLLAB_METRICS_FILE']).parent
    progress={'scope':'capacity4 diagnosis, fixed coordinates, existing Z rows, declared three-ancilla X subset',
              'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
              'n_declared_three_primitives':len(primitives),
              'X_path_scope':'all allowed paths' if enumerate_all else 'six prior roots union',
              'physical_acceptance':False,
              'adoption_authorized':False,'history':[]}
    def save():
        (folder/'three_joint_repair_summary.json').write_text(json.dumps(progress,indent=2)+'\n')
    save()
    model=model_type(dom,backend='finite_domain')
    progress['model_class']=type(model).__name__
    progress['n_X_candidates']=len(model.xrows);progress['stage']='model built';save()
    if resume_path is not None:
        seed=json.loads(resume_path.read_text())
        model.seed_constraints(seed,minimum_distance=15)
        # Recheck saved intermediate Z selections and add the same necessary
        # R_b witnesses as the live solver, before its first new SAT call.
        full_basis=ci.gf2_nullspace(model.alg.u+[model.alg.t],len(model.alg.pn))
        rb_added=[]
        for h in seed['history']:
            if h['solver']['status']!='sat':continue
            for item in model.alg.r_b_bad(h['selected']):
                v=0
                for j in item:v ^= model.alg.b[j]
                if any((v&w).bit_count()%2 for w in model.boolean.witnesses):continue
                w=next(w for w in full_basis if (v&w).bit_count()%2)
                assert all(not (w&z).bit_count()%2 for z in model.alg.u+[model.alg.t])
                model.boolean.add_witness(w);rb_added.append(w)
        progress['independently_rechecked_R_b_witnesses_added']=len(rb_added)
        progress['resume_seed']={'path':str(resume_path.relative_to(REPO_ROOT)),
                                 'sha256':hashlib.sha256(resume_path.read_bytes()).hexdigest()}
        save()
    # Recompute the concrete short-error evidence against the independent target algebra.
    seen={(r['basis'],tuple(map(tuple,r['support']))) for r in model.distance_witnesses}
    for r in roots:
        z=[base['zc'][j] for j in r['selected']]
        ar=algebra.tcms_algebra(base['pw'],base['nw'],fs.used_strip(base,z),z)
        assert ar['direct_decision'] and ar['l1_agrees'] and ar['e_complement_pair']
        for error in r['fixed_verification']['distance_rejected']:
            support=list(map(tuple,error['support']))
            assert ci.verify_logical_witness(ar['code'],error['basis'],support)['ok']
            key=(error['basis'],tuple(support))
            if key not in seen:
                seen.add(key);model.add_distance_witness(error['basis'],support)
    # Each prior annihilator is merely a vector: regenerate the necessary
    # full-span condition with the NEW physical-X rows, never reuse old SAT clauses.
    for r in evidence['trials']:
        w=r['result'].get('witness')
        if w is None:continue
        v=sum(1 << (model.alg.sidx[tuple(q)] if tuple(q) in model.alg.sidx
                    else len(model.alg.strip)+model.alg.pidx[tuple(q)])
              for i,q in enumerate(w['coordinates']) if w['annihilator'] >> i & 1)
        if v not in model.full_span_witnesses:model.add_full_span_witness(v)
    from cultiv._outer._four_three_ancilla_cuts import import_conditions
    progress['regenerated_evidence'] = []
    for source_path, source_capacity in witness_sources:
        raw = source_path.read_bytes()
        imported = import_conditions(model, json.loads(raw),
                                     source_domain=dict(base, capacity=source_capacity))
        progress['regenerated_evidence'].append(dict(imported,
            path=str(source_path.relative_to(REPO_ROOT)), sha256=hashlib.sha256(raw).hexdigest()))
        save()
    preferences=[(v,j in roots[0]['selected']) for j,v in enumerate(model.boolean.selected)]
    reused=repair.BudgetSolver(model.boolean);model.boolean.solver=reused
    progress['initial_projection_constraints']=len(model.projection_witnesses)
    progress['initial_short_error_constraints']=len(model.distance_witnesses)
    progress['initial_full_span_constraints']=len(model.full_span_witnesses)
    progress['stage']='bounded joint search';save()
    for budget in budgets:
        reused.activate(repair.change_bound(model.boolean,preferences,budget))
        result=model.solve(timeout_seconds=timeout_seconds,iterations=iterations,minimum_distance=15,
                           checkpoint=folder/f'three_joint_repair_budget{budget}.json')
        progress['history'].append({'maximum_Z_changes':budget,'status':result['status'],
            'solver_results':[h['solver']['status'] for h in result['history']],
            'full_span_constraints':len(model.full_span_witnesses),
            'distance_constraints':len(model.distance_witnesses),
            'distance_rejections':[h['distance_rejected'] for h in result['history'] if 'distance_rejected'in h]})
        save()
        if result['status'] in ('static_distance_candidate','local_candidate_distance_unresolved'):break
    progress['stage']='bounded diagnosis finished';save()
    _metrics.record('four_three_ancilla_joint_repair_tool_mismatch_count','d5_joint_repair',[],progress)


def test_joint_repair_recent_three_ancilla_candidates():
    run_joint_repair()
