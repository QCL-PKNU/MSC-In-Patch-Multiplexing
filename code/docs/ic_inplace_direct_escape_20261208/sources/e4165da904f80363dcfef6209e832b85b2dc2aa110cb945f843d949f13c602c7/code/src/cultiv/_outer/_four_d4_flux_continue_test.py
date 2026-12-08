"""Constructive capacity2 flux closure using only existing local Z checks."""
import json
import os
from pathlib import Path
from cultiv._outer import REPO_ROOT,_metrics,_four_seam as fs
from cultiv._outer import _four_d4 as d4,_four_d4_local as local
from cultiv._outer._four_d4_flux_repair_test import capture_span
from cultiv._outer._four_d4_joint_grouped import GroupedCompletionModel


def test_d5_continue_flux_closure_with_neutral_steps(tmp_path):
    path=REPO_ROOT/'.collab/checks/20261118-224117-827964/pytest-outer-diagnostic/d5_resume_candidate.json'
    seed=json.loads(path.read_text())
    original=next(h['selected'] for h in reversed(seed['history']) if h['solver']['status']=='sat')
    dom=d4.augmented_domain(fs.seam_domain(5,0,'W','g3o0kB','D3'),'D4b',include_rho=True)
    assert dom['capacity']==2 and seed['domain_digest']==fs.domain_digest(dom)
    alg=d4.Algebra(dom)
    folder=Path(os.environ['COLLAB_METRICS_FILE']).parent
    prior=json.loads((REPO_ROOT/'.collab/checks/20261118-234721-694890/pytest-outer-diagnostic/d5_flux_beam_summary.json').read_text())
    assert prior['capacity']==2 and prior['accepted_static_candidate'] is None
    seeds=[r for r in prior['history'] if r['depth']==2 and r.get('missing_x_rank')==1]
    assert seeds
    history=[];seen={tuple(sorted(set(original)|set(r['added_Z']))) for r in prior['history']}
    front=[sorted(set(original)|set(r['added_Z'])) for r in seeds[:4]];accepted=None
    def save():
        out={'capacity':2,'existing_domain_only':True,'physical_acceptance':False,
             'restricted_constructive_search':True,'seed_check':'20261118-234721-694890','trial_limit':96,'history':history,'accepted_static_candidate':accepted}
        (folder/'d5_flux_continue_summary.json').write_text(json.dumps(out,indent=2)+'\n')
        return out
    for depth in range(2,8):
        next_front=[]
        for selected in front:
            missing,matrices=capture_span(dom,selected)
            if missing['status']!='local_span_obstruction':continue
            order=list(map(tuple,missing['witness']['coordinates']));idx={q:i for i,q in enumerate(order)}
            target,full=matrices
            possible=[]
            for j,tile in enumerate(dom['zc']):
                if j in selected or not tile.support<=set(order) or set(dom['centres_of'][j])&set(order):continue
                mask=sum(1<<idx[q] for q in tile.support)
                if any((mask&v).bit_count()%2 for v in full):continue
                if not any((mask&v).bit_count()%2 for v in target):continue
                if alg.roles_ok(selected+[j]):possible.append(j)
            for j in possible:
                if len(history)>=96:break
                chosen=selected+[j];key=tuple(sorted(chosen))
                if key in seen:continue
                seen.add(key)
                trial=local.localise(dom,chosen,timeout_seconds=30,iterations=100)
                row={'depth':depth+1,'added_Z':sorted(set(chosen)-set(original)),
                     **{k:v for k,v in trial.items() if k in ('ok','status','dim_x','rank_all_local','missing_x_rank')}}
                history.append(row);save()
                if trial.get('ok'):
                    # Direct original acceptance recomputes algebra, exact full
                    # span, split restoration and both distances from scratch.
                    # Search cuts are unnecessary for this pinned candidate.
                    model=GroupedCompletionModel(dom,backend='finite_domain')
                    b=model.boolean
                    b.solver.add(*[v==(i in set(chosen)) for i,v in enumerate(b.selected)])
                    keys={(r['tile'].pauli,tuple(r['centres'])) for r in trial['selected_x']}
                    keys|={(t.pauli,(() if t.measure is None else (fs._k(t.measure),))) for t in trial['fixed_x']}
                    b.solver.add(*[v==((r['tile'].pauli,tuple(r['centres'])) in keys) for v,r in zip(model.xselected,model.xrows)])
                    filename=f'd5_flux_beam_candidate{len(history)}.json'
                    result=model.solve(timeout_seconds=60,iterations=1,minimum_distance=15,checkpoint=folder/filename)
                    row['distance_status']=result['status'];row['distances']=result.get('distances')
                    if result['status']=='static_distance_candidate':
                        accepted=filename;save();break
                elif trial.get('missing_x_rank',999)<=missing['missing_x_rank']:
                    next_front.append((trial['missing_x_rank'],chosen))
                save()
            if accepted or len(history)>=96:break
        if accepted or len(history)>=96:break
        front=[v for _,v in sorted(next_front,key=lambda x:(x[0],tuple(sorted(x[1]))))[:4]]
        if not front:break
    out=save()
    _metrics.record('four_d4_flux_beam_tool_mismatch_count','d5',[],out)
