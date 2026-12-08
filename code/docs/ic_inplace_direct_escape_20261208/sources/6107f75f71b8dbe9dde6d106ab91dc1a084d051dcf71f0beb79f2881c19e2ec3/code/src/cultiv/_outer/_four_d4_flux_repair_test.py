"""Try existing local Z rows that remove a missing flux without enlarging data.

The original localiser is invoked with a read-only elimination observer; its
code, return decisions and physical candidate set are unchanged. Capacity4
is diagnosis only, matching the explicit user authorization.
"""
import hashlib
import json
import os
from pathlib import Path
from types import FunctionType, SimpleNamespace
import pytest
from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs
from cultiv._outer import _four_d4 as d4, _four_d4_local as local
from cultiv._outer._four_d4_joint_grouped import GroupedCompletionModel


def capture_span(dom, selected):
    matrices=[]
    def observe(rows):
        rows=list(rows);matrices.append(rows)
        return fs._elim_combos(rows)
    proxy=SimpleNamespace(**dict(vars(fs),_elim_combos=observe))
    run=FunctionType(local.localise.__code__,dict(local.localise.__globals__,fs=proxy),
                     local.localise.__name__,local.localise.__defaults__,local.localise.__closure__)
    run.__kwdefaults__=local.localise.__kwdefaults__
    result=run(dom,selected,timeout_seconds=30,iterations=100)
    if result['status']=='local_span_obstruction':
        assert len(matrices)==2
        assert len(fs._elim_combos(matrices[0])[0])==result['dim_x']
        assert len(fs._elim_combos(matrices[1])[0])==result['rank_all_local']
    return result,matrices


@pytest.mark.parametrize('case',['d5','common'])
def test_existing_z_flux_repair(tmp_path,case):
    if case=='d5':
        d,c,side,colour=5,0,'W','B'
        source='20261118-224117-827964/pytest-outer-diagnostic/d5_resume_candidate.json'
    else:
        d,c,side,colour=3,2,'N','A'
        source='20261118-215337-613518/pytest-outer-diagnostic/common_span_budget24_step0.json'
    path=REPO_ROOT/'.collab/checks'/source
    seed=json.loads(path.read_text())
    original=d4.augmented_domain(fs.seam_domain(d,c,side,f'g3o0k{colour}','D3'),'D4b',include_rho=True)
    assert seed['domain_digest']==fs.domain_digest(original)
    selected=next(h['selected'] for h in reversed(seed['history']) if h['solver']['status']=='sat')
    folder=Path(os.environ['COLLAB_METRICS_FILE']).parent
    history=[]
    for capacity in (2,4):
        dom=dict(original,capacity=capacity)
        missing,matrices=capture_span(dom,selected)
        assert missing['status']=='local_span_obstruction'
        order=list(map(tuple,missing['witness']['coordinates']));idx={q:i for i,q in enumerate(order)}
        target,full=matrices
        candidates=[]
        alg=d4.Algebra(dom)
        for j,tile in enumerate(dom['zc']):
            if j in selected or not tile.support<=set(order):continue
            if set(dom['centres_of'][j])&set(order):continue
            v=sum(1<<idx[q] for q in tile.support)
            if any((v&x).bit_count()%2 for x in full):continue
            if not any((v&x).bit_count()%2 for x in target):continue
            if not alg.roles_ok(selected+[j]):continue
            candidates.append(j)
        outcomes=[]
        for j in candidates:
            trial=local.localise(dom,selected+[j],timeout_seconds=30,iterations=100)
            row={'added_existing_Z_index':j,**{k:v for k,v in trial.items() if k in
                 ('ok','status','dim_x','rank_all_local','missing_x_rank')}}
            if trial.get('ok'):
                model=GroupedCompletionModel(dom,backend='finite_domain')
                model.seed_constraints(dict(seed,domain_digest=fs.domain_digest(dom)),minimum_distance=15)
                b=model.boolean
                chosen=set(selected+[j])
                b.solver.add(*[v==(i in chosen) for i,v in enumerate(b.selected)])
                keys={(r['tile'].pauli,tuple(r['centres'])) for r in trial['selected_x']}
                keys|={(t.pauli,(() if t.measure is None else (fs._k(t.measure),))) for t in trial['fixed_x']}
                b.solver.add(*[v==((r['tile'].pauli,tuple(r['centres'])) in keys) for v,r in zip(model.xselected,model.xrows)])
                checked=model.solve(timeout_seconds=60,iterations=1,minimum_distance=15,
                                     checkpoint=folder/f'{case}_flux_capacity{capacity}_z{j}.json')
                row['distance_status']=checked['status'];row['distances']=checked.get('distances')
            outcomes.append(row)
        history.append({'capacity':capacity,'initial_missing_rank':missing['missing_x_rank'],
                        'eligible_flux_Z_count':len(candidates),'trials':outcomes})
        out={'scope':'existing Z candidates only; no data/coordinate/primitive changes',
             'physical_acceptance':False,'capacity4_adoption_authorized':False,
             'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'history':history}
        (folder/f'{case}_flux_repair.json').write_text(json.dumps(out,indent=2)+'\n')
    _metrics.record('four_d4_flux_repair_tool_mismatch_count',case,[],out)
