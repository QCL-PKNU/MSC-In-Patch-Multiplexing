"""Direct exact acceptance check of a completed capacity4 diagnostic row set.

The earlier seeded SAT check timed out; its search cuts are unnecessary for
this pinned candidate. Original algebra/locality/distance judges are retained.
No capacity4 result is adopted.
"""
import json
import os
from pathlib import Path
from cultiv._outer import REPO_ROOT,_metrics,_four_seam as fs
from cultiv._outer import _four_d4 as d4,_four_d4_local as local
from cultiv._outer._four_d4_joint_grouped import GroupedCompletionModel


def test_fixed_d5_capacity_four_z1282(tmp_path):
    source=REPO_ROOT/'.collab/checks/20261118-224117-827964/pytest-outer-diagnostic/d5_resume_candidate.json'
    seed=json.loads(source.read_text())
    chosen=next(h['selected'] for h in reversed(seed['history']) if h['solver']['status']=='sat')
    assert 1282 not in chosen
    chosen=sorted(chosen+[1282])
    original=d4.augmented_domain(fs.seam_domain(5,0,'W','g3o0kB','D3'),'D4b',include_rho=True)
    assert original['capacity']==2 and seed['domain_digest']==fs.domain_digest(original)
    approval=json.loads((REPO_ROOT/'code/docs/outer/d4_capacity4_diagnostic_authorization_20261118.json').read_text())
    assert approval['user_answer']=='최대 4회 진단만 허용' and not approval['adoption_authorized']
    dom=dict(original,capacity=4)
    completed=local.localise(dom,chosen,timeout_seconds=30,iterations=100)
    assert completed.get('ok'),completed
    folder=Path(os.environ['COLLAB_METRICS_FILE']).parent
    local_report={k:v for k,v in completed.items() if k not in ('code','selected_x','fixed_x','algebra','strip')}
    loads={}
    for code in (dom['pw'],dom['nw']):
        for tile in code.tiles:
            if tile.basis=='X' and tile not in completed['fixed_x']:continue
            if tile.measure is not None:
                q=fs._k(tile.measure);loads[q]=loads.get(q,0)+1
    for centres in [dom['centres_of'][j] for j in chosen]+[r['centres'] for r in completed['selected_x']]:
        for q in centres:loads[q]=loads.get(q,0)+1
    local_report.update(selected_Z=chosen,proposal_only=True,adoption_authorized=False,
                        maximum_sequential_checks=max(loads.values()),
                        over_capacity_two=[[q,n] for q,n in sorted(loads.items()) if n>2])
    (folder/'d5_cap4_z1282_local.json').write_text(json.dumps(local_report,indent=2)+'\n')
    model=GroupedCompletionModel(dom,backend='finite_domain')
    b=model.boolean
    b.solver.add(*[v==(j in set(chosen)) for j,v in enumerate(b.selected)])
    keys={(r['tile'].pauli,tuple(r['centres'])) for r in completed['selected_x']}
    keys|={(t.pauli,(() if t.measure is None else (fs._k(t.measure),))) for t in completed['fixed_x']}
    b.solver.add(*[v==((r['tile'].pauli,tuple(r['centres'])) in keys) for v,r in zip(model.xselected,model.xrows)])
    result=model.solve(timeout_seconds=90,iterations=1,minimum_distance=15,
                       checkpoint=folder/'d5_cap4_z1282_direct.json')
    report={'capacity':4,'ancillas_per_primitive':2,'proposal_only':True,
            'physical_acceptance':False,'adoption_authorized':False,
            'status':result['status'],'distances':result.get('distances'),
            'locality':result.get('locality'),'history':result['history']}
    (folder/'d5_cap4_z1282_direct_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    _metrics.record('four_d4_cap4_direct_mismatch_count','d5_z1282',[],report)
