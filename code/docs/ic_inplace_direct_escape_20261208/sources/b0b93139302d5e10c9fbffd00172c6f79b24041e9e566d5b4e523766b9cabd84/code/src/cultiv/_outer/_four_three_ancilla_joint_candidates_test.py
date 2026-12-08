"""Independently diagnose every SAT incumbent from the bounded joint repair."""
import json
import hashlib
import os
from pathlib import Path
from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs, _four_d4 as d4
from cultiv._outer import _four_three_ancilla_local as local, _four_d4_algebra as algebra
from cultiv._outer._four_three_ancilla_diagnostic_test import augment
from cultiv._outer._four_three_ancilla_fixed import verify


def test_all_bounded_joint_incumbents_independently():
    path=REPO_ROOT/'.collab/checks/20261119-002821-115334/pytest-outer-diagnostic/three_joint_repair_budget16.json'
    seed=json.loads(path.read_text())
    base=dict(d4.augmented_domain(fs.seam_domain(5,0,'W','g3o0kB','D3'),'D4b',include_rho=True),capacity=4)
    assert seed['domain_digest']==fs.domain_digest(base)
    selected_rows=[h['selected'] for h in seed['history'] if h['solver']['status']=='sat']
    assert len(selected_rows)==3
    folder=Path(os.environ['COLLAB_METRICS_FILE']).parent
    results=[]
    alg=d4.Algebra(base)
    for selected in selected_rows:
        z=[base['zc'][j] for j in selected]
        ar=algebra.tcms_algebra(base['pw'],base['nw'],fs.used_strip(base,z),z)
        decision={k:ar.get(k) for k in ('direct_decision','l1_agrees','e_complement_pair','k','in_span')}
        roles=alg.roles_ok(selected);ra=alg.r_a(selected);rb=alg.r_b_bad(selected)
        row={'selected':selected,'independent_algebra':decision,'roles_ok':roles,'R_a':ra,'R_b_bad':rb}
        if not roles or not ra or rb or not all(ar.get(k) for k in ('direct_decision','l1_agrees','e_complement_pair')):
            # SAT is an intermediate search state, not proof of the target algebra.
            row['result']={'ok':False,'status':'rejected_exact_Z_algebra'}
        else:
            dom=augment(base,selected)
            result=local.localise(dom,selected,timeout_seconds=30,iterations=200)
            row.update(all_fixed_Z_three_primitives=len(dom['three_primitives']),
                       result={k:v for k,v in result.items() if k not in
                               ('code','selected_x','fixed_x','algebra','strip')})
            if result['ok']:
                row['fixed_verification']=verify(dom,selected,result['selected_x'])
        results.append(row)
        out={'scope':'all three new joint SAT incumbents, exact independent all-local-X diagnosis',
             'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'results':results,
             'physical_acceptance':False,'adoption_authorized':False}
        (folder/'three_joint_incumbents_verified.json').write_text(json.dumps(out,indent=2)+'\n')
    _metrics.record('four_three_ancilla_joint_incumbent_tool_mismatch_count','independent_joint_candidates',[],out)
