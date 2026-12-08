"""Exact cardinality packing over audited witnesses, with corner accounting."""
from collections import Counter
import json
import math
import numpy as np
import pytest
from scipy.optimize import Bounds,LinearConstraint
from scipy.sparse import coo_matrix,vstack
import ic_corner_inclusive_20261126 as study


def is_original_corner(s,D):
    center=D-1
    return not s['reflected'] and complex(*s['origin_xy'])==center-1j**s['turn']*center


def pack(sites,D,force_four=False,seconds=120):
    A=study.allocation(D);qi={q:i for i,q in enumerate(sorted(A,key=study.atlas.cmp.order))}
    rr=[];cc=[]
    for i,s in enumerate(sites):
        for xy in s['support_xy']:
            rr.append(qi[complex(*xy)]);cc.append(i)
    a=coo_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(qi),len(sites))).tocsc()
    corner=np.array([is_original_corner(s,D) for s in sites],dtype=float)
    assert corner.sum()==4
    lower=corner if force_four else np.zeros(len(sites))
    result=study.atlas.single_thread_milp(-np.ones(len(sites)),integrality=np.ones(len(sites)),
        bounds=Bounds(lower,1),constraints=LinearConstraint(a,0,1),
        options=dict(time_limit=seconds,mip_rel_gap=0))
    assert result.x is not None
    chosen=np.flatnonzero(result.x>.5)
    N=len(chosen);upper=math.floor(-result.mip_dual_bound+1e-6)
    assert (a[:,chosen].sum(axis=1)<=1).all()
    # At fixed maximal cardinality, prioritize the actual four original
    # corners, without changing the primary count objective.
    if not force_four and N==upper:
        matrix=vstack([a,np.ones((1,len(sites)))]).tocsc()
        tied=study.atlas.single_thread_milp(-corner,integrality=np.ones(len(sites)),
            bounds=Bounds(0,1),constraints=LinearConstraint(matrix,
                np.r_[np.zeros(len(qi)),N],np.r_[np.ones(len(qi)),N]),
            options=dict(time_limit=seconds,mip_rel_gap=0))
        assert tied.x is not None and tied.status==0
        chosen=np.flatnonzero(tied.x>.5)
    selected=[sites[int(i)] for i in chosen]
    assert len(selected)==N and (a[:,chosen].sum(axis=1)<=1).all()
    original_count=sum(is_original_corner(s,D) for s in selected)
    if force_four:assert original_count==4
    return dict(lower=N,upper=upper,optimal=N==upper,selected=selected,
        original_corners_selected=original_count,force_all_four_corners=force_four,
        solver_status=int(result.status),solver_message=result.message,
        location_counts=dict(Counter(s['location_class'] for s in selected)))


@pytest.mark.parametrize('d,D',[(d,D) for d in (3,5) for D in (15,19,23)],
    ids=[f'd{d}_D{D}' for d in (3,5) for D in (15,19,23)])
def test_pack(d,D):
    study.configure()
    folder=study.OUT/f'd{d}_D{D}'
    inv=json.loads((folder/'inventory.json').read_text())
    assert json.loads((folder/'search_summary.json').read_text())['completed']
    jobs={j['job']:json.loads((folder/'jobs'/f"{j['job']:04d}.json").read_text()) for j in inv['jobs']}
    assert all(r['completed'] for r in jobs.values())
    valid=[s for s in inv['sites'] if jobs[s['job']]['passed']]
    for j in {s['job'] for s in valid}:
        r=jobs[j]
        assert r['audit']['passed'] and r['audit']['complete_channel']['quantum_channel_preserved']
        c=study.stim.Circuit((folder/'jobs'/f'{j:04d}.stim').read_text())
        assert study.atlas.cmp.digest(c)==r['circuit_sha256']
    best=pack(valid,D)
    forced=best if best['original_corners_selected']==4 else pack(valid,D,force_four=True)
    bound_path=folder/'geometry_upper_bound.json'
    if bound_path.exists():cover=json.loads(bound_path.read_text())
    else:
        cover=study.atlas.cmp.integer_cover(d,D)
        study.atlas.write(bound_path,cover)
    weights=dict(zip(sorted(study.allocation(D),key=study.atlas.cmp.order),cover['weights']))
    assert all(sum(weights[complex(*q)] for q in s['support_xy'])>=cover['scale'] for s in inv['sites'])
    assert sum(weights.values())//cover['scale']==cover['upper_bound']
    r=dict(d=d,D=D,allocation_qubits=len(study.allocation(D)),
        all_IC_placements=len(inv['sites']),validated_positions=len(valid),
        all_representatives_completed=True,packing=best,four_corner_packing=forced,
        geometry_upper_bound=cover['upper_bound'],status_counts=dict(Counter(r['status'] for r in jobs.values())),
        scope='Exact maximum over all audited witnesses in this completed scan, not an unrestricted Escape maximum.',
        passed_jobs=sorted(j for j,r in jobs.items() if r['passed']),
        job_evidence_sha256={str(j):study.sha(folder/'jobs'/f'{j:04d}.json') for j in jobs})
    study.atlas.write(folder/'packing.json',r)


def test_progress_snapshot():
    study.configure()
    rows=[]
    for d in (3,5):
        for D in (15,19,23):
            folder=study.OUT/f'd{d}_D{D}'
            inv=json.loads((folder/'inventory.json').read_text())
            jobs={int(p.stem):json.loads(p.read_text()) for p in (folder/'jobs').glob('*.json')}
            valid=[s for s in inv['sites'] if jobs.get(s['job'],{}).get('passed')]
            best=pack(valid,D,seconds=15)
            forced=best if best['original_corners_selected']==4 else pack(valid,D,force_four=True,seconds=15)
            rows.append(dict(d=d,D=D,completed_jobs=len(jobs),total_jobs=len(inv['jobs']),
                valid_frames=len(valid),N=best['lower'],original_corners=best['original_corners_selected'],
                composition=best['location_counts'],four_corner_N=forced['lower']))
    study.atlas.write(study.OUT/'progress_packing.json',dict(rows=rows,
        scope='Interim achievable layouts from completed audits; search/refinement can still increase these counts.'))
