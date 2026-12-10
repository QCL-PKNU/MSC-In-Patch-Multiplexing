"""D27 extension of the existing spaced IC and direct-Escape experiment."""
from pathlib import Path
from itertools import combinations
from collections import Counter
from functools import lru_cache
import json
import numpy as np
from scipy.optimize import Bounds,LinearConstraint
from scipy.sparse import lil_matrix,vstack
import ic_corner_inclusive_20261126 as study
from cultiv._construction._surface_code import make_surface_code

ROOT=study.ROOT
OUT=ROOT/'code/docs/ic_d27_extension_20261210'
D=27
PRIOR_ALLOCATION=study.OLD_ALLOCATION

@lru_cache(None)
def extended_baseline_allocation(size):
    if size!=27:return PRIOR_ALLOCATION(size)
    # study.allocation then adds the four original d5 corner footprints.
    # Noncorner circuits are still independently confined to this standard set.
    return frozenset(make_surface_code(size,size).used_set)

def configure():
    # Same hardware construction, extended only for this newly requested D.
    # Original modules keep their already-audited finite-family admission guard.
    study.OLD_ALLOCATION=extended_baseline_allocation
    study.configure()

def read(path):return json.loads(Path(path).read_text())
def write(path,value):study.atlas.write(path,value)
def support(s):return {complex(*q) for q in s['support_xy']}
def distance(a,b):
    x=np.asarray(a['support_xy']);y=np.asarray(b['support_xy'])
    return float(np.abs(x[:,None,:]-y[None,:,:]).sum(axis=2).min())

def geometry(d):
    configure();folder=OUT/f'd{d}_D27'
    inv=study.atlas.inventory(d,D);write(folder/'inventory.json',inv)
    jobs={j['job']:j for j in inv['jobs']};standard=make_surface_code(D,D).used_set
    groups={}
    for j in jobs.values():
        if j['reflected_allocation'] or any(x%2 for x in j['origin_xy']) or j['local_missing_xy']:continue
        orbit=sorted([s for s in inv['sites'] if s['job']==j['job']],key=lambda s:s['turn'])
        if len(orbit)!=4 or any(s['reflected'] for s in orbit):continue
        if j['origin_xy']!=[0,0] and any(not support(s)<=standard for s in orbit):continue
        if min(distance(a,b) for a,b in combinations(orbit,2))<2:continue
        groups[j['job']]=orbit
    keys=sorted(groups);n=len(keys);corner=next(j for j in keys if jobs[j]['origin_xy']==[0,0])
    gaps={(i,j):min(distance(a,b) for a in groups[keys[i]] for b in groups[keys[j]]) for i,j in combinations(range(n),2)}
    conflicts=[(i,j) for (i,j),gap in gaps.items() if gap<2]
    matrix=lil_matrix((len(conflicts),n))
    for k,(i,j) in enumerate(conflicts):matrix[k,i]=matrix[k,j]=1
    matrix=matrix.tocsr();lower=np.zeros(n);lower[keys.index(corner)]=1
    result=study.atlas.single_thread_milp(-np.ones(n),integrality=np.ones(n),bounds=Bounds(lower,1),
        constraints=LinearConstraint(matrix,0,1),options=dict(time_limit=600,mip_rel_gap=0))
    assert result.x is not None,result.message
    count=int(round(sum(result.x)));chosen=[j for j,x in zip(keys,result.x) if x>.5]
    write(folder/'geometry_progress.json',dict(completed_cardinality=True,orbits=n,sites=4*count,
        solver_status=int(result.status),message=result.message,chosen_jobs=chosen))
    # Same secondary objectives: edge/interior balance, then orbit separation.
    allowed=[pair for pair,gap in gaps.items() if gap>=2];size=n+len(allowed)
    augmented=lil_matrix((len(conflicts)+2+len(allowed),size))
    augmented[:len(conflicts),:n]=matrix
    augmented[len(conflicts),:n]=np.ones(n)
    edge=np.array([jobs[j]['location_class']=='edge' for j in keys],float)
    augmented[len(conflicts)+1,:n]=edge
    lo=np.r_[np.zeros(len(conflicts)),count,0,np.full(len(allowed),-np.inf)]
    hi=np.r_[np.ones(len(conflicts)),count,0,np.ones(len(allowed))]
    objective=np.zeros(size);objective[:n]=np.arange(n)*1e-4
    for k,(i,j) in enumerate(allowed):
        row=len(conflicts)+2+k;augmented[row,i]=augmented[row,j]=1;augmented[row,n+k]=-1
        objective[n+k]=1000/gaps[i,j]**2
    balanced=None
    for ecount in sorted(range(count),key=lambda e:(abs(e-(count-1-e)),-e)):
        lo[len(conflicts)+1]=hi[len(conflicts)+1]=ecount
        tied=study.atlas.single_thread_milp(objective,integrality=np.ones(size),bounds=Bounds(np.r_[lower,np.zeros(size-n)],1),
            constraints=LinearConstraint(augmented.tocsr(),lo,hi),options=dict(time_limit=180,mip_rel_gap=0))
        if tied.x is not None:
            balanced=tied;break
        if tied.status!=2:break
    if balanced is not None:chosen=[j for j,x in zip(keys,balanced.x[:n]) if x>.5]
    chosen.sort(key=lambda j:(j!=corner,jobs[j]['location_class']!='edge',j))
    selected=[s for j in chosen for s in groups[j]]
    assert min(distance(a,b) for a,b in combinations(selected,2))>=2
    counts=Counter(s['location_class'] for s in selected)
    layout=dict(d=d,D=D,layout=dict(N=len(selected),selected=selected,**{k:counts[k] for k in ('corner','edge','interior')}),
        allocation_xy=inv['allocation_xy'],canonical_jobs=chosen,geometry_only=True,
        IC_verified=False,direct_Escape_verified=False,full_C4_symmetry=True,
        finite_candidate_orbits=n,cardinality_solver_status=int(result.status),
        finite_geometry_optimal=result.status==0,balanced_solver_status=None if balanced is None else int(balanced.status),
        unrestricted_maximum_claimed=False,rule='Original corners; even-even nonreflected C4 orbits; full IC support Manhattan gap>=2; noncorner IC on standard D27 hardware.',
        source_sha256={str(Path(__file__).relative_to(ROOT)):study.sha(__file__)})
    write(OUT/f'proposals/d{d}_D27.json',layout)
    write(folder/'geometry.json',dict(completed=True,proposal=layout,eligible_jobs=keys,
        chosen_origins=[jobs[j]['origin_xy'] for j in chosen]))
    return dict(d=d,sites=len(selected),jobs=chosen,origins=[jobs[j]['origin_xy'] for j in chosen],counts=dict(counts),optimal=result.status==0)
