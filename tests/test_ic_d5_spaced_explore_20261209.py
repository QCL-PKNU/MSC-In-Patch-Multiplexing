"""Finite geometry bounds and compatible central alternatives for d5."""
from itertools import combinations
import numpy as np
import pytest
from scipy.optimize import Bounds,LinearConstraint
from cultiv._construction._surface_code import make_surface_code
import test_ic_d5_spaced_scale_20261209 as main
study=main.study
OUT=main.OUT/'exploration'

@pytest.mark.parametrize('D',[15,19,23])
def test_geometry(D):
    study.configure()
    inv=main.read(main.source(D)/'inventory.json');layout=main.read(main.layout_path(D))
    selected=layout['layout']['selected'];standard=make_surface_code(D,D).used_set
    known=set(main.read(main.source(D)/'packing.json')['passed_jobs'])
    groups={};individual=[];jobs={r['job']:r for r in inv['jobs']}
    for s in inv['sites']:
        if s['turn'] or s['reflected'] or any(x%2 for x in s['origin_xy']):continue
        if s['job']!=1 and not main.previous.support(s)<=standard:continue
        if jobs[s['job']]['local_missing_xy']:continue
        orbit=[t for t in inv['sites'] if t['job']==s['job']]
        assert len(orbit)==4
        gap=min(main.previous.distance(s,t) for t in selected)
        if gap>=2:
            prior=main.read(main.source(D)/'jobs'/f"{s['job']:04d}.json")
            center=sum(main.previous.support(s))/len(s['support_xy'])
            individual.append(dict(s,gap=gap,center_distance=abs(center-(D-1)),known_pass=s['job'] in known,
                                   previous_status=prior['status']))
        if min(main.previous.distance(a,b) for a,b in combinations(orbit,2))>=2:groups[s['job']]=orbit
    keys=sorted(groups);n=len(keys);rows=[]
    for i,j in combinations(range(n),2):
        if min(main.previous.distance(a,b) for a in groups[keys[i]] for b in groups[keys[j]])<2:
            r=np.zeros(n);r[i]=r[j]=1;rows.append(r)
    matrix=np.array(rows).reshape((-1,n));lower=np.zeros(n);lower[keys.index(1)]=1
    result=study.atlas.single_thread_milp(-np.ones(n),integrality=np.ones(n),bounds=Bounds(lower,1),
        constraints=LinearConstraint(matrix,0,1),options=dict(time_limit=60,mip_rel_gap=0))
    assert result.success
    count=round(sum(result.x))
    # Fixed maximum geometry count; prefer already audited orbits.
    objective=np.array([-(1000 if j in known else 0)+i*1e-4 for i,j in enumerate(keys)])
    result2=study.atlas.single_thread_milp(objective,integrality=np.ones(n),bounds=Bounds(lower,1),
        constraints=LinearConstraint(np.vstack([matrix,np.ones(n)]),np.r_[np.zeros(len(matrix)),count],np.r_[np.ones(len(matrix)),count]),
        options=dict(time_limit=60,mip_rel_gap=0))
    assert result2.success
    chosen=[j for j,x in zip(keys,result2.x) if x>.5]
    individual.sort(key=lambda s:(not s['known_pass'],s['center_distance'],s['job']))
    row=dict(D=D,even_phase_unrefflected_geometry_orbits=len(keys),geometry_maximum_sites=4*count,
        geometry_jobs=chosen,unverified_jobs=[j for j in chosen if j not in known],
        compatible_individual_candidates=individual,
        scope='Finite even-even, unreflected C4 orbit family only; geometry is not an Escape certificate.')
    study.atlas.write(OUT/f'd5_D{D}.json',row)
    print('D',D,'geometry',4*count,'jobs',chosen,'new',row['unverified_jobs'],
          'center',[(s['job'],s['origin_xy'],s['known_pass'],s['center_distance']) for s in individual[:8]],flush=True)
