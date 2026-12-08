"""Constrained witness search with reference preparation away from the IC.

This is a discovery restriction only: failure cannot exclude the original
constructor. Physical acceptance checks remain unchanged.
"""
import json
import time
import traceback
import numpy as np
from scipy.optimize import Bounds
import ic_site_atlas_20261126 as atlas
import cultiv._construction._anchored_graft as graft
import cultiv._construction._anchored_matchable as matchable

graft.milp=matchable.milp=atlas.single_thread_milp

def test_preparation_summary():
    rows=[]
    for d in (3,5):
        for D in (15,19,23):
            for path in (atlas.OUT/f'd{d}_D{D}'/'jobs').glob('*.json'):
                r=json.loads(path.read_text())
                if not r['passed']:continue
                recipes={k:v for k,v in r.get('construction',{}).items() if k.endswith('recipe')}
                for name,recipe in recipes.items():
                    o=complex(*r['origin_xy'])
                    mismatches=[p['xy'] for p in recipe.get('initialization',[])
                        if p['basis']!=('Z' if complex(*p['xy']).imag<o.imag else 'X')]
                    rows.append(dict(d=d,D=D,job=r['job'],recipe=name,mismatch_xy=mismatches))
    atlas.write(atlas.OUT/'preparation_summary.json',rows)

def restricted_solver(candidate,**kwargs):
    original=atlas.direct_graft_module.milp
    new=sorted(set(candidate.data)-candidate.initial.data_set,key=atlas.cmp.order)
    far={q for q in new if min(abs(q-r) for r in candidate.initial.data_set)>3}
    def constrained_milp(c,*,integrality,bounds,constraints,options):
        n=int(np.count_nonzero(np.asarray(c)<-.5))
        assert len(c)>=n+2*len(new)
        hi=np.broadcast_to(bounds.ub,(len(c),)).copy()
        changed=[]
        for bi,b in enumerate('XZ'):
            for qi,q in enumerate(new):
                j=n+bi*len(new)+qi
                if q in far and b!=('Z' if q.imag<candidate.frame.origin.imag else 'X'):
                    assert abs(c[j]-.00001)<1e-12
                    hi[j]=0;changed.append(j)
        result=atlas.single_thread_milp(c,integrality=integrality,
            bounds=Bounds(bounds.lb,hi),constraints=constraints,options=options)
        result.message+=f'; discovery-only fixed {len(changed)} far-field preparation variables'
        return result
    atlas.direct_graft_module.milp=constrained_milp
    try:return atlas_original_solver(candidate,**kwargs)
    finally:atlas.direct_graft_module.milp=original

atlas_original_solver=atlas.solve_syndrome_preserving_graft

def test_restricted_probe():
    atlas.solve_syndrome_preserving_graft=restricted_solver
    rows=[]
    try:
        for d,D,origin in [(3,23,[10,2]),(3,23,[16,0]),(3,23,[12,4]),(5,23,[12,6]),(5,19,[12,6])]:
            inv=json.loads((atlas.OUT/f'd{d}_D{D}'/'inventory.json').read_text())
            job=next(j for j in inv['jobs'] if j['origin_xy']==origin and not j['reflected_allocation'])
            row=dict(**job,passed=False);start=time.monotonic()
            try:
                e,initial,final,evidence=atlas.construct(job,seconds=15);row['construction']=evidence
                if e is not None:
                    row['audit']=atlas.audit(e,initial,final);row['passed']=row['audit']['passed']
                    if row['passed']:
                        circuit=e.circuit.flattened()
                        cp=atlas.OUT/'preparation_probe'/f'd{d}_D{D}_{job["job"]:04d}.stim'
                        cp.parent.mkdir(parents=True,exist_ok=True);cp.write_text(str(circuit)+'\n')
                        row.update(circuit_sha256=atlas.cmp.digest(circuit),required_xy=atlas.cmp.xy(e.required_qubits))
            except Exception as ex:row.update(error=repr(ex),traceback=traceback.format_exc())
            row['seconds']=time.monotonic()-start;rows.append(row)
            atlas.write(atlas.OUT/'preparation_probe.json',rows)
    finally:atlas.solve_syndrome_preserving_graft=atlas_original_solver
