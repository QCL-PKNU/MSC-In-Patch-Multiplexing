import json
import time
import traceback
import ic_site_atlas_20261126 as atlas
import cultiv._construction._anchored_graft as graft
import cultiv._construction._anchored_matchable as matchable
from ic_site_atlas_cryptosat_20261126 import NativeXorSolver,solve_native

graft.milp=matchable.milp=atlas.single_thread_milp

def test_xor_equivalence():
    clauses=[[1,2,-3],[-1,-2,-3],[1,-2,3],[-1,2,3]]
    with NativeXorSolver(name='',bootstrap_with=clauses) as solver:
        assert solver.native==1
        for a in (False,True):
            for b in (False,True):
                assert solver.solve_limited(assumptions=[1 if a else -1,2 if b else -2],expect_interrupt=True)
                assert (3 in solver.get_model())==(a^b)

def test_native_probe():
    old=atlas.solve_syndrome_preserving_graft;atlas.solve_syndrome_preserving_graft=solve_native
    rows=[]
    try:
        for d,D,origin in [(3,15,[6,0]),(3,23,[10,2]),(3,23,[12,4]),(5,19,[12,6])]:
            inv=json.loads((atlas.OUT/f'd{d}_D{D}'/'inventory.json').read_text())
            job=next(j for j in inv['jobs'] if j['origin_xy']==origin and not j['reflected_allocation'])
            row=dict(**job,passed=False);start=time.monotonic()
            try:
                e,initial,final,evidence=atlas.construct(job,seconds=30);row['construction']=evidence
                if e is not None:
                    row['audit']=atlas.audit(e,initial,final);row['passed']=row['audit']['passed']
                    if row['passed']:
                        c=e.circuit.flattened();cp=atlas.OUT/'cryptosat_probe'/f'd{d}_D{D}_{job["job"]:04d}.stim'
                        cp.parent.mkdir(parents=True,exist_ok=True);cp.write_text(str(c)+'\n')
                        row.update(circuit_sha256=atlas.cmp.digest(c),required_xy=atlas.cmp.xy(e.required_qubits))
            except Exception as ex:row.update(error=repr(ex),traceback=traceback.format_exc())
            row['seconds']=time.monotonic()-start;rows.append(row)
            atlas.write(atlas.OUT/'cryptosat_probe.json',rows)
    finally:atlas.solve_syndrome_preserving_graft=old
