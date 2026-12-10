import json
import time
import traceback
import ic_site_atlas_20261126 as atlas
from ic_site_atlas_scip_20261126 import scip_milp

def test_scip_probe():
    old=atlas.direct_graft_module.milp
    atlas.direct_graft_module.milp=scip_milp
    rows=[]
    try:
        for d,D,origin in [(3,15,[3,-3]),(3,15,[5,1]),(5,19,[12,6])]:
            inv=json.loads((atlas.OUT/f'd{d}_D{D}'/'inventory.json').read_text())
            job=next(j for j in inv['jobs'] if j['origin_xy']==origin and not j['reflected_allocation'])
            row=dict(d=d,D=D,origin_xy=origin,passed=False);start=time.monotonic()
            try:
                e,initial,final,evidence=atlas.construct(job,seconds=30)
                row['construction']=evidence
                if e is not None:
                    row['audit']=atlas.audit(e,initial,final)
                    row['passed']=row['audit']['passed']
            except Exception as ex:
                row['error']=repr(ex);row['traceback']=traceback.format_exc()
            row['seconds']=time.monotonic()-start
            rows.append(row)
            atlas.write(atlas.OUT/'scip_probe.json',rows)
    finally:atlas.direct_graft_module.milp=old

