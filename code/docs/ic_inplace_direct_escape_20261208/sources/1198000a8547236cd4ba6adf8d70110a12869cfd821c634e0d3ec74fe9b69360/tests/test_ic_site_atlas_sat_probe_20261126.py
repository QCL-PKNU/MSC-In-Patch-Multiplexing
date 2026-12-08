import json
import time
import traceback
import ic_site_atlas_20261126 as atlas
from ic_site_atlas_sat_20261126 import solve_sat

def test_sat_probe():
    old=atlas.solve_syndrome_preserving_graft
    atlas.solve_syndrome_preserving_graft=solve_sat
    rows=[]
    try:
        for d,D,origin in [(3,15,[3,-3]),(3,15,[12,0]),(3,23,[16,0]),(5,15,[3,-3]),(5,19,[12,6])]:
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
            atlas.write(atlas.OUT/'sat_probe.json',rows)
    finally:atlas.solve_syndrome_preserving_graft=old

