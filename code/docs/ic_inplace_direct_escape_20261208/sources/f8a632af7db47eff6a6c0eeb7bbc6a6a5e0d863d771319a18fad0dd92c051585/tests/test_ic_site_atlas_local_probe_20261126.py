"""Check the existing local seam option on unresolved interior sites."""
import json
import os
from pathlib import Path
import time
import traceback
import ic_site_atlas_20261126 as atlas

def test_local_seam_probe():
    factory=atlas.make_anchored_graft_candidate
    def local_factory(**kwargs):
        kwargs['seam_extent']='local'
        return factory(**kwargs)
    atlas.make_anchored_graft_candidate=local_factory
    rows=[]
    try:
        for d,D,origin in [(3,23,[12,0]),(3,23,[16,0]),(5,23,[12,6]),(5,23,[14,-10])]:
            inv=json.loads((atlas.OUT/f'd{d}_D{D}'/'inventory.json').read_text())
            job=next(j for j in inv['jobs'] if j['origin_xy']==origin and not j['reflected_allocation'])
            row=dict(d=d,D=D,origin_xy=origin,seam_extent='local',passed=False)
            start=time.monotonic()
            try:
                e,initial,final,evidence=atlas.construct(job,seconds=20)
                row['construction']=evidence
                if e is not None:
                    row['audit']=atlas.audit(e,initial,final)
                    row['passed']=row['audit']['passed']
            except Exception as ex:
                row['error']=repr(ex);row['traceback']=traceback.format_exc()
            row['seconds']=time.monotonic()-start
            rows.append(row)
            atlas.write(atlas.OUT/'local_seam_probe.json',rows)
    finally:
        atlas.make_anchored_graft_candidate=factory

