"""Diagnostic checkerboard-phase choice, never silently accepted into the atlas."""
import json
import time
import traceback
import ic_site_atlas_20261126 as atlas

def test_checkerboard_phase_probe():
    old=atlas.make_anchored_graft_candidate
    def flipped(**kwargs):
        kwargs['surface_xz']=True
        return old(**kwargs)
    atlas.make_anchored_graft_candidate=flipped
    rows=[]
    try:
        for d,D,origin in [(3,15,[3,-3]),(3,15,[7,-1]),(5,15,[3,-3]),(5,19,[9,-1])]:
            inv=json.loads((atlas.OUT/f'd{d}_D{D}'/'inventory.json').read_text())
            job=next(j for j in inv['jobs'] if j['origin_xy']==origin and not j['reflected_allocation'])
            row=dict(d=d,D=D,origin_xy=origin,surface_xz=True,passed=False);start=time.monotonic()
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
            atlas.write(atlas.OUT/'checkerboard_phase_probe.json',rows)
    finally:atlas.make_anchored_graft_candidate=old

