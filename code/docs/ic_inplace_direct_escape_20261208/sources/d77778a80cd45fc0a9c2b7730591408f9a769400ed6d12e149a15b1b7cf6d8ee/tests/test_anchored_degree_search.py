"""Joint decoding-degree / logical-channel candidate search, not acceptance."""
import json
import os
from pathlib import Path
import pytest
from cultiv._construction._anchored_graft import make_anchored_graft_candidate,make_candidate_round,input_channel_certificate
from cultiv._construction._anchored_matchable import solve_degree_limited_seam
from cultiv._construction._positioned_escape import SiteFrame

@pytest.mark.parametrize('kind,origin',[('edge',7+5j),('interior',9-1j)])
def test_degree_search(kind,origin):
    path=Path(os.environ['COLLAB_METRICS_FILE']).parent/f'degree_{kind}.json'
    results=[]
    for policy in ['reference','bulk_only']:
        for extent in ['local','to_boundaries']:
            base=make_anchored_graft_candidate(dcolor=3,dsurface=15,frame=SiteFrame(origin=origin),
                local_policy=policy,seam_extent=extent)
            c,init,info=solve_degree_limited_seam(base,time_limit=20)
            row=dict(policy=policy,extent=extent,solver=info)
            if c is not None:
                row['channel']=input_channel_certificate(c,make_candidate_round(c),initialization=init)
                row['initialization']=[dict(xy=[q.real,q.imag],basis=b) for q,b in init.items()]
                row['selected']=[dict(basis=t.basis,data=[[q.real,q.imag] for q in t.data],
                    ancillas=[[q.real,q.imag] for q in t.ancillas]) for t in c.added]
            results.append(row)
            path.write_text(json.dumps(results,indent=2)+'\n')
