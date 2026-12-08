"""Search physical candidates retaining Gidney's local stabilizer structure."""
import json
import os
from pathlib import Path
import pytest
from cultiv._construction._anchored_graft import (
    make_anchored_graft_candidate,solve_product_initialization,
    make_candidate_round,input_channel_certificate,
)
from cultiv._construction._positioned_escape import SiteFrame

@pytest.mark.parametrize('kind,origin',[('edge',7+5j),('interior',9-1j)])
def test_reference_search(kind,origin):
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent/f'reference_{kind}.json'
    results=[]
    for extent in ['local','to_boundaries']:
        for order in ['short','long','random']:
            for seed in range(2):
                c=make_anchored_graft_candidate(dcolor=3,dsurface=15,frame=SiteFrame(origin=origin),
                    local_policy='reference',check_order=order,order_seed=seed,seam_extent=extent)
                init,info=solve_product_initialization(c,time_limit=5)
                row=dict(extent=extent,order=order,seed=seed,diagnosis=c.diagnose(),initialization=info)
                if init is not None:
                    row['channel']=input_channel_certificate(c,make_candidate_round(c),initialization=init)
                results.append(row)
                out.write_text(json.dumps(results,indent=2)+'\n')
