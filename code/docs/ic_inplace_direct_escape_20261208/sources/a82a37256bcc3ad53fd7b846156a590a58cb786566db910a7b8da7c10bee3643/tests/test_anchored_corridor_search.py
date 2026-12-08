"""Extend allowed seam edits to the fixed left/bottom target boundaries."""
import json
import os
from pathlib import Path
import pytest
from cultiv._construction._anchored_graft import (
    make_anchored_graft_candidate,make_candidate_round,solve_product_initialization,
    input_channel_certificate,distance_witness,
)
from cultiv._construction._positioned_escape import SiteFrame


@pytest.mark.parametrize('kind,origin',[('edge',7+5j),('interior',9-1j)])
def test_corridor_redesign(kind,origin):
    rows=[]
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent/f'corridor_{kind}.json'
    for parity in (False,True):
        for order in ('long','random'):
            for seed in range(3):
                c=make_anchored_graft_candidate(dcolor=3,dsurface=15,frame=SiteFrame(origin=origin),
                    local_policy='bulk_only',check_order=order,order_seed=seed,surface_xz=parity,
                    seam_extent='to_boundaries')
                row=c.diagnose()
                row.update(order=order,seed=seed,kind=kind,surface_xz=parity,accepted_escape=False)
                assert row['initial_data_unchanged'] and row['anticommuting_pairs']==0
                if row['encoded_qubits']<=3:
                    assignment,info=solve_product_initialization(c,time_limit=6)
                    row['initialization_search']=info
                    if assignment is not None:
                        chunk=make_candidate_round(c)
                        row['channel']=input_channel_certificate(c,chunk,initialization=assignment)
                        assert row['channel']['quantum_channel_preserved']
                        row['distance_X']=distance_witness(c,'X',time_limit=5)
                        row['distance_Z']=distance_witness(c,'Z',time_limit=5)
                rows.append(row)
                out.write_text(json.dumps(rows,indent=2)+'\n')
