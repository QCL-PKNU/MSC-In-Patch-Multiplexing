"""Boundary-operator redesign search on a single predeclared target patch."""
import json
import os
from pathlib import Path

import pytest

from cultiv._construction._anchored_graft import (
    make_anchored_graft_candidate, make_candidate_round, input_channel_certificate, distance_witness,
)
from cultiv._construction._positioned_escape import SiteFrame


@pytest.mark.parametrize('d,D,kind,origin',[
    (3,15,'edge',7+5j),(3,15,'interior',9-1j),
    (5,19,'edge',7+5j),(5,19,'interior',13-1j),
])
def test_boundary_redesign(d,D,kind,origin):
    out = Path(os.environ['COLLAB_METRICS_FILE']).parent/f'redesign_d{d}_D{D}_{kind}.json'
    rows = []
    # Both global checkerboard choices are separate fixed-target experiments.
    for parity in (False,True):
        for order in ('short','long','random'):
            for seed in range(3):
                c = make_anchored_graft_candidate(dcolor=d,dsurface=D,frame=SiteFrame(origin=origin),
                    surface_xz=parity,order_seed=seed,local_policy='bulk_only',check_order=order)
                a = c.diagnose()
                a.update(d1=d,d2=D,kind=kind,origin_xy=[origin.real,origin.imag],
                         surface_xz=parity,order=order,seed=seed,accepted_escape=False)
                assert a['anticommuting_pairs']==0 and a['initial_data_unchanged']
                # Cheap algebraic gate first. Record incomplete candidates too.
                if a['encoded_qubits']==1:
                    a['distance_X'] = distance_witness(c,'X',time_limit=3)
                    a['distance_Z'] = distance_witness(c,'Z',time_limit=3)
                    try:
                        chunk = make_candidate_round(c)
                        a['physical_round_verified']=True
                        a['input_channel']=input_channel_certificate(c,chunk)
                    except (ValueError,AssertionError) as ex:
                        a['physical_round_verified']=False
                        a['failure']=str(ex)[:2000]
                rows.append(a)
                out.write_text(json.dumps(rows,indent=2)+'\n')
