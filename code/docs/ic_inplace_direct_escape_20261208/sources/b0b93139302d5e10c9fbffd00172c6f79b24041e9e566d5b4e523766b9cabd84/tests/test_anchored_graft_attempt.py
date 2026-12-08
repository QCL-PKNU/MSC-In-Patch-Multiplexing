"""Fixed-target construction attempts. Passing diagnostics != accepted escape."""
import json
import os
from pathlib import Path

import pytest

from cultiv._construction._anchored_graft import (
    make_anchored_graft_candidate, make_candidate_round, distance_witness, input_channel_certificate,
)
from cultiv._construction._positioned_escape import SiteFrame


def _write(name, rows):
    (Path(os.environ['COLLAB_METRICS_FILE']).parent/name).write_text(json.dumps(rows,indent=2)+'\n')


@pytest.mark.parametrize('d,D,kind,origin',[
    (3,15,'corner',0),(3,15,'edge',7+5j),(3,15,'interior',9-1j),
    (5,19,'corner',0),(5,19,'edge',7+5j),(5,19,'interior',13-1j),
])
def test_anchored_attempt(d,D,kind,origin):
    rows = []
    for parity in ([False] if kind=='corner' else [False,True]):
        candidate = make_anchored_graft_candidate(dcolor=d,dsurface=D,
            frame=SiteFrame(origin=origin),surface_xz=parity)
        row = candidate.diagnose()
        row.update(d1=d,d2=D,kind=kind,origin_xy=[origin.real,origin.imag],surface_xz=parity)
        assert row['anticommuting_pairs']==0
        assert row['initial_data_unchanged']
        # The target remains the origin-zero common patch, independent of seed.
        assert 0 in candidate.target.data_set
        assert max(q.real for q in candidate.target.data_set)==2*(D-1)
        try:
            chunk = make_candidate_round(candidate)
            row['physical_round_verified'] = True
            row['round_ticks'] = chunk.circuit.num_ticks
            coords = {i:q for q,i in chunk.q2i.items()}
            busy = set()
            for inst in chunk.circuit:
                if inst.name=='TICK':
                    busy.clear()
                if inst.name=='CX':
                    ts = inst.targets_copy()
                    for a,b in zip(ts[::2],ts[1::2]):
                        assert a.value not in busy and b.value not in busy
                        busy.update([a.value,b.value])
                        assert abs(coords[a.value]-coords[b.value])==1
            row['input_channel'] = input_channel_certificate(candidate,chunk)
        except (ValueError,AssertionError) as ex:
            row['physical_round_verified'] = False
            row['round_failure'] = str(ex)[:3000]
        row['distance_X'] = distance_witness(candidate,'X',time_limit=8)
        row['distance_Z'] = distance_witness(candidate,'Z',time_limit=8)
        row['accepted_escape'] = False
        row['acceptance_note'] = 'No final matchable conversion or full connected escape certification yet.'
        rows.append(row)
        _write(f'anchored_d{d}_D{D}_{kind}.json',rows)
