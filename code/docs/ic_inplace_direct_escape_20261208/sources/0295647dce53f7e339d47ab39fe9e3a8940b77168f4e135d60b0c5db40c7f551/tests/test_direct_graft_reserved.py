"""Search with physical sites reserved for the original ablation flags."""
import json
import os
from pathlib import Path

import pytest

from cultiv._construction._anchored_graft import make_anchored_graft_candidate
from cultiv._construction._direct_graft import reserve_ablation_ancillas,solve_syndrome_preserving_graft
from cultiv._construction._positioned_escape import SiteFrame


@pytest.mark.parametrize('kind,origin',[('corner',0j),('edge',6+6j),('interior',8+0j)])
def test_reserved_ancilla_search(kind,origin):
    rows=[]
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent/f'reserved_{kind}.json'
    for extent in ['local','to_boundaries']:
        base=make_anchored_graft_candidate(dcolor=3,dsurface=15,frame=SiteFrame(origin=origin),
                                         local_policy='reference',seam_extent=extent)
        base=reserve_ablation_ancillas(base)
        candidate,init,info=solve_syndrome_preserving_graft(base,time_limit=45)
        row=dict(kind=kind,extent=extent,search=info,accepted_escape=False)
        if candidate is not None:
            row['selected']=[dict(basis=t.basis,data=[[q.real,q.imag] for q in t.data],
                                ancillas=[[q.real,q.imag] for q in t.ancillas]) for t in candidate.added]
            row['initialization']=[dict(xy=[q.real,q.imag],basis=b) for q,b in init.items()]
        rows.append(row)
        out.write_text(json.dumps(rows,indent=2)+'\n')
        if kind=='corner':
            assert candidate is not None
            return
