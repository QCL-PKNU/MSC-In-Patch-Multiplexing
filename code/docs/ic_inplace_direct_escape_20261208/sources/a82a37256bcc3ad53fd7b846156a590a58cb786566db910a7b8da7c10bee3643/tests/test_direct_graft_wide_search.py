"""Keep a wider reference neighborhood around the outgoing logical rays."""
import json
import os
from pathlib import Path
import pytest
from cultiv._construction._anchored_graft import make_anchored_graft_candidate
from cultiv._construction._direct_graft import (
    reserve_ablation_ancillas,protect_reference_growth_strip,solve_syndrome_preserving_graft,
)
from cultiv._construction._positioned_escape import SiteFrame


@pytest.mark.parametrize('kind,origin',[('edge',6+6j),('interior',8+0j)])
def test_wide_direct_search(kind,origin):
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent/f'wide_{kind}.json'
    base=make_anchored_graft_candidate(dcolor=3,dsurface=15,frame=SiteFrame(origin=origin),
        local_policy='reference',seam_extent='to_boundaries')
    base=protect_reference_growth_strip(reserve_ablation_ancillas(base),half_width=6)
    candidate,init,info=solve_syndrome_preserving_graft(base,time_limit=60,require_final_degree_two=True)
    row=dict(kind=kind,search=info,accepted_escape=False,half_width=6)
    if candidate is not None:
        row['selected']=[dict(basis=t.basis,data=[[q.real,q.imag] for q in t.data],
                            ancillas=[[q.real,q.imag] for q in t.ancillas]) for t in candidate.added]
        row['initialization']=[dict(xy=[q.real,q.imag],basis=b) for q,b in init.items()]
    out.write_text(json.dumps(row,indent=2)+'\n')
