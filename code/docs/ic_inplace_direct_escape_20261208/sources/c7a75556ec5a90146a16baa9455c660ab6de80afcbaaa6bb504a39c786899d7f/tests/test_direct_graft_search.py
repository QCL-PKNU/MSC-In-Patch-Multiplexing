"""Diagnostic search. A completed search is not an accepted Escape result."""
import json
import os
from pathlib import Path

import pytest

from cultiv._construction._anchored_graft import make_anchored_graft_candidate
from cultiv._construction._direct_graft import solve_syndrome_preserving_graft
from cultiv._construction._positioned_escape import SiteFrame


@pytest.mark.parametrize('kind,origin', [('corner', 0j), ('edge', 6+6j), ('interior', 8+0j)])
def test_direct_syndrome_search(kind, origin):
    out = Path(os.environ['COLLAB_METRICS_FILE']).parent / f'direct_search_{kind}.json'
    rows = []
    for policy in ['reference', 'bulk_only']:
        for extent in ['local', 'to_boundaries']:
            base = make_anchored_graft_candidate(dcolor=3, dsurface=15,
                frame=SiteFrame(origin=origin), local_policy=policy, seam_extent=extent)
            candidate, initialization, info = solve_syndrome_preserving_graft(base, time_limit=35)
            row = dict(kind=kind, policy=policy, extent=extent, search=info,
                       accepted_escape=False)
            if candidate is not None:
                row['selected'] = [dict(basis=t.basis,
                    data=[[q.real,q.imag] for q in sorted(t.data,key=lambda q:(q.real,q.imag))],
                    ancillas=[[q.real,q.imag] for q in t.ancillas]) for t in candidate.added]
                row['initialization'] = [dict(xy=[q.real,q.imag],basis=b)
                                        for q,b in initialization.items()]
            rows.append(row)
            out.write_text(json.dumps(rows, indent=2)+'\n')
            if kind == 'corner':
                assert candidate is not None, 'the reference control must be feasible'
                return
