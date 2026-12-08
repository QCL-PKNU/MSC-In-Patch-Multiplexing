"""Evaluate a concrete fixed-boundary candidate, without accepting failures."""
import json
import os
from pathlib import Path

from cultiv._construction._fixed_boundary_graft_candidate import make_fixed_boundary_graft_candidate
from cultiv._construction._positioned_escape import SiteFrame
from cultiv._construction._escape_stage import make_hybrid_color_surface_code


def test_fixed_boundary_overlay_diagnostic():
    out = Path(os.environ['COLLAB_METRICS_FILE']).parent
    rows = []
    for d,D,pitch in [(3,15,4),(5,19,6)]:
        canonical = make_fixed_boundary_graft_candidate(dcolor=d,dsurface=D,frame=SiteFrame())
        reference = make_hybrid_color_surface_code(dcolor=d,dsurface=D,obs_location='right')
        assert canonical.code.stabilizers == reference.stabilizers
        control = canonical.diagnose()
        assert control['commuting']
        assert control['encoded_qubits'] == 1
        # Same translations as the established IC grid, preserving all IC sites.
        for label,origin in [('corner_adjacent',1-1j),
                             ('side',1+pitch+(pitch-1)*1j),
                             ('interior',1+2*pitch-1j)]:
            for final in (False,True):
                candidate = make_fixed_boundary_graft_candidate(
                    dcolor=d,dsurface=D,frame=SiteFrame(origin=origin),final=final)
                row = candidate.diagnose()
                row.update(d1=d,d2=D,location=label,origin_xy=[origin.real,origin.imag],
                           stage='final' if final else 'hybrid')
                repair = candidate.without_conflicting_surface_checks().diagnose()
                assert repair['commuting']
                assert repair['data_ancilla_role_collisions'] == 0
                row['conservative_commutation_repair'] = repair
                rows.append(row)
    (out/'fixed_boundary_graft_candidates.json').write_text(json.dumps({
        'family':'Gidney local tiles translated; outer surface-code grid fixed',
        'status':'diagnostic_only; inspect each candidate, not a validated escape',
        'rows':rows,
    },indent=2)+'\n')
