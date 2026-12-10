"""Separate frozen IC geometry from inherited corner-code protrusions."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from cultiv._construction._color_code import make_color_code
from cultiv._construction._escape_stage import make_hybrid_color_surface_code, make_post_escape_matchable_code
from cultiv._construction._positioned_escape import SiteFrame
from cultiv._construction._surface_code import make_surface_code
from test_ic_direct_escape_footprint_audit_20261209 import BASE, OUT, ROOT, hull, outside_hull, xy


def test_boundary_causes_by_position():
    contract = json.loads((BASE / 'contract.json').read_text())
    footprints = json.loads((OUT / 'audit.json').read_text())
    retained = {(r['case'], r['site_index']): r for r in footprints['circuits']
                if r['group'] == 'retained_direct'}
    rows = []; corners = []
    for name, layout in contract['layouts'].items():
        d, D = map(int, name[1:].split('_D'))
        boundary = hull(make_surface_code(D, D).used_set)
        initial = make_color_code(d, obs_location='all')
        for site in layout['sites']:
            job = contract['jobs'][f"{name}_j{site['job']:04d}"]['input']
            frame = SiteFrame(complex(*site['origin_xy']), 1j**site['turn'], site['reflected'])
            data = {frame(q) for q in initial.data_set}
            support = {complex(*p) for p in site['support_xy']}
            assert data <= support
            old = retained.get((name, site['index']))
            rows.append(dict(case=name, site_index=site['index'], location=job['location_class'],
                             IC_data_outside_standard_hull=xy(q for q in data if outside_hull(q, boundary)),
                             IC_ancillas_outside_standard_hull=xy(q for q in support-data if outside_hull(q, boundary)),
                             retained_direct=old is not None,
                             direct_Escape_outside_standard_hull=old['escape_outside_standard_hull'] if old else None))
        hybrid = make_hybrid_color_surface_code(dcolor=d, dsurface=D, obs_location='right')
        final = make_post_escape_matchable_code(dcolor=d, dsurface=D)
        corners.append(dict(case=name, orientation='canonical corner',
                            hybrid_data_outside_standard_hull=xy(q for q in hybrid.data_set if outside_hull(q, boundary)),
                            hybrid_ancillas_outside_standard_hull=xy(q for q in hybrid.measure_set if outside_hull(q, boundary)),
                            final_data_outside_standard_hull=xy(q for q in final.data_set if outside_hull(q, boundary)),
                            final_ancillas_outside_standard_hull=xy(q for q in final.measure_set if outside_hull(q, boundary))))
    assert len(rows) == 141
    summaries = []
    for location in ('corner', 'edge', 'interior'):
        group = [r for r in rows if r['location'] == location]
        summaries.append(dict(location=location, IC_sites=len(group),
                              IC_sites_with_data_outside=sum(bool(r['IC_data_outside_standard_hull']) for r in group),
                              IC_sites_with_ancillas_outside=sum(bool(r['IC_ancillas_outside_standard_hull']) for r in group),
                              retained_direct_sites=sum(r['retained_direct'] for r in group),
                              retained_direct_with_Escape_outside=sum(bool(r['direct_Escape_outside_standard_hull']) for r in group)))
    files = [Path(__file__), BASE / 'contract.json', OUT / 'audit.json',
             ROOT / 'code/src/cultiv/_construction/_escape_stage.py',
             ROOT / 'code/src/cultiv/_construction/_color_code.py',
             ROOT / 'code/src/cultiv/_construction/_inplace_existing_structure_search.py',
             ROOT / 'tests/ic_corner_inclusive_20261126.py']
    result = dict(scope='Frozen IC support and current reference-code geometry; no new circuit or fault validation.',
                  no_impossibility_claim=True, no_design_changed=True, summaries=summaries,
                  canonical_corner_codes=corners, sites=rows,
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (OUT / 'position_causes.json').write_text(json.dumps(result, indent=2)+'\n')
