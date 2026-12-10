"""IC-only protrusions beyond the drawn surface-code data rectangle."""
import csv
import hashlib
import json
from pathlib import Path

from cultiv._construction._color_code import make_color_code
from cultiv._construction._positioned_escape import SiteFrame
from test_ic_direct_escape_footprint_audit_20261209 import BASE, ROOT, outside_outline, xy

OUT = ROOT / 'code/docs/ic_edge_rectangle_20261209'


def test_frozen_edge_ic_rectangle():
    contract = json.loads((BASE / 'contract.json').read_text())
    map_path = ROOT / 'code/docs/ic_escape_validation_map_20261208/sites.csv'
    with map_path.open() as f:
        displayed = {(int(r['d']), int(r['D']), int(r['index'])): int(r['site'])
                     for r in csv.DictReader(f)}
    rows = []; summaries = []
    for name, layout in contract['layouts'].items():
        d, D = map(int, name[1:].split('_D'))
        data0 = make_color_code(d, obs_location='all').data_set
        case_rows = []
        for site in layout['sites']:
            job = contract['jobs'][f"{name}_j{site['job']:04d}"]['input']
            if job['location_class'] != 'edge':
                continue
            frame = SiteFrame(complex(*site['origin_xy']), 1j**site['turn'], site['reflected'])
            data = {frame(q) for q in data0}
            support = {complex(*p) for p in site['support_xy']}
            assert data <= support
            row = dict(case=name, d=d, D=D, site=displayed[d, D, site['index']],
                       index=site['index'], origin_xy=site['origin_xy'],
                       data_outside_rectangle=xy(q for q in data if outside_outline(q, D)),
                       ancillas_outside_rectangle=xy(q for q in support-data if outside_outline(q, D)))
            rows.append(row); case_rows.append(row)
        summaries.append(dict(case=name, edge_sites=len(case_rows),
            sites_with_data_outside=sum(bool(r['data_outside_rectangle']) for r in case_rows),
            sites_with_ancillas_outside=sum(bool(r['ancillas_outside_rectangle']) for r in case_rows),
            protruding_sites=[r['site'] for r in case_rows if r['data_outside_rectangle'] or r['ancillas_outside_rectangle']],
            data_outside_counts=[len(r['data_outside_rectangle']) for r in case_rows],
            ancilla_outside_counts=[len(r['ancillas_outside_rectangle']) for r in case_rows]))
    assert len(rows) == 64
    OUT.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), BASE / 'contract.json', map_path,
             ROOT / 'code/src/cultiv/_construction/_color_code.py']
    (OUT / 'audit.json').write_text(json.dumps(dict(
        scope='All 64 frozen edge IC sites; IC only, no Escape operations.',
        boundary='The drawn final surface-code DATA rectangle: 0 <= (x-y)/2, (x+y)/2 <= D-1.',
        user_clarification='Existing corner IC protrusions are expected and accepted; geometric protrusion alone is not a defect.',
        no_design_changed=True, summaries=summaries, sites=rows,
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}), indent=2)+'\n')
