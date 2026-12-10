"""Audit interior IC geometry without changing any circuit or criterion."""
import csv
import hashlib
import json
from pathlib import Path

from cultiv._construction._color_code import make_color_code
from cultiv._construction._positioned_escape import SiteFrame
from cultiv._construction._surface_code import make_surface_code
from test_ic_direct_escape_footprint_audit_20261209 import BASE, ROOT, outside_outline, xy

OUT = ROOT / 'code/docs/ic_interior_rectangle_20261209'


def test_interior_ic_and_saved_escape_geometry():
    contract_path = BASE / 'contract.json'
    footprint_path = ROOT / 'code/docs/ic_direct_escape_footprint_audit_20261209/audit.json'
    map_path = ROOT / 'code/docs/ic_escape_validation_map_20261208/sites.csv'
    contract = json.loads(contract_path.read_text())
    footprint = json.loads(footprint_path.read_text())
    with map_path.open() as f:
        displayed = {(int(r['d']), int(r['D']), int(r['index'])): int(r['site'])
                     for r in csv.DictReader(f)}
    files = [Path(__file__), contract_path, footprint_path, map_path,
             ROOT / 'code/src/cultiv/_construction/_color_code.py',
             ROOT / 'code/src/cultiv/_construction/_surface_code.py']
    rows = []
    for name, layout in contract['layouts'].items():
        d, D = map(int, name[1:].split('_D'))
        data0 = make_color_code(d, obs_location='all').data_set
        for site in layout['sites']:
            job = contract['jobs'][f"{name}_j{site['job']:04d}"]['input']
            if job['location_class'] != 'interior':
                continue
            frame = SiteFrame(complex(*site['origin_xy']), 1j**site['turn'], site['reflected'])
            data = {frame(q) for q in data0}
            support = {complex(*p) for p in site['support_xy']}
            assert data <= support
            rows.append(dict(case=name, site=displayed[d, D, site['index']],
                             index=site['index'], origin_xy=site['origin_xy'],
                             data_outside_rectangle=xy(q for q in data if outside_outline(q, D)),
                             ancillas_outside_rectangle=xy(q for q in support-data if outside_outline(q, D))))
    assert len(rows) == 53
    assert all(not r['data_outside_rectangle'] and not r['ancillas_outside_rectangle'] for r in rows)
    retained = []
    for r in footprint['circuits']:
        if r.get('location') != 'interior' or r['group'] != 'retained_direct':
            continue
        d, D = map(int, r['case'][1:].split('_D'))
        cp = ROOT / r['evidence']
        assert hashlib.sha256(cp.read_bytes()).hexdigest() == footprint['source_sha256'][r['evidence']]
        files.append(cp)
        assert not r['escape_outside_standard_sites']
        assert not r['escape_outside_standard_hull']
        # The drawn data rectangle excludes ordinary boundary syndrome sites.
        apparent = {complex(*q) for q in r['escape_outside_data_outline']}
        standard = make_surface_code(D, D)
        assert apparent <= standard.measure_set
        retained.append(dict(case=r['case'], site=displayed[d, D, r['site_index']],
                             source=r['evidence'], outside_standard_sites=0,
                             outside_standard_hull=0,
                             used_standard_boundary_ancilla_sites_outside_data_rectangle=len(apparent)))
    assert len(retained) == 3
    summary = [dict(case=name, interior_IC_sites=sum(r['case'] == name for r in rows),
                    retained_direct_sites=[r['site'] for r in retained if r['case'] == name])
               for name in contract['layouts']]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'audit.json').write_text(json.dumps(dict(
        scope='All 53 frozen interior ICs and existing geometry evidence for three retained direct Escapes.',
        data_rectangle='0 <= (x-y)/2, (x+y)/2 <= D-1',
        standard_patch='make_surface_code(D,D).used_set, including ordinary syndrome ancillas',
        no_design_changed=True, new_fault_validation=False,
        summaries=summary, interior_IC=rows, retained_direct=retained,
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}),
        indent=2)+'\n')
