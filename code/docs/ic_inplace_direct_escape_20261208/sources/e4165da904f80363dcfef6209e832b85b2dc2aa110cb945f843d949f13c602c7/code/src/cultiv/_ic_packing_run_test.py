"""Investigation run (plan R0 / step 2): writes the per-dcolor section of
``code/assets/gen/lifetime_cost/phase1/geometry_footprint.json.gz``.

This is a generator invoked through the configured check
(``./collab.sh check pytest --target code/src/cultiv/_ic_packing_run_test.py::test_footprint[d3]``
and ``[d5]``), not an acceptance test: it only asserts that the artifact was
written and read back and that the mirror configurations compiled.  The
scientific comparison against the hand/operator tables lives in
``_ic_packing_test.py``.
"""

import time

import pytest

from cultiv import _ic_packing as geo
from cultiv import _phase1_artifacts as art


@pytest.mark.parametrize('dcolor', [3, 5], ids=['d3', 'd5'])
def test_footprint(dcolor):
    t0 = time.monotonic()
    section = geo.footprint_table(dcolor)
    section['placement_P1'] = geo.placement_json(geo.placement(dcolor, geo.DSURFACE, geo.SHIFT_P1))
    section['placement_P2'] = geo.placement_json(geo.placement(dcolor, geo.DSURFACE, geo.SHIFT_P2))
    section['placement_paper'] = geo.placement_json(geo.placement(dcolor, geo.DSURFACE, 0j))
    section['sweep_P1'] = geo.feasibility_sweep(dcolor)
    section['seconds'] = round(time.monotonic() - t0, 1)
    generator = f'cultiv/_ic_packing_run_test.py::test_footprint[d{dcolor}]'
    sha = art.update_geometry_section(dcolor, section, generator=generator)
    payload = art.read_artifact(art.PHASE1_DIR / art.GEOMETRY_ARTIFACT)
    sec = payload['data']['dcolor'][str(dcolor)]
    assert sec['status'] == 'completed'
    assert sec['source_fingerprint'] == payload['source_fingerprint']['combined']
    assert len(sec['configurations']) == len(geo.LAYOUTS) * len(geo.CORNER1_TRANSFORMS)
    for cfg in sec['configurations']:
        if cfg['corner1'] == 'mirror':
            assert cfg['all_corners_compile'], cfg
    print(f'[footprint] d={dcolor} written sha256={sha} seconds={section["seconds"]} '
          f'generation_id={sec["generation_id"]}')
    for cfg in sec['configurations']:
        if cfg['all_corners_compile']:
            print(f"  {cfg['layout']:>16} {cfg['corner1']:>6}: union={cfg['union_sites']} "
                  f"outside449={cfg['union_outside_standard449']} outside481={cfg['union_outside_481_envelope']} "
                  f"outsideHull={cfg['union_outside_standard_hull']} added_sites={cfg['added_sites_vs_paper_mirror']} "
                  f"added_edges={cfg['added_edges_vs_paper_mirror']}")
        else:
            print(f"  {cfg['layout']:>16} {cfg['corner1']:>6}: compile failure "
                  f"{[r.get('error') for r in cfg['corners'] if not r['compiles']][:1]}")
