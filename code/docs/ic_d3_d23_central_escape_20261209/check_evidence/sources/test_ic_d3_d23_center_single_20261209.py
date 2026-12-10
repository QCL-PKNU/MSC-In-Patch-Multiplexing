"""A separate 21-site alternative with one nearly centered IC.

This is not a 25th simultaneous site in the four-addition layout: those IC
footprints overlap. Keep the original 20 sites and verify this alternative in
its own output directory using the exact same noise and acceptance gates.
"""
from itertools import combinations
import shutil

import test_ic_d3_d23_central_escape_20261209 as central
import test_ic_edge_first_validation_20261207 as validation
import test_ic_edge_first_branches_20261207 as branches

OUT=central.OUT/'center_single'


def test_01_geometry_and_circuits():
    old=central.read(central.scale.layout_path(23))
    inv=central.read(central.SOURCE/'inventory.json')
    addition=next(s for s in inv['sites'] if s['job']==430 and s['turn']==0 and not s['reflected'])
    selected=old['layout']['selected']+[addition]
    gap=min(central.scale.previous.distance(a,b) for a,b in combinations(selected,2))
    assert gap>=2
    central.study.atlas.write(OUT/'layouts/d3_D23.json',dict(d=3,D=23,allocation_xy=old['allocation_xy'],
        layout=dict(N=21,selected=selected,corner=4,edge=8,interior=9),
        canonical_jobs=old['canonical_jobs']+[430],new_jobs=[430],
        minimum_support_manhattan_distance=gap,existing_sites_unchanged=True,
        separate_alternative_to_24_site_layout=True))
    target=OUT/'validation/d3_D23/jobs';target.mkdir(parents=True,exist_ok=True)
    for job in old['canonical_jobs']+[430]:
        source=(central.OUT/f'full_template/probes/{job:04d}.json' if job==430 else
                central.scale.OUT/f'validation/d3_D23/jobs/{job:04d}.json')
        row=central.read(source)
        assert row['passed'] and all(row['audit']['single_faults'][k]==0 for k in
            ('misdecoded','undetected','opposite_observable_collisions'))
        row.update(adoption_source=str(source.relative_to(central.ROOT)),adoption_source_sha256=central.study.sha(source))
        central.study.atlas.write(target/source.name,row)
        shutil.copyfile(source.with_suffix('.stim'),target/source.with_suffix('.stim').name)


def test_02_ic_million(monkeypatch):
    monkeypatch.setattr(validation,'LAYOUTS',OUT/'layouts')
    monkeypatch.setattr(validation,'OUT',OUT/'validation')
    validation.test_parallel_ic_million(3,23)


def test_03_every_winner(monkeypatch):
    monkeypatch.setattr(validation,'LAYOUTS',OUT/'layouts')
    monkeypatch.setattr(validation,'OUT',OUT/'validation')
    branches.test_all_winners_in_full_parallel_layout(3,23)
    result=central.read(OUT/'validation/d3_D23/branch_validation.json')
    assert result['completed'] and result['validated_branches']==21
