"""Validate IC in the central gap before making any Escape claim."""
from itertools import combinations
from pathlib import Path
import shutil

import test_ic_d3_d23_central_escape_20261209 as central
import test_ic_edge_first_validation_20261207 as validation
import test_ic_edge_first_branches_20261207 as branches

ROOT=central.ROOT
OUT=central.OUT
study=central.study


def test_01_augmented_geometry():
    study.configure()
    old_path=central.scale.layout_path(23)
    old=central.read(old_path)
    inv=central.read(central.SOURCE/'inventory.json')
    additions=sorted([s for s in inv['sites'] if s['job']==282],key=lambda s:s['turn'])
    assert len(additions)==4 and all(not s['reflected'] for s in additions)
    selected=old['layout']['selected']+additions
    gap=min(central.scale.previous.distance(a,b) for a,b in combinations(selected,2))
    assert gap>=2
    row=dict(d=3,D=23,allocation_xy=old['allocation_xy'],
        layout=dict(N=len(selected),selected=selected,corner=4,edge=8,interior=12),
        canonical_jobs=old['canonical_jobs']+[282],new_jobs=[282],new_labels=['N20','N21','N22','N23'],
        minimum_support_manhattan_distance=gap,existing_sites_unchanged=True,
        previous_layout=str(old_path.relative_to(ROOT)),previous_layout_sha256=study.sha(old_path),
        geometry_only=True,IC_validated=False,direct_Escape_validated=False,
        note='Separate evidence files must establish IC and Escape; geometry is not acceptance.')
    study.atlas.write(OUT/'layouts/d3_D23.json',row)


def test_02_parallel_ic_million(monkeypatch):
    monkeypatch.setattr(validation,'LAYOUTS',OUT/'layouts')
    monkeypatch.setattr(validation,'OUT',OUT/'validation')
    validation.test_parallel_ic_million(3,23)


def test_03_prepare_validated_circuits():
    layout=central.read(OUT/'layouts/d3_D23.json')
    folder=OUT/'validation/d3_D23/jobs'
    folder.mkdir(parents=True,exist_ok=True)
    for job in layout['canonical_jobs']:
        if job not in layout['new_jobs']:
            source=central.scale.OUT/f'validation/d3_D23/jobs/{job:04d}.json'
        else:
            choices=[OUT/sub/'probes'/f'{job:04d}.json' for sub in ('full_template','completion','template','extended','')]
            choices=[p for p in choices if p.exists() and central.read(p).get('passed')]
            assert choices,f'No validated direct Escape for central job {job}; do not adopt.'
            source=choices[0]
        row=central.read(source)
        assert row['passed'] and row['audit']['complete_channel']['quantum_channel_preserved']
        assert all(row['audit']['single_faults'][k]==0 for k in ('misdecoded','undetected','opposite_observable_collisions'))
        row.update(adoption_source=str(source.relative_to(ROOT)),adoption_source_sha256=study.sha(source))
        study.atlas.write(folder/source.name,row)
        shutil.copyfile(source.with_suffix('.stim'),folder/source.with_suffix('.stim').name)


def test_04_every_winner(monkeypatch):
    monkeypatch.setattr(validation,'LAYOUTS',OUT/'layouts')
    monkeypatch.setattr(validation,'OUT',OUT/'validation')
    branches.test_all_winners_in_full_parallel_layout(3,23)
    result=central.read(OUT/'validation/d3_D23/branch_validation.json')
    assert result['completed'] and result['validated_branches']==24
