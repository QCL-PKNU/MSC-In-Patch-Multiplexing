"""A separate 16-site D23 candidate; unverified Escape remains explicit."""
from itertools import combinations
from pathlib import Path
import shutil
import test_ic_d5_spaced_scale_20261209 as main
study=main.study
OUT=main.OUT/'sixteen'

def test_01_layout():
    inv=main.read(main.source(23)/'inventory.json');geometry=main.read(main.OUT/'exploration/d5_D23.json')
    jobs=geometry['geometry_jobs'];selected=[s for j in jobs for s in inv['sites'] if s['job']==j]
    assert len(selected)==16
    gap=min(main.previous.distance(a,b) for a,b in combinations(selected,2));assert gap>=2
    paths=[Path(__file__),main.source(23)/'inventory.json',main.OUT/'exploration/d5_D23.json']
    r=dict(d=5,D=23,allocation_xy=inv['allocation_xy'],canonical_jobs=jobs,
        layout=dict(N=16,selected=selected,**{k:sum(s['location_class']==k for s in selected) for k in ('corner','edge','interior')}),
        minimum_support_manhattan_distance=gap,geometry_only=True,
        rule='Original corners, C4 symmetry, even-even phase, full IC-support Manhattan gap >=2. Separate 16-site alternative; branch evidence determines acceptance.',
        source_sha256={str(p.relative_to(main.ROOT)):study.sha(p) for p in paths},
        old_frozen_layout_changed=False,hardware_changed=False,new_measurement_structure=False)
    study.atlas.write(OUT/'layouts/d5_D23.json',r)

def test_02_ic(monkeypatch):
    monkeypatch.setattr(main.validation,'LAYOUTS',OUT/'layouts')
    monkeypatch.setattr(main.validation,'OUT',OUT/'validation')
    main.validation.test_parallel_ic_million(5,23)

def test_03_known(monkeypatch):
    monkeypatch.setattr(main.validation,'OUT',OUT/'validation')
    source=main.validation.snapshot();inv=main.read(main.source(23)/'inventory.json')
    for j in (1,38,77):
        job=next(r for r in inv['jobs'] if r['job']==j)
        row=main.validation.candidate_worker((job,source));assert row['passed']
        row['selected_protocol']='previous_direct_graft'
        if j!=1:
            from cultiv._construction._surface_code import make_surface_code
            assert {complex(*q) for q in row['required_xy']}<=make_surface_code(23,23).used_set
            first=main.previous.restore(study.atlas.make_base(5,23,complex(*job['origin_xy']),study.allocation(23)),row['construction']['first_recipe'])
            last=study.atlas.ablate_reference_graft(first)
            row['fresh_static_stages']=dict(first_graft=first.diagnose(),final=last.diagnose())
            assert first.diagnose()['encoded_qubits']==1 and last.diagnose()['encoded_qubits']==2
            assert first.diagnose()['anticommuting_pairs']==last.diagnose()['anticommuting_pairs']==0
        study.atlas.write(OUT/f'validation/d5_D23/jobs/{j:04d}.json',row)

def test_04_new_and_branches(monkeypatch):
    source=main.OUT/'probes/d5_D23/0519.json';row=main.read(source);assert row['completed']
    dest=OUT/'validation/d5_D23/jobs/0519.json'
    study.atlas.write(dest,dict(row,source_job=str(source.relative_to(main.ROOT)),source_job_sha256=study.sha(source)))
    if row['passed']:shutil.copyfile(source.with_suffix('.stim'),dest.with_suffix('.stim'))
    monkeypatch.setattr(main.validation,'LAYOUTS',OUT/'layouts')
    monkeypatch.setattr(main.validation,'OUT',OUT/'validation')
    main.branches.test_all_winners_in_full_parallel_layout(5,23)
