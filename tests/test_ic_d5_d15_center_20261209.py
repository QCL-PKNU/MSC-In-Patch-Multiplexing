"""Four original corners plus a newly solved IC near the D15 center."""
from pathlib import Path
from itertools import combinations
import shutil
import test_ic_d5_spaced_scale_20261209 as main
study=main.study
OUT=main.OUT/'center'

def test_01_prepare():
    r=main.read(main.layout_path(15));inv=main.read(main.source(15)/'inventory.json')
    selected=r['layout']['selected']+[s for s in inv['sites'] if s['job']==118 and s['turn']==0]
    assert len(selected)==5
    gap=min(main.previous.distance(a,b) for a,b in combinations(selected,2));assert gap>=2
    r=dict(r,layout=dict(N=5,selected=selected,corner=4,edge=0,interior=1),canonical_jobs=[1,118],
        rule='Four unchanged original corners plus one IC whose support centroid is near the center; the single triangular inner IC breaks full C4 symmetry.',
        full_C4_symmetry=False,minimum_support_manhattan_distance=gap,
        optimal_within_restricted_orbit_pool=False,separate_alternative=True,
        tie_break='Choose the closest-to-center compatible even-phase canonical IC; build and audit its direct Escape.')
    r['source_sha256'][str(Path(__file__).relative_to(main.ROOT))]=study.sha(Path(__file__))
    for j,source in [(1,main.OUT/'validation/d5_D15/jobs/0001.json'),(118,main.OUT/'probes/d5_D15/0118.json')]:
        row=main.read(source);assert row['completed'] and row['passed']
        dest=OUT/f'validation/d5_D15/jobs/{j:04d}.json'
        study.atlas.write(dest,dict(row,source_job=str(source.relative_to(main.ROOT)),source_job_sha256=study.sha(source)))
        shutil.copyfile(source.with_suffix('.stim'),dest.with_suffix('.stim'))
        r['source_sha256'][str(source.relative_to(main.ROOT))]=study.sha(source)
    study.atlas.write(OUT/'layouts/d5_D15.json',r)

def test_02_ic(monkeypatch):
    monkeypatch.setattr(main.validation,'LAYOUTS',OUT/'layouts');monkeypatch.setattr(main.validation,'OUT',OUT/'validation')
    main.validation.test_parallel_ic_million(5,15)

def test_03_branches(monkeypatch):
    monkeypatch.setattr(main.validation,'LAYOUTS',OUT/'layouts');monkeypatch.setattr(main.validation,'OUT',OUT/'validation')
    main.branches.test_all_winners_in_full_parallel_layout(5,15)
