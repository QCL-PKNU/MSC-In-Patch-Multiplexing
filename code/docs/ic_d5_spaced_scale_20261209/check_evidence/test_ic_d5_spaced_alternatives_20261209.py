"""Separately verified alternatives: one inner D15 IC and a D19 interior orbit."""
from itertools import combinations
from pathlib import Path
import shutil
import pytest
import test_ic_d5_spaced_scale_20261209 as main
study=main.study
OUT=main.OUT/'alternatives'

@pytest.mark.parametrize('D',[15,19])
def test_01_layout(D):
    r=main.read(main.layout_path(D));inv=main.read(main.source(D)/'inventory.json')
    corners=[s for s in r['layout']['selected'] if s['job']==1]
    if D==15:
        extras=[s for s in inv['sites'] if s['job']==79 and s['turn']==0]
        description='Four unchanged corners plus one independently oriented inner IC. Full C4 symmetry is relaxed only for this separate alternative.'
    else:
        candidates=[]
        for j in r['eligible_canonical_orbits']:
            orbit=[s for s in inv['sites'] if s['job']==j]
            if orbit[0]['location_class']!='interior':continue
            gap=min(main.previous.distance(a,b) for a,b in combinations(corners+orbit,2))
            if gap>=2:candidates.append((gap,-j,orbit))
        assert candidates,'No known compatible interior orbit'
        candidates.sort(key=lambda x:(x[0],x[1]),reverse=True)
        extras=candidates[0][2]
        description='Four original corners plus a C4 interior orbit, a separate equal-size alternative to the edge layout.'
    selected=corners+extras
    gap=min(main.previous.distance(a,b) for a,b in combinations(selected,2));assert gap>=2
    r=dict(r,layout=dict(N=len(selected),selected=selected,corner=4,edge=0,interior=len(extras)),
        canonical_jobs=sorted({s['job'] for s in selected}),rule=description,
        minimum_support_manhattan_distance=gap,optimal_within_restricted_orbit_pool=False,
        tie_break='D15: known passing inner site closest to center compatible with all four corners. D19: maximize minimum gap among compatible known inner orbits.',
        full_C4_symmetry=(D==19),separate_alternative=True)
    r['source_sha256'][str(Path(__file__).relative_to(main.ROOT))]=study.sha(Path(__file__))
    study.atlas.write(OUT/f'layouts/d5_D{D}.json',r)
    print(D,r['canonical_jobs'],gap,flush=True)

@pytest.mark.parametrize('D',[15,19])
def test_02_audit(D,monkeypatch):
    monkeypatch.setattr(main,'OUT',OUT)
    main.test_02_fresh_canonical(D)

@pytest.mark.parametrize('D',[15,19])
def test_03_ic(D,monkeypatch):
    monkeypatch.setattr(main.validation,'LAYOUTS',OUT/'layouts')
    monkeypatch.setattr(main.validation,'OUT',OUT/'validation')
    main.validation.test_parallel_ic_million(5,D)

@pytest.mark.parametrize('D',[15,19])
def test_04_branches(D,monkeypatch):
    monkeypatch.setattr(main.validation,'LAYOUTS',OUT/'layouts')
    monkeypatch.setattr(main.validation,'OUT',OUT/'validation')
    main.branches.test_all_winners_in_full_parallel_layout(5,D)
