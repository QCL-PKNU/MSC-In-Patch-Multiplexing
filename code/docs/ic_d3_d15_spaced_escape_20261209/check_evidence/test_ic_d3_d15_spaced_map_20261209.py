"""Figures and alternative-orbit accounting for the spaced d3 D15 layout."""
from itertools import combinations
import json
from pathlib import Path

import test_ic_d3_d15_spaced_escape_20261209 as spaced

ROOT = spaced.ROOT
OUT = spaced.OUT
MIXED = OUT / 'mixed'


def test_count_equal_size_alternatives():
    layout = spaced.read(OUT/'layouts/d3_D15.json')
    inventory = spaced.read(spaced.SOURCE/'inventory.json')
    groups = {j:[s for s in inventory['sites'] if s['job']==j] for j in layout['eligible_canonical_orbits']}
    keys = sorted(j for j in groups if j != 1)
    pairs = {(a,b): min(spaced.distance(x,y) for x in groups[a] for y in groups[b])
             for a,b in combinations(sorted(groups),2)}
    alternatives = []
    for rest in combinations(keys,layout['layout']['N']//4-1):
        jobs = (1,*rest)
        if any(pairs[tuple(sorted((a,b)))]<2 for a,b in combinations(jobs,2)):
            continue
        counts = {k:sum(s['location_class']==k for j in jobs for s in groups[j]) for k in ('corner','edge','interior')}
        alternatives.append(dict(jobs=list(jobs),counts=counts))
    spaced.study.atlas.write(OUT/'equal_size_alternatives.json',dict(alternatives=alternatives,
        note='Geometric alternatives among existing canonical witnesses; new parallel-layout audits are required before coloring a new layout green.'))
    print(alternatives)


def test_build_mixed_layout():
    prior = spaced.read(OUT/'layouts/d3_D15.json')
    alternatives = spaced.read(OUT/'equal_size_alternatives.json')['alternatives']
    chosen = [1,88,94]
    option = next(a for a in alternatives if a['jobs']==chosen)
    inventory = spaced.read(spaced.SOURCE/'inventory.json')
    selected = [dict(s) for job in (1,94,88)
                for s in sorted(inventory['sites'],key=lambda s:s['turn']) if s['job']==job]
    minimum = min(spaced.distance(a,b) for i,a in enumerate(selected) for b in selected[i+1:])
    assert minimum>=2 and len(selected)==12
    record = dict(prior, canonical_jobs=[1,94,88],
        layout=dict(N=12,selected=selected,**option['counts']),
        minimum_support_manhattan_distance=minimum,
        selection_note='Same maximum count in the restricted spaced C4 family; include corners, edges and interior. Edge orbit 94 includes origin (8,6), one cell along the edge from old site 11 at (7,5).')
    record['source_sha256'] = dict(prior['source_sha256'])
    for p in (Path(__file__),OUT/'equal_size_alternatives.json',OUT/'layouts/d3_D15.json'):
        record['source_sha256'][str(p.relative_to(ROOT))]=spaced.study.sha(p)
    spaced.study.atlas.write(MIXED/'layouts/d3_D15.json',record)


def test_validate_mixed_layout(monkeypatch):
    monkeypatch.setattr(spaced,'OUT',MIXED)
    spaced.test_02_fresh_canonical_audits()
    spaced.test_03_parallel_ic_million(monkeypatch)
    spaced.test_04_every_winner_branch(monkeypatch)
