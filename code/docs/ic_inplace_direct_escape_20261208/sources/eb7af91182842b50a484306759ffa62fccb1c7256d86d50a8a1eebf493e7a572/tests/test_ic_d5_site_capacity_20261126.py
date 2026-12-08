"""Check existing IC footprints at the fixed twelve multiplexing positions.

This is an IC allocation test, not a distance-five edge/interior Escape audit.
No circuit, placement recipe, or old scientific result is changed.
"""
import itertools
import json
import os
from collections import Counter
from pathlib import Path

import pytest
from cultiv._construction._cultivation_stage import (
    make_inject_and_cultivate_chunks_d3,make_inject_and_cultivate_chunks_d5,
)
from cultiv._construction._positioned_escape import _chunk_qubits


@pytest.mark.parametrize('D',[15,19,23])
def test_existing_twelve_sites(D):
    root=Path(__file__).resolve().parents[1]
    previous=json.loads((root/'code/docs/current_capacity_100shots_20261125.json').read_text())
    layout=next(r for r in previous['layouts'] if r['D']==D)
    sites=tuple(itertools.product(('corner','edge','interior'),range(4)))
    origins={'corner':0j,'edge':6+6j,'interior':8+0j}
    rows=[]
    for d,factory in [(3,make_inject_and_cultivate_chunks_d3),(5,make_inject_and_cultivate_chunks_d5)]:
        base=_chunk_qubits(factory(style='unitary'))
        supports=[]
        for kind,turn in sites:
            origin=origins[kind]
            transform=lambda q:(D-1)+1j**turn*(q+origin-(D-1))
            prior=next(c for c in layout['candidates'] if c['kind']==kind and c['turn']==turn)
            assert [transform(0).real,transform(0).imag]==prior['origin']
            support=frozenset(transform(q) for q in base)
            if d==3:
                assert support==frozenset(complex(*p) for p in prior['support'])
            supports.append(support)
        conflicts=[(a,b) for a,b in itertools.combinations(range(12),2)
                   if supports[a]&supports[b]]
        valid=[]
        for mask in range(1<<12):
            if not any((mask>>a)&(mask>>b)&1 for a,b in conflicts):
                valid.append(tuple(i for i in range(12) if mask>>i&1))
        maximum=max(map(len,valid))
        best=[ids for ids in valid if len(ids)==maximum]
        if d==3:assert maximum==12 and not conflicts
        rows.append(dict(d1=d,qubits_per_IC_including_ancillas=len(base),
            all_twelve_disjoint=not conflicts,
            maximum_disjoint_subset_among_fixed_sites=maximum,
            number_of_maximum_subsets=len(best),
            example_maximum_subset=[list(sites[i]) for i in best[0]],
            maximum_subset_type_counts=[dict(Counter(sites[i][0] for i in ids)) for ids in best],
            conflict_pairs=[dict(a=list(sites[a]),b=list(sites[b]),
                overlapping_qubits=len(supports[a]&supports[b])) for a,b in conflicts],
            same_kind_four_disjoint={kind:all(not supports[a]&supports[b]
                for a,b in itertools.combinations([i for i,s in enumerate(sites) if s[0]==kind],2))
                for kind in origins},
            supports=[dict(site=list(s),xy=[[q.real,q.imag] for q in sorted(qs,key=lambda q:(q.real,q.imag))])
                for s,qs in zip(sites,supports)]))
    result=dict(D=D,results=rows,scope='IC allocation only at existing fixed origins/orientations; protrusions allowed; no d5 direct edge/interior Escape or new packing optimization')
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/f'ic_d5_fixed_sites_D{D}.json').write_text(json.dumps(result,indent=2)+'\n')
