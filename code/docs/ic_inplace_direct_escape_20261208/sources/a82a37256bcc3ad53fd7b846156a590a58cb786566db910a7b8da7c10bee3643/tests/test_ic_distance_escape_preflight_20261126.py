"""Read-only geometry preflight for a future same-hardware Escape design."""
import itertools
import json
import os
from pathlib import Path

from cultiv import ic_distance_comparison as cmp

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'code/docs/ic_distance_comparison_20261126'


def test_escape_preflight():
    rows=[]
    for D in (15,19,23):
        available=cmp.existing_allocation(D)
        supported=[]
        for kind,origin in [('corner',0j),('edge',6+6j),('interior',8+0j)]:
            for turn in range(4):
                center=D-1
                f=cmp.SiteFrame(center+1j**turn*(origin-center),1j**turn)
                support=frozenset(f(q) for q in cmp.footprint(5))
                supported.append(dict(kind=kind,turn=turn,support=support,
                                      missing=cmp.xy(support-available)))
        valid=[i for i,r in enumerate(supported) if not r['missing']]
        conflicts={(a,b) for a,b in itertools.combinations(valid,2)
                   if supported[a]['support']&supported[b]['support']}
        feasible=[]
        for mask in range(1<<len(valid)):
            ids=[valid[i] for i in range(len(valid)) if mask>>i&1]
            if all((a,b) not in conflicts for a,b in itertools.combinations(ids,2)):
                feasible.append(ids)
        best=max(feasible,key=len)
        # Enumerate all whole-reference embeddings; subset by the full support.
        reference=cmp.make_positioned_escape(dcolor=5,dsurface=D,frame=cmp.SiteFrame(),
                                             r_growing=5,r_end=2).required_qubits
        embeddings=[]
        for reflected,turn in itertools.product((False,True),range(4)):
            shape=frozenset(1j**turn*(q.conjugate() if reflected else q) for q in reference)
            anchor=min(shape,key=cmp.order)
            for target in sorted(available,key=cmp.order):
                origin=target-anchor
                if all(q+origin in available for q in shape):
                    embeddings.append(dict(origin=[origin.real,origin.imag],
                                           reflected=reflected,turn=turn))
        rows.append(dict(D=D,d1=5,
            old_twelve_coordinates=[dict(kind=r['kind'],turn=r['turn'],
                missing_IC_qubits=r['missing']) for r in supported],
            original_twelve_IC_only_feasible_maximum=len(best),
            original_twelve_IC_only_selected=[dict(kind=supported[i]['kind'],turn=supported[i]['turn']) for i in best],
            full_reference_Escape_feasible_embeddings=embeddings,
            interpretation='no claim that redesigned grafts are impossible; this checks unchanged reference circuits only'))
    (OUT/'escape_preflight.json').write_text(json.dumps(rows,indent=2)+'\n')
    (Path(os.environ['COLLAB_METRICS_FILE']).parent/'escape_preflight.json').write_text(json.dumps(rows,indent=2)+'\n')

