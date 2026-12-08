import json
import os
from pathlib import Path
import pytest
from cultiv.ic_capacity import existing_allocation,enumerate_placements,refine_packing,xy


def test_enlarge_inner_layout():
    root=Path(__file__).resolve().parents[1];base=root/'.collab/checks'
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    previous=json.loads((base/'20261126-095728-327441/pytest-outer-diagnostic/packing_D15.json').read_text())
    for D in [19,23]:
        avail=existing_allocation(D);candidates=enumerate_placements(avail)
        lookup={s:i for i,(_,s) in enumerate(candidates)}
        shift=D-previous['D']
        ids=[]
        for p in previous['placements']:
            support=frozenset(complex(*q)+shift for q in p['support_xy'])
            assert support<=avail
            ids.append(lookup[support])
        placements=[dict(candidate_index=i,origin=[candidates[i][0].origin.real,candidates[i][0].origin.imag],
            quarter_turns=next(t for t in range(4) if 1j**t==candidates[i][0].x_axis),
            reflected=candidates[i][0].reflected,support_xy=xy(candidates[i][1])) for i in ids]
        initial=dict(D=D,placements=placements)
        ordered=sorted(ids,key=lambda i:abs(sum(candidates[i][1])/15-(D-1)))
        best=json.loads((base/f'20261126-100044-479553/pytest-outer-diagnostic/symmetric_D{D}.json').read_text())
        history=[]
        for core in [8,12,16]:
            r=refine_packing(initial,time_limit=30,fixed_ids=ordered[:core+(8 if D==23 else 0)])
            history.append(dict(core=core,lower_bound=r['lower_bound'],seconds=r['elapsed_seconds']))
            if r['lower_bound']>best['lower_bound']:best=r
            (out/f'enlarge_D{D}.json').write_text(json.dumps(dict(best,history=history),indent=2)+'\n')
        previous=best
