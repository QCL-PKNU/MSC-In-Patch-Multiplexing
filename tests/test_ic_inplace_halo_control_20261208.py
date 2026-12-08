"""Preserve every local Gidney graft check touching the selected IC."""
import json
import ic_corner_inclusive_20261126 as study
import cultiv._construction._anchored_graft as algebra
from cultiv._construction._inplace_projected_graft import make_projected_graft
from cultiv._construction._inplace_preparation_patterns import compatible_preparation,initial_syndromes_recoverable
from test_ic_inplace_direct_escape_20261208 import OUT,write


def test_halo_syndrome_control():
    study.configure();jobs=json.loads((OUT/'contract.json').read_text())['jobs'];rows=[]
    for key,seed in [('d3_D15_j0075',5),('d5_D15_j0119',2)]:
      j=jobs[key]['input'];d,D=j['d'],j['D'];A=study.allocation(D)
      for dual in [False,True]:
       for halo in [0,1,2,3]:
        row=dict(key=key,seed=seed,dual=dual,halo=halo);rows.append(row)
        try:
            g=make_projected_graft(d,D,complex(*j['origin_xy']),A,seed=seed,dual_core=dual,halo=halo)
            c=algebra.AnchoredGraftCandidate(g.target,g.initial,g.grown,tuple(sorted(g.grown.data_set,key=lambda q:(q.real,q.imag))),[],[],g.frame,(),d,D)
            init={q:('Z' if (q-g.frame.origin).imag<0 else 'X') for q in set(c.data)-g.initial.data_set}
            if dual:init={q:'Z' if b=='X' else 'X' for q,b in init.items()}
            row.update(missing_input_syndromes=initial_syndromes_recoverable(c,init),logical_channel=compatible_preparation(c,init),data=len(c.data))
        except Exception as e:row['error']=repr(e)
        write(OUT/'projected_graft/halo_control.json',rows)
    assert rows
