"""Screen new full-D boundary completions; no physical acceptance inferred."""
import json
import traceback
from test_ic_inplace_direct_escape_20261208 import OUT,write
import ic_corner_inclusive_20261126 as study
import cultiv._construction._anchored_graft as algebra
from cultiv._construction._inplace_projected_graft import make_projected_graft
from cultiv._construction._inplace_encoded_site import code_rank
from cultiv._construction._inplace_encoded_site_circuit import physical_candidate


def test_projected_graft_screen():
    from ic_site_atlas_scip_20261126 import scip_milp
    study.configure();algebra.milp=scip_milp
    jobs=json.loads((OUT/'contract.json').read_text())['jobs'];rows=[]
    for key in ['d3_D15_j0075','d5_D15_j0119','d5_D15_j0280']:
      j=jobs[key]['input'];d,D=j['d'],j['D'];A=study.allocation(D)
      if j['reflected_allocation']:A=frozenset(D-1+(q-(D-1)).conjugate() for q in A)
      for seed in range(6):
        row=dict(key=key,seed=seed,accepted=False);rows.append(row)
        try:
            g=make_projected_graft(d,D,complex(*j['origin_xy']),A,reflected=j['reflected_allocation'],seed=seed)
            row.update(grown=code_rank(g.grown),final=code_rank(g.final),
                max_weight=max(len(t.data_set) for t in g.grown.tiles),
                max_final_degree=max(sum(t.basis==b and q in t.data_set for t in g.final.tiles) for b in 'XZ' for q in g.final.data_set))
            c=algebra.AnchoredGraftCandidate(g.target,g.initial,g.grown,tuple(sorted(g.grown.data_set,key=lambda q:(q.real,q.imag))),[],[],g.frame,(),d,D)
            init,info=algebra.solve_product_initialization(c,time_limit=15)
            row['init']=info
            if init is not None:
                row['prep']=[dict(xy=[q.real,q.imag],basis=b) for q,b in init.items()]
                from cultiv._construction._inplace_transition_diagnostic import preparation_fault_screen
                row['ideal_transition']=preparation_fault_screen(c,init)
        except Exception as e:row['error']=repr(e);row['traceback']=traceback.format_exc()
        write(OUT/'projected_graft/screen.json',rows)
    assert rows
