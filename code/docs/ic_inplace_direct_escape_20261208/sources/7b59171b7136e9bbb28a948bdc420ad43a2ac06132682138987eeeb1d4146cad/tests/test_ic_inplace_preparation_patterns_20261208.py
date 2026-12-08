"""Find initialization candidates with actual ideal-measurement fault evidence."""
import json
from test_ic_inplace_direct_escape_20261208 import OUT,write
import ic_corner_inclusive_20261126 as study
import cultiv._construction._anchored_graft as algebra
from cultiv._construction._inplace_projected_graft import make_projected_graft
from cultiv._construction._inplace_encoded_site import make_encoded_site_graft,pad_within_fixed_domain
from cultiv._construction._inplace_encoded_site_circuit import initialization_from_exterior_code
from cultiv._construction._inplace_preparation_patterns import patterns,compatible_preparation
from cultiv._construction._inplace_transition_diagnostic import preparation_fault_screen


def test_preparation_patterns():
    study.configure();jobs=json.loads((OUT/'contract.json').read_text())['jobs'];rows=[]
    for key in ['d3_D15_j0075','d5_D15_j0119','d5_D15_j0280']:
      j=jobs[key]['input'];d,D=j['d'],j['D'];A=study.allocation(D)
      if j['reflected_allocation']:A=frozenset(D-1+(q-(D-1)).conjugate() for q in A)
      for architecture in ['projected','encoded_site']:
       for seed in (range(6) if architecture=='projected' else [0]):
        row=dict(key=key,architecture=architecture,seed=seed,screened=0,compatible=0,candidates=[],accepted_physical=False);rows.append(row)
        try:
          if architecture=='projected':g=make_projected_graft(d,D,complex(*j['origin_xy']),A,reflected=j['reflected_allocation'],seed=seed)
          else:g=make_encoded_site_graft(d,D,complex(*j['origin_xy']),A,reflected=j['reflected_allocation'],reuse_measurement_pair=False,preferred_contraction_basis='X',protect_input_channel=True)
          c=algebra.AnchoredGraftCandidate(g.target,g.initial,g.grown,tuple(sorted(g.grown.data_set,key=lambda q:(q.real,q.imag))),[],[],g.frame,(),d,D)
          for description,init in patterns(c):
            row['screened']+=1
            if not compatible_preparation(c,init):continue
            row['compatible']+=1
            result=preparation_fault_screen(c,init)
            row['candidates'].append(dict(pattern=description,**result))
            if not result['undetected_preparation_logicals']:
                row['safe_preparation_candidate']=[dict(xy=[q.real,q.imag],basis=b) for q,b in init.items()]
                break
        except Exception as e:row['error']=repr(e)
        write(OUT/'preparation_patterns.json',rows)
    assert rows
