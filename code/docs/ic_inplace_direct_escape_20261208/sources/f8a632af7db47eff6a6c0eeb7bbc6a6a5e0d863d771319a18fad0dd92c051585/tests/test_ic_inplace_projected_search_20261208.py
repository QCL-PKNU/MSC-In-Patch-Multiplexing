"""Finite search for an in-place full-D graft with a safe preparation and RGB basis.

A successful row is a design-screen result, NEVER physical Escape approval.
"""
import json
import time
import traceback
import gen
import ic_corner_inclusive_20261126 as study
import cultiv._construction._anchored_graft as algebra
from cultiv._construction._inplace_projected_graft import make_projected_graft,reduce_check_incidence
from cultiv._construction._inplace_surface_ablation import route_changed_checks_generically
from cultiv._construction._inplace_preparation_patterns import patterns,compatible_preparation
from cultiv._construction._inplace_transition_diagnostic import preparation_fault_screen
from cultiv._construction._anchored_matchable import assign_seam_colors
from test_ic_inplace_direct_escape_20261208 import OUT,write


def worker(key,dual_core=False,edge_extended=False,surface_shift=0j):
    study.configure();j=json.loads((OUT/'contract.json').read_text())['jobs'][key]['input'];d,D=j['d'],j['D'];A=study.allocation(D)
    if j['reflected_allocation']:A=frozenset(D-1+(q-(D-1)).conjugate() for q in A)
    rows=[];start=time.monotonic()
    for seed in range(100):
      row=dict(seed=seed,physical_accepted=False,compatible_patterns=0,safe_preparation=False,rgb_basis=False);rows.append(row)
      try:
        g=make_projected_graft(d,D,complex(*j['origin_xy']),A,reflected=j['reflected_allocation'],seed=seed,dual_core=dual_core,edge_extended=edge_extended,surface_shift=surface_shift)
        def candidate(code):return algebra.AnchoredGraftCandidate(g.target,g.initial,code,tuple(sorted(code.data_set,key=lambda q:(q.real,q.imag))),[],[],g.frame,(),d,D)
        c=candidate(g.grown)
        for description,init in patterns(c):
          if not compatible_preparation(c,init):continue
          row['compatible_patterns']+=1
          result=preparation_fault_screen(c,init)
          if result['undetected_preparation_logicals']:continue
          row.update(safe_preparation=True,pattern=description,preparation_screen=result)
          row['preparation']=[dict(xy=[q.real,q.imag],basis=b) for q,b in init.items()]
          break
        if row['safe_preparation']:
          row['basis_attempts']=[]
          for basis_seed in range(24):
            code=route_changed_checks_generically(reduce_check_incidence(g.grown,3,seed=basis_seed,steps=1500))
            try:
              colors,info=assign_seam_colors(candidate(code),time_limit=2)
              row.update(rgb_basis=True,basis_seed=basis_seed,coloring=info)
              break
            except ValueError as e:row['basis_attempts'].append(dict(seed=basis_seed,error=str(e)))
      except Exception as e:row['error']=repr(e)
      write(OUT/(f'projected_graft/search_shift{surface_shift}_dual{int(dual_core)}' if surface_shift else f'projected_graft/search_edges_dual{int(dual_core)}' if edge_extended else 'projected_graft/search_dual' if dual_core else 'projected_graft/search')/f'{key}.json',dict(key=key,seconds=time.monotonic()-start,rows=rows,physical_accepted=False))
      if row['rgb_basis']:break
    return key,len(rows),bool(rows[-1].get('rgb_basis'))


def test_projected_search():
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    with ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork')) as pool:
        results=list(pool.map(worker,['d3_D15_j0075','d5_D15_j0119']))
    write(OUT/'projected_graft/search/summary.json',results)
    assert len(results)==2
