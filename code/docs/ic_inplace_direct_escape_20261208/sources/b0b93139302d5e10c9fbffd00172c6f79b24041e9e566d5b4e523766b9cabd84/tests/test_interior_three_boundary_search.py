"""Exploratory joint three-interface search, separate from acceptance tests."""
import json
import os
from pathlib import Path
import pytest
from dataclasses import replace
from cultiv._construction._interior_three_boundary import make_three_boundary_base,ablate_three_boundary
from cultiv._construction._direct_graft import solve_syndrome_preserving_graft


@pytest.mark.parametrize('basis',['X','Z','XZ'])
def test_three_boundary_search(basis):
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent/f'three_boundary_{basis}.json'
    row=dict(extended_basis=basis,accepted_escape=False,left_strip_required=True,
             nontrivial_interface_required=True)
    try:
        base=make_three_boundary_base(extended_basis=basis)
        base=replace(base,pool=[t for t in base.pool if len(t.data)>=2])
        row['base']=base.diagnose()
        final=ablate_three_boundary(base)
        required=[]
        for dx in (0,-2,-4):
            m=base.frame.origin+dx+3j
            required.append(('X',frozenset(m+d for d in (1,-1,1j,-1j))))
        if os.environ.get('THREE_FULL_JUNCTION','0')=='1':
            m=base.frame.origin+1j
            required.append(('X',frozenset(m+d for d in (1,-1,1j,-1j))))
            row['full_surface_junction_required']=True
        if os.environ.get('THREE_GUARD_JUNCTION','0')=='1':
            m=base.frame.origin-1+2j
            required.append(('Z',frozenset(m+d for d in (1,-1,1j,-1j))))
            row['junction_neighbor_required']=True
        joint_final=os.environ.get('THREE_JOINT_FINAL','1')=='1'
        row['joint_final']=joint_final
        final_extra=[]
        if os.environ.get('THREE_FINAL_CLOSURE','0')=='1':
            final_extra=[('Z',frozenset(base.frame(q) for q in (2j,1+3j,1+1j,2+3j)))]
            row['final_four_body_split_required']=True
        c,init,info=solve_syndrome_preserving_graft(base,time_limit=int(os.environ.get('THREE_SEARCH_SECONDS','90')),
            require_final_degree_two=joint_final,final_fixed_candidate=final,min_degree=1,
            required_checks=required,require_single_logical=True,
            required_anticommutations=[(b,{base.frame(2j),base.frame(1+3j)}) for b in basis],
            preparation_mismatch_cost=float(os.environ.get('THREE_PREP_COST','.00001')),
            final_extra_checks=final_extra)
        row['search']=info
        if c is not None:
            row['selected']=[dict(basis=t.basis,data=[[q.real,q.imag] for q in t.data],
                                 ancillas=[[q.real,q.imag] for q in t.ancillas]) for t in c.added]
            row['initialization']=[dict(xy=[q.real,q.imag],basis=b) for q,b in init.items()]
    except Exception as ex:
        row['exception']=dict(type=type(ex).__name__,message=str(ex))
        raise
    finally:out.write_text(json.dumps(row,indent=2)+'\n')
