"""Compare solver-selected and reference preparations on the original graft."""
import gen
import ic_corner_inclusive_20261126 as study
from test_ic_inplace_direct_escape_20261208 import OUT,write
from cultiv._construction._escape_stage import make_hybrid_color_surface_code
from cultiv._construction._color_code import make_color_code
from cultiv._construction._positioned_escape import SiteFrame
import cultiv._construction._anchored_graft as algebra
from cultiv._construction._inplace_transition_diagnostic import preparation_fault_screen


def test_original_preparation_fault_control():
    from ic_site_atlas_scip_20261126 import scip_milp
    study.configure();algebra.milp=scip_milp
    rows=[]
    for d in (3,5):
        g=make_hybrid_color_surface_code(dcolor=d,dsurface=15,obs_location='right')
        i=make_color_code(d,obs_location='all')
        c=algebra.AnchoredGraftCandidate(g,i,g,tuple(sorted(g.data_set,key=lambda q:(q.real,q.imag))),[],[],SiteFrame(0),(),d,15)
        ref={q:'Z' if q.imag<0 else 'X' for q in g.data_set-i.data_set}
        init,info=algebra.solve_product_initialization(c,time_limit=15)
        for name,prep in [('reference',ref),('solver',init)]:
            row=dict(d=d,mode=name);rows.append(row)
            try:row.update(preparation_fault_screen(c,prep))
            except Exception as e:row['error']=repr(e)
    write(OUT/'initialization_fault_control.json',rows)
    assert all(not r.get('error') for r in rows)
    assert all(not r['undetected_preparation_logicals'] for r in rows if r['mode']=='reference')
    assert all(r['undetected_preparation_logicals'] for r in rows if r['mode']=='solver')
