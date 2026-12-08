"""Joint physical roles with exact fixed-product-preparation elimination."""
from test_ic_inplace_direct_escape_20261208 import OUT,write,study,json,time,traceback
from cultiv._construction._inplace_graft_20261208 import variable_geometry_base
import cultiv._construction._inplace_known_preparation_roles as search
from cultiv._construction._anchored_graft import input_channel_certificate
from cultiv._construction._direct_graft import make_direct_graft_round


def test_known_role_search_d3_edge():
    from ic_site_atlas_scip_20261126 import scip_milp
    study.configure();search.milp=scip_milp
    job=json.loads((OUT/'contract.json').read_text())['jobs']['d3_D15_j0075']['input']
    A=study.allocation(15)
    base,mandatory,preferred=variable_geometry_base(3,15,complex(*job['origin_xy']),A)
    init={q:'Z' if (q-base.frame.origin).imag<0 else 'X' for q in set(base.data)-base.initial.data_set}
    row=dict(input=job,pool_size=len(base.pool),scientific_task_complete=False)
    write(OUT/'known_role_search/d3_D15_0075.json',row)
    start=time.monotonic()
    first,info=search.solve_known_preparation_roles(base,init,mandatory_data=mandatory,preferred_data=preferred,time_limit=180)
    row['search']=info
    if first is not None:
        init={q:b for q,b in init.items() if q in first.data}
        row['recipe']=study.atlas.recipe(first,init)
        raw=make_direct_graft_round(first)
        row['actual_growth_channel']=input_channel_certificate(first,raw,initialization=init)
        assert row['actual_growth_channel']['quantum_channel_preserved']
    row.update(completed=True,seconds=time.monotonic()-start)
    write(OUT/'known_role_search/d3_D15_0075.json',row)
