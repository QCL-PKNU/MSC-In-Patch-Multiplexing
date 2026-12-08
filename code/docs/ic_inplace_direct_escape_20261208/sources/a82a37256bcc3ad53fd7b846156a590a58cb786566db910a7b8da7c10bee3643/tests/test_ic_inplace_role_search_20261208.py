"""Physical role search: the IC data are fixed; opened-seam roles are designed."""
from test_ic_inplace_direct_escape_20261208 import OUT,write,study,json,time
from cultiv._construction._inplace_graft_20261208 import variable_geometry_base
import cultiv._construction._inplace_graft_role_search as search
from cultiv._construction._anchored_graft import input_channel_certificate
from cultiv._construction._direct_graft import make_direct_graft_round


def test_role_search_d3_edge():
    from ic_site_atlas_scip_20261126 import scip_milp
    study.configure();search.milp=scip_milp
    contract=json.loads((OUT/'contract.json').read_text())
    job=contract['jobs']['d3_D15_j0075']['input']
    A=study.allocation(15)
    base,mandatory,preferred=variable_geometry_base(3,15,complex(*job['origin_xy']),A)
    start=time.monotonic()
    row=dict(input=job,pool_size=len(base.pool),possible_data=len(base.data),mandatory_data=len(mandatory),
             scientific_task_complete=False)
    write(OUT/'role_search/d3_D15_0075.json',row)
    first,init,info=search.solve_variable_geometry_graft(base,mandatory_data=mandatory,preferred_data=preferred,
        time_limit=180,max_degree=3,require_single_logical=True,preserve_all_inputs=True)
    row['search']=info
    if first is not None:
        row['recipe']=study.atlas.recipe(first,init)
        raw=make_direct_graft_round(first)
        row['actual_growth_channel']=input_channel_certificate(first,raw,initialization=init)
        assert row['actual_growth_channel']['quantum_channel_preserved']
    row.update(completed=True,seconds=time.monotonic()-start)
    write(OUT/'role_search/d3_D15_0075.json',row)
