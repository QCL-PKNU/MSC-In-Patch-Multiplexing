"""Full-D static distance restoration, all extra sites inside frozen hardware."""
from test_ic_inplace_direct_escape_20261208 import OUT,write,study,json,traceback,time
from cultiv._construction._inplace_encoded_site import make_encoded_site_graft,pad_within_fixed_domain,code_rank
import pytest


@pytest.mark.parametrize('key',['d3_D15_j0075','d3_D15_j0425','d5_D15_j0280','d5_D15_j0119'])
def test_in_domain_distance_padding(key):
    c=json.loads((OUT/'contract.json').read_text());job=c['jobs'][key]['input']
    d,D=job['d'],job['D'];A=study.allocation(D)
    if job['reflected_allocation']:A=frozenset(D-1+(q-(D-1)).conjugate() for q in A)
    row=dict(key=key,scientific_task_complete=False);start=time.monotonic()
    try:
        g=make_encoded_site_graft(d,D,complex(*job['origin_xy']),A,
            reflected=job['reflected_allocation'],reuse_measurement_pair=True,preferred_contraction_basis='X')
        g,distances=pad_within_fixed_domain(g,A,D=D)
        row.update(distances=distances,padding=g.padding,grown=code_rank(g.grown),final=code_rank(g.final),
            data_within_frozen_hardware=g.final.data_set<=A,
            unchanged_IC_data=g.initial.data_set<=g.final.data_set,passed=True)
        assert all(v['distance']>=D for v in distances.values())
    except Exception as ex:
        row.update(error=repr(ex),traceback=traceback.format_exc(),passed=False)
        raise
    finally:
        row['seconds']=time.monotonic()-start
        write(OUT/'encoded_site/distance_padding'/f'{key}.json',row)
