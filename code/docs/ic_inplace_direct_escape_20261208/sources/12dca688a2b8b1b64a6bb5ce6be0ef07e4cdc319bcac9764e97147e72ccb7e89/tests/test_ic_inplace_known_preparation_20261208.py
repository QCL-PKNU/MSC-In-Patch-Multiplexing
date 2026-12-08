"""Full-D boundary candidates using exact elimination of known preparation."""
from test_ic_inplace_direct_escape_20261208 import OUT,write,study,json,time,traceback
from cultiv._construction._routed_regular_graft_v2 import adaptive_base,make_routed_round
from cultiv._construction._anchored_graft import input_channel_certificate
from cultiv._construction._regular_graft_guided import promote_reference
import cultiv._construction._inplace_known_preparation_search as search
import pytest


@pytest.mark.parametrize('key',['d3_D15_j0075','d3_D15_j0425','d5_D15_j0280','d5_D15_j0119'])
def test_known_preparation(key):
    from ic_site_atlas_scip_20261126 import scip_milp
    study.configure();search.milp=scip_milp
    job=json.loads((OUT/'contract.json').read_text())['jobs'][key]['input']
    d,D=job['d'],job['D'];o=complex(*job['origin_xy']);A=study.allocation(D)
    if job['reflected_allocation']:A=frozenset(D-1+(q-(D-1)).conjugate() for q in A)
    row=dict(input=job,attempts=[],scientific_task_complete=False)
    start=time.monotonic()
    for sides in [(1,1),(1,0),(0,1),(0,0)]:
        a=dict(logical_sides=sides);row['attempts'].append(a)
        try:
            base=adaptive_base(d,D,o,A,reflected=job['reflected_allocation'],logical_sides=sides)
            init={q:'Z' if (q-o).imag<0 else 'X' for q in set(base.data)-base.initial.data_set}
            first,info=search.solve_known_preparation(base,init,time_limit=30)
            a['search']=info
            if first is None:continue
            first=promote_reference(first)
            a['recipe']=study.atlas.recipe(first,init)
            raw=make_routed_round(first)
            a['channel']=input_channel_certificate(first,raw,initialization=init)
            assert a['channel']['quantum_channel_preserved']
            break
        except Exception as ex:a.update(error=repr(ex),traceback=traceback.format_exc())
        finally:
            row['seconds']=time.monotonic()-start
            write(OUT/'known_preparation'/f'{key}.json',row)
    row.update(completed=True,seconds=time.monotonic()-start)
    write(OUT/'known_preparation'/f'{key}.json',row)
