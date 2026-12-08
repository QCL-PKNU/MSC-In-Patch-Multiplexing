"""New X/Z-dual local graft designs with the same fixed outer D boundaries."""
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from test_ic_inplace_projected_search_20261208 import worker
from test_ic_inplace_direct_escape_20261208 import OUT,write


def test_dual_core_boundary_search():
    with ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork')) as pool:
        futures=[pool.submit(worker,key,True) for key in ['d3_D15_j0075','d5_D15_j0119']]
        results=[f.result() for f in futures]
    write(OUT/'projected_graft/search_dual/summary.json',dict(results=results,
        protocol='X/Z dual local graft, unchanged initial IC and fixed target boundary',physical_accepted=False))
    assert len(results)==2
