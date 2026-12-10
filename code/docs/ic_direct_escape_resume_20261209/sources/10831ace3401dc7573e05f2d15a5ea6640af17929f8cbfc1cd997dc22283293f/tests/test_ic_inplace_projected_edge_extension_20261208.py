"""Prepare a coherent exterior cellulation before imposing the Gidney core."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from test_ic_inplace_projected_search_20261208 import worker
from test_ic_inplace_direct_escape_20261208 import OUT,write


def test_edge_extended_d5_grafts():
    with ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork')) as pool:
        futures=[pool.submit(worker,'d5_D15_j0119',dual,True) for dual in [False,True]]
        results=[f.result() for f in futures]
    write(OUT/'projected_graft/edge_extension_search.json',dict(results=results,physical_accepted=False))
