import multiprocessing
import ic_d27_extension_20261210 as ex

def test_allocation_formula_matches_previous_sizes():
    for D in (15,19,23):
        shape=set(ex.make_surface_code(D,D).used_set)
        shape.update((D-1)+1j**t*(q-(D-1)) for t in range(4) for q in ex.study.reference(5,D).required_qubits)
        assert shape==ex.study.allocation(D)

def test_geometry_d3_d5():
    with multiprocessing.get_context('spawn').Pool(2) as pool:
        rows=list(pool.imap_unordered(ex.geometry,[3,5]))
    ex.write(ex.OUT/'geometry_summary.json',dict(completed=True,rows=rows))
