import multiprocessing
import ic_d31_extension_20261210 as ex

def test_standard_plus_corners_preserves_previous_used_hardware():
    import stim
    for D in (15,19,23):
        shape=set(ex.make_surface_code(D,D).used_set)
        shape.update((D-1)+1j**t*(q-(D-1)) for t in range(4) for q in ex.study.reference(5,D).required_qubits)
        old=ex.study.allocation(D)
        assert shape<=old and len(old-shape)==8
        # The legacy common allocation also includes eight unused edge-halo
        # padding sites. No current representative noncorner circuit uses them.
        summary=ex.read(ex.ROOT/'code/docs/ic_verified_six_panel_20261209/summary.json')
        for case in summary['cases']:
            if case['D']!=D:continue
            lp=ex.ROOT/case['layout_path'];layout=ex.read(lp)
            vp=lp.parent.parent/f"validation/d{case['d']}_D{D}"
            for site in layout['layout']['selected']:
                circ=stim.Circuit((vp/f"jobs/{site['job']:04d}.stim").read_text())
                used={complex(*xy[:2]) for xy in circ.get_final_qubit_coordinates().values()}
                assert {(D-1)+1j**site['turn']*(q-(D-1)) for q in used}<=shape

def test_geometry_d3_d5():
    with multiprocessing.get_context('spawn').Pool(2) as pool:
        rows=list(pool.imap_unordered(ex.geometry,[3,5]))
    ex.write(ex.OUT/'geometry_summary.json',dict(completed=True,rows=rows))
