"""Audit a distinct pre-graft encoded-state transport, retaining the d5 output."""
import time
import traceback
import gen
import test_ic_edge_first_validation_20261207 as v
from cultiv._construction._transported_ic_escape import make_transported_ic_escape
from cultiv._construction._color_code import make_color_code
from cultiv._construction._restored_d5_boundary_escape import encoded_qubits

OUT=v.ROOT/'code/docs/ic_d5_central_transport_20261207'


def test_central_transport():
    v.study.configure();start=time.monotonic()
    old=v.read(v.LAYOUTS/'d5_D15.json')
    inv=v.read(v.study.OUT/'d5_D15/inventory.json')
    seeds=v.study.atlas.cmp.footprint(3)
    s=next(s for s in old['layout']['selected'] if v.study.atlas.location(
        {v.SiteFrame(complex(*s['origin_xy']),1j**s['turn'],s['reflected'])(q) for q in seeds},15)=='interior')
    job=next(j for j in inv['jobs'] if j['job']==s['job'])
    row=dict(job,passed=False)
    try:
        A=v.study.allocation(15)
        if job['reflected_allocation']:A=frozenset(q.conjugate() for q in A)
        e=make_transported_ic_escape(dsurface=15,origin=complex(*job['origin_xy']),allocation=A,
                                     reflected_endpoint=job['reflected_allocation'])
        v.verify_chunks(e.chunks);assert encoded_qubits(e.final_code)==2
        initial=make_color_code(5,obs_location='all').with_transformed_coords(e.reference.frame)
        circuit=e.circuit().flattened()
        full=v.study.atlas.DirectGraftEscape(frame=e.reference.frame,ic_chunks=e.reference.ic_chunks,
            circuit=circuit,target=e.final_code,final_checks=tuple((t.basis,t.data_set) for t in e.final_code.tiles),
            physical_parts={},metadata=dict(dcolor=5,target_size=15))
        # The old permanent seed-data guard is inapplicable after physical
        # transport. Full signed XYZ preservation is checked independently.
        row.update(geometry=e.metadata,status='auditing')
        OUT.mkdir(parents=True,exist_ok=True)
        (OUT/'prototype.stim').write_text(str(circuit)+'\n')
        v.write(OUT/'progress.json',row)
        row['audit']=v.study.atlas.audit(full,initial,e.final_code)
        row['passed']=row['audit']['passed']
    except Exception as ex:row.update(error=repr(ex),traceback=traceback.format_exc())
    row.update(seconds=time.monotonic()-start)
    v.write(OUT/'prototype.json',row)
    assert row['passed'],row.get('traceback',row)
