"""Physical reflected d5 endpoint candidate on the D15 edge."""
import time
import traceback
import gen
import test_ic_edge_first_validation_20261207 as v
from cultiv._construction._routed_d5_boundary_escape import make_routed_d5_boundary_escape
from cultiv._construction._color_code import make_color_code
from cultiv._construction._escape_stage import make_post_escape_matchable_code

OUT=v.ROOT/'code/docs/ic_d5_reflected_restore_20261207'


def test_reflected_d5_endpoint():
    v.study.configure();start=time.monotonic()
    row=dict(d=5,D=15,origin_xy=[4,2],passed=False)
    try:
        A=frozenset(q.conjugate() for q in v.study.allocation(15))
        e=make_routed_d5_boundary_escape(dsurface=15,origin=4+2j,allocation=A)
        v.verify_chunks(e.chunks)
        assert e.final_code==make_post_escape_matchable_code(dcolor=5,dsurface=15).with_transformed_coords(lambda q:q.conjugate())
        initial=make_color_code(5,obs_location='all').with_transformed_coords(e.reference.frame)
        circuit=e.circuit().flattened()
        parts={f'original_{i}':c for i,c in enumerate(e.reference.escape_chunks) if isinstance(c,gen.Chunk)}
        full=v.study.atlas.DirectGraftEscape(frame=e.reference.frame,ic_chunks=e.reference.ic_chunks,
            circuit=circuit,target=e.final_code,final_checks=tuple((t.basis,t.data_set) for t in e.final_code.tiles),
            physical_parts=parts,metadata=dict(dcolor=5,target_size=15))
        OUT.mkdir(parents=True,exist_ok=True)
        (OUT/'prototype.stim').write_text(str(circuit)+'\n')
        row.update(geometry=e.metadata,status='auditing')
        v.write(OUT/'progress.json',row)
        row['audit']=v.study.atlas.audit(full,initial,e.final_code)
        row['passed']=row['audit']['passed']
    except Exception as ex:row.update(error=repr(ex),traceback=traceback.format_exc())
    row.update(seconds=time.monotonic()-start)
    v.write(OUT/'prototype.json',row)
    assert row['passed'],row.get('traceback',row)
