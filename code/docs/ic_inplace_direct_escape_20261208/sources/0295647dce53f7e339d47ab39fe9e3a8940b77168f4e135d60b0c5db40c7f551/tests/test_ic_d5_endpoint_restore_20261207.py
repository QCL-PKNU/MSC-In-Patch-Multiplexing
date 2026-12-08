"""Audit a physical restoration of the exact original d5 final code."""
from pathlib import Path
import traceback
import time
import gen
import test_ic_edge_first_validation_20261207 as v
from cultiv._construction._restored_d5_boundary_escape import make_restored_d5_boundary_escape,encoded_qubits
from cultiv._construction._color_code import make_color_code
from cultiv._construction._escape_stage import make_post_escape_matchable_code

OUT=v.ROOT/'code/docs/ic_d5_endpoint_restore_20261207'


def test_original_d5_endpoint_restoration():
    v.study.configure();start=time.monotonic()
    row=dict(d=5,D=19,origin_xy=[10,-1],passed=False)
    try:
        e=make_restored_d5_boundary_escape(dsurface=19,origin=10-1j,allocation=v.study.allocation(19))
        v.verify_chunks(e.chunks)
        reference=make_post_escape_matchable_code(dcolor=5,dsurface=19)
        assert e.final_code==reference
        assert encoded_qubits(e.final_code)==2
        initial=make_color_code(5,obs_location='all').with_transformed_coords(e.reference.frame)
        parts={f'original_{i}':c for i,c in enumerate(e.reference.escape_chunks) if isinstance(c,gen.Chunk)}
        circuit=e.circuit().flattened()
        full=v.study.atlas.DirectGraftEscape(frame=e.reference.frame,ic_chunks=e.reference.ic_chunks,
            circuit=circuit,target=e.final_code,final_checks=tuple((t.basis,t.data_set) for t in e.final_code.tiles),
            physical_parts=parts,metadata=dict(dcolor=5,target_size=19))
        row.update(geometry=e.metadata,audit=v.study.atlas.audit(full,initial,e.final_code))
        row['passed']=row['audit']['passed']
        OUT.mkdir(parents=True,exist_ok=True)
        (OUT/'prototype.stim').write_text(str(circuit)+'\n')
    except Exception as ex:
        row.update(error=repr(ex),traceback=traceback.format_exc())
    row.update(seconds=time.monotonic()-start)
    v.write(OUT/'prototype.json',row)
    assert row['passed'],row.get('traceback',row)
