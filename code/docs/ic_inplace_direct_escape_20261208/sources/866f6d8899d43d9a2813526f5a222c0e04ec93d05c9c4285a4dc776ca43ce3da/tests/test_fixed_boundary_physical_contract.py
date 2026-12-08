import pytest
import gen
from cultiv._construction._fixed_boundary_escape import make_fixed_boundary_escape
from cultiv._construction._color_code import make_color_code


@pytest.mark.parametrize('dcolor,distance,origin',[(3,15,14+0j),(5,19,18+0j)])
def test_physical_locality_and_no_ic_reset(dcolor,distance,origin):
    e=make_fixed_boundary_escape(dcolor=dcolor,dsurface=distance,origin=origin)
    seed=make_color_code(dcolor,obs_location='all').with_transformed_coords(e.reference.frame)
    # The first physical escape chunk is the original Gidney reset layer.
    first=next(c for c in e.reference.escape_chunks if isinstance(c,gen.Chunk))
    i2q={i:q for q,i in first.q2i.items()}
    for inst in first.circuit:
        if inst.name in ('R','RZ','RX','RY'):
            assert not {i2q[t.value] for t in inst.targets_copy()}&seed.data_set
    for c in e.chunks:
        parts=c.chunks if isinstance(c,gen.ChunkLoop) else [c]
        for part in parts:
            if not isinstance(part,gen.Chunk):continue
            i2q={i:q for q,i in part.q2i.items()}
            for inst in part.circuit.flattened():
                assert inst.name!='MPP'
                if inst.name=='CX':
                    targets=inst.targets_copy()
                    for a,b in zip(targets[::2],targets[1::2]):
                        assert a.is_qubit_target and b.is_qubit_target
                        assert abs(i2q[a.value]-i2q[b.value])==1
