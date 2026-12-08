import numpy as np
import pytest
import gen
from cultiv._construction._fixed_boundary_escape import make_fixed_boundary_escape, _reference_at_site
from cultiv._construction._positioned_escape import make_positioned_escape, SiteFrame
from cultiv._construction._surface_code import make_surface_code
from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
from cultiv._decoding._desaturation_sampler import _DemError


def _expanded_chunks(chunks):
    for chunk in chunks:
        if isinstance(chunk,gen.ChunkLoop):
            for _ in range(chunk.repetitions):yield from _expanded_chunks(chunk.chunks)
        else:yield chunk


@pytest.mark.parametrize('dcolor,size,origin',[(3,9,7+5j),(5,10,18+0j)])
def test_cached_reference_is_exactly_the_original_circuit(dcolor,size,origin):
    a=_reference_at_site(dcolor,size,dcolor,dcolor,origin)
    b=make_positioned_escape(dcolor=dcolor,dsurface=size,frame=SiteFrame(origin=origin),
        r_growing=dcolor,r_end=dcolor)
    assert list(_expanded_chunks(a.ic_chunks))==list(_expanded_chunks(b.ic_chunks))
    assert list(_expanded_chunks(a.escape_chunks))==list(_expanded_chunks(b.escape_chunks))
    assert a.connected_circuit()==b.connected_circuit()


@pytest.mark.parametrize('dcolor,distance,origin',[
    (3,15,28+0j),(3,15,21-7j),(3,15,14+0j),(5,19,18+0j),(5,19,17+1j)])
def test_automatic_orientation_and_minimum_core(dcolor,distance,origin):
    e=make_fixed_boundary_escape(dcolor=dcolor,dsurface=distance,origin=origin)
    assert e.reference.frame.origin==origin
    assert e.final_code.data_set==make_surface_code(distance,distance).data_set
    circuit=e.circuit()
    det,obs=circuit.compile_detector_sampler(seed=612).sample(64,separate_observables=True)
    assert not det.any() and not obs.any()
    noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(circuit)
    decoder=AnchoredDesaturationDecoder(noisy)
    assert not any(i.type=='error' and not (f:=_DemError.from_error_instruction(i)).det_set
        and f.obs_mask for i in decoder.dem.flattened())
    det,obs=noisy.compile_detector_sampler(seed=612).sample(256,separate_observables=True)
    keep,pred,gaps=decoder.decode(det)
    assert keep.any() and np.isfinite(gaps[keep]).all()
