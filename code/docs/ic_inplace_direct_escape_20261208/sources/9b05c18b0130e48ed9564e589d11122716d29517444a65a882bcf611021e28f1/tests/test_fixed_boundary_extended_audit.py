"""Physical-fault and adaptive-record audits independent of ideal execution."""
import json
import os
from pathlib import Path
import numpy as np
import pytest
import gen
from cultiv.fixed_boundary_escape import FixedBoundaryEscapeSampler, make_fixed_boundary_escape
from cultiv._construction._fixed_boundary_escape import choose_inward_turn, uv, rectangle, grow_rectangle
from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
from cultiv._decoding._desaturation_sampler import _DemError


@pytest.mark.parametrize('dcolor,distance,base,turn',[
    (3,19,6+6j,1),(3,23,8+0j,2),(5,19,6+6j,0),(5,19,8+0j,3)])
def test_full_single_fault_audit(dcolor,distance,base,turn):
    origin=distance-1+(base-(distance-1))*1j**turn
    e=make_fixed_boundary_escape(dcolor=dcolor,dsurface=distance,origin=origin,quarter_turns=turn)
    c=e.circuit()
    noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(c)
    decoder=AnchoredDesaturationDecoder(noisy)
    faults=[_DemError.from_error_instruction(i) for i in decoder.dem.flattened() if i.type=='error']
    errors=kept=0;symptoms={};collisions=undetected=0
    for f in faults:
        undetected+=int(not f.det_set and bool(f.obs_mask))
        collisions+=int(f.det_set in symptoms and symptoms[f.det_set]!=f.obs_mask)
        symptoms[f.det_set]=f.obs_mask
    for start in range(0,len(faults),256):
        batch=faults[start:start+256]
        det=np.zeros((len(batch),decoder.dem.num_detectors),dtype=np.bool_)
        for i,f in enumerate(batch):det[i,list(f.det_set)]=True
        keep,pred,gaps=decoder.decode(det)
        assert np.isfinite(gaps[keep]).all()
        actual=np.array([bool(f.obs_mask) for f in batch])
        errors+=int(np.count_nonzero(pred[keep]^actual[keep]));kept+=int(keep.sum())
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/f'audit_d{dcolor}_D{distance}_{int(base.real)}_r{turn}.json').write_text(json.dumps({**e.metadata,
        'fault_patterns':len(faults),'surviving_patterns':kept,'misdecoded_patterns':errors,
        'undetected_single_fault_patterns':undetected,'opposite_logical_equal_syndrome_pairs':collisions,
        'doublets':decoder.num_doublets,'qubits':c.num_qubits,'ticks':c.num_ticks},indent=2))
    assert undetected==collisions==errors==0


def _symptom_probabilities(dem, remap):
    result={}
    for inst in dem.flattened():
        if inst.type!='error':continue
        f=_DemError.from_error_instruction(inst)
        det=frozenset(remap[d] for d in f.det_set if d in remap)
        if not det and not f.obs_mask:continue
        key=det,f.obs_mask
        p=result.get(key,0.)
        result[key]=p+f.p-2*p*f.p
    return result


def test_shared_execution_matches_independent_winner_error_models():
    s=FixedBoundaryEscapeSampler(sites=[(0j,0),(6+6j,0),(8+0j,0)],seed=922)
    for site in range(3):
        selected=list(s.ic_detectors[site])+list(range(s.num_ic_detectors,
            s.num_ic_detectors+s.branches.suffixes[site].num_detectors))
        actual=_symptom_probabilities(s.branches.branch(site).flattened().detector_error_model(),
            {old:new for new,old in enumerate(selected)})
        expected=_symptom_probabilities(s.decoders[site].dem,
            {i:i for i in range(s.decoders[site].dem.num_detectors)})
        assert actual.keys()==expected.keys()
        assert all(np.isclose(actual[k],expected[k],rtol=1e-9,atol=1e-14) for k in actual)


@pytest.mark.parametrize('dcolor,distance',[(3,15),(5,19)])
def test_every_data_lattice_origin_has_an_inward_fit(dcolor,distance):
    for u in range(distance):
        for v in range(distance):
            origin=complex(u+v,v-u)
            turn=choose_inward_turn(dsurface=distance,dcolor=dcolor,origin=origin)
            a,b=uv(distance-1+(origin-(distance-1))/(1j**turn))
            assert min(distance-a,distance-b)>=2*dcolor


@pytest.mark.parametrize('parity',[0,1])
def test_boundary_growth_preserves_signed_xyz(parity):
    bounds=(4,9,4,9)
    for basis in 'XYZ':
        prev=rectangle(bounds,parity=parity,logical_u=9,logical_v=9)
        old_bounds=bounds
        for axis,value,prep in [(0,0,'Z'),(1,14,'Z'),(2,0,'X'),(3,14,'X')]:
            new_bounds=list(old_bounds);new_bounds[axis]=value;new_bounds=tuple(new_bounds)
            nxt=rectangle(new_bounds,parity=parity,logical_u=9,logical_v=9)
            for c in grow_rectangle(prev,nxt,preparation=prep,basis=basis):
                if isinstance(c,gen.Chunk):c.verify()
            prev=nxt;old_bounds=new_bounds
