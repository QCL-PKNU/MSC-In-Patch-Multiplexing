"""Physical protection gate for the wider direct-graft layout."""
import json
import os
from pathlib import Path
import gen
import numpy as np
import pytest
from cultiv.direct_graft_escape import make_direct_graft_escape
from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
from cultiv._decoding._desaturation_sampler import _DemError


@pytest.mark.parametrize('kind',['edge','interior'])
@pytest.mark.parametrize('distance',[15,19,23])
def test_wide_direct_fault_audit(kind,distance):
    variant='halo'
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    example=make_direct_graft_escape(kind=kind,variant=variant,dsurface=distance)
    row={**example.metadata,'accepted_escape':False}
    path=out/f'{variant}_audit_D{distance}_{kind}.json'
    def save():path.write_text(json.dumps(row,indent=2)+'\n')
    save()
    circuit=example.circuit
    (out/f'{variant}_audit_D{distance}_{kind}.stim').write_text(str(circuit)+'\n')
    det,obs=circuit.compile_detector_sampler(seed=519).sample(128,separate_observables=True)
    assert not det.any() and not obs.any()
    row['ideal_shots']=128;save()
    noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(circuit)
    decoder=AnchoredDesaturationDecoder(noisy)
    faults=[_DemError.from_error_instruction(i) for i in decoder.dem.flattened() if i.type=='error']
    errors=kept=undetected=kept20=errors20=collisions=0;seen={}
    for f in faults:
        if f.det_set in seen and seen[f.det_set]!=f.obs_mask:collisions+=1
        seen[f.det_set]=f.obs_mask
    for start in range(0,len(faults),1024):
        batch=faults[start:start+1024]
        dets=np.zeros((len(batch),decoder.dem.num_detectors),dtype=np.bool_)
        for i,f in enumerate(batch):dets[i,list(f.det_set)]=True
        keep,pred,gaps=decoder.decode(dets)
        assert np.isfinite(gaps[keep]).all()
        actual=np.array([bool(f.obs_mask) for f in batch])
        errors+=int(np.count_nonzero(pred[keep]^actual[keep]));kept+=int(keep.sum())
        selected=keep & (gaps>=20)
        kept20+=int(selected.sum());errors20+=int(np.count_nonzero(pred[selected]^actual[selected]))
        undetected+=sum(not f.det_set and bool(f.obs_mask) for f in batch)
    row.update(single_terms=len(faults),surviving=kept,misdecoded=errors,undetected_logicals=undetected,
        single_error_syndrome_collisions=collisions,doublets=decoder.num_doublets,
        gap20_surviving=kept20,gap20_misdecoded=errors20)
    save()
    assert errors==undetected==collisions==0
    row['accepted_escape']=True;save()
