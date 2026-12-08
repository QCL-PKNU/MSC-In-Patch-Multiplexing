"""Keep raw decoding failures and confidence gaps visible during design."""
import json
import os
from pathlib import Path
import gen
import numpy as np
import pytest
import stim
from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
from cultiv._decoding._desaturation_sampler import _DemError


@pytest.mark.parametrize('kind',['edge','interior'])
def test_protected_decoder_failure_details(kind):
    root=Path(__file__).resolve().parents[1]
    path=root/'.collab/checks/20261125-121853-927803/pytest-outer-diagnostic'/f'protected_physical_{kind}.stim'
    circuit=stim.Circuit.from_file(str(path))
    noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(circuit)
    decoder=AnchoredDesaturationDecoder(noisy)
    faults=[_DemError.from_error_instruction(i) for i in decoder.dem.flattened() if i.type=='error']
    bad=[];unmatched=[];collisions=[];seen={}
    for f in faults:
        if f.det_set in seen and seen[f.det_set]!=f.obs_mask:
            collisions.append(sorted(f.det_set))
        seen[f.det_set]=f.obs_mask
    coords=decoder.dem.get_detector_coordinates()
    def audit(batch):
        dets=np.zeros((len(batch),decoder.dem.num_detectors),dtype=np.bool_)
        for j,f in enumerate(batch):dets[j,list(f.det_set)]=True
        try:keep,pred,gaps=decoder.decode(dets)
        except ValueError as ex:
            if len(batch)>1:
                k=len(batch)//2;audit(batch[:k]);audit(batch[k:]);return
            f=batch[0]
            unmatched.append(dict(detectors=sorted(f.det_set),obs=f.obs_mask,error=str(ex),
                                  coordinates={d:coords[d] for d in f.det_set}))
            return
        for i,f in enumerate(batch):
            if keep[i] and pred[i]!=bool(f.obs_mask):
                bad.append(dict(detectors=sorted(f.det_set),obs=f.obs_mask,gap=float(gaps[i]),
                                coordinates={d:coords[d] for d in f.det_set}))
    for k in range(0,len(faults),1024):audit(faults[k:k+1024])
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent/f'decoder_details_{kind}.json'
    out.write_text(json.dumps(dict(kind=kind,bad=bad,unmatched=unmatched,
                                  single_error_syndrome_collisions=collisions),indent=2)+'\n')
