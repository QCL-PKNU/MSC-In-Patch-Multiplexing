"""Physical acceptance gates for the protected outgoing-growth construction."""
import json
import os
from pathlib import Path

import gen
import numpy as np
import pytest

from cultiv._construction._anchored_graft import make_connected_candidate
from cultiv._construction._anchored_matchable import assign_seam_colors,make_parallel_candidate_round
from cultiv._construction._direct_graft import load_direct_graft_candidate,ablate_reference_graft,make_direct_graft_round
from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
from cultiv._decoding._desaturation_sampler import _DemError


@pytest.mark.parametrize('kind',['edge','interior'])
@pytest.mark.xfail(strict=True,reason='Historical narrow-strip candidate fails strict decoding gates; accepted halo family has separate unweakened tests.')
def test_protected_direct_circuit(kind):
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    row=dict(kind=kind,accepted_escape=False)
    path=out/f'protected_physical_{kind}.json'
    def save():path.write_text(json.dumps(row,indent=2)+'\n')
    candidate,init=load_direct_graft_candidate(kind,protected=True)
    row['hybrid']=candidate.diagnose();save()
    colors,info=assign_seam_colors(candidate)
    row['coloring']=info;save()
    final=ablate_reference_graft(candidate)
    row['final']=final.diagnose();save()
    circuit,parts=make_connected_candidate(candidate,init,rounds=3,
        round_factory=make_direct_graft_round,check_colors=colors,
        final_candidate=final,preserve_boundary_detectors=True)
    row['signed_channel']=parts['input_channel']['quantum_channel_preserved'];save()
    (out/f'protected_physical_{kind}.stim').write_text(str(circuit)+'\n')
    coords={i:complex(*p[:2]) for i,p in circuit.get_final_qubit_coordinates().items()}
    for inst in circuit.flattened():
        if inst.name=='CX':
            ts=inst.targets_copy()
            for a,b in zip(ts[::2],ts[1::2]):assert abs(coords[a.value]-coords[b.value])==1
    det,obs=circuit.compile_detector_sampler(seed=519).sample(128,separate_observables=True)
    assert not det.any() and not obs.any()
    row['ideal_shots']=128;save()
    noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(circuit)
    decoder=AnchoredDesaturationDecoder(noisy)
    faults=[_DemError.from_error_instruction(i) for i in decoder.dem.flattened() if i.type=='error']
    errors=kept=undetected=0
    for start in range(0,len(faults),1024):
        batch=faults[start:start+1024]
        dets=np.zeros((len(batch),decoder.dem.num_detectors),dtype=np.bool_)
        for i,f in enumerate(batch):dets[i,list(f.det_set)]=True
        keep,pred,gaps=decoder.decode(dets)
        assert np.isfinite(gaps[keep]).all()
        actual=np.array([bool(f.obs_mask) for f in batch])
        errors+=int(np.count_nonzero(pred[keep]^actual[keep]));kept+=int(keep.sum())
        undetected+=sum(not f.det_set and bool(f.obs_mask) for f in batch)
    row.update(single_terms=len(faults),surviving=kept,misdecoded=errors,
               undetected_logicals=undetected,doublets=decoder.num_doublets)
    save()
    assert final.diagnose()['encoded_qubits']==1
    assert errors==undetected==0
    row['accepted_escape']=True;save()
