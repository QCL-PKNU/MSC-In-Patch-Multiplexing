"""Test a fully matchable final layout and report unfiltered/gap-filtered faults."""
import json
import os
from pathlib import Path
import gen
import numpy as np
import pytest
from cultiv._construction._anchored_graft import make_connected_candidate
from cultiv._construction._anchored_matchable import assign_seam_colors
from cultiv._construction._direct_graft import load_direct_graft_candidate,ablate_reference_graft,make_direct_graft_round
from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
from cultiv._decoding._desaturation_sampler import _DemError


@pytest.mark.parametrize('kind',['edge','interior'])
def test_joint_circuit_diagnostic(kind):
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    row=dict(kind=kind,accepted_escape=False)
    path=out/f'joint_physical_{kind}.json'
    def save():path.write_text(json.dumps(row,indent=2)+'\n')
    candidate,init=load_direct_graft_candidate(kind,joint=True)
    final=ablate_reference_graft(candidate)
    for b in 'XZ':
        for q in candidate.data:assert sum(bb==b and q in qs for bb,qs in final.all_checks)<=2
    row['hybrid']=candidate.diagnose();row['final']=final.diagnose();save()
    colors,info=assign_seam_colors(candidate);row['coloring']=info;save()
    circuit,parts=make_connected_candidate(candidate,init,rounds=3,
        round_factory=make_direct_graft_round,check_colors=colors,
        final_candidate=final,preserve_boundary_detectors=True)
    (out/f'joint_physical_{kind}.stim').write_text(str(circuit)+'\n')
    det,obs=circuit.compile_detector_sampler(seed=519).sample(128,separate_observables=True)
    assert not det.any() and not obs.any()
    row['ideal_shots']=128;row['signed_channel']=parts['input_channel']['quantum_channel_preserved'];save()
    noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(circuit)
    decoder=AnchoredDesaturationDecoder(noisy)
    faults=[_DemError.from_error_instruction(i) for i in decoder.dem.flattened() if i.type=='error']
    errors=kept=undetected=kept20=errors20=0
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
        doublets=decoder.num_doublets,gap20_surviving=kept20,gap20_misdecoded=errors20,
        strict_single_fault_gate_passed=(errors==undetected==0))
    save()
