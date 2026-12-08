"""Evaluate direct candidates; do not confuse diagnostic completion with success."""
import json
import os
from pathlib import Path

import gen
import numpy as np
import pytest

from cultiv._construction._anchored_graft import (
    make_anchored_graft_candidate, make_connected_candidate,
)
from cultiv._construction._anchored_matchable import (
    assign_seam_colors, ablate_to_degree_two, make_parallel_candidate_round,
)
from cultiv._construction._direct_graft import solve_syndrome_preserving_graft, ablate_reference_graft
from cultiv._construction._positioned_escape import SiteFrame
from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
from cultiv._decoding._desaturation_sampler import _DemError


@pytest.mark.parametrize('kind,origin', [('corner',0j),('edge',6+6j),
    pytest.param('interior',8+0j,marks=pytest.mark.xfail(strict=True,
        reason='Historical local-only overlay: ablation helper resets surface data; superseded by reserved halo layout.'))])
def test_direct_physical_diagnostic(kind, origin):
    out = Path(os.environ['COLLAB_METRICS_FILE']).parent
    row = dict(kind=kind, accepted_escape=False, complete=False)
    path = out/f'direct_physical_{kind}.json'
    def save():
        path.write_text(json.dumps(row, indent=2)+'\n')
    save()
    base=make_anchored_graft_candidate(dcolor=3,dsurface=15,frame=SiteFrame(origin=origin),
                                     local_policy='reference',seam_extent='local')
    candidate,init,info=solve_syndrome_preserving_graft(base,time_limit=30)
    row['search']=info
    assert candidate is not None
    save()
    colors,info=assign_seam_colors(candidate)
    final=ablate_reference_graft(candidate)
    row['final']=final.diagnose()
    save()
    circuit,parts=make_connected_candidate(candidate,init,rounds=3,
        round_factory=make_parallel_candidate_round,check_colors=colors,final_candidate=final,
        preserve_boundary_detectors=True)
    (out/f'direct_physical_{kind}.stim').write_text(str(circuit)+'\n')
    row['channel']=parts['input_channel']['quantum_channel_preserved']
    row['ticks']=circuit.num_ticks
    det,obs=circuit.compile_detector_sampler(seed=519).sample(128,separate_observables=True)
    assert not det.any() and not obs.any()
    row['ideal_shots']=128
    save()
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
               undetected_logicals=undetected,doublets=decoder.num_doublets,complete=True,
               accepted_escape=(errors==undetected==0 and final.diagnose()['encoded_qubits']==1))
    save()
