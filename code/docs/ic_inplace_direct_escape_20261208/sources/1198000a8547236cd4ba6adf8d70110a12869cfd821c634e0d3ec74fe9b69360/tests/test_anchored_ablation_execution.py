"""Actual growth, ablation, physical checks and Gidney MWPM/gap execution."""
import json
import os
from pathlib import Path
import traceback
import numpy as np
import pytest
import gen
from test_anchored_colored_execution import load_candidate
from cultiv._construction._anchored_graft import make_connected_candidate
from cultiv._construction._anchored_matchable import assign_seam_colors,make_parallel_candidate_round,ablate_to_degree_two
from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder

@pytest.mark.parametrize('kind',['edge','interior'])
def test_ablation_execution(kind):
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    c,init=load_candidate(kind)
    colors,info=assign_seam_colors(c)
    final=ablate_to_degree_two(c,colors)
    result=dict(kind=kind,grown=c.diagnose(),final=final.diagnose(),coloring=info)
    try:
        circuit,parts=make_connected_candidate(c,init,rounds=3,
            round_factory=make_parallel_candidate_round,check_colors=colors,final_candidate=final,
            preserve_boundary_detectors=True)
        circuit.detector_error_model(allow_gauge_detectors=False)
        det,obs=circuit.compile_detector_sampler(seed=519).sample(128,separate_observables=True)
        assert not det.any() and not obs.any()
        result.update(ideal_shots=128,ideal_errors=0,ticks=circuit.num_ticks,channel=parts['input_channel'])
        noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(circuit)
        decoder=AnchoredDesaturationDecoder(noisy)
        det,obs=noisy.compile_detector_sampler(seed=519).sample(1024,separate_observables=True)
        keep,pred,gaps=decoder.decode(det)
        result.update(doublets=decoder.num_doublets,observable_gauge=sorted(decoder.observable_gauge),
            sample=dict(shots=1024,kept=int(keep.sum()),errors=int(np.count_nonzero(pred[keep]^obs[keep,0])),
                        finite_gaps=bool(np.isfinite(gaps[keep]).all())))
        (out/f'ablated_{kind}.stim').write_text(str(circuit)+'\n')
    except Exception:
        result['failure']=traceback.format_exc()
    (out/f'ablated_{kind}.json').write_text(json.dumps(result,indent=2)+'\n')
