"""Inspect complementary gaps of the stochastic errors observed in the audit."""
import json
import os
from pathlib import Path
import gen
import numpy as np
from cultiv._construction._simultaneous_three_boundary import simultaneous_example
from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder


def test_gap_filter_on_observed_simultaneous_sample_errors():
    root=Path(__file__).resolve().parents[1]
    audit=root/'.collab/checks/20261125-210857-583878/pytest-outer-diagnostic'
    rows=[]
    for D in (15,19,23):
        noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(
            simultaneous_example(D).circuit)
        decoder=AnchoredDesaturationDecoder(noisy)
        det,obs=noisy.compile_detector_sampler(seed=20261125).sample(4096,separate_observables=True)
        keep,pred,gaps=decoder.decode(det)
        wrong=keep & (pred ^ obs[:,0])
        original=json.loads((audit/f'simultaneous_faults_D{D}.json').read_text())
        assert int(keep.sum())==original['stochastic_kept']
        assert int(wrong.sum())==original['stochastic_logical_errors']
        thresholds=[]
        for threshold in (0,10,20,30):
            selected=keep & (gaps>=threshold)
            thresholds.append(dict(threshold=threshold,kept=int(selected.sum()),
                errors=int((wrong & selected).sum())))
        rows.append(dict(D=D,shots=4096,kept=int(keep.sum()),errors=int(wrong.sum()),
            error_shot_indices=np.flatnonzero(wrong).tolist(),error_gaps=gaps[wrong].tolist(),
            thresholds=thresholds,seed=20261125,noise=.0001))
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/'simultaneous_gap_followup.json').write_text(json.dumps(rows,indent=2)+'\n')
