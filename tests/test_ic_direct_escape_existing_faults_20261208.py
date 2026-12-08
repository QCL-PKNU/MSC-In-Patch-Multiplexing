"""Explain remaining collisions and decoder failures of the existing structure."""
from collections import Counter
import hashlib
import json

import gen
import numpy as np
import stim

from test_ic_direct_escape_existing_structure_20261208 import OUT,save


def test_syndrome_root_counterexamples():
    from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
    from cultiv._decoding._desaturation_sampler import _DemError
    folder=OUT/'syndrome_root/d5_D15_j0119'
    cp=folder/'circuit.stim';saved=json.loads((folder/'audit.json').read_text())
    assert hashlib.sha256(cp.read_bytes()).hexdigest()==saved['circuit_sha256']
    circuit=stim.Circuit(cp.read_text())
    noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(circuit)
    decoder=AnchoredDesaturationDecoder(noisy)
    instructions=[i for i in decoder.dem.flattened() if i.type=='error']
    faults=[_DemError.from_error_instruction(i) for i in instructions]
    seen={};pairs=[];wrong=[];weights=Counter()
    for i,f in enumerate(faults):
        prev=seen.get(f.det_set)
        if prev is not None and faults[prev].obs_mask!=f.obs_mask:
            pairs.append((prev,i))
        seen[f.det_set]=i
    for start in range(0,len(faults),1024):
        batch=faults[start:start+1024]
        dets=np.zeros((len(batch),decoder.dem.num_detectors),dtype=np.bool_)
        for i,f in enumerate(batch):dets[i,list(f.det_set)]=True
        keep,pred,gaps=decoder.decode(dets)
        for k in np.flatnonzero(keep & (pred ^ np.array([bool(f.obs_mask) for f in batch]))):
            i=start+int(k);wrong.append(i);weights[len(faults[i].det_set)]+=1
    assert len(pairs)==saved['audit']['single_faults']['opposite_observable_collisions']
    assert len(wrong)==saved['audit']['single_faults']['misdecoded']
    selected={i for pair in pairs for i in pair}|set(wrong[:12])
    filt=stim.DetectorErrorModel()
    for i in sorted(selected):filt.append(instructions[i])
    explanations=noisy.explain_detector_error_model_errors(dem_filter=filt,
        reduce_to_one_representative_error=True)
    save(folder/'counterexamples.json',dict(scientific_accepted=False,
        circuit_sha256=saved['circuit_sha256'],collision_pairs=len(pairs),misdecoded=len(wrong),
        wrong_detector_weights=dict(weights),
        pairs=[[str(instructions[a]),str(instructions[b])] for a,b in pairs],
        first_wrong=[str(instructions[i]) for i in wrong[:12]],
        explanations=[str(e) for e in explanations]))
