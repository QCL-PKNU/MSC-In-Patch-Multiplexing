"""Preserve rejected physical counterexamples. Diagnostic completion is not acceptance."""
import hashlib,json
import numpy as np
import gen,stim
from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
from cultiv._decoding._desaturation_sampler import _DemError
from test_ic_inplace_direct_escape_20261208 import OUT,write


def test_rejected_counterexamples():
    folder=OUT/'verified_cat/physical/d3_D15_j0075'
    path=folder/'circuit.stim';c=stim.Circuit(path.read_text())
    noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(c)
    decoder=AnchoredDesaturationDecoder(noisy)
    instructions=[i for i in decoder.dem.flattened() if i.type=='error']
    faults=[_DemError.from_error_instruction(i) for i in instructions]
    seen={};pairs=[];counts=dict(terms=len(faults),hard_kept_wrong=0,gap20_kept_wrong=0)
    for index,f in enumerate(faults):
        prior=seen.get(f.det_set)
        if prior is not None and faults[prior].obs_mask!=f.obs_mask:pairs.append((prior,index))
        seen[f.det_set]=index
    examples=[]
    for start in range(0,len(faults),1024):
        batch=faults[start:start+1024];dets=np.zeros((len(batch),decoder.dem.num_detectors),dtype=np.bool_)
        for i,f in enumerate(batch):dets[i,list(f.det_set)]=True
        keep,pred,gaps=decoder.decode(dets);actual=np.array([bool(f.obs_mask) for f in batch]);wrong=keep&(pred^actual)
        counts['hard_kept_wrong']+=int(wrong.sum());counts['gap20_kept_wrong']+=int((wrong&(gaps>=20)).sum())
        for k in np.flatnonzero(wrong)[:max(0,10-len(examples))]:
            index=start+int(k);examples.append(dict(term=str(instructions[index]),gap=float(gaps[k]),prediction=bool(pred[k]),actual=bool(actual[k])))
    filter=stim.DetectorErrorModel()
    ids=set(i for pair in pairs[:4] for i in pair)
    for i in sorted(ids):filter.append(instructions[i])
    explained=noisy.explain_detector_error_model_errors(dem_filter=filter,reduce_to_one_representative_error=True)
    row=dict(scientific_accepted=False,circuit_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),p=.0001,
        counts=counts,opposite_observable_pairs=len(pairs),wrong_examples=examples,
        collision_pair_terms=[[str(instructions[i]) for i in pair] for pair in pairs[:4]],
        physical_explanations=[str(e) for e in explained],
        note='Gap-20 results are diagnostic only. The original strict single-fault acceptance criteria are unchanged.')
    write(folder/'counterexamples.json',row)
    assert pairs and counts['hard_kept_wrong']>0
