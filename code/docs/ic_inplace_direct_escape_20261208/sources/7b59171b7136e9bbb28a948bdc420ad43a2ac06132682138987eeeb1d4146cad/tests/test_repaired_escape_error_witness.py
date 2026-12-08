"""Retain and check rare accepted multi-fault events instead of hiding them."""
import json
import os
from pathlib import Path
from collections import Counter

import numpy as np
import pytest
import gen
from cultiv.direct_graft_escape import make_direct_graft_escape
from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
from cultiv._decoding._desaturation_sampler import _DemError


@pytest.mark.parametrize('D',[19,23])
def test_edge_accepted_error_witness(D):
    e=make_direct_graft_escape(kind='edge',dsurface=D)
    c=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(e.circuit)
    decoder=AnchoredDesaturationDecoder(c)
    faults=[_DemError.from_error_instruction(i) for i in decoder.dem.flattened() if i.type=='error']
    rng=decoder.dem.compile_sampler(seed=202611250000+D+100)
    witnesses=[]
    counts=Counter()
    for batch in range(20):
        det,obs,errors=rng.sample(1000,return_errors=True)
        keep,pred,gaps=decoder.decode(det)
        wrong=keep & (pred!=obs[:,0])
        counts['accepted']+=int(keep.sum())
        counts['errors']+=int(wrong.sum())
        counts['gap20_accepted']+=int((keep & (gaps>=20)).sum())
        counts['gap20_errors']+=int((wrong & (gaps>=20)).sum())
        for shot in np.flatnonzero(wrong):
            terms=np.flatnonzero(errors[shot]).tolist()
            assert len(terms)>=2
            symptoms=set()
            logical=0
            for k in terms:
                symptoms.symmetric_difference_update(faults[k].det_set)
                logical^=faults[k].obs_mask
            assert symptoms==set(np.flatnonzero(det[shot]))
            assert bool(logical)==bool(obs[shot,0])
            assert not symptoms & decoder.compiled.postselected_detectors
            witnesses.append(dict(
                shot=batch*1000+int(shot),gap=float(gaps[shot]),
                actual=bool(obs[shot,0]),prediction=bool(pred[shot]),
                DEM_fault_count=len(terms),DEM_fault_indices=terms,
                detectors=sorted(symptoms),
                mechanisms=[dict(index=k,probability=faults[k].p,
                    detectors=sorted(faults[k].det_set),observable_mask=faults[k].obs_mask)
                    for k in terms]))
    # Same seed and batch size as the independent acceptance diagnostic.
    assert counts['errors']=={19:1,23:4}[D]
    assert counts['gap20_errors']==1
    assert len(witnesses)==counts['errors']
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/f'accepted_error_witness_edge_D{D}.json').write_text(json.dumps(dict(
        D=D,kind='edge',p=.0001,shots=20000,counts=dict(counts),witnesses=witnesses,
        interpretation='finite-probability multiple-DEM-mechanism decoding error; not a single-fault or noiseless failure',
        scope='does not prove every multi-fault error correctable or a target circuit distance'),indent=2)+'\n')
