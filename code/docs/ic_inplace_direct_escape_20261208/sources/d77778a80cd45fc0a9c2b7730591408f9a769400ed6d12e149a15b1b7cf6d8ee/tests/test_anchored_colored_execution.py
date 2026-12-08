"""Physical, annotated IC-to-graft execution and decoding diagnostics."""
import json
import os
from pathlib import Path
from dataclasses import replace
import numpy as np
import pytest
import sinter
import gen
from cultiv._construction._anchored_graft import make_anchored_graft_candidate,SeamCheck,make_connected_candidate
from cultiv._construction._anchored_matchable import assign_seam_colors,make_parallel_candidate_round
from cultiv._construction._positioned_escape import SiteFrame
from cultiv._decoding._desaturation_sampler import CompiledDesaturationSampler,_DemError


def load_candidate(kind):
    root=Path(__file__).resolve().parents[1]
    rows=json.loads((root/'.collab/checks/20261124-101432-489379/pytest-outer-diagnostic'/f'degree_{kind}.json').read_text())
    row=next(r for r in rows if r.get('channel',{}).get('quantum_channel_preserved'))
    origin=7+5j if kind=='edge' else 9-1j
    c=make_anchored_graft_candidate(dcolor=3,dsurface=15,frame=SiteFrame(origin=origin),
        local_policy=row['policy'],seam_extent=row['extent'])
    c=replace(c,added=[SeamCheck(t['basis'],frozenset(complex(*q) for q in t['data']),
        tuple(complex(*q) for q in t['ancillas'])) for t in row['selected']])
    init={complex(*r['xy']):r['basis'] for r in row['initialization']}
    return c,init


@pytest.mark.parametrize('kind',['edge','interior'])
def test_colored_execution(kind):
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    c,init=load_candidate(kind)
    colors,color_info=assign_seam_colors(c)
    circuit,parts=make_connected_candidate(c,init,rounds=3,
        round_factory=make_parallel_candidate_round,check_colors=colors)
    det,obs=circuit.compile_detector_sampler(seed=519).sample(128,separate_observables=True)
    assert not det.any() and not obs.any()
    circuit.detector_error_model(allow_gauge_detectors=False)
    noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(circuit)
    dem=noisy.detector_error_model()
    result=dict(kind=kind,diagnosis=c.diagnose(),coloring=color_info,ticks=circuit.num_ticks,
        channel=parts['input_channel'],ideal_shots=128,ideal_errors=0)
    try:
        dec=CompiledDesaturationSampler.from_task(sinter.Task(circuit=noisy,detector_error_model=dem))
        result['doublets']=dec.num_dets-dem.num_detectors-1
        result['postselected']=len(dec.postselected_detectors)
        det,obs=dec.gap_circuit.compile_detector_sampler(seed=519).sample(1024,separate_observables=True,bit_packed=True)
        keep=~np.any(det&dec._discard_mask,axis=1)
        pred,gaps=dec._decode_batch_overwrite_last_byte(det[keep].copy())
        result['sample']=dict(shots=1024,kept=int(keep.sum()),errors=int(np.count_nonzero(pred^obs[keep,0])),
            finite_gaps=bool(np.isfinite(gaps).all()),min_gap=float(gaps.min()) if len(gaps) else None)
        accepted=[]
        for inst in dem.flattened():
            if inst.type!='error':continue
            err=_DemError.from_error_instruction(inst)
            if not err.det_set&dec.postselected_detectors:accepted.append(err)
        batch=np.zeros((len(accepted),dec.num_dets),dtype=np.uint8)
        for k,e in enumerate(accepted):batch[k,list(e.det_set)]=1
        pred,gaps=dec._decode_batch_overwrite_last_byte(np.packbits(batch,axis=1,bitorder='little'))
        result['single_error_decode']=dict(accepted_mechanisms=len(accepted),finite_gaps=bool(np.isfinite(gaps).all()),
            misdecoded=int(sum(bool(p)!=bool(e.obs_mask) for p,e in zip(pred,accepted))))
    except Exception as ex:
        result['decoder_error']=repr(ex)
    (out/f'colored_{kind}.json').write_text(json.dumps(result,indent=2)+'\n')
    (out/f'colored_{kind}.stim').write_text(str(circuit)+'\n')
