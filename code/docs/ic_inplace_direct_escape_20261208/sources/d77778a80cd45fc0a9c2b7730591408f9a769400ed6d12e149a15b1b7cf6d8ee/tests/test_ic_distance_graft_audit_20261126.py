"""Physical and fault gates for d5 candidates; failed candidates stay rejected."""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import traceback

import gen
import numpy as np
import stim
import pytest

from cultiv.ic_operational_comparison import build_candidate
from cultiv._construction._anchored_graft import input_channel_certificate
from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
from cultiv._decoding._desaturation_sampler import _DemError
from cultiv._decoding._shared_qubit_sampler import _ic_measurement_count, _split_tick_index

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'code/docs/ic_distance_comparison_20261126'


def audit_candidate(recipe,D,stem):
    row=dict(d=5,D=D,origin_xy=recipe['origin_xy'],accepted_escape=False,
        scope='same final k=2 as unchanged d5 reference; explicitly approved by user on 2026-11-26')
    def save():
        data=json.dumps(row,indent=2)+'\n'
        (OUT/f'{stem}_D{D}_audit.json').write_text(data)
        (Path(os.environ['COLLAB_METRICS_FILE']).parent/f'{stem}_D{D}_audit.json').write_text(data)
    try:
        e,candidate,final=build_candidate(recipe,D,diagnose_reference_auxiliary_logical=True)
        circuit=e.circuit.flattened()
        row.update(built=True,grown=candidate.diagnose(),final=final.diagnose(),
            input_channel=e.metadata['input_channel'],coloring=e.metadata['coloring'],
            qubits=circuit.num_qubits,ticks=circuit.num_ticks,
            circuit_sha256=hashlib.sha256(str(circuit).encode()).hexdigest())
        (OUT/f'{stem}_D{D}.stim').write_text(str(circuit)+'\n')
        save()
        coordinates={i:complex(*p[:2]) for i,p in circuit.get_final_qubit_coordinates().items()}
        terminal=False;busy=set()
        for inst in circuit:
            if inst.name=='MPP':terminal=True
            if terminal:
                assert inst.name in ('MPP','DETECTOR','OBSERVABLE_INCLUDE','QUBIT_COORDS','SHIFT_COORDS','TICK')
            if inst.name=='TICK':busy.clear()
            if inst.name=='CX':
                ts=inst.targets_copy()
                for a,b in zip(ts[::2],ts[1::2]):
                    assert abs(coordinates[a.value]-coordinates[b.value])==1
                    assert a.value not in busy and b.value not in busy
                    busy.update((a.value,b.value))
            assert inst.name not in ('SWAP','ISWAP')
        for part in e.physical_parts.values():
            if isinstance(part,gen.Chunk):
                part.verify()
                i2q={i:q for q,i in part.q2i.items()}
                for inst in part.circuit.flattened():
                    assert inst.name!='MPP'
                    if inst.name in ('R','RZ','RX','RY'):
                        assert not {i2q[t.value] for t in inst.targets_copy()} & candidate.initial.data_set
        for basis in 'XZ':
            assert all(sum(b==basis and q in qs for b,qs in final.all_checks)<=2 for q in final.data)
        split=_split_tick_index(circuit,_ic_measurement_count(e.ic_chunks))
        bare=stim.Circuit();terminal=False
        for inst in circuit[split+1:]:
            if inst.name=='MPP':terminal=True
            if terminal or inst.name in ('DETECTOR','OBSERVABLE_INCLUDE','QUBIT_COORDS','SHIFT_COORDS'):continue
            bare.append(inst)
        q2i={q:i for i,q in coordinates.items()}
        harness=SimpleNamespace(initial=candidate.initial,fixed=final.fixed,
            data=tuple(candidate.initial.data_set),frame=e.frame)
        cert=input_channel_certificate(harness,gen.Chunk(circuit=bare,q2i=q2i,flows=[]),initialization={})
        row['complete_channel']=cert;save()
        assert cert['quantum_channel_preserved']
        det,obs=circuit.compile_detector_sampler(seed=20261126).sample(256,separate_observables=True)
        assert not det.any() and not obs.any()
        row['ideal_256_passed']=True;save()
        noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(circuit)
        decoder=AnchoredDesaturationDecoder(noisy)
        row['decoder_built']=True;save()
        faults=[_DemError.from_error_instruction(i) for i in decoder.dem.flattened() if i.type=='error']
        errors=kept=undetected=collisions=0;seen={}
        bad=[]
        for f in faults:
            if f.det_set in seen and seen[f.det_set]!=f.obs_mask:collisions+=1
            seen[f.det_set]=f.obs_mask
        for start in range(0,len(faults),1024):
            batch=faults[start:start+1024]
            dets=np.zeros((len(batch),decoder.dem.num_detectors),dtype=np.bool_)
            for i,f in enumerate(batch):dets[i,list(f.det_set)]=True
            keep,pred,gaps=decoder.decode(dets)
            actual=np.array([bool(f.obs_mask) for f in batch])
            wrong=keep & (pred^actual)
            bad.extend(dict(index=start+i,detectors=sorted(batch[i].det_set),
                observable=batch[i].obs_mask,gap=float(gaps[i])) for i in np.flatnonzero(wrong))
            errors+=int(wrong.sum());kept+=int(keep.sum())
            undetected+=sum(not f.det_set and bool(f.obs_mask) for f in batch)
        row['single_faults']=dict(terms=len(faults),kept=kept,misdecoded=errors,
            undetected=undetected,opposite_observable_collisions=collisions,bad=bad)
        save()
        assert errors==undetected==collisions==0
        row['physical_and_single_fault_gates_passed']=True
        # Interface geometry and any multi-fault distance claim remain separate.
        save()
        return row
    except Exception as ex:
        row['failure']=repr(ex);row['traceback']=traceback.format_exc();save()
        raise


@pytest.mark.parametrize('D',[19,23])
def test_first_d5_candidate(D):
    recipes=json.loads((OUT/'d5_same_hardware_graft_search.json').read_text())
    recipe=next(r for r in recipes if r['origin_xy']==[4,0])
    audit_candidate(recipe,D,'d5_first_graft')

