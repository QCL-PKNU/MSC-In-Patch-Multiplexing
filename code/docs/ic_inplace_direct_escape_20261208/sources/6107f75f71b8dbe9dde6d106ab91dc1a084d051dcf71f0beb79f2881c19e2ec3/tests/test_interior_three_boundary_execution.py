"""Strict physical acceptance checks for an explicitly supplied search witness."""
import json
import os
from pathlib import Path
from dataclasses import replace

import gen
import numpy as np

from cultiv._construction._anchored_graft import SeamCheck,make_connected_candidate
from cultiv._construction._anchored_matchable import assign_seam_colors
from cultiv._construction._direct_graft import make_direct_graft_round
from cultiv._construction._interior_three_boundary import make_three_boundary_base,complete_three_boundary_ablation,solve_three_boundary_ablation
from cultiv._construction._three_boundary_certificate import three_boundary_certificate
from cultiv._construction._interior_three_boundary import make_exterior_preparation
from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
from cultiv._decoding._desaturation_sampler import _DemError


def test_three_boundary_physical_execution():
    recipe=json.loads(Path(os.environ['THREE_BOUNDARY_RECIPE']).read_text())
    basis=recipe['extended_basis']
    row=dict(extended_basis=basis,accepted_escape=False)
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    path=out/'three_boundary_physical.json'
    def save():path.write_text(json.dumps(row,indent=2)+'\n')
    save()
    try:
        base=make_three_boundary_base(extended_basis=basis)
        c=replace(base,added=[SeamCheck(t['basis'],frozenset(complex(*q) for q in t['data']),
                                      tuple(complex(*q) for q in t['ancillas'])) for t in recipe['selected']])
        assert set(c.added)<=set(c.pool)
        init={complex(*t['xy']):t['basis'] for t in recipe['initialization']}
        if recipe.get('joint_final',True):
            final=complete_three_boundary_ablation(c)
        else:
            final,info=solve_three_boundary_ablation(c)
            row['ablation_search']=info;save()
            assert final is not None
        row['final_selected']=[dict(basis=t.basis,data=[[q.real,q.imag] for q in t.data],
                                   ancillas=[[q.real,q.imag] for q in t.ancillas]) for t in final.added]
        row.update(grown=c.diagnose(),final=final.diagnose());save()
        row['interfaces']=three_boundary_certificate(c);save()
        assert row['interfaces']['three_interface_witness_passed']
        assert c.diagnose()['encoded_qubits']==final.diagnose()['encoded_qubits']==1
        assert c.diagnose()['anticommuting_pairs']==final.diagnose()['anticommuting_pairs']==0
        colors,info=assign_seam_colors(c)
        row['coloring']=info;save()
        seam_first=os.environ.get('THREE_SEAM_FIRST','0')=='1'
        row['seam_first']=seam_first
        prep_rounds=int(os.environ.get('THREE_PREP_ROUNDS','0'))
        row['exterior_preparation_rounds']=prep_rounds
        factory=lambda candidate:make_direct_graft_round(candidate,seam_first=seam_first)
        if os.environ.get('THREE_STAGED','0')=='1':
            from cultiv._construction._staged_three_boundary import make_staged_three_boundary
            circuit,parts=make_staged_three_boundary(c,final,init)
            row['staged_attachment']=parts['third_attachment_channel']
            row['seam_first_by_stage']={'first':False,'third':True,'ablation':True}
        else:
            circuit,parts=make_connected_candidate(c,init,rounds=3,
                round_factory=factory,check_colors=colors,final_candidate=final,final_rounds=2,
                preserve_boundary_detectors=True,preserve_transition_products=True,
                growth_prefix=(lambda candidate:make_exterior_preparation(candidate,rounds=prep_rounds)) if prep_rounds else None)
        row['input_channel']=parts['input_channel'];save()
        (out/'three_boundary_physical.stim').write_text(str(circuit)+'\n')
        coords={i:complex(*p[:2]) for i,p in circuit.get_final_qubit_coordinates().items()}
        end=False
        for inst in circuit.flattened():
            if inst.name=='MPP':end=True
            if end:assert inst.name in ('MPP','DETECTOR','OBSERVABLE_INCLUDE','SHIFT_COORDS','QUBIT_COORDS','TICK')
            if inst.name=='CX':
                ts=inst.targets_copy()
                assert all(abs(coords[a.value]-coords[b.value])==1 for a,b in zip(ts[::2],ts[1::2]))
        for b in 'XZ':
            assert all(sum(bb==b and q in qs for bb,qs in final.all_checks)<=2 for q in final.data)
        circuit.detector_error_model(allow_gauge_detectors=False)
        det,obs=circuit.compile_detector_sampler(seed=20261125).sample(128,separate_observables=True)
        assert not det.any() and not obs.any()
        row['ideal_shots']=128;save()
        noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(circuit)
        decoder=AnchoredDesaturationDecoder(noisy)
        faults=[_DemError.from_error_instruction(i) for i in decoder.dem.flattened() if i.type=='error']
        errors=kept=undetected=collisions=0;seen={}
        for f in faults:
            if f.det_set in seen and seen[f.det_set]!=f.obs_mask:collisions+=1
            seen[f.det_set]=f.obs_mask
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
                   undetected_logicals=undetected,single_error_syndrome_collisions=collisions,
                   doublets=decoder.num_doublets);save()
        assert errors==undetected==collisions==0
        row['accepted_escape']=True;save()
    except Exception as ex:
        row['exception']=dict(type=type(ex).__name__,message=str(ex));save()
        raise
