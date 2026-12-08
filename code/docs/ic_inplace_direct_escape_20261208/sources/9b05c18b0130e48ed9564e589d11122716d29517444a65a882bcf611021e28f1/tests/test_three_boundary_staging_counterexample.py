"""Reproduce why simultaneous opening is excluded from the accepted schedule."""
import json
import os
from pathlib import Path

import gen
import stim

from cultiv._construction._anchored_graft import make_connected_candidate
from cultiv._construction._anchored_matchable import assign_seam_colors
from cultiv._construction._direct_graft import make_direct_graft_round
from cultiv._construction._interior_three_boundary import load_three_boundary_candidate
from cultiv._decoding._desaturation_sampler import _DemError


def test_simultaneous_three_interface_opening_has_physical_two_fault_witness():
    candidate,final,init,_=load_three_boundary_candidate()
    colors,_=assign_seam_colors(candidate)
    circuit,_=make_connected_candidate(candidate,init,rounds=3,
        round_factory=lambda c:make_direct_graft_round(c,seam_first=True),
        check_colors=colors,final_candidate=final,final_rounds=2,
        preserve_boundary_detectors=True,preserve_transition_products=True)
    noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(circuit).flattened()
    faults=[_DemError.from_error_instruction(i) for i in noisy.detector_error_model().flattened() if i.type=='error']
    seen={};pairs=[]
    for f in faults:
        if f.det_set in seen and seen[f.det_set].obs_mask!=f.obs_mask:pairs.append((seen[f.det_set],f))
        seen[f.det_set]=f
    assert pairs, 'negative control no longer reproduces; investigate before updating'
    for a,b in pairs:
        filter_dem=stim.DetectorErrorModel()
        filter_dem.append(a.to_instruction());filter_dem.append(b.to_instruction())
        explained=noisy.explain_detector_error_model_errors(dem_filter=filter_dem,
            reduce_to_one_representative_error=False)
        if len(explained)!=2:continue
        selected=next(((x,y) for x in explained[0].circuit_error_locations
                       for y in explained[1].circuit_error_locations
                       if x.flipped_pauli_product and y.flipped_pauli_product
                       and x.stack_frames[0].instruction_offset!=y.stack_frames[0].instruction_offset),None)
        if selected is None:continue
        offsets={loc.stack_frames[0].instruction_offset:loc for loc in selected}
        witness=stim.Circuit()
        for k,inst in enumerate(noisy):
            if k in offsets:
                witness.append('E',[t.gate_target for t in offsets[k].flipped_pauli_product],1)
            if inst.name in ('DEPOLARIZE1','DEPOLARIZE2','X_ERROR','Y_ERROR','Z_ERROR',
                             'PAULI_CHANNEL_1','PAULI_CHANNEL_2','E','ELSE_CORRELATED_ERROR'):continue
            if inst.name in ('M','MX','MY','MZ','MR','MRX','MRY','MRZ','MPP'):
                witness.append(inst.name,inst.targets_copy())
            else:witness.append(inst)
        det,obs=witness.compile_detector_sampler(seed=20261125).sample(128,separate_observables=True)
        out=Path(os.environ['COLLAB_METRICS_FILE']).parent
        (out/'simultaneous_three_two_fault_witness.stim').write_text(str(witness)+'\n')
        (out/'simultaneous_three_two_fault_witness.json').write_text(json.dumps(dict(
            simultaneous_schedule_accepted=False,shots=128,detector_flips=int(det.sum()),
            logical_flips=int(obs.sum()),syndrome_collisions=len(pairs),
            fault_locations=[str(loc) for loc in selected]),indent=2)+'\n')
        assert not det.any() and obs.all()
        return
    raise AssertionError('no distinct physical two-fault realization found')
