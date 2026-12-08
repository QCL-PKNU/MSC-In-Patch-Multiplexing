"""Reproduce a two-fault witness, instead of inferring one from decoder errors."""
import json
import os
from pathlib import Path
import gen
import pytest
import stim
from cultiv.direct_graft_escape import make_direct_graft_escape
from cultiv._decoding._desaturation_sampler import _DemError


@pytest.mark.parametrize('kind',['edge','interior'])
def test_two_fault_witness(kind):
    example=make_direct_graft_escape(kind=kind,variant='wide')
    noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(example.circuit).flattened()
    faults=[_DemError.from_error_instruction(i) for i in noisy.detector_error_model().flattened() if i.type=='error']
    seen={};pairs=[]
    for f in faults:
        if f.det_set in seen and seen[f.det_set].obs_mask!=f.obs_mask:pairs.append((seen[f.det_set],f))
        seen[f.det_set]=f
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    row=dict(kind=kind,syndrome_collisions=len(pairs),physical_witness_verified=False)
    path=out/f'pair_witness_{kind}.json'
    path.write_text(json.dumps(row,indent=2)+'\n')
    for a,b in pairs:
        filter_dem=stim.DetectorErrorModel()
        filter_dem.append(a.to_instruction());filter_dem.append(b.to_instruction())
        explanations=noisy.explain_detector_error_model_errors(dem_filter=filter_dem,
            reduce_to_one_representative_error=False)
        if len(explanations)!=2:continue
        selected=None
        for x in explanations[0].circuit_error_locations:
            for y in explanations[1].circuit_error_locations:
                if not x.flipped_pauli_product or not y.flipped_pauli_product:continue
                if x.stack_frames[0].instruction_offset==y.stack_frames[0].instruction_offset:continue
                selected=(x,y);break
            if selected:break
        if selected is None:continue
        offsets={loc.stack_frames[0].instruction_offset:loc for loc in selected}
        circuit=stim.Circuit()
        for k,inst in enumerate(noisy):
            if k in offsets:
                loc=offsets[k]
                circuit.append('E',[t.gate_target for t in loc.flipped_pauli_product],1)
            if inst.name in ('DEPOLARIZE1','DEPOLARIZE2','X_ERROR','Y_ERROR','Z_ERROR','PAULI_CHANNEL_1','PAULI_CHANNEL_2','E','ELSE_CORRELATED_ERROR'):
                continue
            if inst.name in ('M','MX','MY','MZ','MR','MRX','MRY','MRZ','MPP'):
                circuit.append(inst.name,inst.targets_copy())
            else:circuit.append(inst)
        det,obs=circuit.compile_detector_sampler(seed=20261125).sample(128,separate_observables=True)
        row.update(physical_witness_verified=bool(not det.any() and obs.all()),
            detector_flips=int(det.sum()),logical_flips=int(obs.sum()),shots=128,
            locations=[str(loc) for loc in selected],syndrome=sorted(a.det_set),
            syndrome_coordinates={d:noisy.get_detector_coordinates()[d] for d in a.det_set})
        path.write_text(json.dumps(row,indent=2)+'\n')
        (out/f'pair_witness_{kind}.stim').write_text(str(circuit)+'\n')
        assert row['physical_witness_verified']
        return
    if pairs:raise AssertionError('failed to materialize the two-fault counterexample')
