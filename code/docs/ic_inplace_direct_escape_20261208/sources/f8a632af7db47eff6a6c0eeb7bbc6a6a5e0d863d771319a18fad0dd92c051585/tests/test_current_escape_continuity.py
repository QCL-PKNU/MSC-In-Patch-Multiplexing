"""Independently check adaptive branch records and retained IC Pauli errors."""
import json
import os
from pathlib import Path

import numpy as np
import stim

from cultiv.direct_graft_escape import DirectGraftEscapeSampler
from cultiv._construction._color_code import make_color_code


def projected_dem(circuit,selected):
    remap={d:i for i,d in enumerate(selected)}
    result={}
    for inst in circuit.detector_error_model(allow_gauge_detectors=False).flattened():
        if inst.type!='error':continue
        key=[]
        for t in inst.targets_copy():
            if t.is_relative_detector_id() and t.val in remap:
                key.append(('D',remap[t.val]))
            elif t.is_logical_observable_id():
                key.append(('L',t.val))
        if not key:continue
        key=tuple(sorted(key))
        p=inst.args_copy()[0];old=result.get(key,0.0)
        result[key]=old+p-2*old*p
    return result


def test_current_selected_branch_dem_matches_standalone():
    sampler=DirectGraftEscapeSampler(noise_strength=.0001,seed=20261125)
    rows=[]
    for site,kind in enumerate(('corner','edge','interior')):
        single=sampler.branches.single_circuits[site]
        branch=sampler.branches.branch(site)
        selected=list(sampler.ic_detectors[site])+list(range(
            sampler.num_ic_detectors,branch.num_detectors))
        actual=projected_dem(branch,selected)
        expected=projected_dem(single,range(single.num_detectors))
        assert actual.keys()==expected.keys()
        delta=max(abs(actual[k]-expected[k]) for k in actual)
        assert delta<1e-12
        rows.append(dict(kind=kind,selected_detectors=len(selected),
                         unique_error_symptoms=len(actual),max_probability_difference=delta))
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/'current_branch_dem_equivalence.json').write_text(json.dumps(rows,indent=2)+'\n')


def test_current_ic_boundary_errors_reach_escape():
    sampler=DirectGraftEscapeSampler(noise_strength=0,seed=20261125)
    coords=sampler.branches.prefix.get_final_qubit_coordinates()
    q2i={complex(*p[:2]):i for i,p in coords.items()}
    rows=[]
    for site,kind in enumerate(('corner','edge','interior')):
        seed=make_color_code(3,obs_location='all').with_transformed_coords(sampler.examples[site].frame)
        q=min(seed.data_set,key=lambda q:(q.real,q.imag))
        for pauli in 'XZ':
            existing=sampler._run_ic(1)
            injected=existing.copy(seed=20261125)
            injected.do(stim.CircuitInstruction(pauli+'_ERROR',[q2i[q]],[1]))
            continued=sampler._run_escape(injected,site)
            actual=np.concatenate([
                continued.get_detector_flips()[sampler.ic_detectors[site],0],
                continued.get_detector_flips()[sampler.num_ic_detectors:,0]])
            actual_obs=continued.get_observable_flips()[site,0]
            joined=sampler.branches.prefix.copy()
            joined.append(pauli+'_ERROR',[q2i[q]],1)
            joined+=sampler.branches.reset_losers[site]
            joined+=sampler.branches.suffixes[site]
            reference=stim.Circuit()
            for inst in joined:
                if inst.name=='OBSERVABLE_INCLUDE':
                    if inst.gate_args_copy()==[site]:
                        reference.append('OBSERVABLE_INCLUDE',inst.targets_copy(),0)
                else:reference.append(inst)
            selected=list(sampler.ic_detectors[site])+list(range(
                sampler.num_ic_detectors,reference.num_detectors))
            det,obs=reference.compile_detector_sampler(seed=20261125).sample(16,separate_observables=True)
            np.testing.assert_array_equal(det[:,selected],np.tile(actual,(16,1)))
            assert np.all(obs[:,0]==actual_obs)
            assert actual.any() or actual_obs
            rows.append(dict(kind=kind,pauli=pauli,qubit=[q.real,q.imag],
                detector_flips=int(actual.sum()),logical_flip=bool(actual_obs),
                adaptive_matches_connected_circuit=True,shots=16))
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/'current_boundary_error_continuity.json').write_text(json.dumps(rows,indent=2)+'\n')

