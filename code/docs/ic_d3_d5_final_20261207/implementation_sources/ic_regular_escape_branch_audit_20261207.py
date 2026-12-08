"""Exercise a validated winner while EVERY proposed IC runs in parallel.

Unvalidated winners are explicitly unresolved, never silently replaced by a
validated site. This is branch validation, not a full-layout acceptance run.
"""
from collections import Counter
from pathlib import Path
import hashlib
import json

import numpy as np
import pytest
import stim
import gen
import test_ic_edge_first_validation_20261207 as v
from cultiv.ic_operational_comparison import candidate_isometry
from cultiv._construction._positioned_escape import SiteFrame
from cultiv._construction._color_code import make_color_code
from cultiv._decoding._shared_qubit_sampler import (
    _to_physical_frame,_as_circuit,_interleave_with_record_map,
    _remap_suffix_records,_ic_measurement_count,_split_tick_index)
from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
from cultiv.positioned_escape import select_passing_site


def without_coords(circuit,*,drop_observables=False):
    out = stim.Circuit()
    for inst in circuit.flattened():
        if inst.name not in ('QUBIT_COORDS','SHIFT_COORDS'):
            if drop_observables and inst.name=='OBSERVABLE_INCLUDE':continue
            out.append(inst)
    return out


def observable_records(circuit):
    """Absolute local measurement indices in an unfinished IC observable."""
    records = set();m = 0
    for op in circuit.flattened():
        if op.name=='OBSERVABLE_INCLUDE':
            assert all(t.is_measurement_record_target for t in op.targets_copy())
            for t in op.targets_copy():
                k = m+t.value
                if k in records:records.remove(k)
                else:records.add(k)
        one = stim.Circuit();one.append(op);m += one.num_measurements
    return records


def parallel_with_records(r):
    d,D = r['d'],r['D']
    master = {q:i for i,q in enumerate(sorted(v.study.allocation(D),key=v.study.atlas.cmp.order))}
    circuits = [];supports = []
    for i,s in enumerate(r['layout']['selected']):
        frame = SiteFrame(complex(*s['origin_xy']),1j**s['turn'],s['reflected'])
        c = gen.stim_circuit_with_transformed_coords(v.study.atlas.cmp.prefix(d),frame)
        mapping = {j:master[complex(*xy[:2])] for j,xy in c.get_final_qubit_coordinates().items()}
        circuits.append(_to_physical_frame(c,mapping,0,i))
        supports.append(set(mapping.values()))
    assert sum(map(len,supports))==len(set().union(*supports))
    merged,records = _interleave_with_record_map(circuits)
    prefix = stim.Circuit()
    for q,i in master.items():prefix.append('QUBIT_COORDS',[i],[q.real,q.imag])
    prefix += _as_circuit(merged)
    expected,_,_ = v.study.atlas.cmp.parallel(v.packing_for(r))
    assert prefix == expected
    return prefix,records,master,supports,circuits


def selected_observable(circuit,winner):
    result = stim.Circuit()
    for op in circuit.flattened():
        if op.name=='OBSERVABLE_INCLUDE':
            if op.gate_args_copy()==[winner]:
                result.append('OBSERVABLE_INCLUDE',op.targets_copy(),0)
        else:result.append(op)
    return result


@pytest.mark.parametrize('d,D',v.CASES,ids=[f'd{d}_D{D}' for d,D in v.CASES])
def test_all_winners_in_full_parallel_layout(d,D):
    v.study.configure()
    layout_path = v.LAYOUTS/f'd{d}_D{D}.json';r = v.read(layout_path)
    folder = v.OUT/f'd{d}_D{D}'
    source = v.snapshot()
    branch_sha = v.study.sha(Path(__file__))
    branch_snapshot = v.OUT/'source_snapshots'/f'{branch_sha}.py'
    branch_snapshot.write_bytes(Path(__file__).read_bytes())
    source.update(branch_source_sha256=branch_sha,branch_source_snapshot=str(branch_snapshot.relative_to(v.ROOT)))
    ideal,records,master,supports,prefix_parts = parallel_with_records(r)
    n = len(supports);occupied = set().union(*supports)
    noise = gen.NoiseModel.uniform_depolarizing(v.P)
    noisy = noise.noisy_circuit_skipping_mpp_boundaries(ideal)
    ic_evidence = v.read(folder/'ic_million.json')
    assert v.study.atlas.cmp.digest(ideal)==ic_evidence['ideal_sha256']
    assert v.study.atlas.cmp.digest(noisy)==ic_evidence['noisy_sha256']
    grouped = [[] for _ in supports]
    for i,xy in ideal.get_detector_coordinates().items():grouped[int(xy[5])].append(i)
    groups = [np.array(ids,dtype=np.int64) for ids in grouped]
    suffixes = {};resets = {};decoders = {};audit_rows = []
    job_evidence = {}
    for i,s in enumerate(r['layout']['selected']):
        jp = folder/'jobs'/f"{s['job']:04d}.json";job = v.read(jp)
        assert job['completed']
        job_evidence[str(jp.relative_to(v.ROOT))] = v.study.sha(jp)
        row = dict(site=i,index=s['index'],job=s['job'],origin_xy=s['origin_xy'],
                   turn=s['turn'],reflected=s['reflected'],canonical_status=job['status'],passed=False)
        if not job['passed']:
            row['status'] = 'escape_unresolved';audit_rows.append(row);continue
        cp = jp.with_suffix('.stim');canonical_circuit = stim.Circuit(cp.read_text())
        assert v.study.atlas.cmp.digest(canonical_circuit)==job['circuit_sha256']
        e,_,_ = v.saved_example(job,canonical_circuit)
        e = candidate_isometry(e,turn=s['turn'],reflected=s['reflected'])
        assert e.required_qubits<=v.study.allocation(D)
        assert v.study.atlas._chunk_qubits(e.ic_chunks)=={complex(*q) for q in s['support_xy']}
        full = e.connected_circuit().flattened()
        mapping = {j:master[complex(*xy[:2])] for j,xy in full.get_final_qubit_coordinates().items()}
        nm = _ic_measurement_count(e.ic_chunks);split = _split_tick_index(full,nm)
        placed_prefix = _as_circuit(_to_physical_frame(full[:split+1],mapping,0,i))
        common_prefix = _as_circuit(prefix_parts[i])
        actual_prefix = without_coords(placed_prefix,drop_observables=True)
        expected_prefix = without_coords(common_prefix,drop_observables=True)
        # Saved Stim text rounds centroid coordinates. Require identical
        # gates, targets, measurement records, time/color/site labels; only
        # allow the documented text roundoff in detector spatial centroids.
        prefix_spatial_delta = 0.0
        assert len(actual_prefix)==len(expected_prefix)
        for a,b in zip(actual_prefix,expected_prefix):
            assert a.name==b.name and a.targets_copy()==b.targets_copy()
            aa,bb = a.gate_args_copy(),b.gate_args_copy()
            if a.name=='DETECTOR':
                assert aa[2:]==bb[2:]
                delta_xy = max(abs(x-y) for x,y in zip(aa[:2],bb[:2]))
                assert delta_xy<1e-4
                prefix_spatial_delta = max(prefix_spatial_delta,delta_xy)
            else:assert aa==bb
        reset = stim.Circuit();reset.append('R',sorted(occupied-supports[i]))
        reset_q = {t.value for op in reset for t in op.targets_copy()}
        assert reset_q==occupied-supports[i] and not reset_q&supports[i]
        # The IC-only prefix's unfinished observable uses the corner output
        # frame. A graft can choose a different measurement-record frame.
        # Reconcile these ANNOTATIONS only: no gate, reset, measurement, or
        # preparation is added. The full projected DEM below must exactly
        # equal the branch's original continuous single-site circuit.
        difference = observable_records(placed_prefix)^observable_records(common_prefix)
        correction = stim.Circuit()
        if difference:
            correction.append('OBSERVABLE_INCLUDE',[
                stim.target_rec(records[i][k]-ideal.num_measurements) for k in sorted(difference)],i)
        ideal_tail = correction+_as_circuit(_remap_suffix_records(
            _to_physical_frame(full[split+1:],mapping,0,i),records[i],ideal.num_measurements))
        noisy_single = noise.noisy_circuit_skipping_mpp_boundaries(full).flattened()
        ns = _split_tick_index(noisy_single,nm)
        noisy_tail = correction+_as_circuit(_remap_suffix_records(
            _to_physical_frame(noisy_single[ns+1:],mapping,0,i),records[i],noisy.num_measurements))
        initial_data = {master[q] for q in make_color_code(d,obs_location='all').with_transformed_coords(e.frame).data_set}
        if job.get('selected_protocol','previous_direct_graft')=='previous_direct_graft':
            for op in ideal_tail:
                if op.name in ('R','RX','RY','RZ'):
                    assert not initial_data & {t.value for t in op.targets_copy()}
        elif job.get('selected_protocol')=='pre_graft_encoded_state_transport':
            row['deformation_lifecycle']=verify_pre_graft_transport_lifecycle(job,canonical_circuit)
        else:
            # A separate protocol contract: the original Gidney Escape must
            # occur before any deformation/transfer. The exact complete XYZ
            # channel certifies arbitrary input information survives later
            # measurement/reset of retired physical sites. This is not a
            # relaxation of the old direct-graft test, which remains unchanged.
            row['deformation_lifecycle']=verify_deformation_lifecycle(job,canonical_circuit)
        branch = selected_observable(ideal+reset+ideal_tail,i)
        det,obs = branch.compile_detector_sampler(seed=202612071000+i).sample(256,separate_observables=True)
        assert not det.any() and not obs.any()
        noisy_branch = selected_observable(noisy+reset+noisy_tail,i)
        dem = noisy_branch.detector_error_model(allow_gauge_detectors=False).flattened()
        projected = {g:j for j,g in enumerate(groups[i])}
        projected.update({noisy.num_detectors+k:len(groups[i])+k for k in range(noisy_tail.num_detectors)})
        assert len(projected)==noisy_single.num_detectors
        reference = v.study.atlas.cmp.dem_entries(noisy_single.detector_error_model().flattened(),
                                               {j:j for j in range(noisy_single.num_detectors)})
        actual = v.study.atlas.cmp.dem_entries(dem,projected)
        assert reference.keys()==actual.keys()
        delta = max(abs(reference[k]-actual[k]) for k in reference)
        assert delta<1e-12
        # Any physical fault affecting the winner must not also affect another
        # IC. Loser Reset cancels pre-Reset loser Pauli errors before reuse.
        others = set(range(noisy.num_detectors))-set(groups[i])
        for op in dem:
            if op.type!='error':continue
            ds = {t.val for t in op.targets_copy() if t.is_relative_detector_id()}
            obs_fault = any(t.is_logical_observable_id() for t in op.targets_copy())
            assert not (ds&others and (ds&projected.keys() or obs_fault))
        targets = {t.value for op in ideal_tail if op.name not in
                   ('QUBIT_COORDS','DETECTOR','OBSERVABLE_INCLUDE','MPP')
                   for t in op.targets_copy() if t.is_qubit_target}
        decoders[i] = AnchoredDesaturationDecoder(noisy_single)
        suffixes[i] = noisy_tail;resets[i] = reset
        row.update(status='validated_with_all_ICs_present',passed=True,
                   ideal_256_shots=True,full_prefix_matches_frozen_IC_run=True,
                   max_saved_detector_spatial_roundoff=prefix_spatial_delta,
                   observable_frame_correction_local_records=sorted(difference),
                   projected_full_DEM_equals_single=True,max_probability_delta=delta,
                   loser_reset_qubits=len(reset_q),loser_qubits_reused_by_Escape=len(reset_q&targets),
                   winner_IC_data_never_reset=(
                       row.get('deformation_lifecycle',{}).get('retired_seed_reset_operations_after_Gidney',0)==0
                       and row.get('deformation_lifecycle',{}).get('retired_seed_reset_operations_after_transport',0)==0),
                   winner_logical_state_not_reprepared=True,no_cross_IC_fault_terms=True,
                   circuit_sha256=v.study.atlas.cmp.digest(noisy_branch),
                   canonical_circuit_evidence_sha256=v.study.sha(cp))
        audit_rows.append(row)
        v.write(folder/'branch_progress.json',dict(completed_sites=len(audit_rows),total_sites=n,
                                                  passed=sum(x['passed'] for x in audit_rows)))
    # Actual uniform selection from all passing ICs. Unimplemented winner
    # suffixes remain explicit unresolved trials and are never counted as
    # discards or replaced with a more convenient winner.
    shots = 10000;batch_size = 512
    rng = np.random.default_rng(202612072000+d*100+D)
    data = dict(winners=np.full(shots,-1,dtype=np.int16),tested=np.zeros(shots,dtype=bool),
                kept=np.zeros(shots,dtype=bool),errors=np.zeros(shots,dtype=bool),
                gaps=np.full(shots,np.nan),passes=np.zeros((n,shots),dtype=bool))
    for begin in range(0,shots,batch_size):
        end = min(begin+batch_size,shots);m = end-begin
        sim = stim.FlipSimulator(batch_size=m,num_qubits=len(master),seed=int(rng.integers(0,2**63)))
        sim.do(noisy)
        dets = sim.get_detector_flips()
        passed = np.array([~dets[ids].any(axis=0) for ids in groups])
        winners = select_passing_site(passed,rng)
        data['winners'][begin:end]=winners;data['passes'][:,begin:end]=passed
        for i in sorted(decoders):
            mask = winners==i
            if not mask.any():continue
            escaped = sim.copy(seed=int(rng.integers(0,2**63)))
            escaped.do(resets[i]);escaped.do(suffixes[i])
            all_det = escaped.get_detector_flips()
            own = np.concatenate([all_det[groups[i]][:,mask],all_det[noisy.num_detectors:,mask]],axis=0).T
            assert not own[:,:len(groups[i])].any()
            keep,pred,gap = decoders[i].decode(own)
            keep &= gap>=20
            actual = escaped.get_observable_flips()[i,mask]
            ids = begin+np.flatnonzero(mask)
            data['tested'][ids]=True;data['kept'][ids]=keep
            data['errors'][ids]=keep&(pred^actual);data['gaps'][ids]=gap
    assert set(data['winners'])==set(range(n))
    assert all(np.any((data['winners']==i)&data['tested']) for i in decoders)
    for row in audit_rows:
        mask = data['winners']==row['site']
        row.update(selected_trials=int(mask.sum()),escape_tested_trials=int(data['tested'][mask].sum()),
                   accepted_trials=int(data['kept'][mask].sum()),accepted_errors=int(data['errors'][mask].sum()))
    np.savez_compressed(folder/'branch_trials.npz',**data)
    result = dict(d=d,D=D,N=n,completed=True,source=source,
                  layout_sha256=v.study.sha(layout_path),job_evidence_sha256=job_evidence,
                  sites=audit_rows,validated_branches=len(decoders),unresolved_branches=n-len(decoders),
                  all_sites_escape_validated=len(decoders)==n,
                  adaptive_trials=shots,noise_p=v.P,gap=20,
                  trials_with_tested_Escape=int(data['tested'].sum()),
                  trials_with_unresolved_winner=int(((data['winners']>=0)&~data['tested']).sum()),
                  no_passing_IC=int((data['winners']<0).sum()),
                  trials_sha256=v.study.sha(folder/'branch_trials.npz'),
                  protocol='All ICs run; select uniformly from actual passing ICs; reset all losers; same-state Escape once when implemented.',
                  missing_branches='Explicitly unresolved; never reselect, count as a failure, or infer an overall acceptance rate.',
                  scope='Clifford/Y proxy, existing independent depolarizing model, ideal zero-duration loser resets.')
    assert job_evidence=={p:v.study.sha(v.ROOT/p) for p in job_evidence}
    v.write(folder/'branch_validation.json',result)


def physical_atoms(circuit):
    coords={i:tuple(p[:2]) for i,p in circuit.get_final_qubit_coordinates().items()}
    result=[]
    for op in circuit.flattened():
        if op.name=='MPP':break
        if op.name in ('QUBIT_COORDS','SHIFT_COORDS','DETECTOR','OBSERVABLE_INCLUDE'):continue
        if op.name=='TICK':result.append(('TICK',));continue
        args=tuple(op.gate_args_copy());ts=op.targets_copy()
        width=2 if op.name in ('CX','CZ','CY','XCZ','SWAP') else 1
        for k in range(0,len(ts),width):
            targets=[]
            for t in ts[k:k+width]:
                targets.append(('rec',t.value) if t.is_measurement_record_target else ('q',coords[t.value],t.is_inverted_result_target))
            result.append((op.name,args,tuple(targets)))
    return result


def verify_deformation_lifecycle(job,circuit):
    from cultiv._construction._fixed_boundary_escape import _reference_at_site
    g=job['geometry']
    assert g['original_graft_and_ablation_unchanged']
    assert job['audit']['complete_channel']['quantum_channel_preserved']
    assert all(job['audit']['complete_channel'][b]['preserved'] for b in 'XYZ')
    ref=_reference_at_site(job['d'],g['intermediate_size'],job['d'],2,complex(*job['origin_xy']))
    original=physical_atoms(ref.connected_circuit())
    while original and original[-1]==('TICK',):original.pop()
    actual=physical_atoms(circuit)
    assert actual[:len(original)]==original, 'original IC and Gidney Escape physical prefix changed'
    seed={tuple((q.real,q.imag)) for q in make_color_code(job['d'],obs_location='all').with_transformed_coords(ref.frame).data_set}
    reset_after=sum(op[0] in ('R','RX','RY','RZ') and any(t[0]=='q' and t[1] in seed for t in op[2])
                    for op in actual[len(original):] if op[0]!='TICK')
    return dict(original_IC_and_Gidney_prefix_atom_count=len(original),
                original_IC_and_Gidney_prefix_exact=True,
                full_signed_XYZ_channel_verified=True,
                retired_seed_reset_operations_after_Gidney=reset_after,
                protocol='State-preserving deformation after original Escape; physical seed sites may be reused.')


_TRANSPORT_LIFECYCLE_CACHE={}


def verify_pre_graft_transport_lifecycle(job,circuit):
    from cultiv._construction._fixed_boundary_escape import _reference_at_origin
    from cultiv._construction._transported_ic_escape import make_transported_ic_escape
    assert job['geometry']['physical_encoded_state_transport_before_graft']
    assert not job['geometry']['original_graft_at_IC_location']
    assert not job['geometry']['target_state_reprepared']
    assert job['audit']['complete_channel']['quantum_channel_preserved']
    assert all(job['audit']['complete_channel'][b]['preserved'] for b in 'XYZ')
    key=(job['D'],job['job'],v.study.atlas.cmp.digest(circuit))
    if key in _TRANSPORT_LIFECYCLE_CACHE:return dict(_TRANSPORT_LIFECYCLE_CACHE[key])
    reflected=job['reflected_allocation'];A=v.study.allocation(job['D'])
    if reflected:A=frozenset(q.conjugate() for q in A)
    e=make_transported_ic_escape(dsurface=job['D'],origin=complex(*job['origin_xy']),
                                allocation=A,reflected_endpoint=reflected)
    actual=physical_atoms(circuit)
    assert actual==physical_atoms(e.circuit()),'saved physical transport differs from reconstruction'
    ref=_reference_at_origin(5,job['D'],5,2)
    original=ref.connected_circuit().flattened()
    if reflected:original=gen.stim_circuit_with_transformed_coords(original,lambda q:q.conjugate())
    split=_split_tick_index(original,_ic_measurement_count(ref.ic_chunks))
    suffix=stim.Circuit()
    for i,xy in original.get_final_qubit_coordinates().items():suffix.append('QUBIT_COORDS',[i],xy)
    suffix+=original[split+1:]
    atoms=physical_atoms(suffix)
    while atoms and atoms[0]==('TICK',):atoms.pop(0)
    while atoms and atoms[-1]==('TICK',):atoms.pop()
    while actual and actual[-1]==('TICK',):actual.pop()
    assert actual[-len(atoms):]==atoms,'original Gidney Escape physical suffix changed'
    seed={tuple((q.real,q.imag)) for q in make_color_code(5,obs_location='all').with_transformed_coords(e.reference.frame).data_set}
    # Count resets after the unaltered IC, when sites can be retired by transfer.
    ic_count=len(physical_atoms(v.study.atlas.cmp.prefix(5)))
    resets=sum(op[0] in ('R','RX','RY','RZ') and any(t[0]=='q' and t[1] in seed for t in op[2])
               for op in actual[ic_count:] if op[0]!='TICK')
    result=dict(original_Gidney_escape_suffix_atom_count=len(atoms),
        original_Gidney_escape_suffix_exact=True,physical_transport_before_graft=True,
        full_signed_XYZ_channel_verified=True,physical_transport_reconstruction_exact=True,
        retired_seed_reset_operations_after_transport=resets,
        protocol='Actual encoded state is transported before the original Gidney graft; no state re-preparation.')
    _TRANSPORT_LIFECYCLE_CACHE[key]=result
    return dict(result)
