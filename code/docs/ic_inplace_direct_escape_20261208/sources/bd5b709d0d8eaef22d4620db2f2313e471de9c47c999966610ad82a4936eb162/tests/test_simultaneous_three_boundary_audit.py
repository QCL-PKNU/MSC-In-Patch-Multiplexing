"""Separate functional and error-protection verdicts for simultaneous grafting.

These checks must never be described as approval of the known two-fault case.
The default staged implementation and its previous source hashes are retained.
"""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gen
import numpy as np
import pymatching
import pytest
import stim

from cultiv.direct_graft_escape import DirectGraftEscapeSampler, make_direct_graft_escape
from cultiv._construction._anchored_graft import input_channel_certificate
from cultiv._construction._color_code import make_color_code
from cultiv._construction._simultaneous_three_boundary import candidates, simultaneous_example
from cultiv._construction._surface_code import make_surface_code
from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
from cultiv._decoding._desaturation_sampler import _DemError
from cultiv._decoding._shared_qubit_sampler import _ic_measurement_count, _split_tick_index
from test_current_escape_audit import check_css, strip_coords
from test_current_escape_continuity import projected_dem


def write(name, row):
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/(name+'.json')).write_text(json.dumps(row,indent=2)+'\n')


@lru_cache(None)
def full_channel(D):
    e=simultaneous_example(D)
    c=e.circuit.flattened()
    split=_split_tick_index(c,_ic_measurement_count(e.ic_chunks))
    bare=stim.Circuit();terminal=False
    for inst in c[split+1:]:
        if inst.name=='MPP':terminal=True
        if terminal or inst.name in ('DETECTOR','OBSERVABLE_INCLUDE','SHIFT_COORDS','QUBIT_COORDS'):continue
        bare.append(inst)
    q2i={complex(*p[:2]):i for i,p in c.get_final_qubit_coordinates().items()}
    seed=make_color_code(3,obs_location='all').with_transformed_coords(e.frame)
    _,final,_,_=candidates(D)
    harness=SimpleNamespace(initial=seed,fixed=final.fixed,data=tuple(seed.data_set),frame=e.frame)
    cert=input_channel_certificate(harness,gen.Chunk(circuit=bare,q2i=q2i,flows=[]),initialization={})
    assert cert['quantum_channel_preserved']
    return cert


@pytest.mark.parametrize('D',[15,19,23])
@pytest.mark.parametrize('turn',range(4))
def test_simultaneous_structure_and_whole_channel(D,turn):
    e=simultaneous_example(D,turn)
    c,f,_,cert=candidates(D)
    assert cert['three_interface_witness_passed']
    grown=check_css(c.all_checks);final=check_css(e.final_checks)
    assert e.target==make_surface_code(D,D)
    assert set(e.physical_parts)=={'growth','idle','transition','final_idle'}
    assert strip_coords(e.circuit)==strip_coords(simultaneous_example(D).circuit)
    for b in 'XZ':
        assert all(sum(bb==b and q in qs for bb,qs in f.all_checks)<=2 for q in f.data)
    seed=make_color_code(3,obs_location='all').with_transformed_coords(e.frame)
    # The six-body THIRD interface really appears in the FIRST growth round.
    third=gen.PauliMap(zs=[e.frame(q) for q in (1+1j,2+1j,2+3j,3+2j,2j,1+3j)])
    assert any(flow.end==third for flow in e.physical_parts['growth'].flows)
    for part in e.physical_parts.values():
        part.verify()
        i2q={i:q for q,i in part.q2i.items()}
        busy=set()
        for inst in part.circuit.flattened():
            assert inst.name not in ('MPP','SWAP','ISWAP')
            if inst.name=='TICK':busy.clear()
            if inst.name in ('R','RX','RY','RZ'):
                assert not {i2q[t.value] for t in inst.targets_copy()} & seed.data_set
            if inst.name=='CX':
                ts=inst.targets_copy()
                for a,b in zip(ts[::2],ts[1::2]):
                    assert a.value not in busy and b.value not in busy
                    busy.update((a.value,b.value))
                    assert abs(i2q[a.value]-i2q[b.value])==1
    e.circuit.detector_error_model(allow_gauge_detectors=False)
    det,obs=e.circuit.compile_detector_sampler(seed=20261125).sample(256,separate_observables=True)
    assert not det.any() and not obs.any()
    channel=full_channel(D)
    write(f'simultaneous_structure_D{D}_r{turn}',dict(
        D=D,turn=turn,functional_checks_passed=True,fault_protection_accepted=False,
        grown=grown,final=final,all_three_interfaces_in_first_growth=True,
        full_xyz_channel=channel,ideal_shots=256,ideal_detector_flips=int(det.sum()),
        ideal_logical_flips=int(obs.sum()),ticks=e.circuit.num_ticks,qubits=e.circuit.num_qubits,
        circuit_sha256=hashlib.sha256(str(e.circuit).encode()).hexdigest()))


@pytest.mark.parametrize('D',[15,19,23])
def test_simultaneous_decoder_and_record_remaining_fault_weakness(D):
    e=simultaneous_example(D)
    noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(e.circuit)
    decoder=AnchoredDesaturationDecoder(noisy)
    assert isinstance(decoder.compiled.gap_decoder,pymatching.Matching)
    faults=[_DemError.from_error_instruction(i) for i in decoder.dem.flattened() if i.type=='error']
    seen={};collisions=[];errors=kept=0
    for f in faults:
        if f.det_set in seen and seen[f.det_set]!=f.obs_mask:
            collisions.append(dict(detectors=sorted(f.det_set),
                postselection_would_reject_either_single=bool(f.det_set & decoder.compiled.postselected_detectors)))
        seen[f.det_set]=f.obs_mask
    undetected=sum(not f.det_set and bool(f.obs_mask) for f in faults)
    for start in range(0,len(faults),1024):
        batch=faults[start:start+1024]
        dets=np.zeros((len(batch),decoder.dem.num_detectors),dtype=np.bool_)
        for i,f in enumerate(batch):dets[i,list(f.det_set)]=True
        keep,pred,gaps=decoder.decode(dets)
        assert np.isfinite(gaps[keep]).all()
        actual=np.array([bool(f.obs_mask) for f in batch])
        errors+=int(np.count_nonzero(pred[keep]^actual[keep]));kept+=int(keep.sum())
    det,obs=noisy.compile_detector_sampler(seed=20261125).sample(4096,separate_observables=True)
    keep,pred,gaps=decoder.decode(det)
    assert np.isfinite(gaps[keep]).all()
    row=dict(D=D,single_dem_terms=len(faults),surviving=kept,misdecoded=errors,
        undetected_single_logicals=undetected,opposite_single_syndrome_collisions=collisions,
        doublets=decoder.num_doublets,finite_kept_gaps=True,
        stochastic_shots=4096,stochastic_kept=int(keep.sum()),
        stochastic_logical_errors=int(np.count_nonzero(pred[keep]^obs[keep,0])),
        fault_protection_gate_passed=not(errors or undetected or collisions),
        circuit_sha256=hashlib.sha256(str(e.circuit).encode()).hexdigest())
    write(f'simultaneous_faults_D{D}',row)
    # Functional decoding checks, expressly NOT acceptance of two-fault safety.
    assert errors==undetected==0
    assert collisions and not row['fault_protection_gate_passed']


def test_actual_multiplexing_with_experimental_interior():
    def factory(**kwargs):
        if kwargs['kind']=='interior':
            return simultaneous_example(kwargs['dsurface'],kwargs['quarter_turns'])
        return make_direct_graft_escape(**kwargs)
    # Test-only injection of this branch. The real sampling/selection/record
    # continuation and decoding code is unchanged. The patch is then restored.
    with patch('cultiv.direct_graft_escape.make_direct_graft_escape',side_effect=factory):
        sampler=DirectGraftEscapeSampler(noise_strength=.0001,seed=20261125)
    batch=sampler.sample_batch(2048)
    rows=[]
    for site,kind in enumerate(('corner','edge','interior-simultaneous')):
        chosen=batch.winners==site;kept=chosen & batch.kept
        assert chosen.any() and kept.any()
        assert np.all(batch.passed[site,chosen])
        assert np.isfinite(batch.gaps[kept]).all()
        branch=sampler.branches.branch(site)
        selected=list(sampler.ic_detectors[site])+list(range(sampler.num_ic_detectors,branch.num_detectors))
        actual=projected_dem(branch,selected)
        single=sampler.branches.single_circuits[site]
        expected=projected_dem(single,range(single.num_detectors))
        assert actual.keys()==expected.keys()
        delta=max(abs(actual[k]-expected[k]) for k in actual)
        assert delta<1e-12
        rows.append(dict(kind=kind,selected=int(chosen.sum()),kept=int(kept.sum()),
            errors=int(batch.errors[kept].sum()),gap20_kept=int((kept & (batch.gaps>=20)).sum()),
            standalone_dem_max_difference=delta))
    write('simultaneous_multiplexing',dict(shots=2048,noise=.0001,rows=rows,
        statistical_performance_claim=False,default_factory_unchanged=True))


def test_previous_staged_sources_and_circuit_are_unchanged():
    root=Path(__file__).resolve().parents[1]
    old=json.loads((root/'code/docs/current_escape_audit_20261125.json').read_text())
    for path,expected in old['source_sha256'].items():
        assert hashlib.sha256((root/path).read_bytes()).hexdigest()==expected,path
    current=make_direct_graft_escape(kind='interior')
    assert hashlib.sha256(str(current.circuit).encode()).hexdigest()== \
        '36d4fdb10f4de638078ad459129a3e8d32b4dae2b2c9baa95e71048ec8be264e'
    write('simultaneous_default_preserved',dict(
        all_previous_source_hashes_unchanged=True,source_count=len(old['source_sha256']),
        staged_default_circuit_unchanged=True))
