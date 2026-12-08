"""Audit the CURRENT public defaults for corner, edge, and three-sided interior.

Uses actual circuit operations, not only factory metadata or old halo reports.
Does not modify scientific constructions, decoder rules, or existing results.
"""
import hashlib
import json
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pymatching
import pytest
import stim
import gen

from cultiv.direct_graft_escape import make_direct_graft_escape, DirectGraftEscapeSampler
from cultiv._construction._anchored_graft import _rank, input_channel_certificate
from cultiv._construction._color_code import make_color_code
from cultiv._construction._direct_graft import load_direct_graft_candidate
from cultiv._construction._interior_three_boundary import load_three_boundary_candidate
from cultiv._construction._positioned_escape import SiteFrame, make_positioned_escape
from cultiv._construction._surface_code import make_surface_code
from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
from cultiv._decoding._desaturation_sampler import _DemError
from cultiv._decoding._shared_qubit_sampler import _ic_measurement_count, _split_tick_index

KINDS=('corner','edge','interior')
SIZES=(15,19,23)


def write(name,row):
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/(name+'.json')).write_text(json.dumps(row,indent=2)+'\n')


def circuit_hash(c):
    return hashlib.sha256(str(c).encode()).hexdigest()


def strip_coords(c):
    result=stim.Circuit()
    for inst in c.flattened():
        if inst.name not in ('QUBIT_COORDS','DETECTOR','SHIFT_COORDS'):
            result.append(inst)
    return result


def check_css(checks):
    checks=[(b,frozenset(qs)) for b,qs in checks if qs]
    data=set().union(*(qs for b,qs in checks))
    qi={q:i for i,q in enumerate(sorted(data,key=lambda q:(q.real,q.imag)))}
    rows={b:[sum(1<<qi[q] for q in qs) for bb,qs in checks if bb==b] for b in 'XZ'}
    conflicts=sum((a&b).bit_count()%2 for a in rows['X'] for b in rows['Z'])
    k=len(data)-_rank(rows['X'])-_rank(rows['Z'])
    assert conflicts==0
    assert k==1
    return dict(data=len(data),checks=len(checks),encoded_qubits=k,
                anticommuting_pairs=conflicts,
                weight_histogram=dict(sorted(Counter(len(qs) for b,qs in checks).items())))


def physical_chunks(chunks):
    for c in chunks:
        if isinstance(c,gen.ChunkLoop):
            if c.repetitions:
                yield from physical_chunks(c.chunks)
        elif isinstance(c,gen.Chunk):
            yield c


@lru_cache(None)
def codes(kind,D):
    if kind=='corner':
        ref=make_positioned_escape(dcolor=3,dsurface=D,frame=SiteFrame(),
                                  r_growing=3,r_end=2)
        return ref.hybrid_code,ref.final_code
    if kind=='edge':
        from cultiv._construction._direct_graft import ablate_reference_graft
        c,_=load_direct_graft_candidate('edge',halo=True,dsurface=D)
        return c.fixed,ablate_reference_graft(c).fixed
    c,f,_,_=load_three_boundary_candidate(dsurface=D)
    return c.fixed,f.fixed


@pytest.mark.parametrize('D',SIZES)
@pytest.mark.parametrize('kind',KINDS)
@pytest.mark.parametrize('turn',range(4))
def test_current_physical_structure(D,kind,turn):
    e=make_direct_graft_escape(kind=kind,dsurface=D,quarter_turns=turn)
    base=make_direct_graft_escape(kind=kind,dsurface=D)
    expected_variant='three-sided' if kind=='interior' else 'halo'
    assert e.metadata['variant']==expected_variant
    assert e.target==make_surface_code(D,D)
    assert strip_coords(e.circuit)==strip_coords(base.circuit)
    seed=make_color_code(3,obs_location='all').with_transformed_coords(e.frame)
    c=e.circuit.flattened()
    coords={i:complex(*p[:2]) for i,p in c.get_final_qubit_coordinates().items()}
    terminal=False;busy=set();cx_count=0
    for inst in c:
        if inst.name=='MPP':terminal=True
        if terminal:
            assert inst.name in ('MPP','DETECTOR','OBSERVABLE_INCLUDE','QUBIT_COORDS','SHIFT_COORDS','TICK')
        if inst.name=='TICK':busy.clear()
        if inst.name=='CX':
            targets=inst.targets_copy()
            for a,b in zip(targets[::2],targets[1::2]):
                assert a.is_qubit_target and b.is_qubit_target
                assert a.value!=b.value
                assert a.value not in busy and b.value not in busy
                busy.update((a.value,b.value))
                assert abs(coords[a.value]-coords[b.value])==1
                cx_count+=1
        assert inst.name not in ('SWAP','ISWAP')
    if kind=='corner':
        ref=make_positioned_escape(dcolor=3,dsurface=D,frame=e.frame,
                                  r_growing=3,r_end=2)
        # Public wrapping transforms an already compiled reference. A raw
        # transformed-chunk recompilation can renumber wires and leaves empty
        # detector coordinate lists unchanged. Compare the entire reference
        # circuit in the same coordinate convention, including its records.
        canonical_ref=make_positioned_escape(dcolor=3,dsurface=D,frame=SiteFrame(),
                                            r_growing=3,r_end=2)
        # Keep the same arithmetic order for fractional detector centroids:
        # origin + axis*q and center + axis*(q-center) can differ by one ULP.
        expected=gen.stim_circuit_with_transformed_coords(canonical_ref.connected_circuit(),
            lambda q:(D-1)+1j**turn*(q-(D-1)))
        assert e.circuit==expected
        chunks=list(physical_chunks(ref.escape_chunks))
        grown=check_css((t.basis,t.data_set) for t in ref.hybrid_code.tiles)
    else:
        chunks=list(e.physical_parts.values())
        stage_name='third_attachment' if kind=='interior' else 'growth'
        grown=check_css((next(iter(set(f.end.values()))),frozenset(f.end.keys()))
            for f in e.physical_parts[stage_name].flows if f.end and f.obs_key is None)
        assert all(e.metadata['input_channel'][b]['preserved'] for b in 'XYZ')
    for chunk in chunks:
        chunk.verify()
        i2q={i:q for q,i in chunk.q2i.items()}
        for inst in chunk.circuit.flattened():
            assert inst.name!='MPP'
            if inst.name in ('R','RX','RY','RZ'):
                assert not {i2q[t.value] for t in inst.targets_copy()} & seed.data_set
    final=check_css(e.final_checks)
    for basis in 'XZ':
        for q in {q for _,qs in e.final_checks for q in qs}:
            assert sum(b==basis and q in qs for b,qs in e.final_checks)<=2
    if kind=='interior':
        cert=e.metadata['interfaces_in_canonical_frame']
        assert cert['three_interface_witness_passed']
        assert not cert['third_added_data_is_pure_tensor_factor']
        assert not cert['extension_parities']['Z']['exterior_parity_is_stabilizer']
        assert e.metadata['third_attachment_channel']['quantum_channel_preserved']
        assert e.metadata['ablation_channel']['quantum_channel_preserved']
        assert not e.metadata['third_attachment_channel']['removed_data']
        third=gen.PauliMap(zs=[e.frame(q) for q in (1+1j,2+1j,2+3j,3+2j,2j,1+3j)])
        assert any(f.end==third for f in e.physical_parts['third_attachment'].flows)
    c.detector_error_model(allow_gauge_detectors=False)
    det,obs=c.compile_detector_sampler(seed=20261125).sample(256,separate_observables=True)
    assert not det.any() and not obs.any()
    write(f'current_structure_{kind}_D{D}_r{turn}',dict(
        kind=kind,D=D,turn=turn,variant=expected_variant,passed=True,
        circuit_sha256=circuit_hash(e.circuit),grown=grown,final=final,
        nearest_neighbor_CX=True,no_two_CX_share_qubit_in_tick=True,
        escape_never_resets_seed=True,intermediate_MPP=False,
        rotation_preserves_operation_sequence=True,ideal_shots=256,
        ideal_detector_flips=int(det.sum()),ideal_logical_flips=int(obs.sum()),
        qubits=c.num_qubits,ticks=c.num_ticks,cx_count=cx_count))


@pytest.mark.parametrize('D',SIZES)
@pytest.mark.parametrize('kind',KINDS)
def test_complete_escape_preserves_xyz_logical_channel(D,kind):
    e=make_direct_graft_escape(kind=kind,dsurface=D)
    connected=e.circuit.flattened()
    n=_ic_measurement_count(e.ic_chunks)
    split=_split_tick_index(connected,n)
    # Test exactly the complete physical Escape after the IC boundary.
    # Terminal MPPs are output diagnostics, excluded from the quantum channel.
    bare=stim.Circuit();terminal=False
    for inst in connected[split+1:]:
        if inst.name=='MPP':terminal=True
        if terminal or inst.name in ('DETECTOR','OBSERVABLE_INCLUDE','QUBIT_COORDS','SHIFT_COORDS'):
            continue
        assert all(not t.is_measurement_record_target for t in inst.targets_copy())
        bare.append(inst)
    q2i={complex(*p[:2]):i for i,p in connected.get_final_qubit_coordinates().items()}
    seed=make_color_code(3,obs_location='all').with_transformed_coords(e.frame)
    _,final=codes(kind,D)
    # No additional data preparation is added by the harness: the tested
    # Escape itself must prepare its data and preserve arbitrary encoded input.
    harness=SimpleNamespace(initial=seed,fixed=final,data=tuple(seed.data_set),frame=e.frame)
    chunk=gen.Chunk(circuit=bare,q2i=q2i,flows=[])
    cert=input_channel_certificate(harness,chunk,initialization={})
    write(f'current_channel_{kind}_D{D}',dict(kind=kind,D=D,certificate=cert,
        scope='all physical Escape operations from IC boundary through final measured round',
        artificial_input_constraints='MPP of initial code stabilizers in verification harness only',
        added_preparations_in_harness=False,circuit_sha256=circuit_hash(e.circuit)))
    assert cert['quantum_channel_preserved']


@pytest.mark.parametrize('D',SIZES)
@pytest.mark.parametrize('kind',KINDS)
def test_current_default_single_error_decode(D,kind):
    e=make_direct_graft_escape(kind=kind,dsurface=D)
    noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(e.circuit)
    decoder=AnchoredDesaturationDecoder(noisy)
    assert isinstance(decoder.compiled.gap_decoder,pymatching.Matching)
    assert decoder.num_doublets>0
    faults=[_DemError.from_error_instruction(i) for i in decoder.dem.flattened() if i.type=='error']
    errors=kept=undetected=collisions=0
    seen={}
    for f in faults:
        if f.det_set in seen and seen[f.det_set]!=f.obs_mask:
            collisions+=1
        seen[f.det_set]=f.obs_mask
    for start in range(0,len(faults),1024):
        batch=faults[start:start+1024]
        dets=np.zeros((len(batch),decoder.dem.num_detectors),dtype=np.bool_)
        for i,f in enumerate(batch):dets[i,list(f.det_set)]=True
        keep,pred,gaps=decoder.decode(dets)
        assert np.isfinite(gaps[keep]).all()
        actual=np.array([bool(f.obs_mask) for f in batch])
        errors+=int(np.count_nonzero(pred[keep]^actual[keep]))
        kept+=int(keep.sum())
        undetected+=sum(not f.det_set and bool(f.obs_mask) for f in batch)
    write(f'current_faults_{kind}_D{D}',dict(kind=kind,D=D,
        circuit_sha256=circuit_hash(e.circuit),single_dem_terms=len(faults),
        kept=kept,postselected_out=len(faults)-kept,misdecoded=errors,
        undetected_logicals=undetected,opposite_single_term_collisions=collisions,
        doublets=decoder.num_doublets,finite_kept_gaps=True,
        actual_MWPM_type=type(decoder.compiled.gap_decoder).__name__,
        scope='all single DEM terms, not an exhaustive multiple-fault distance proof'))
    assert errors==undetected==collisions==0


@pytest.mark.parametrize('noise',[0,.0001])
def test_current_actual_multiplexing_by_branch(noise):
    sampler=DirectGraftEscapeSampler(noise_strength=noise,seed=20261125)
    batch=sampler.sample_batch(2048)
    for i,winner in enumerate(batch.winners):
        if winner>=0:assert batch.passed[winner,i]
        else:assert not batch.passed[:,i].any()
    rows=[]
    for site,kind in enumerate(KINDS):
        chosen=batch.winners==site
        kept=chosen & batch.kept
        assert chosen.any() and kept.any()
        if noise:
            decoder=sampler.decoders[site]
            assert isinstance(decoder.compiled.gap_decoder,pymatching.Matching)
            assert np.isfinite(batch.gaps[kept]).all()
        rows.append(dict(kind=kind,selected=int(chosen.sum()),kept=int(kept.sum()),
            logical_errors=int(batch.errors[kept].sum()),
            gap20_kept=int((kept & (batch.gaps>=20)).sum()),
            doublets=sampler.decoders[site].num_doublets if noise else None))
    if not noise:
        assert batch.kept.all() and not batch.errors.any()
    write(f'current_multiplexing_p{noise}',dict(shots=2048,seed=20261125,noise=noise,
        rows=rows,all_ic_failed=int((batch.winners<0).sum()),qubits=sampler.num_qubits,
        scope='actual selection and state/record continuity; finite-sample function check'))

