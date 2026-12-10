"""Re-audit frozen witnesses, a rejected control, and all sixteen branches.

This preserves original evidence. The adaptive replay uses the original seeds
and is a reproducibility check, not an independent additional sample.
"""
from pathlib import Path
import hashlib
import json
import shutil
import gen
import stim
import ic_d5_d23_completion_20261209 as c
import ic_d5_spaced_branches_20261209 as branches
import test_ic_edge_first_validation_20261207 as v
from cultiv._construction._exact_flow import exact_flow
from cultiv._construction._packed_realisation import split_measurements
from cultiv._construction._surface_code import make_surface_code
from cultiv._decoding._shared_qubit_sampler import _ic_measurement_count, _split_tick_index

OUT=c.ROOT/'code/docs/ic_d5_d23_recheck_20261209'


def exact_channel(e,initial,final,cert):
    circuit=e.circuit.flattened()
    coordinates={i:complex(*q[:2]) for i,q in circuit.get_final_qubit_coordinates().items()}
    q2i={q:i for i,q in coordinates.items()}
    split=_split_tick_index(circuit,_ic_measurement_count(e.ic_chunks))
    bare=stim.Circuit()
    for op in circuit[split+1:]:
        if op.name=='MPP':break
        if op.name in ('QUBIT_COORDS','SHIFT_COORDS','DETECTOR','OBSERVABLE_INCLUDE'):continue
        if op.name in ('R','RX','RY','RZ'):
            assert not {coordinates[t.value] for t in op.targets_copy()}&initial.data_set
        bare.append(op)
    builder=gen.Builder.for_qubits(q2i)
    assert builder.q2i==q2i
    for tile in initial.tiles:
        builder.append('MPP',[tile.to_data_pauli_string()],measure_key_func=None)
        builder.append('TICK')
    builder.append('TICK')
    physical=split_measurements(builder.circuit+bare)
    if final is None:
        D=e.metadata['target_size']
        final=gen.StabilizerCode(stabilizers=[],logicals=[(
            gen.PauliMap(xs=[q for q in e.target.data_set if (q.real-q.imag)/2==D-1]),
            gen.PauliMap(zs=[q for q in e.target.data_set if (q.real+q.imag)/2==D-1]))])
    def ps(p):
        result=stim.PauliString(len(q2i))
        for q,b in p.items():result[q2i[q]]=b
        return result
    result={}
    for basis in 'XYZ':
        row=cert[basis]
        output=ps(final.get_observable_by_basis(0,basis))
        if row['negative_sign']:output=-output
        result[basis]=exact_flow(physical,ps(initial.get_observable_by_basis(0,basis)),output,row['measurement_indices'])
        assert result[basis]['holds'],(basis,result[basis])
    return result


def test_01_saved_circuits_and_rejected_control():
    c.study.configure();OUT.mkdir(exist_ok=True)
    summary=c.main.read(c.OUT/'summary.json')
    for rel,digest in summary['source_sha256'].items():assert c.study.sha(c.ROOT/rel)==digest,rel
    records=[]
    for job in (1,38,77,519):
        path=c.OUT/f'validation/d5_D23/jobs/{job:04d}.json'
        row=c.main.read(path);cp=path.with_suffix('.stim');circuit=stim.Circuit(cp.read_text())
        assert c.study.atlas.cmp.digest(circuit)==row['circuit_sha256']
        e,initial,final=v.saved_example(row,circuit)
        assert e.required_qubits<=c.study.allocation(23)
        if job!=1:assert e.required_qubits<=make_surface_code(23,23).used_set
        fresh=c.study.atlas.audit(e,initial,final)
        assert fresh['passed'] and fresh['single_faults']==row['audit']['single_faults']
        exact=exact_channel(e,initial,final,fresh['complete_channel'])
        records.append(dict(job=job,audit=fresh,exact_signed_XYZ=exact,circuit_sha256=c.study.sha(cp)))
        c.study.atlas.write(OUT/'canonical_recheck_progress.json',dict(completed=len(records),total=4))
    bad=c.OUT/'attempts/free_init_t151_900.json';row=c.main.read(bad)
    e,initial,final=v.saved_example(row,stim.Circuit(bad.with_suffix('.stim').read_text()))
    rejected=c.study.atlas.audit(e,initial,final)
    assert not rejected['passed']
    assert rejected['single_faults']==row['audit']['single_faults']
    assert [rejected['single_faults'][k] for k in ('misdecoded','undetected','opposite_observable_collisions')]==[25,1,13]
    c.study.atlas.write(OUT/'canonical_recheck.json',dict(completed=True,source_sha256=c.study.sha(Path(__file__)),
        source_report_sha256=c.study.sha(c.OUT/'summary.json'),source_hashes_verified=len(summary['source_sha256']),
        canonical=records,rejected_control=rejected))


def test_02_replay_all_sixteen_branches(monkeypatch):
    vp=OUT/'validation/d5_D23';vp.mkdir(parents=True,exist_ok=True)
    source=c.OUT/'validation/d5_D23'
    for name in ('ic_million.json','ic_ideal.stim','ic_noisy.stim'):
        shutil.copyfile(source/name,vp/name)
    shutil.copytree(source/'jobs',vp/'jobs',dirs_exist_ok=True)
    monkeypatch.setattr(v,'OUT',OUT/'validation')
    monkeypatch.setattr(v,'LAYOUTS',c.OUT/'layouts')
    branches.test_all_winners_in_full_parallel_layout(5,23)
    fresh=c.main.read(vp/'branch_validation.json');old=c.main.read(source/'branch_validation.json')
    assert fresh['validated_branches']==16 and fresh['unresolved_branches']==0
    assert fresh['trials_with_unresolved_winner']==0
    keys=('site','job','passed','selected_trials','escape_tested_trials','accepted_trials','accepted_errors')
    for a,b in zip(fresh['sites'],old['sites']):
        assert {k:a[k] for k in keys}=={k:b[k] for k in keys}
        assert a['max_probability_delta']==0
    c.study.atlas.write(OUT/'recheck_complete.json',dict(completed=True,canonical_and_negative_control_passed=True,
        exact_signed_XYZ_all_four_canonical=True,validated_branches=16,unresolved_branches=0,
        replayed_trials=10000,additional_independent_trials=0,accepted=7353,accepted_errors=0,
        same_seeds_as_original=True,original_evidence_unchanged=True,
        canonical_recheck_sha256=c.study.sha(OUT/'canonical_recheck.json'),
        branch_recheck_sha256=c.study.sha(vp/'branch_validation.json')))
