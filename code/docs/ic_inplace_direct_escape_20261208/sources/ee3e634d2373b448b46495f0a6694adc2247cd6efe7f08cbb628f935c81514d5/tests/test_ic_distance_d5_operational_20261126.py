"""Actual d5 IC -> same-site Escape, after explicit reference-k=2 approval."""
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pytest
import stim
from cultiv import ic_distance_comparison as cmp
from cultiv.ic_operational_comparison import (
    build_candidate,candidate_isometry,pack_examples,sampler_for_examples,
)
from test_current_escape_continuity import projected_dem
from test_repaired_capacity_experiment import check_parallel_prefix

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'code/docs/ic_distance_comparison_20261126'
SHOTS=10000


@pytest.mark.parametrize('D',[15,19,23])
def test_d5_actual_operational_probability(D):
    start=time.monotonic()
    recipe=next(r for r in json.loads((OUT/'d5_same_hardware_graft_search.json').read_text())
        if r['origin_xy']==[4,0])
    audit_name='d5_first_graft_audit.json' if D==15 else f'd5_first_graft_D{D}_audit.json'
    audit=json.loads((OUT/audit_name).read_text())
    assert audit['physical_and_single_fault_gates_passed']
    assert audit['complete_channel']['quantum_channel_preserved']
    base,_,_=build_candidate(recipe,D,diagnose_reference_auxiliary_logical=True)
    assert hashlib.sha256(str(base.circuit.flattened()).encode()).hexdigest()==audit['circuit_sha256']
    examples,packing=pack_examples([candidate_isometry(base,turn=t,reflected=r)
        for r in (False,True) for t in range(4)],D)
    return run_experiment(D,examples,packing,stem=f'd5_D{D}_operational',
        capacity_scope='maximum over isometries of audited origin-4 d5 graft; not over every new graft')


def run_experiment(D,examples,packing,*,stem,capacity_scope):
    start=time.monotonic()
    row=dict(d=5,D=D,parallel_ICs=len(examples),shots=0,planned_shots=SHOTS,
        seed=202611265000+D+(2000 if 'final' in stem else 1000 if 'best' in stem else 0),p=.0001,gap_threshold=20,packing=packing,
        approved_reference_final_encoded_qubits=2,target_logical_XYZ_preserved=True,
        capacity_scope=capacity_scope,
        winner='uniform among actual passing ICs; one Escape attempt; no retry',
        simulation='Clifford/Y proxy',loser_reset='ideal zero-duration',crosstalk=False,
        physical_rounds=dict(growth=5,final=2),third_interface_verified=False)
    def save():
        text=json.dumps(row,indent=2)+'\n'
        (OUT/f'{stem}.json').write_text(text)
        (Path(os.environ['COLLAB_METRICS_FILE']).parent/f'{stem}.json').write_text(text)
    save()
    ideal=sampler_for_examples(examples,D,noise_strength=0,seed=row['seed'])
    checks=check_parallel_prefix(ideal)
    batch=ideal.sample_batch(128)
    assert batch.kept.all() and not batch.errors.any()
    for site in range(len(examples)):
        det,obs=ideal.branches.branch(site).compile_detector_sampler(seed=900+site).sample(
            16,separate_observables=True)
        assert not det.any() and not obs.any()
    row['ideal_trials']=128;row['physical_prefix_checks']=checks;save()
    sampler=sampler_for_examples(examples,D,seed=row['seed'])
    assert sampler.branches.allocation==cmp.existing_allocation(D)
    row['continuity']=[]
    for site,circuit in enumerate(sampler.branches.single_circuits):
        branch=sampler.branches.branch(site)
        selected=list(sampler.ic_detectors[site])+list(range(sampler.num_ic_detectors,branch.num_detectors))
        actual=projected_dem(branch,selected)
        expected=projected_dem(circuit,range(circuit.num_detectors))
        assert actual.keys()==expected.keys()
        delta=max((abs(actual[k]-expected[k]) for k in actual),default=0.)
        assert delta<1e-12
        row['continuity'].append(dict(site=site,branch_DEM_matches_standalone=True,max_probability_difference=delta))
    row.update(allocation_qubits=len(sampler.branches.allocation),
        single_hashes=[hashlib.sha256(str(c).encode()).hexdigest() for c in sampler.branches.single_circuits],
        prefix_sha256=hashlib.sha256(str(sampler.branches.prefix).encode()).hexdigest())
    save()
    accepted=[];errors=[];gaps=[];winners=[];passes=[]
    for _ in range(SHOTS//500):
        batch=sampler.sample_batch(500)
        assert np.isfinite(batch.gaps[batch.kept]).all()
        assert np.array_equal(batch.winners>=0,batch.passed.any(axis=0))
        for i,w in enumerate(batch.winners):
            if w>=0:assert batch.passed[w,i]
        accepted.extend(batch.kept.tolist());errors.extend(batch.errors.tolist())
        gaps.extend(batch.gaps.tolist());winners.extend(batch.winners.tolist())
        passes.append(batch.passed)
        ok=np.array(accepted)&(np.array(gaps)>=20)
        row.update(shots=len(accepted),at_least_one_IC_passed=sum(w>=0 for w in winners),
            gap20_accepted=int(ok.sum()),gap20_errors=int((ok&np.array(errors)).sum()),
            probability=float(ok.mean()),wilson95=cmp.wilson(int(ok.sum()),len(ok)),
            seconds=time.monotonic()-start)
        save()
    np.savez_compressed(OUT/f'{stem}_shots.npz',
        kept=np.array(accepted),errors=np.array(errors),gaps=np.array(gaps),
        winners=np.array(winners),passes=np.concatenate(passes,axis=1))
    row['by_site']=[]
    for site,e in enumerate(examples):
        mask=np.array(winners)==site
        row['by_site'].append(dict(origin_xy=[e.frame.origin.real,e.frame.origin.imag],
            turn=e.metadata['turn'],reflected=e.metadata['reflected'],chosen=int(mask.sum()),
            accepted=int((mask&ok).sum()),errors=int((mask&ok&np.array(errors)).sum())))
    row['completed']=True
    row['seconds']=time.monotonic()-start
    save()
    return row

