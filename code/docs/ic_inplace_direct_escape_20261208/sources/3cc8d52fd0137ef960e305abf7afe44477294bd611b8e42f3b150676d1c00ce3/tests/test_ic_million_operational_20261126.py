"""Six million fresh adaptive IC -> Escape trials, with frozen audited layouts.

Run individual parameterized cases through ./collab.sh check. Child processes
only parallelize independent Monte Carlo shots of the unchanged sampler.
"""
import hashlib
import itertools
import json
import multiprocessing
import os
from pathlib import Path
import platform
import time

import numpy as np
import pytest
import stim

from cultiv import ic_distance_comparison as cmp
from cultiv.direct_graft_escape import DirectGraftEscapeSampler
from cultiv.ic_operational_comparison import build_candidate, candidate_isometry, sampler_for_examples
from cultiv._construction._positioned_escape import _chunk_qubits


ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT/'code/docs/ic_distance_comparison_20261126'
OUT = ROOT/'code/docs/ic_million_operational_20261126'
SITES = tuple(itertools.product(('corner','edge','interior'),range(4)))
SHARDS = 20
SHOTS_PER_SHARD = 50_000
BATCH = 2048
WORKERS = 4
_SAMPLER = None
_CONTRACT = None
_CASE_DIR = None


def digest_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def source_hashes():
    paths = sorted((ROOT/'code/src').rglob('*.py')) + sorted((ROOT/'code/src').rglob('*.json'))
    paths.append(Path(__file__))
    return {str(p.relative_to(ROOT)):digest_file(p) for p in paths}


def prepare(d,D,seed):
    evidence = {}
    def read(path):
        evidence[str(path.relative_to(ROOT))] = digest_file(path)
        return json.loads(path.read_text())
    if d == 3:
        packing = next(r for r in read(OLD/'d3_audited_isometry_capacity.json') if r['D']==D)
        prior = read(OLD/f'd3_D{D}_operational.json')
        assert packing['optimal'] and packing['maximum_in_this_family']==12
        sampler = DirectGraftEscapeSampler(sites=SITES,dsurface=D,noise_strength=1e-4,
                                           seed=seed,batch_size=BATCH)
        site_labels = [dict(kind=k,turn=t) for k,t in SITES]
        for kind in ('corner','edge','interior'):
            p = ROOT/f'code/docs/escape_postselection_fix_20261125/baseline/{kind}_D{D}.stim'
            evidence[str(p.relative_to(ROOT))] = digest_file(p)
    else:
        packing = read(OLD/f'd5_D{D}_{"expanded" if D==15 else "final"}_packing.json')
        prior = read(OLD/f'd5_D{D}_{"best" if D==15 else "final"}_operational.json')
        original = read(OLD/'d5_same_hardware_graft_search.json')[0]
        extended = read(OLD/'d5_extended_graft_search.json')
        large = read(OLD/'d5_larger_hardware_graft_search.json')
        recipes = {'d5_first_graft':original}
        recipes.update({f'd5_extended_{i}':r for i,r in enumerate(extended)})
        recipes.update({f'd5_large_{i}':r for i,r in enumerate(large)})
        assert packing['optimal'] and packing['maximum_in_this_family']=={15:4,19:8,23:9}[D]
        selected = [packing['candidates'][j] for j in packing['selected']]
        canonical = {}
        for name in dict.fromkeys(r['name'] for r in selected):
            audit = read(ROOT/packing['audits'][name])
            assert audit['physical_and_single_fault_gates_passed']
            assert audit['complete_channel']['quantum_channel_preserved']
            base,_,_ = build_candidate(recipes[name],D,diagnose_reference_auxiliary_logical=True)
            assert cmp.digest(base.circuit.flattened())==audit['circuit_sha256']
            canonical[name] = base
        examples = [candidate_isometry(canonical[r['name']],turn=r['turn'],reflected=r['reflected'])
                    for r in selected]
        sampler = sampler_for_examples(examples,D,seed=seed,batch_size=BATCH)
        site_labels = [{k:r[k] for k in ('name','turn','reflected')} for r in selected]
    assert sampler.branches.allocation==cmp.existing_allocation(D)
    assert sampler.num_sites==packing['maximum_in_this_family']
    prefix_digest = cmp.digest(sampler.branches.prefix)
    singles = [cmp.digest(c) for c in sampler.branches.single_circuits]
    # This ties all previous physical, channel and branch-continuity audits
    # to exactly the circuits used by the new adaptive execution.
    assert prefix_digest==prior['prefix_sha256']
    assert singles==prior['single_hashes']
    occupied = set()
    layout = []
    expected_supports = {frozenset(complex(*q) for q in packing['candidates'][j]['support'])
                         for j in packing['selected']}
    for i,e in enumerate(sampler.examples):
        support = _chunk_qubits(e.ic_chunks)
        assert not occupied & support
        assert support<=sampler.branches.allocation
        assert support in expected_supports
        assert e.required_qubits<=sampler.branches.allocation
        occupied.update(support)
        layout.append(dict(site=i,**site_labels[i],origin_xy=[e.frame.origin.real,e.frame.origin.imag],
                           support_xy=cmp.xy(support)))
    assert len(layout)==len(expected_supports)
    return sampler,dict(packing=packing,layout=layout,evidence_sha256=evidence,
                        prefix_sha256=prefix_digest,single_hashes=singles,
                        circuit_identity_matches_prior_audited_experiment=True)


def summarize(kept,errors,gaps,winners,passes):
    n = len(winners)
    supplied = winners>=0
    accepted = kept & (gaps>=20)
    assert np.array_equal(supplied,passes.any(axis=0))
    assert not (kept & ~supplied).any()
    assert np.isfinite(gaps[kept]).all()
    ids = np.flatnonzero(supplied)
    assert passes[winners[ids],ids].all()
    k = int(accepted.sum())
    bad = int((accepted & errors).sum())
    n_supplied = int(supplied.sum())
    no_ic = int((~supplied).sum())
    post_fail = int((supplied & ~kept).sum())
    gap_fail = int((kept & (gaps<20)).sum())
    assert no_ic+post_fail+gap_fail+k==n
    by_site = []
    for site in range(len(passes)):
        chosen = winners==site
        by_site.append(dict(site=site,IC_passed=int(passes[site].sum()),chosen=int(chosen.sum()),
            accepted=int((chosen & accepted).sum()),accepted_errors=int((chosen & accepted & errors).sum())))
    return dict(shots=n,parallel_ICs=len(passes),at_least_one_IC_passed=n_supplied,
        IC_supply_probability=n_supplied/n,IC_supply_wilson95=cmp.wilson(n_supplied,n),
        individual_IC_passes=int(passes.sum()),individual_IC_attempts=passes.size,
        individual_IC_acceptance=float(passes.mean()),all_IC_failed=no_ic,
        escape_postselection_failed=post_fail,gap_below_20=gap_fail,
        escape_postselection_accepted=int(kept.sum()),final_accepted=k,final_errors=bad,
        final_acceptance=k/n,final_acceptance_wilson95=cmp.wilson(k,n),
        escape_acceptance_given_IC_supply=k/n_supplied if n_supplied else None,
        conditional_escape_wilson95=cmp.wilson(k,n_supplied) if n_supplied else None,
        accepted_logical_error_rate=bad/k if k else None,
        accepted_logical_error_wilson95=cmp.wilson(bad,k) if k else None,
        by_site=by_site)


def run_shard(index):
    """Independent seeds; exact legacy sample_batch and decoder implementation."""
    sampler = _SAMPLER
    base = _CASE_DIR/f'shard_{index:02d}'
    path = base.with_suffix('.json')
    data_path = base.with_suffix('.npz')
    contract_sha = hashlib.sha256(json.dumps(_CONTRACT,sort_keys=True).encode()).hexdigest()
    seed = 20261126000000 + _CONTRACT['d']*1_000_000 + _CONTRACT['D']*10_000 + index
    if path.exists():
        cached = json.loads(path.read_text())
        assert cached['contract_sha256']==contract_sha and cached['seed']==seed
        if cached.get('completed'):
            assert digest_file(data_path)==cached['shots_sha256']
            assert cached['shots']==SHOTS_PER_SHARD
            return cached
    a,b = np.random.SeedSequence(seed).spawn(2)
    sampler._winner_rng = np.random.default_rng(a)
    sampler._noise_rng = np.random.default_rng(b)
    kept = np.zeros(SHOTS_PER_SHARD,dtype=np.bool_)
    errors = np.zeros(SHOTS_PER_SHARD,dtype=np.bool_)
    gaps = np.full(SHOTS_PER_SHARD,np.nan)
    winners = np.full(SHOTS_PER_SHARD,-1,dtype=np.int16)
    passes = np.zeros((sampler.num_sites,SHOTS_PER_SHARD),dtype=np.bool_)
    start = time.monotonic()
    common = dict(shard=index,seed=seed,contract_sha256=contract_sha,completed=False,
                  d=_CONTRACT['d'],D=_CONTRACT['D'],planned_shots=SHOTS_PER_SHARD)
    write_json(path,dict(**common,shots=0))
    for first in range(0,SHOTS_PER_SHARD,BATCH):
        last = min(first+BATCH,SHOTS_PER_SHARD)
        batch = sampler.sample_batch(last-first)
        kept[first:last] = batch.kept
        errors[first:last] = batch.errors
        gaps[first:last] = batch.gaps
        winners[first:last] = batch.winners
        passes[:,first:last] = batch.passed
        if first==0 or last==SHOTS_PER_SHARD or (first//BATCH)%5==4:
            row = dict(**common,**summarize(kept[:last],errors[:last],gaps[:last],winners[:last],passes[:,:last]),
                       seconds=time.monotonic()-start)
            write_json(path,row)
    tmp = base.with_suffix('.npz.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,kept=kept,errors=errors,gaps=gaps,winners=winners,passes=passes)
    tmp.replace(data_path)
    row.update(completed=True,shots_sha256=digest_file(data_path),seconds=time.monotonic()-start)
    write_json(path,row)
    return row


@pytest.mark.parametrize('d,D',[(d,D) for d in (3,5) for D in (15,19,23)],
                         ids=[f'd{d}_D{D}' for d in (3,5) for D in (15,19,23)])
def test_million_trials(d,D):
    global _SAMPLER,_CONTRACT,_CASE_DIR
    start = time.monotonic()
    sources = source_hashes()
    _CASE_DIR = OUT/f'd{d}_D{D}'
    _CASE_DIR.mkdir(parents=True,exist_ok=True)
    write_json(_CASE_DIR/'status.json',dict(stage='preparing',d=d,D=D,planned_shots=1_000_000))
    _SAMPLER,proof = prepare(d,D,202611269000+d*100+D)
    _CONTRACT = dict(d=d,D=D,p=1e-4,gap_threshold=20,planned_shots=SHARDS*SHOTS_PER_SHARD,
        shots_per_shard=SHOTS_PER_SHARD,batch_size=BATCH,parallel_ICs=_SAMPLER.num_sites,
        allocation_qubits=len(_SAMPLER.branches.allocation),allocation_xy=cmp.xy(_SAMPLER.branches.allocation),
        winner='uniform among actual passing ICs; one same-state Escape; no retry',
        loser_reset='ideal zero-duration',crosstalk=False,simulation='Clifford/Y proxy',
        capacity_scope='exact maximum in the frozen audited candidate family; not a global maximum over arbitrary Escape designs',
        d5_final_logical_degrees_of_freedom=2 if d==5 else None,
        scientific_limit='output distance D and T-state fidelity are not certified by these yield trials',
        source_sha256=sources,python=platform.python_version(),stim=stim.__version__,numpy=np.__version__,
        sampler_method='unchanged PositionedEscapeSampler.sample_batch with existing decoder',
        **proof)
    manifest = _CASE_DIR/'manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text())==json.loads(json.dumps(_CONTRACT))
    write_json(manifest,_CONTRACT)
    write_json(_CASE_DIR/'status.json',dict(stage='sampling',d=d,D=D,planned_shots=1_000_000,
                                           preparation_seconds=time.monotonic()-start))
    # Fork shares the already compiled read-mostly circuits/decoders. Each child
    # has its own address space and resets both RNG streams for every shard.
    ctx = multiprocessing.get_context('fork')
    results = []
    with ctx.Pool(WORKERS) as pool:
        for row in pool.imap_unordered(run_shard,range(SHARDS)):
            results.append(row)
            write_json(_CASE_DIR/'status.json',dict(stage='sampling',d=d,D=D,
                completed_shards=len(results),completed_shots=sum(r['shots'] for r in results),
                planned_shots=1_000_000,seconds=time.monotonic()-start))
    arrays = {k:[] for k in ('kept','errors','gaps','winners','passes')}
    shard_evidence = []
    for i in range(SHARDS):
        path = _CASE_DIR/f'shard_{i:02d}.npz'
        row = json.loads(path.with_suffix('.json').read_text())
        assert row['completed'] and row['shots']==SHOTS_PER_SHARD
        assert digest_file(path)==row['shots_sha256']
        with np.load(path) as data:
            actual = summarize(**{k:data[k] for k in arrays})
            for key in actual:
                assert actual[key]==row[key],(i,key)
            for k in arrays:
                arrays[k].append(data[k])
        shard_evidence.append(dict(index=i,seed=row['seed'],json_sha256=digest_file(path.with_suffix('.json')),
                                   shots_sha256=row['shots_sha256']))
    merged = {k:np.concatenate(v,axis=1 if k=='passes' else 0) for k,v in arrays.items()}
    summary = summarize(**merged)
    assert summary['shots']==1_000_000
    assert source_hashes()==sources
    for name,expected in proof['evidence_sha256'].items():
        assert digest_file(ROOT/name)==expected
    summary.update(d=d,D=D,p=1e-4,gap_threshold=20,completed=True,
        allocation_qubits=_CONTRACT['allocation_qubits'],layout=proof['layout'],
        capacity_scope=_CONTRACT['capacity_scope'],manifest_sha256=digest_file(manifest),
        shards=shard_evidence,workers=WORKERS,seconds=time.monotonic()-start)
    write_json(_CASE_DIR/'result.json',summary)
    write_json(Path(os.environ['COLLAB_METRICS_FILE']).parent/f'd{d}_D{D}_million.json',summary)
    write_json(_CASE_DIR/'status.json',dict(stage='completed',d=d,D=D,shots=1_000_000,
        final_accepted=summary['final_accepted'],final_errors=summary['final_errors'],seconds=time.monotonic()-start))
