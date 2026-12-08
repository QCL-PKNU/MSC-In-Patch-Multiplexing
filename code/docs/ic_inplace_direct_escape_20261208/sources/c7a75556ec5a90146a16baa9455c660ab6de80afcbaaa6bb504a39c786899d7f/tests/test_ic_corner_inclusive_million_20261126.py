"""Fresh adaptive million-shot runs, including every original d5 corner."""
import hashlib
import json
import multiprocessing
from pathlib import Path
import time
import numpy as np
import pytest
import stim
import gen
import ic_corner_inclusive_20261126 as study
import test_ic_site_atlas_million_20261126 as previous
from test_ic_million_operational_20261126 import summarize
from test_ic_corner_inclusive_packing_20261126 import is_original_corner

SAMPLER=CONTRACT=CASE=None
SHOTS=50000
BATCH=2048


def audit_prefix(sampler,d,D,layout):
    prefix=sampler.branches.prefix
    coord={i:complex(*p[:2]) for i,p in prefix.get_final_qubit_coordinates().items()}
    index={q:i for i,q in coord.items()}
    supports=[{index[complex(*q)] for q in s['support_xy']} for s in layout]
    owner={}
    for i,s in enumerate(supports):
        assert not owner.keys() & s
        owner.update({q:i for q in s})
    single=study.atlas.cmp.prefix(d)
    noise=gen.NoiseModel.uniform_depolarizing(1e-4)
    expected=study.atlas.cmp.qubit_operation_traces(noise.noisy_circuit_skipping_mpp_boundaries(single))
    actual=study.atlas.cmp.qubit_operation_traces(prefix)
    for e,support in zip(sampler.examples,supports):
        mapping={i:index[e.frame(complex(*p[:2]))] for i,p in single.get_final_qubit_coordinates().items()}
        assert set(mapping.values())==support
        for q,trace in expected.items():
            assert actual[mapping[q]]==[(t,name,args,tuple(mapping[k] for k in qs)) for t,name,args,qs in trace]
    for q in set(actual)-set(owner):
        assert all(name=='DEPOLARIZE1' and qs==(q,) for _,name,_,qs in actual[q])
    busy=set()
    for op in prefix.flattened():
        if op.name=='TICK':busy.clear()
        if op.name=='CX':
            ts=op.targets_copy()
            for a,b in zip(ts[::2],ts[1::2]):
                a,b=a.value,b.value
                assert a not in busy and b not in busy and owner[a]==owner[b]
                assert abs(coord[a]-coord[b])==1
                busy.update((a,b))
    det_only=stim.Circuit()
    for op in prefix:
        if op.name!='OBSERVABLE_INCLUDE':det_only.append(op)
    dem=det_only.detector_error_model(allow_gauge_detectors=False)
    labels={i:int(p[5]) for i,p in dem.get_detector_coordinates().items()}
    for op in dem.flattened():
        if op.type=='error':
            assert len({labels[t.val] for t in op.targets_copy() if t.is_relative_detector_id()})<=1
    for i,support in enumerate(supports):
        reset=sampler.branches.reset_losers[i]
        assert all(op.name=='R' for op in reset)
        assert {t.value for op in reset for t in op.targets_copy()}==set(owner)-support
    return dict(noisy_per_wire_trace_matches_independent_IC=True,
        no_CX_collision=True,no_inter_IC_error_terms=True,loser_reset_excludes_winner=True,
        ticks=prefix.num_ticks,original_corners=sum(is_original_corner(s,D) for s in layout))


def run_shard(i):
    seed=20261128000000+CONTRACT['d']*1000000+CONTRACT['D']*10000+CONTRACT['variant_id']*100+i
    path=CASE/f'shard_{i:02d}.npz';meta=path.with_suffix('.json')
    digest=hashlib.sha256(json.dumps(CONTRACT,sort_keys=True).encode()).hexdigest()
    if meta.exists():
        row=json.loads(meta.read_text())
        assert row['contract_sha256']==digest and row['seed']==seed
        if row.get('completed'):
            assert study.sha(path)==row['data_sha256']
            return row
    a,b=np.random.SeedSequence(seed).spawn(2)
    SAMPLER._winner_rng=np.random.default_rng(a)
    SAMPLER._noise_rng=np.random.default_rng(b)
    data=dict(kept=np.zeros(SHOTS,dtype=bool),errors=np.zeros(SHOTS,dtype=bool),
        gaps=np.full(SHOTS,np.nan),winners=np.full(SHOTS,-1,dtype=np.int16),
        passes=np.zeros((SAMPLER.num_sites,SHOTS),dtype=bool))
    start=time.monotonic()
    for first in range(0,SHOTS,BATCH):
        end=min(first+BATCH,SHOTS);batch=SAMPLER.sample_batch(end-first)
        for k in ('kept','errors','gaps','winners'):data[k][first:end]=getattr(batch,k)
        data['passes'][:,first:end]=batch.passed
    row=summarize(**data)
    row.update(seed=seed,index=i,completed=True,contract_sha256=digest,seconds=time.monotonic()-start)
    tmp=path.with_suffix('.npz.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**data)
    tmp.replace(path);row['data_sha256']=study.sha(path)
    study.atlas.write(meta,row)
    return row


def execute(d,D,variant,packing,record,packing_path):
    global SAMPLER,CONTRACT,CASE
    start=time.monotonic()
    assert packing['optimal']
    layout=packing['selected']
    layout_sha=hashlib.sha256(json.dumps(layout,sort_keys=True).encode()).hexdigest()
    CASE=study.OUT/'experiments'/f'd{d}_D{D}'/f'{variant}_N{len(layout)}_{layout_sha[:10]}'
    CASE.mkdir(parents=True,exist_ok=True)
    examples,evidence=previous.load_examples(d,D,packing)
    ideal=study.operational.sampler_for_examples(examples,D,noise_strength=0,seed=20261128,batch_size=1024)
    batch=ideal.sample_batch(1024)
    assert batch.passed.all() and batch.kept.all() and not batch.errors.any()
    assert set(batch.winners)==set(range(len(layout)))
    SAMPLER=study.operational.sampler_for_examples(examples,D,noise_strength=1e-4,seed=20261128,batch_size=BATCH)
    assert SAMPLER.branches.allocation==study.allocation(D)
    checked=audit_prefix(SAMPLER,d,D,layout)
    sources=[Path(__file__),Path(study.__file__),Path(study.atlas.__file__),Path(previous.__file__),
        study.ROOT/'tests/test_ic_million_operational_20261126.py',
        *sorted((study.ROOT/'code/src').rglob('*.py')),*sorted((study.ROOT/'code/src').rglob('*.json'))]
    CONTRACT=dict(d=d,D=D,variant=variant,variant_id=0 if variant=='maximum' else 1,
        shots=1000000,shots_per_shard=SHOTS,shards=20,p=1e-4,gap=20,
        layout=layout,parallel_ICs=len(layout),original_corners=checked['original_corners'],
        allocation_xy=study.atlas.cmp.xy(study.allocation(D)),allocation_qubits=len(study.allocation(D)),
        capacity_scope=record['scope'],packing_sha256=study.sha(packing_path),evidence_sha256=evidence,
        prefix_sha256=study.atlas.cmp.digest(SAMPLER.branches.prefix),
        single_sha256=[study.atlas.cmp.digest(c) for c in SAMPLER.branches.single_circuits],
        source_sha256={str(p.relative_to(study.ROOT)):study.sha(p) for p in sources},
        parallel_physical_audit=checked,ideal_parallel_1024=True,
        protocol='actual parallel IC -> uniform actual passing winner -> same-state Escape once -> gap>=20',
        simulation='Clifford/Y proxy',loser_reset='ideal zero-duration',
        python_seed_family='20261128000000+d*1000000+D*10000+variant_id*100+shard',
        stim_version=stim.__version__,numpy_version=np.__version__,batch_size=BATCH)
    mp=CASE/'manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==json.loads(json.dumps(CONTRACT))
    study.atlas.write(mp,CONTRACT)
    results=[]
    with multiprocessing.get_context('fork').Pool(4) as pool:
        for row in pool.imap_unordered(run_shard,range(20)):
            results.append(row)
            study.atlas.write(CASE/'status.json',dict(completed_shards=len(results),completed_shots=len(results)*SHOTS,total_shots=1000000))
    arrays={k:[] for k in ('kept','errors','gaps','winners','passes')}
    for i in range(20):
        path=CASE/f'shard_{i:02d}.npz';row=json.loads(path.with_suffix('.json').read_text())
        assert row['completed'] and study.sha(path)==row['data_sha256']
        with np.load(path) as data:
            actual=summarize(**{k:data[k] for k in arrays})
            assert all(actual[k]==row[k] for k in actual)
            for k in arrays:arrays[k].append(data[k])
    result=summarize(**{k:np.concatenate(v,axis=1 if k=='passes' else 0) for k,v in arrays.items()})
    assert result['shots']==1000000
    for name,digest in {**evidence,**CONTRACT['source_sha256']}.items():assert study.sha(study.ROOT/name)==digest
    assert study.sha(packing_path)==CONTRACT['packing_sha256']
    result.update(d=d,D=D,variant=variant,completed=True,manifest_sha256=study.sha(mp),
        seconds=time.monotonic()-start,layout=layout,fresh_trials=True,original_corners=checked['original_corners'])
    study.atlas.write(CASE/'result.json',result)
    return dict(experiment=str(CASE.relative_to(study.ROOT)),manifest_sha256=study.sha(mp),
        result_sha256=study.sha(CASE/'result.json'),variant=variant,
        parallel_ICs=len(layout),original_corners=checked['original_corners'])


@pytest.mark.parametrize('d,D',[(d,D) for d in (3,5) for D in (15,19,23)],
    ids=[f'd{d}_D{D}' for d in (3,5) for D in (15,19,23)])
def test_million(d,D):
    study.configure()
    path=study.OUT/f'd{d}_D{D}'/'packing.json'
    r=json.loads(path.read_text())
    assert r['all_representatives_completed']
    for job,digest in r['job_evidence_sha256'].items():
        assert study.sha(path.parent/'jobs'/f'{int(job):04d}.json')==digest
    pointers=[execute(d,D,'maximum',r['packing'],r,path)]
    if r['packing']['original_corners_selected']<4:
        pointers.append(execute(d,D,'four_corners',r['four_corner_packing'],r,path))
    assert any(p['original_corners']==4 for p in pointers)
    study.atlas.write(path.parent/'selected_experiments.json',dict(completed=True,experiments=pointers,
        packing_sha256=study.sha(path),all_original_corners_actually_sampled=True))
