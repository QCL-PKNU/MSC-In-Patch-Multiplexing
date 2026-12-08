"""Fresh one-million-trial experiments on the completed full-site scan packings."""
from functools import lru_cache
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import time
import numpy as np
import pytest
import stim
import ic_site_atlas_20261126 as atlas
from test_ic_million_operational_20261126 import summarize
from cultiv.ic_operational_comparison import candidate_isometry,sampler_for_examples
from cultiv._construction._surface_code import make_surface_code

OUT=atlas.ROOT/'code/docs/ic_site_atlas_million_20261126'
SAMPLER=CONTRACT=CASE=None
SHOTS=50000
BATCH=2048

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def load_examples(d,D,packing):
    folder=atlas.OUT/f'd{d}_D{D}'
    canonical={}
    evidence={}
    for s in packing['selected']:
        j=s['job']
        if j in canonical:continue
        jp=folder/'jobs'/f'{j:04d}.json'
        cp=jp.with_suffix('.stim')
        row=json.loads(jp.read_text());c=stim.Circuit(cp.read_text())
        assert row['passed'] and row['revision']==atlas.REVISION
        assert atlas.cmp.digest(c)==row['circuit_sha256']
        assert row['audit']['complete_channel']['quantum_channel_preserved']
        frame=atlas.SiteFrame(origin=complex(*row['origin_xy']))
        factory=atlas.make_inject_and_cultivate_chunks_d3 if d==3 else atlas.make_inject_and_cultivate_chunks_d5
        canonical[j]=atlas.DirectGraftEscape(frame=frame,
            ic_chunks=[ch.with_transformed_coords(frame) for ch in factory(style='unitary')],
            circuit=c,target=make_surface_code(D,D),final_checks=(),physical_parts={},
            metadata=dict(dcolor=d,target_size=D))
        evidence[str(jp.relative_to(atlas.ROOT))]=sha(jp)
        evidence[str(cp.relative_to(atlas.ROOT))]=sha(cp)
    examples=[candidate_isometry(canonical[s['job']],turn=s['turn'],reflected=s['reflected'])
              for s in packing['selected']]
    occupied=set()
    for s,e in zip(packing['selected'],examples):
        support=atlas._chunk_qubits(e.ic_chunks)
        assert support=={complex(*q) for q in s['support_xy']}
        assert not occupied & support
        occupied.update(support)
        assert e.required_qubits<=atlas.cmp.existing_allocation(D)
        assert e.frame.origin==complex(*s['origin_xy'])
    return examples,evidence

def run_shard(i):
    seed=20261127000000+CONTRACT['d']*1_000_000+CONTRACT['D']*10000+i
    path=CASE/f'shard_{i:02d}.npz'
    meta=path.with_suffix('.json')
    digest=hashlib.sha256(json.dumps(CONTRACT,sort_keys=True).encode()).hexdigest()
    if meta.exists():
        row=json.loads(meta.read_text())
        assert row['contract_sha256']==digest and row['seed']==seed
        if row.get('completed'):
            assert sha(path)==row['data_sha256']
            return row
    a,b=np.random.SeedSequence(seed).spawn(2)
    SAMPLER._winner_rng=np.random.default_rng(a)
    SAMPLER._noise_rng=np.random.default_rng(b)
    data=dict(kept=np.zeros(SHOTS,dtype=bool),errors=np.zeros(SHOTS,dtype=bool),
        gaps=np.full(SHOTS,np.nan),winners=np.full(SHOTS,-1,dtype=np.int16),
        passes=np.zeros((SAMPLER.num_sites,SHOTS),dtype=bool))
    start=time.monotonic()
    for first in range(0,SHOTS,BATCH):
        end=min(first+BATCH,SHOTS)
        batch=SAMPLER.sample_batch(end-first)
        for k in ('kept','errors','gaps','winners'):data[k][first:end]=getattr(batch,k)
        data['passes'][:,first:end]=batch.passed
    row=summarize(**data)
    row.update(seed=seed,index=i,completed=True,contract_sha256=digest,seconds=time.monotonic()-start)
    tmp=path.with_suffix('.npz.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**data)
    tmp.replace(path)
    row['data_sha256']=sha(path)
    atlas.write(meta,row)
    return row

@pytest.mark.parametrize('d,D',[(d,D) for d in (3,5) for D in (15,19,23)],
                         ids=[f'd{d}_D{D}' for d in (3,5) for D in (15,19,23)])
def test_million(d,D):
    global SAMPLER,CONTRACT,CASE
    start=time.monotonic()
    p=atlas.OUT/f'd{d}_D{D}'/'atlas_packing.json'
    r=json.loads(p.read_text())
    assert r['all_representatives_completed'] and r['packing']['optimal']
    examples,evidence=load_examples(d,D,r['packing'])
    CASE=OUT/f'd{d}_D{D}';CASE.mkdir(parents=True,exist_ok=True)
    # A noiseless actual parallel run checks selection and retained-state linkage.
    ideal=sampler_for_examples(examples,D,noise_strength=0,seed=20261127,batch_size=256)
    batch=ideal.sample_batch(256)
    assert batch.passed.all() and batch.kept.all() and not batch.errors.any()
    assert set(batch.winners)==set(range(len(examples)))
    SAMPLER=sampler_for_examples(examples,D,noise_strength=1e-4,seed=20261127,batch_size=BATCH)
    assert SAMPLER.branches.allocation==atlas.cmp.existing_allocation(D)
    CONTRACT=dict(d=d,D=D,shots=1_000_000,shots_per_shard=SHOTS,shards=20,p=1e-4,gap=20,
        layout=r['packing']['selected'],parallel_ICs=len(examples),
        capacity_scope=r['scope'],all_IC_placements=r['all_IC_placements'],
        validated_positions=r['validated_positions'],packing_sha256=sha(p),
        evidence_sha256=evidence,prefix_sha256=atlas.cmp.digest(SAMPLER.branches.prefix),
        single_sha256=[atlas.cmp.digest(c) for c in SAMPLER.branches.single_circuits],
        source_sha256={str(q.relative_to(atlas.ROOT)):sha(q) for q in
            [Path(__file__),Path(atlas.__file__),*sorted((atlas.ROOT/'code/src').rglob('*.py')),
             *sorted((atlas.ROOT/'code/src').rglob('*.json'))]},
        protocol='actual parallel IC -> uniform actual passing winner -> same-state Escape once -> gap>=20',
        ideal_parallel_256=True,simulation='Clifford/Y proxy',loser_reset='ideal zero-duration',
        python_seed_family='20261127000000+d*1000000+D*10000+shard',
        stim_version=stim.__version__,numpy_version=np.__version__,batch_size=BATCH)
    mp=CASE/'manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==json.loads(json.dumps(CONTRACT))
    atlas.write(mp,CONTRACT)
    results=[]
    with multiprocessing.get_context('fork').Pool(4) as pool:
        for row in pool.imap_unordered(run_shard,range(20)):
            results.append(row)
            atlas.write(CASE/'status.json',dict(completed_shards=len(results),
                completed_shots=len(results)*SHOTS,total_shots=1_000_000))
    arrays={k:[] for k in ('kept','errors','gaps','winners','passes')}
    for i in range(20):
        npz=CASE/f'shard_{i:02d}.npz';row=json.loads(npz.with_suffix('.json').read_text())
        assert row['completed'] and sha(npz)==row['data_sha256']
        with np.load(npz) as data:
            actual=summarize(**{k:data[k] for k in arrays})
            assert all(actual[k]==row[k] for k in actual)
            for k in arrays:arrays[k].append(data[k])
    result=summarize(**{k:np.concatenate(v,axis=1 if k=='passes' else 0) for k,v in arrays.items()})
    assert result['shots']==1_000_000
    for name,digest in {**evidence,**CONTRACT['source_sha256']}.items():assert sha(atlas.ROOT/name)==digest
    result.update(d=d,D=D,completed=True,manifest_sha256=sha(mp),seconds=time.monotonic()-start,
                  layout=CONTRACT['layout'],fresh_trials=True)
    atlas.write(CASE/'result.json',result)
    atlas.write(Path(os.environ['COLLAB_METRICS_FILE']).parent/f'd{d}_D{D}_million.json',result)

