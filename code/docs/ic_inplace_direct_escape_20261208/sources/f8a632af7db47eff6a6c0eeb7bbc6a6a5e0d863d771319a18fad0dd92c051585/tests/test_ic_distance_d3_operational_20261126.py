"""10,000 actual adaptive trials for the 12 verified d3 Escape branches."""
import hashlib
import itertools
import json
import os
from pathlib import Path
import time

import numpy as np
import pytest
from cultiv import ic_distance_comparison as cmp
from cultiv.direct_graft_escape import DirectGraftEscapeSampler

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'code/docs/ic_distance_comparison_20261126'
SITES=tuple(itertools.product(('corner','edge','interior'),range(4)))
SHOTS=10000


@pytest.mark.parametrize('D',[15,19,23])
def test_d3_actual_operational_probability(D):
    start=time.monotonic()
    row=dict(d=3,D=D,parallel_ICs=12,shots=0,planned_shots=SHOTS,
        seed=202611261000+D,p=.0001,gap_threshold=20,
        capacity_scope='maximum over already audited allocation-contained isometries only',
        winner='uniform among actual passing ICs; one Escape attempt; no retry',
        simulation='Clifford/Y proxy',loser_reset='ideal zero-duration',crosstalk=False)
    def save():
        text=json.dumps(row,indent=2)+'\n'
        (OUT/f'd3_D{D}_operational.json').write_text(text)
        (Path(os.environ['COLLAB_METRICS_FILE']).parent/f'd3_D{D}_operational.json').write_text(text)
    save()
    sampler=DirectGraftEscapeSampler(sites=SITES,dsurface=D,noise_strength=.0001,
        seed=row['seed'],batch_size=500)
    assert sampler.branches.allocation==cmp.existing_allocation(D)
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
    np.savez_compressed(OUT/f'd3_D{D}_operational_shots.npz',
        kept=np.array(accepted),errors=np.array(errors),gaps=np.array(gaps),
        winners=np.array(winners),passes=np.concatenate(passes,axis=1))
    row['by_site']=[]
    for site,(kind,turn) in enumerate(SITES):
        mask=np.array(winners)==site
        row['by_site'].append(dict(kind=kind,turn=turn,chosen=int(mask.sum()),
            accepted=int((mask&ok).sum()),errors=int((mask&ok&np.array(errors)).sum())))
    row['completed']=True
    row['seconds']=time.monotonic()-start
    save()

