"""Prioritize unresolved positions that could enlarge a disjoint packing."""
from collections import Counter
import json
import multiprocessing
import time
import traceback
import pytest
import ic_site_atlas_20261126 as atlas
import cultiv._construction._anchored_graft as graft
import cultiv._construction._anchored_matchable as matchable
from ic_site_atlas_cryptosat_20261126 import solve_native
from test_ic_site_atlas_report_20261126 import pack_sites

graft.milp=matchable.milp=atlas.single_thread_milp
OUT=atlas.OUT/'native_followup'

def select_jobs():
    selected=[]
    for D,limit in [(19,4),(23,8)]:
        folder=atlas.OUT/f'd3_D{D}'
        inv=json.loads((folder/'inventory.json').read_text())
        jobs={j['job']:json.loads((folder/'jobs'/f"{j['job']:04d}.json").read_text()) for j in inv['jobs']}
        possible=set()
        for j,r in jobs.items():
            ev=r.get('construction',{})
            if not r['passed'] and ev.get('third_search',{}).get('solver_status')==1:
                possible.add(j)
        sites=[s for s in inv['sites'] if jobs[s['job']]['passed'] or s['job'] in possible]
        optimistic=pack_sites(sites,atlas.cmp.existing_allocation(D),seconds=15)
        frequency=Counter(s['job'] for s in optimistic['selected'] if s['job'] in possible)
        priorities=[j for j,_ in frequency.most_common()]
        priorities+=sorted(possible-set(priorities))
        for j in priorities[:limit]:selected.append(next(job for job in inv['jobs'] if job['job']==j))
    return selected

def worker(job):
    folder=OUT/f"d{job['d']}_D{job['D']}";path=folder/f"{job['job']:04d}.json"
    if path.exists():return json.loads(path.read_text())
    old=atlas.solve_syndrome_preserving_graft;atlas.solve_syndrome_preserving_graft=solve_native
    r=dict(**job,passed=False);start=time.monotonic()
    try:
        e,initial,final,evidence=atlas.construct(job,seconds=30);r['construction']=evidence
        if e is not None:
            r['audit']=atlas.audit(e,initial,final);r['passed']=r['audit']['passed']
            if r['passed']:
                c=e.circuit.flattened();folder.mkdir(parents=True,exist_ok=True)
                path.with_suffix('.stim').write_text(str(c)+'\n')
                r.update(circuit_sha256=atlas.cmp.digest(c),required_xy=atlas.cmp.xy(e.required_qubits))
    except Exception as ex:r.update(error=repr(ex),traceback=traceback.format_exc())
    finally:atlas.solve_syndrome_preserving_graft=old
    r.update(seconds=time.monotonic()-start,completed=True)
    atlas.write(path,r);return r

def test_native_followup():
    plan=OUT/'plan.json'
    if plan.exists():jobs=json.loads(plan.read_text())['jobs']
    else:
        jobs=select_jobs()
        atlas.write(plan,dict(jobs=jobs,selection='Unresolved third interface; prioritize sites in an optimistic packing. Optimistic packing is not a capacity claim.'))
    rows=[]
    with multiprocessing.get_context('spawn').Pool(4) as pool:
        for r in pool.imap_unordered(worker,jobs):
            rows.append(r);atlas.write(OUT/'status.json',dict(completed=len(rows),total=len(jobs),passed=sum(x['passed'] for x in rows)))
    atlas.write(OUT/'summary.json',dict(completed=True,results=[dict(d=r['d'],D=r['D'],job=r['job'],passed=r['passed']) for r in rows]))

def test_provisional_capacity():
    sources=json.loads((atlas.OUT/'cryptosat_probe.json').read_text())
    sources+=[json.loads(p.read_text()) for p in OUT.glob('d*_D*/*.json')]
    rows=[]
    for D in (19,23):
        folder=atlas.OUT/f'd3_D{D}';inv=json.loads((folder/'inventory.json').read_text())
        positive={r['job'] for r in sources if (r['d'],r['D'])==(3,D) and r['passed'] and r['audit']['passed']}
        positive|={j['job'] for j in inv['jobs'] if json.loads((folder/'jobs'/f"{j['job']:04d}.json").read_text())['passed']}
        sites=[s for s in inv['sites'] if s['job'] in positive]
        packing=pack_sites(sites,atlas.cmp.existing_allocation(D),seconds=30)
        rows.append(dict(d=3,D=D,validated_union_packing=packing,
            interpretation='Achievable packing of independently audited current and native-XOR witnesses. Remaining search may still add sites; this is not an unrestricted maximum.'))
    atlas.write(OUT/'provisional_capacity.json',rows)

@pytest.mark.parametrize('d,D',[(3,19),(3,23)],ids=['d3_D19','d3_D23'])
def test_promote_native_witnesses(d,D):
    sources=[]
    probe=atlas.OUT/'cryptosat_probe.json'
    for r in json.loads(probe.read_text()):
        cp=atlas.OUT/'cryptosat_probe'/f"d{r['d']}_D{r['D']}_{r['job']:04d}.stim"
        sources.append((r,cp))
    summary=json.loads((OUT/'summary.json').read_text())
    assert summary['completed']
    for p in OUT.glob('d*_D*/*.json'):sources.append((json.loads(p.read_text()),p.with_suffix('.stim')))
    destination=OUT/f'promoted_d{d}_D{D}.json'
    promoted=json.loads(destination.read_text())['promoted'] if destination.exists() else []
    for r,cp in sources:
        if (r['d'],r['D'])!=(d,D):continue
        if not r['passed']:continue
        folder=atlas.OUT/f"d{r['d']}_D{r['D']}";path=folder/'jobs'/f"{r['job']:04d}.json"
        old=json.loads(path.read_text())
        if old['passed']:continue
        status=json.loads((folder/'refinement_status.json').read_text())
        assert status['completed']==status['total']
        assert json.loads((folder/'refinement_summary.json').read_text())['completed']
        c=atlas.stim.Circuit(cp.read_text())
        assert atlas.cmp.digest(c)==r['circuit_sha256']
        assert r['audit']['passed'] and r['audit']['complete_channel']['quantum_channel_preserved']
        A=atlas.cmp.existing_allocation(r['D'])
        assert not r['reflected_allocation']
        assert {complex(*q) for q in r['required_xy']}<=A
        atlas.write(folder/'before_native_witness'/path.name,old)
        result=dict(**r,revision=atlas.REVISION,status='validated',witness_backend='CryptoMiniSat native XOR')
        result['completed']=True
        path.with_suffix('.stim').write_text(str(c)+'\n')
        atlas.write(path,result)
        promoted.append(dict(d=r['d'],D=r['D'],job=r['job'],source=str(cp.relative_to(atlas.ROOT))))
    atlas.write(destination,dict(promoted=promoted,completed=True))
