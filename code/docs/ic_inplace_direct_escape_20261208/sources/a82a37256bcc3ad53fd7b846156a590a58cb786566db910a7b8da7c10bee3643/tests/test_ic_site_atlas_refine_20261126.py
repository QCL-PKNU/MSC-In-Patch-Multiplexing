"""Resolve time-limited sites with a longer search; preserve first-pass evidence."""
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import time
import traceback
import pytest
import ic_site_atlas_20261126 as atlas
import cultiv._construction._anchored_graft as graft_module
import cultiv._construction._anchored_matchable as matchable_module

# Color/channel subproblems must use the same HiGHS thread count, including
# when they are reached during the SCIP preflight before the first HiGHS graft.
graft_module.milp=atlas.single_thread_milp
matchable_module.milp=atlas.single_thread_milp

SECONDS=120

def construct_with_preflight(job,seconds=SECONDS):
    if seconds==20:
        e,initial,final,evidence=atlas.construct(job,seconds=20)
        return e,initial,final,evidence,dict(backend='HiGHS',reason='Repeat the failed initial 20-second solve with consistent threads'),None
    from ic_site_atlas_scip_20261126 import scip_milp
    original=atlas.direct_graft_module.milp
    try:
        atlas.direct_graft_module.milp=scip_milp
        e,initial,final,evidence=atlas.construct(job,seconds=12)
        preflight=dict(construction=evidence,seconds_per_solve=12,backend='SCIP with redundant XOR constraints')
        latest=next((evidence[k] for k in ('third_search','rank_constrained_search','first_search') if k in evidence),{})
        if e is None and latest.get('solver_status')==2:
            return e,initial,final,evidence,preflight,None
        if e is not None:
            audit=atlas.audit(e,initial,final)
            preflight['audit']=audit
            if audit['passed']:
                return e,initial,final,evidence,preflight,audit
    except Exception as ex:
        preflight=dict(error=repr(ex),traceback=traceback.format_exc())
    finally:
        atlas.direct_graft_module.milp=original
    e,initial,final,evidence=atlas.construct(job,seconds=seconds)
    return e,initial,final,evidence,preflight,None

def retry_job(job):
    folder=atlas.OUT/f"d{job['d']}_D{job['D']}"
    path=folder/'jobs'/f"{job['job']:04d}.json"
    old=json.loads(path.read_text())
    retry=folder/'refinement_120'/path.name
    if retry.exists():
        cached=json.loads(retry.read_text())
        ev=cached.get('construction',{})
        latest=next((ev[k] for k in ('third_search','rank_constrained_search','first_search') if k in ev),{})
        if latest.get('solver_status')!=4:return cached
        atlas.write(folder/'numerical_attempt_backup'/path.name,cached)
    assert not old['passed']
    first_path=folder/'first_pass'/path.name
    if not first_path.exists():atlas.write(first_path,old)
    digest=hashlib.sha256(first_path.read_bytes()).hexdigest()
    first=json.loads(first_path.read_text())
    ev=first.get('construction',{})
    latest=next((ev[k] for k in ('third_search','rank_constrained_search','first_search') if k in ev),{})
    seconds=20 if latest.get('solver_status')==4 else SECONDS
    row=dict(**job,revision=atlas.REVISION,completed=False,passed=False,
             refinement_seconds=seconds,first_pass_sha256=digest)
    start=time.monotonic()
    try:
        e,initial,final,evidence,preflight,checked=construct_with_preflight(job,seconds)
        row['same_constraints_preflight']=preflight
        row['construction']=evidence
        if e is None:row['status']='no_witness_found'
        else:
            row['audit']=checked if checked is not None else atlas.audit(e,initial,final)
            row['passed']=row['audit']['passed']
            row['status']='validated' if row['passed'] else 'fault_audit_failed'
            if row['passed']:
                circuit=e.circuit.flattened()
                path.with_suffix('.stim').write_text(str(circuit)+'\n')
                row['circuit_sha256']=atlas.cmp.digest(circuit)
                row['required_xy']=atlas.cmp.xy(e.required_qubits)
    except Exception as ex:
        row['status']='construction_or_audit_failed'
        row['error']=repr(ex);row['traceback']=traceback.format_exc()
    row.update(completed=True,seconds=time.monotonic()-start)
    atlas.write(retry,row)
    atlas.write(path,row)
    return row

@pytest.mark.parametrize('d,D',[(d,D) for d in (3,5) for D in (15,19,23)],
                         ids=[f'd{d}_D{D}' for d in (3,5) for D in (15,19,23)])
def test_refine(d,D):
    folder=atlas.OUT/f'd{d}_D{D}'
    summary=json.loads((folder/'search_summary.json').read_text())
    assert summary['completed']
    inv=json.loads((folder/'inventory.json').read_text())
    todo=[]
    for job in inv['jobs']:
        path=folder/'jobs'/f"{job['job']:04d}.json"
        first=folder/'first_pass'/path.name
        r=json.loads((first if first.exists() else path).read_text())
        if r['passed']:continue
        evidence=r.get('construction',{})
        info=next((evidence[k] for k in ('third_search','rank_constrained_search','first_search')
                   if k in evidence),{})
        if info.get('solver_status') in (1,4):todo.append(job)
    atlas.write(folder/'refinement_plan.json',dict(d=d,D=D,seconds=SECONDS,numerical_initial_solve_repair_seconds=20,jobs=[j['job'] for j in todo]))
    atlas.write(folder/'refinement_summary.json',dict(completed=False,total=len(todo)))
    rows=[]
    workers=int(os.environ.get('IC_ATLAS_WORKERS',12 if (d,D)==(3,23) else 8))
    with multiprocessing.get_context('spawn').Pool(workers) as pool:
        for row in pool.imap_unordered(retry_job,todo):
            rows.append(row)
            atlas.write(folder/'refinement_status.json',dict(completed=len(rows),total=len(todo),
                newly_validated=sum(r['passed'] for r in rows)))
    atlas.write(folder/'refinement_summary.json',dict(completed=True,total=len(rows),
        newly_validated=[r['job'] for r in rows if r['passed']],
        still_timed_out=[r['job'] for r in rows if not r['passed'] and
            any(v.get('solver_status')==1 for v in r.get('construction',{}).values() if isinstance(v,dict))]))

