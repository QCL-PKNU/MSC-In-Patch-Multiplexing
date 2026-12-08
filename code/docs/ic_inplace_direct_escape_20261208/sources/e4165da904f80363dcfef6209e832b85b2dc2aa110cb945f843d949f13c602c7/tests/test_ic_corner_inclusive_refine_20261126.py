"""Resolve timed-out corner-inclusive candidates without changing audit gates."""
import json
import multiprocessing
import os
import time
import traceback
import pytest
import ic_corner_inclusive_20261126 as study


def last_solver(row):
    ev=row.get('construction',{})
    return next((ev[k] for k in ('third_search','rank_constrained_search','first_search') if k in ev),{})


def retry(job):
    study.configure()
    folder=study.OUT/f"d{job['d']}_D{job['D']}"
    path=folder/'jobs'/f"{job['job']:04d}.json"
    old=json.loads(path.read_text())
    target=folder/'refinement_120'/path.name
    if target.exists():return json.loads(target.read_text())
    if old['passed']:return old
    first=folder/'first_pass'/path.name
    if not first.exists():study.atlas.write(first,old)
    row=dict(**job,revision=study.atlas.REVISION,corner_inclusive_version=study.VERSION,
        completed=False,passed=False,first_pass_sha256=study.sha(first),refinement_seconds=120)
    start=time.monotonic()
    try:
        from ic_site_atlas_scip_20261126 import scip_milp
        original=study.atlas.direct_graft_module.milp
        checked=None;result=None
        try:
            study.atlas.direct_graft_module.milp=scip_milp
            e,initial,final,ev=study.construct(job,seconds=12)
            row['preflight']=dict(construction=ev,seconds=12,backend='SCIP')
            if e is None and last_solver(dict(construction=ev)).get('solver_status')==2:
                result=(e,initial,final,ev)
            elif e is not None:
                a=study.atlas.audit(e,initial,final)
                row['preflight']['audit']=a
                if a['passed']:result=(e,initial,final,ev);checked=a
        except Exception as ex:
            row['preflight']=dict(error=repr(ex),traceback=traceback.format_exc())
        finally:study.atlas.direct_graft_module.milp=original
        if result is None:result=study.construct(job,seconds=120)
        e,initial,final,ev=result;row['construction']=ev
        if e is None:row['status']='no_witness_found'
        else:
            row['audit']=checked if checked is not None else study.atlas.audit(e,initial,final)
            row['passed']=row['audit']['passed']
            row['status']='validated' if row['passed'] else 'fault_audit_failed'
            if row['passed']:
                c=e.circuit.flattened()
                path.with_suffix('.stim').write_text(str(c)+'\n')
                row.update(circuit_sha256=study.atlas.cmp.digest(c),required_xy=study.atlas.cmp.xy(e.required_qubits))
    except Exception as ex:row.update(status='construction_or_audit_failed',error=repr(ex),traceback=traceback.format_exc())
    row.update(completed=True,seconds=time.monotonic()-start)
    study.atlas.write(target,row);study.atlas.write(path,row)
    return row


@pytest.mark.parametrize('d,D',[(d,D) for d in (3,5) for D in (15,19,23)],
    ids=[f'd{d}_D{D}' for d in (3,5) for D in (15,19,23)])
def test_refine(d,D):
    study.configure()
    folder=study.OUT/f'd{d}_D{D}'
    assert json.loads((folder/'search_summary.json').read_text())['completed']
    inv=json.loads((folder/'inventory.json').read_text())
    todo=[]
    for job in inv['jobs']:
        path=folder/'jobs'/f"{job['job']:04d}.json"
        first=folder/'first_pass'/path.name
        current=json.loads(path.read_text())
        if current['passed']:continue
        inherited=current.get('reused_no_witness',{}).get('certificate',{})
        if inherited.get('previous_refinement_seconds',0)>=120:continue
        row=json.loads((first if first.exists() else path).read_text())
        reused=row.get('reused_no_witness',{}).get('certificate',{})
        if reused.get('previous_refinement_seconds',0)>=120:continue
        # Early first-pass jobs ran before the old/new pool-equivalence
        # optimization. Prefer their existing 120-second evidence when the
        # complete constructor input is unchanged, retaining both records.
        prior_path=study.old_jobs(d,D).get((tuple(job['origin_xy']),job['reflected_allocation']))
        prior=json.loads(prior_path.read_text()) if prior_path else None
        if last_solver(row).get('solver_status')==1 and prior and prior.get('refinement_seconds',0)>=120:
            certificate=study.unchanged_search_domain(job,prior)
            if certificate:
                if not first.exists():study.atlas.write(first,current)
                inherited_row=dict(current,construction=prior['construction'],status='no_witness_found',
                    reused_no_witness=dict(source=str(prior_path.relative_to(study.ROOT)),
                        sha256=study.sha(prior_path),certificate=certificate))
                study.atlas.write(path,inherited_row)
                continue
        if not row['passed'] and last_solver(row).get('solver_status') in (1,4):todo.append(job)
    study.atlas.write(folder/'refinement_plan.json',dict(jobs=[j['job'] for j in todo],seconds_per_solve=120))
    study.atlas.write(folder/'refinement_summary.json',dict(completed=False,total=len(todo)))
    rows=[]
    with multiprocessing.get_context('spawn').Pool(int(os.environ.get('IC_CORNER_WORKERS',4))) as pool:
        for row in pool.imap_unordered(retry,todo):
            rows.append(row)
            study.atlas.write(folder/'refinement_status.json',dict(completed=len(rows),total=len(todo),newly_validated=sum(r['passed'] for r in rows)))
    study.atlas.write(folder/'refinement_summary.json',dict(completed=True,total=len(rows),
        newly_validated=[r['job'] for r in rows if r['passed']],
        still_timed_out=[r['job'] for r in rows if not r['passed'] and last_solver(r).get('solver_status')==1]))
