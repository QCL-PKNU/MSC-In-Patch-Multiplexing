"""Extend the spaced D23 layout into its central gap, without new hardware.

Search diagnostics are distinct from acceptance. All selected physical circuits
must pass the unchanged signed-channel and exhaustive single-fault audit before
they can enter a freshly audited parallel layout. Historical evidence is read
only. No extra measurement family or post-data verification is introduced.
"""
from itertools import combinations
import json
import multiprocessing
from pathlib import Path
import time
import traceback

import pytest

import test_ic_d3_spaced_scale_20261209 as scale

study=scale.study
ROOT=study.ROOT
OUT=ROOT/'code/docs/ic_d3_d23_central_escape_20261209'
SOURCE=scale.source(23)
PROBE_JOBS=[430,282,351,428]


def read(p):
    return json.loads(p.read_text())


def run_probe(job_id):
    study.configure()
    from ic_site_atlas_cryptosat_20261126 import solve_native
    inv=read(SOURCE/'inventory.json')
    job=next(j for j in inv['jobs'] if j['job']==job_id)
    old_path=SOURCE/'jobs'/f'{job_id:04d}.json'
    row=dict(job,completed=False,passed=False,previous_evidence=str(old_path.relative_to(ROOT)),
             previous_sha256=study.sha(old_path),search='native XOR, existing physical seam pool',
             source_sha256=study.sha(Path(__file__)),time_limit_per_solve=120)
    started=time.monotonic()
    target=OUT/'probes'/f'{job_id:04d}.json'
    study.atlas.write(target,row)
    original=study.atlas.solve_syndrome_preserving_graft
    study.atlas.solve_syndrome_preserving_graft=solve_native
    try:
        e,initial,final,ev=study.construct(job,seconds=120)
        row['construction']=ev
        if e is None:
            row['status']='no_witness_found'
        else:
            from cultiv._construction._surface_code import make_surface_code
            assert e.required_qubits<=make_surface_code(23,23).used_set
            row['audit']=study.atlas.audit(e,initial,final)
            row['passed']=row['audit']['passed']
            row['status']='validated' if row['passed'] else 'single_fault_audit_failed'
            c=e.circuit.flattened()
            target.with_suffix('.stim').write_text(str(c)+'\n')
            row.update(circuit_sha256=study.atlas.cmp.digest(c),required_xy=study.atlas.cmp.xy(e.required_qubits))
    except Exception as ex:
        row.update(status='construction_or_audit_failed',error=repr(ex),traceback=traceback.format_exc())
    finally:
        study.atlas.solve_syndrome_preserving_graft=original
    row.update(completed=True,seconds=time.monotonic()-started)
    study.atlas.write(target,row)
    print('central',job_id,row['status'],row.get('audit',{}).get('single_faults'),flush=True)
    return row


def test_01_central_inventory():
    study.configure()
    inv=read(SOURCE/'inventory.json');old=read(scale.layout_path(23))
    selected=old['layout']['selected']
    candidates=[]
    for s in inv['sites']:
        if s['turn'] or s['reflected']:
            continue
        center=sum(scale.previous.support(s))/len(s['support_xy'])
        if abs(center-22)>10:
            continue
        gap=min(scale.previous.distance(s,t) for t in selected)
        if gap<2:
            continue
        orbit=[t for t in inv['sites'] if t['job']==s['job']]
        orbit_gap=min(scale.previous.distance(a,b) for a,b in combinations(orbit,2))
        prior=read(SOURCE/'jobs'/f"{s['job']:04d}.json")
        candidates.append(dict(s,center_distance=abs(center-22),gap_to_existing=gap,
            orbit_gap=orbit_gap,previous_status=prior['status'],previous_passed=prior['passed']))
    assert all(any(s['job']==j for s in candidates) for j in PROBE_JOBS)
    study.atlas.write(OUT/'inventory.json',dict(d=3,D=23,candidates=candidates,probe_jobs=PROBE_JOBS,
        existing_layout_path=str(scale.layout_path(23).relative_to(ROOT)),existing_layout_sha256=study.sha(scale.layout_path(23)),
        existing_sites_unchanged=True,new_hardware=False,new_measurement_family=False,
        central_radius_in_lattice_coordinates=10,unrestricted_impossibility_claimed=False))
    print('compatible central candidates',len(candidates),flush=True)


def test_02_native_probe():
    with multiprocessing.get_context('spawn').Pool(4) as pool:
        rows=list(pool.imap_unordered(run_probe,PROBE_JOBS))
    assert len(rows)==len(PROBE_JOBS) and all(r['completed'] for r in rows)
    study.atlas.write(OUT/'probe_summary.json',dict(completed=True,rows=rows,
        passed_jobs=[r['job'] for r in rows if r['passed']],
        scope='Search completion only; individual passed flags are the scientific verdicts.'))
