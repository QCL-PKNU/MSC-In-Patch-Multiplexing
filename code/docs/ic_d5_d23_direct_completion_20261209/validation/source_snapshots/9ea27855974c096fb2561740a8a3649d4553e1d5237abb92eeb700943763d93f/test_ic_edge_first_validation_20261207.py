"""Actual circuit validation of the frozen edge-first regular proposals.

Do not move any selected IC, change hardware, or modify earlier evidence.
IC sampling is distinguished from per-winner Escape validation throughout.
"""
from collections import Counter
from pathlib import Path
import hashlib
import json
import multiprocessing
import time
import traceback

import numpy as np
import pytest
import stim
import gen
import ic_corner_inclusive_20261126 as study
from cultiv._construction._color_code import make_color_code
from cultiv._construction._surface_code import make_surface_code
from cultiv._construction._positioned_escape import SiteFrame

ROOT = study.ROOT
LAYOUTS = ROOT/'code/docs/ic_edge_first_layout_20261207'
OUT = ROOT/'code/docs/ic_edge_first_validation_20261207'
CASES = [(d,D) for d in (3,5) for D in (15,19,23)]
P = 1e-4


def read(path):
    return json.loads(path.read_text())


def write(path,value):
    study.atlas.write(path,value)


def snapshot():
    sources = [Path(__file__),Path(study.__file__),Path(study.atlas.__file__),
               *sorted((ROOT/'code/src').rglob('*.py')),
               *sorted((ROOT/'code/src').rglob('*.json'))]
    hashes = {str(p.relative_to(ROOT)):study.sha(p) for p in sources}
    digest = hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    folder = OUT/'source_snapshots'/digest
    folder.mkdir(parents=True,exist_ok=True)
    (folder/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    write(folder/'hashes.json',hashes)
    return dict(source_manifest=str((folder/'hashes.json').relative_to(ROOT)),
                source_manifest_sha256=study.sha(folder/'hashes.json'),
                test_source_snapshot=str((folder/Path(__file__).name).relative_to(ROOT)),
                test_source_sha256=study.sha(Path(__file__)))


def packing_for(r):
    return dict(d1=r['d'],D=r['D'],placements=[dict(candidate_index=s['index'],
                origin=s['origin_xy'],quarter_turns=s['turn'],reflected=s['reflected'],
                support_xy=s['support_xy']) for s in r['layout']['selected']])


def verify_chunks(chunks):
    count = 0
    for ch in chunks:
        if isinstance(ch,gen.ChunkLoop):
            count += verify_chunks(ch.chunks)
        elif isinstance(ch,gen.Chunk):
            ch.verify();count += 1
    return count


@pytest.mark.parametrize('d,D',CASES,ids=[f'd{d}_D{D}' for d,D in CASES])
def test_parallel_ic_million(d,D):
    study.configure()
    path = LAYOUTS/f'd{d}_D{D}.json';before = study.sha(path)
    r = read(path);folder = OUT/f'd{d}_D{D}';folder.mkdir(parents=True,exist_ok=True)
    source = snapshot()
    factory = study.atlas.make_inject_and_cultivate_chunks_d3 if d==3 else study.atlas.make_inject_and_cultivate_chunks_d5
    chunks = factory(style='unitary')
    checked = 0
    for s in r['layout']['selected']:
        frame = SiteFrame(complex(*s['origin_xy']),1j**s['turn'],s['reflected'])
        placed = [ch.with_transformed_coords(frame) for ch in chunks]
        assert study.atlas._chunk_qubits(placed) == {complex(*q) for q in s['support_xy']}
        checked += verify_chunks(placed)
    result,ideal,noisy = study.atlas.cmp.audit_and_sample(packing_for(r),shots=1_000_000,
                                  noise_strength=P,seed=202612070000+d*1000+D)
    (folder/'ic_ideal.stim').write_text(str(ideal)+'\n')
    (folder/'ic_noisy.stim').write_text(str(noisy)+'\n')
    assert study.sha(path)==before
    result.update(completed=True,layout_sha256=before,source=source,
                  physical_sites=r['layout']['selected'],chunk_verifications=checked,
                  every_IC_has_disjoint_full_data_and_ancilla_support=True,
                  quantum_state_not_reprepared_at_IC_end=True)
    write(folder/'ic_million.json',result)


def saved_example(row,circuit):
    d,D = row['d'],row['D']
    frame = SiteFrame(origin=complex(*row['origin_xy']))
    factory = study.atlas.make_inject_and_cultivate_chunks_d3 if d==3 else study.atlas.make_inject_and_cultivate_chunks_d5
    e = study.atlas.DirectGraftEscape(frame=frame,
            ic_chunks=[ch.with_transformed_coords(frame) for ch in factory(style='unitary')],
            circuit=circuit,target=make_surface_code(D,D),final_checks=(),physical_parts={},
            metadata=dict(dcolor=d,target_size=D))
    initial = make_color_code(d,obs_location='all').with_transformed_coords(frame)
    # Graft constructors use the far-right logical representatives. The
    # original corner retains its actual Gidney final code representatives.
    final = study.reference(d,D).final_code if row['origin_xy']==[0,0] else None
    return e,initial,final


def last_solver(evidence):
    return next((evidence[k] for k in ('third_search','rank_constrained_search','first_search') if k in evidence),{})


def candidate_worker(task):
    job,source = task
    study.configure()
    d,D,j = job['d'],job['D'],job['job']
    path = OUT/f'd{d}_D{D}'/'jobs'/f'{j:04d}.json'
    old_path = study.OUT/f'd{d}_D{D}'/'jobs'/path.name
    old = read(old_path)
    if path.exists():
        cached = read(path)
        if cached.get('completed') and cached.get('old_evidence_sha256')==study.sha(old_path):
            return cached
    row = dict(**job,passed=False,completed=False,source=source,
               old_status=old['status'],old_evidence=str(old_path.relative_to(ROOT)),
               old_evidence_sha256=study.sha(old_path),attempts=[])
    start = time.monotonic()
    try:
        if old['passed']:
            cp = old_path.with_suffix('.stim');circuit = stim.Circuit(cp.read_text())
            assert study.atlas.cmp.digest(circuit)==old['circuit_sha256']
            e,initial,final = saved_example(job,circuit)
            A = study.allocation(D);center = D-1
            if job['reflected_allocation']:
                A = frozenset(center+(q-center).conjugate() for q in A)
            assert e.required_qubits <= A
            row.update(audit=study.atlas.audit(e,initial,final),
                       old_circuit_sha256=study.sha(cp),construction=old.get('construction',{}),
                       mode='Fresh channel/ideal/single-fault audit of frozen successful circuit')
        else:
            # Rebuild even local-support failures to record the actual current
            # constructor rejection. No padding or clipping is introduced.
            e,initial,final,evidence = study.construct(job,seconds=30)
            row['attempts'].append(dict(backend='HiGHS',seconds_per_solve=30,construction=evidence))
            # A time limit is unknown, not an infeasibility proof. Retry with
            # the established exact-constraint SCIP adapter when available.
            if e is None and last_solver(evidence).get('solver_status') in (1,4):
                try:
                    from ic_site_atlas_scip_20261126 import scip_milp
                    previous = study.atlas.direct_graft_module.milp
                    try:
                        study.atlas.direct_graft_module.milp = scip_milp
                        e,initial,final,evidence = study.construct(job,seconds=30)
                        row['attempts'].append(dict(backend='SCIP',seconds_per_solve=30,construction=evidence))
                    finally:
                        study.atlas.direct_graft_module.milp = previous
                except Exception as ex:
                    row['attempts'].append(dict(backend='SCIP',error=repr(ex)))
            row['construction'] = evidence
            if e is None:
                row['status'] = 'no_witness_in_current_constructor'
            else:
                row['audit'] = study.atlas.audit(e,initial,final)
                if not row['audit']['passed']:
                    path.parent.mkdir(parents=True,exist_ok=True)
                    path.with_suffix('.failed.stim').write_text(str(e.circuit.flattened())+'\n')
        if 'audit' in row:
            row['passed'] = row['audit']['passed']
            row['status'] = 'validated' if row['passed'] else 'single_fault_audit_failed'
            if row['passed']:
                circuit = e.circuit.flattened()
                path.parent.mkdir(parents=True,exist_ok=True)
                path.with_suffix('.stim').write_text(str(circuit)+'\n')
                row.update(circuit_sha256=study.atlas.cmp.digest(circuit),
                           required_xy=study.atlas.cmp.xy(e.required_qubits))
    except Exception as ex:
        row.update(status='construction_or_channel_audit_failed',error=repr(ex),traceback=traceback.format_exc())
    row.update(completed=True,seconds=time.monotonic()-start)
    assert study.sha(old_path)==row['old_evidence_sha256']
    write(path,row)
    return row


def test_escape_candidates():
    source = snapshot();tasks = [];inputs = {}
    for d,D in CASES:
        p = LAYOUTS/f'd{d}_D{D}.json';r = read(p)
        inv_path = study.OUT/f'd{d}_D{D}'/'inventory.json';inv = read(inv_path)
        inputs[str(p.relative_to(ROOT))] = study.sha(p)
        inputs[str(inv_path.relative_to(ROOT))] = study.sha(inv_path)
        jobs = {s['job'] for s in r['layout']['selected']}
        tasks += [(j,source) for j in inv['jobs'] if j['job'] in jobs]
    write(OUT/'escape_plan.json',dict(canonical_jobs=len(tasks),input_sha256=inputs,source=source,
                                     fixed_layouts=True,workers=4))
    done = []
    with multiprocessing.get_context('spawn').Pool(4,maxtasksperchild=4) as pool:
        for row in pool.imap_unordered(candidate_worker,tasks):
            done.append(row)
            write(OUT/'escape_progress.json',dict(completed=len(done),total=len(tasks),
                         passed=sum(r['passed'] for r in done),statuses=dict(Counter(r['status'] for r in done))))
    assert len(done)==len(tasks)
    assert inputs=={p:study.sha(ROOT/p) for p in inputs}
    write(OUT/'escape_candidates_complete.json',dict(completed=True,canonical_jobs=len(done),
             passed=sum(r['passed'] for r in done),statuses=dict(Counter(r['status'] for r in done))))
