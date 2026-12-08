"""Fixed regular ICs: reference graft followed by explicit boundary deformation.

This is a distinct protocol candidate, not the failed direct-graft family.
It preserves the IC orientation and common hardware. The original IC data
may be reset only AFTER the logical state has escaped into the intermediate
code and the subsequent signed channel is verified. d5 k=1 is NOT accepted
under the user's approved original-d5 k=2 endpoint contract.
"""
from pathlib import Path
import json
import multiprocessing
import time
import traceback

import gen
import ic_corner_inclusive_20261126 as study
from cultiv._construction._transported_boundary_escape import make_transported_boundary_escape as make_fixed_boundary_escape
from cultiv._construction._color_code import make_color_code

ROOT=study.ROOT
OLD=ROOT/'code/docs/ic_edge_first_validation_20261207'
OUT=ROOT/'code/docs/ic_regular_escape_transport_20261207'


def verify(chunks):
    for ch in chunks:
        if isinstance(ch,gen.Chunk):ch.verify()
        elif isinstance(ch,gen.ChunkLoop):verify(ch.chunks)


def worker(job):
    study.configure();start=time.monotonic()
    d,D=job['d'],job['D'];o=complex(*job['origin_xy']);c=D-1
    A=study.allocation(D)
    if job['reflected_allocation']:A=frozenset(c+(q-c).conjugate() for q in A)
    row=dict(**job,passed=False,status='constructing',protocol='in-place Gidney graft, then boundary deformation')
    folder=OUT/f'd{d}_D{D}'/'jobs';folder.mkdir(parents=True,exist_ok=True)
    try:
        e=make_fixed_boundary_escape(dsurface=D,dcolor=d,origin=o,quarter_turns=0,
                                     allocation=A,r_growing=d,r_local=2,r_deform=d)
        branch=e.as_winner_branch()
        row['geometry']=e.metadata
        if not branch.required_qubits<=A:
            row.update(status='outside_unchanged_hardware',missing_xy=study.atlas.cmp.xy(branch.required_qubits-A))
        else:
            verify(e.chunks)
            initial=make_color_code(d,obs_location='all').with_transformed_coords(e.reference.frame)
            # Preserve the entire original Gidney initial Escape. The later
            # physical deformation is separately covered by complete XYZ flow.
            parts={f'initial_escape_{i}':ch for i,ch in enumerate(e.reference.escape_chunks) if isinstance(ch,gen.Chunk)}
            circuit=e.circuit().flattened()
            full=study.atlas.DirectGraftEscape(frame=e.reference.frame,ic_chunks=e.reference.ic_chunks,
                circuit=circuit,target=e.final_code,final_checks=tuple((t.basis,t.data_set) for t in e.final_code.tiles),
                physical_parts=parts,metadata=dict(dcolor=d,target_size=D))
            row['audit']=study.atlas.audit(full,initial,e.final_code)
            row['final_encoded_qubits']=1
            row['endpoint_contract_satisfied']=d==3
            row['passed']=row['audit']['passed'] and d==3
            row['status']=('validated_deformation_candidate' if row['passed'] else
                'd5_endpoint_changed_to_k1' if row['audit']['passed'] else 'single_fault_failed')
            row.update(circuit_sha256=study.atlas.cmp.digest(circuit),required_xy=study.atlas.cmp.xy(branch.required_qubits),
                output_logicals={b:study.atlas.cmp.xy(e.final_code.get_observable_by_basis(0,b).keys()) for b in 'XZ'},
                original_IC_data_may_be_reused_only_after_intermediate_escape=True,
                protocol_changed_from_direct_graft=True)
            (folder/f"{job['job']:04d}.stim").write_text(str(circuit)+'\n')
    except Exception as ex:row.update(status='construction_or_audit_failed',error=repr(ex),traceback=traceback.format_exc())
    row.update(completed=True,seconds=time.monotonic()-start)
    study.atlas.write(folder/f"{job['job']:04d}.json",row)
    return row


def test_frozen_layout_deformation_routes():
    tasks=[];sources={}
    for d in (3,5):
        for D in (15,19,23):
            for p in sorted((OLD/f'd{d}_D{D}'/'jobs').glob('*.json')):
                r=json.loads(p.read_text())
                sources[str(p.relative_to(ROOT))]=study.sha(p)
                if not r['passed'] and not json.loads((ROOT/'code/docs/ic_regular_escape_deformation_20261207'/f'd{d}_D{D}'/'jobs'/p.name).read_text())['passed']:tasks.append({k:r[k] for k in ('d','D','job','origin_xy','reflected_allocation','location_class')})
    study.atlas.write(OUT/'plan.json',dict(jobs=tasks,old_evidence_sha256=sources,
        new_runner_sha256=study.sha(Path(__file__)),source_sha256=study.sha(ROOT/'code/src/cultiv/_construction/_transported_boundary_escape.py'),
        same_hardware=True,same_IC_positions_and_orientations=True,d5_k1_not_accepted=True))
    done=[]
    with multiprocessing.get_context('spawn').Pool(4) as pool:
        for row in pool.imap_unordered(worker,tasks):
            done.append(row)
            study.atlas.write(OUT/'progress.json',dict(completed=len(done),total=len(tasks),
                passed=sum(r['passed'] for r in done),statuses={s:sum(r['status']==s for r in done) for s in {r['status'] for r in done}}))
    assert len(done)==len(tasks)
    assert sources=={p:study.sha(ROOT/p) for p in sources}
