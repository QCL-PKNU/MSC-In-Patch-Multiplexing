"""d5 regular packing with contained Escape and exact original-k2 endpoint."""
from pathlib import Path
import math
import multiprocessing
import shutil
import time
import traceback

import pytest
import stim
import gen
import test_ic_edge_first_layout_20261207 as geometry
import test_ic_edge_first_validation_20261207 as v
import ic_regular_escape_branch_audit_20261207 as branches
from cultiv._construction._restored_d5_boundary_escape import make_restored_d5_boundary_escape,encoded_qubits
from cultiv._construction._color_code import make_color_code
from cultiv._construction._escape_stage import make_post_escape_matchable_code

g=geometry.g
ROOT=g.ROOT
OUT=ROOT/'code/docs/ic_d5_inward_20261207'
LAYOUTS=OUT/'layouts'


@pytest.mark.parametrize('D',[15,19,23])
def test_01_choose_layout(D):
    v.study.configure()
    ip=g.SOURCE/f'd5_D{D}/inventory.json';pp=g.SOURCE/f'd5_D{D}/packing.json'
    sp=g.SOURCE/f'd3_D{D}/inventory.json';oldlp=v.LAYOUTS/f'd5_D{D}.json'
    hashes={str(p.relative_to(ROOT)):g.sha(p) for p in (ip,pp,sp,oldlp)}
    inv,pack,seed_inv,previous=map(g.read,(ip,pp,sp,oldlp))
    seed=g.support(next(s for s in seed_inv['sites'] if g.original(s,D) and s['turn']==0))
    passed=set(pack['passed_jobs'])
    allocation=frozenset(complex(*q) for q in inv['allocation_xy'])
    eligible=set();screening=[];refs={}
    target_required=v.study.reference(5,D).required_qubits
    for job in inv['jobs']:
        o=complex(*job['origin_xy']);u,w=geometry.uv(o)
        maximum=math.floor(min(D-u,D-w))
        A=allocation if not job['reflected_allocation'] else frozenset(q.conjugate() for q in allocation)
        target_fits=target_required<=A
        fits=[]
        if min(u,w)>=0 and target_fits:
            for L in range(maximum,9,-1):
                if L not in refs:refs[L]=v.study.reference(5,L).required_qubits
                if all(q+o in A for q in refs[L]):fits.append(L)
        allowed=bool(fits) or job['job'] in passed
        if allowed:eligible.add(job['job'])
        screening.append(dict(job=job['job'],origin_xy=job['origin_xy'],
            maximum_directional_width=maximum,contained_reference_sizes=fits,
            original_endpoint_hardware_fits=target_fits,
            prior_direct_escape_passed=job['job'] in passed,eligible=allowed))
    sites=[s for s in inv['sites'] if s['job'] in eligible]
    corners,edges=geometry.regular_edges(sites,D,seed)
    interior=geometry.interior_lattice(sites,corners+edges['selected'],D,seed)
    chosen=corners+edges['selected']+interior['selected']
    g.check_layout(corners+edges['selected'],allocation,D,seed,c4=True)
    g.check_layout(chosen,allocation,D,seed,c4=False)
    desc=g.describe(chosen,D,seed,passed)
    assert desc['corner']==4
    record=dict(d=5,D=D,allocation_xy=inv['allocation_xy'],corners=corners,
        edges=edges,interior=interior,layout=desc,source_sha256=hashes,
        analysis_source_sha256=g.sha(Path(__file__)),geometry_only=True,
        rule='Four corners; maximum contained-Escape regular edge count; then maximum screened uniform interior lattice.')
    g.write(LAYOUTS/f'd5_D{D}.json',record)
    jobs={s['job'] for s in chosen}
    g.write(OUT/f'd5_D{D}/plan.json',dict(jobs=[j for j in inv['jobs'] if j['job'] in jobs],
        screening=screening,layout_sha256=g.sha(LAYOUTS/f'd5_D{D}.json'),source_sha256=hashes,
        counts={k:desc[k] for k in ('N','corner','edge','interior')},
        previous_counts={k:previous['layout'][k] for k in ('N','corner','edge','interior')},
        runner_sha256=g.sha(Path(__file__))))
    assert hashes=={p:g.sha(ROOT/p) for p in hashes}
    print(D,{k:desc[k] for k in ('N','corner','edge','interior')},
          'edge',edges['family'],edges['pitch'],edges['end_gaps'])


def route_worker(job):
    v.study.configure();start=time.monotonic()
    D=job['D'];name=f"{job['job']:04d}.json";folder=OUT/f'd5_D{D}/jobs'
    folder.mkdir(parents=True,exist_ok=True)
    old=g.SOURCE/f'd5_D{D}/jobs'/name
    row=dict(job,passed=False,completed=False)
    try:
        prior=g.read(old)
        if prior['passed']:
            cp=old.with_suffix('.stim');circuit=stim.Circuit(cp.read_text())
            assert v.study.atlas.cmp.digest(circuit)==prior['circuit_sha256']
            e,initial,final=v.saved_example(job,circuit)
            row=dict(prior,audit=v.study.atlas.audit(e,initial,final),
                selected_protocol='previous_direct_graft',selected_source=str(old.relative_to(ROOT)),
                selected_source_sha256=g.sha(old),selected_circuit_file_sha256=g.sha(cp),
                fresh_channel_and_single_fault_audit=True)
        else:
            A=v.study.allocation(D)
            if job['reflected_allocation']:A=frozenset(q.conjugate() for q in A)
            e=make_restored_d5_boundary_escape(dsurface=D,origin=complex(*job['origin_xy']),allocation=A)
            v.verify_chunks(e.chunks)
            target=make_post_escape_matchable_code(dcolor=5,dsurface=D)
            assert e.final_code==target and encoded_qubits(target)==2
            initial=make_color_code(5,obs_location='all').with_transformed_coords(e.reference.frame)
            parts={f'original_{i}':c for i,c in enumerate(e.reference.escape_chunks) if isinstance(c,gen.Chunk)}
            circuit=e.circuit().flattened()
            full=v.study.atlas.DirectGraftEscape(frame=e.reference.frame,ic_chunks=e.reference.ic_chunks,
                circuit=circuit,target=e.final_code,final_checks=tuple((t.basis,t.data_set) for t in e.final_code.tiles),
                physical_parts=parts,metadata=dict(dcolor=5,target_size=D))
            row.update(geometry=e.metadata,audit=v.study.atlas.audit(full,initial,e.final_code),
                final_encoded_qubits=2,endpoint_contract_satisfied=True,
                selected_protocol='inward_d5_original_endpoint_restoration',
                original_IC_data_may_be_reused_only_after_intermediate_escape=True,
                required_xy=v.study.atlas.cmp.xy(e.as_winner_branch().required_qubits))
        row.update(passed=row['audit']['passed'],status='validated' if row['audit']['passed'] else 'single_fault_audit_failed',
                   circuit_sha256=v.study.atlas.cmp.digest(circuit))
        (folder/name.replace('.json','.stim')).write_text(str(circuit)+'\n')
    except Exception as ex:
        row.update(status='construction_or_audit_failed',error=repr(ex),traceback=traceback.format_exc())
    row.update(completed=True,seconds=time.monotonic()-start)
    g.write(folder/name,row)
    return row


@pytest.mark.parametrize('D',[15,19,23])
def test_02_validate_routes(D):
    plan=g.read(OUT/f'd5_D{D}/plan.json');done=[]
    assert plan['layout_sha256']==g.sha(LAYOUTS/f'd5_D{D}.json')
    with multiprocessing.get_context('spawn').Pool(4) as pool:
        for row in pool.imap_unordered(route_worker,plan['jobs']):
            done.append(row)
            g.write(OUT/f'd5_D{D}/route_progress.json',dict(completed=len(done),total=len(plan['jobs']),
                passed=sum(r['passed'] for r in done),failures=[dict(job=r['job'],status=r['status']) for r in done if not r['passed']]))
    assert all(r['passed'] for r in done),[(r['job'],r.get('error',r['status'])) for r in done if not r['passed']]


@pytest.mark.parametrize('D',[15,19,23])
def test_03_parallel_ic_million(D,monkeypatch):
    monkeypatch.setattr(v,'OUT',OUT);monkeypatch.setattr(v,'LAYOUTS',LAYOUTS)
    v.test_parallel_ic_million(5,D)


@pytest.mark.parametrize('D',[15,19,23])
def test_04_all_winners_and_selection(D,monkeypatch):
    monkeypatch.setattr(v,'OUT',OUT);monkeypatch.setattr(v,'LAYOUTS',LAYOUTS)
    branches.test_all_winners_in_full_parallel_layout(5,D)
    r=g.read(OUT/f'd5_D{D}/branch_validation.json')
    assert r['all_sites_escape_validated'] and r['unresolved_branches']==0
