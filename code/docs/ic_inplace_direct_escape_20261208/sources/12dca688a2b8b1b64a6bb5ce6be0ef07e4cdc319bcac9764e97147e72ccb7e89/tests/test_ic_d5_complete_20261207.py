"""Joint edge/interior optimization and complete d5 original-k2 validation."""
from pathlib import Path
import multiprocessing
import time
import traceback
import shutil
import pytest
import gen
import stim
import test_ic_d5_routed_inward_20261207 as screen
import ic_regular_escape_branch_audit_20261207 as branches
from cultiv._construction._restored_d5_boundary_escape import make_restored_d5_boundary_escape,encoded_qubits
from cultiv._construction._routed_d5_boundary_escape import make_routed_d5_boundary_escape
from cultiv._construction._color_code import make_color_code
from cultiv._construction._escape_stage import make_post_escape_matchable_code

g=screen.g;v=screen.v;geometry=screen.geometry;ROOT=g.ROOT
OUT=ROOT/'code/docs/ic_d5_complete_20261207'
LAYOUTS=OUT/'layouts'


@pytest.mark.parametrize('D',[15,19,23])
def test_01_choose_layout(D):
    plan=g.read(screen.OUT/f'd5_D{D}/plan.json')
    assert plan['source_sha256']=={p:g.sha(ROOT/p) for p in plan['source_sha256']}
    inv=g.read(g.SOURCE/f'd5_D{D}/inventory.json');pack=g.read(g.SOURCE/f'd5_D{D}/packing.json')
    seed_inv=g.read(g.SOURCE/f'd3_D{D}/inventory.json')
    seed=g.support(next(s for s in seed_inv['sites'] if g.original(s,D) and s['turn']==0))
    eligible={j['job'] for j in plan['screening'] if j['eligible']}
    sites=[s for s in inv['sites'] if s['job'] in eligible]
    corners,options=geometry.regular_edges(sites,D,seed,include_candidates=True)
    max_edge=options['max_per_side_without_centering']
    seen=set();best=None;trials=[]
    for edge in options['candidates']:
        key=tuple(sorted(s['index'] for s in edge['selected']))
        if edge['n']!=max_edge or key in seen:continue
        seen.add(key)
        interior=geometry.interior_lattice(sites,corners+edge['selected'],D,seed)
        score=(-len(interior['selected']),edge['imbalance'],edge['pitch'] or 0,edge['family'],edge['first'])
        trials.append(dict(edge_indices=list(key),interior_count=len(interior['selected']),
            imbalance=edge['imbalance'],family=edge['family'],first=edge['first']))
        if best is None or score<best[0]:best=(score,edge,interior)
    assert best is not None
    _,edges,interior=best;chosen=corners+edges['selected']+interior['selected']
    allocation=frozenset(complex(*q) for q in inv['allocation_xy'])
    g.check_layout(corners+edges['selected'],allocation,D,seed,c4=True)
    g.check_layout(chosen,allocation,D,seed,c4=False)
    desc=g.describe(chosen,D,seed,set(pack['passed_jobs']))
    r=dict(d=5,D=D,allocation_xy=inv['allocation_xy'],corners=corners,edges=edges,
        interior=interior,layout=desc,source_sha256=plan['source_sha256'],
        source_screen_sha256=g.sha(screen.OUT/f'd5_D{D}/plan.json'),
        analysis_source_sha256=g.sha(Path(__file__)),geometry_only=True,
        rule='Four original corners; maximum regular edge count; maximum uniform-lattice interior count; minimum edge imbalance and deterministic ties.')
    g.write(LAYOUTS/f'd5_D{D}.json',r)
    jobs={s['job'] for s in chosen}
    g.write(OUT/f'd5_D{D}/plan.json',dict(jobs=[j for j in inv['jobs'] if j['job'] in jobs],
        counts={k:desc[k] for k in ('N','corner','edge','interior')},
        layout_sha256=g.sha(LAYOUTS/f'd5_D{D}.json'),edge_candidates_compared=trials,
        source_sha256=plan['source_sha256']))


def route_worker(job):
    v.study.configure();start=time.monotonic();D=job['D']
    name=f"{job['job']:04d}.json";folder=OUT/f'd5_D{D}/jobs';folder.mkdir(parents=True,exist_ok=True)
    old=g.SOURCE/f'd5_D{D}/jobs'/name;prior=g.read(old)
    row=dict(job,passed=False,completed=False)
    try:
        if prior['passed']:
            cp=old.with_suffix('.stim');circuit=stim.Circuit(cp.read_text())
            assert v.study.atlas.cmp.digest(circuit)==prior['circuit_sha256']
            assert prior['audit']['passed'] and prior['audit']['complete_channel']['quantum_channel_preserved']
            row=dict(prior,selected_protocol='previous_direct_graft',
                selected_source=str(old.relative_to(ROOT)),selected_source_sha256=g.sha(old),
                selected_circuit_file_sha256=g.sha(cp))
        else:
            A=v.study.allocation(D)
            reflected=job['reflected_allocation']
            if reflected:A=frozenset(q.conjugate() for q in A)
            constructor=make_routed_d5_boundary_escape if reflected else make_restored_d5_boundary_escape
            e=constructor(dsurface=D,origin=complex(*job['origin_xy']),allocation=A)
            v.verify_chunks(e.chunks)
            target=make_post_escape_matchable_code(dcolor=5,dsurface=D)
            if reflected:target=target.with_transformed_coords(lambda q:q.conjugate())
            assert e.final_code==target and encoded_qubits(target)==2
            initial=make_color_code(5,obs_location='all').with_transformed_coords(e.reference.frame)
            parts={f'original_{i}':c for i,c in enumerate(e.reference.escape_chunks) if isinstance(c,gen.Chunk)}
            circuit=e.circuit().flattened()
            row.update(geometry=e.metadata,status='auditing')
            g.write(folder/name,row)
            full=v.study.atlas.DirectGraftEscape(frame=e.reference.frame,ic_chunks=e.reference.ic_chunks,
                circuit=circuit,target=e.final_code,final_checks=tuple((t.basis,t.data_set) for t in e.final_code.tiles),
                physical_parts=parts,metadata=dict(dcolor=5,target_size=D))
            prototype=ROOT/'code/docs/ic_d5_reflected_restore_20261207/prototype.json'
            cached=g.read(prototype) if D==15 and job['origin_xy']==[4,2] and reflected and prototype.exists() else None
            if cached and cached['passed'] and v.study.atlas.cmp.digest(circuit)==v.study.atlas.cmp.digest(stim.Circuit(prototype.with_suffix('.stim').read_text())):
                audit=cached['audit']
                row.update(reused_identical_prototype=str(prototype.relative_to(ROOT)),
                    prototype_sha256=g.sha(prototype),prototype_circuit_sha256=g.sha(prototype.with_suffix('.stim')))
            else:audit=v.study.atlas.audit(full,initial,e.final_code)
            row.update(audit=audit,final_encoded_qubits=2,
                endpoint_contract_satisfied=True,selected_protocol='original_d5_endpoint_restoration',
                original_IC_data_may_be_reused_only_after_intermediate_escape=True,
                required_xy=v.study.atlas.cmp.xy(e.as_winner_branch().required_qubits))
        row.update(passed=row['audit']['passed'],status='validated' if row['audit']['passed'] else 'single_fault_audit_failed',
                   circuit_sha256=v.study.atlas.cmp.digest(circuit))
        (folder/name.replace('.json','.stim')).write_text(str(circuit)+'\n')
    except Exception as ex:row.update(status='construction_or_audit_failed',error=repr(ex),traceback=traceback.format_exc())
    row.update(completed=True,seconds=time.monotonic()-start)
    g.write(folder/name,row);return row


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
