"""Full regular d5 layouts, with physical state transfer where a local graft does not fit."""
from pathlib import Path
import multiprocessing
import time
import traceback
import pytest
import stim
import test_ic_d5_transport_layout_20261207 as layout
import test_ic_d5_complete_20261207 as previous
import ic_regular_escape_branch_audit_20261207 as branches
from cultiv._construction._transported_ic_escape import make_transported_ic_escape
from cultiv._construction._restored_d5_boundary_escape import encoded_qubits
from cultiv._construction._color_code import make_color_code
from cultiv._construction._escape_stage import make_post_escape_matchable_code

g=previous.g;v=previous.v;ROOT=g.ROOT
OUT=ROOT/'code/docs/ic_d5_transport_complete_20261207'
LAYOUTS=layout.LAYOUTS


def route_worker(job):
    v.study.configure();start=time.monotonic();D=job['D']
    name=f"{job['job']:04d}.json";folder=OUT/f'd5_D{D}/jobs';folder.mkdir(parents=True,exist_ok=True)
    row=dict(job,passed=False,completed=False)
    try:
        old=None
        for p in (previous.OUT/f'd5_D{D}/jobs'/name,g.SOURCE/f'd5_D{D}/jobs'/name):
            if p.exists() and g.read(p)['passed']:old=p;break
        if old is not None:
            prior=g.read(old);cp=old.with_suffix('.stim');circuit=stim.Circuit(cp.read_text())
            assert v.study.atlas.cmp.digest(circuit)==prior['circuit_sha256']
            assert prior['audit']['passed'] and prior['audit']['complete_channel']['quantum_channel_preserved']
            row=dict(prior,selected_protocol=prior.get('selected_protocol','previous_direct_graft'),
                selected_source=str(old.relative_to(ROOT)),selected_source_sha256=g.sha(old),
                selected_circuit_file_sha256=g.sha(cp))
        else:
            A=v.study.allocation(D);reflected=job['reflected_allocation']
            if reflected:A=frozenset(q.conjugate() for q in A)
            e=make_transported_ic_escape(dsurface=D,origin=complex(*job['origin_xy']),allocation=A,
                                         reflected_endpoint=reflected)
            v.verify_chunks(e.chunks)
            target=make_post_escape_matchable_code(dcolor=5,dsurface=D)
            if reflected:target=target.with_transformed_coords(lambda q:q.conjugate())
            assert e.final_code==target and encoded_qubits(target)==2
            initial=make_color_code(5,obs_location='all').with_transformed_coords(e.reference.frame)
            circuit=e.circuit().flattened()
            row.update(geometry=e.metadata,status='auditing');g.write(folder/name,row)
            full=v.study.atlas.DirectGraftEscape(frame=e.reference.frame,ic_chunks=e.reference.ic_chunks,
                circuit=circuit,target=e.final_code,final_checks=tuple((t.basis,t.data_set) for t in e.final_code.tiles),
                physical_parts={},metadata=dict(dcolor=5,target_size=D))
            prototype=ROOT/'code/docs/ic_d5_central_transport_20261207/prototype.json'
            cached=g.read(prototype) if D==15 and job['job']==119 and prototype.exists() else None
            if cached and cached['passed'] and v.study.atlas.cmp.digest(circuit)==v.study.atlas.cmp.digest(stim.Circuit(prototype.with_suffix('.stim').read_text())):
                audit=cached['audit']
                row.update(reused_identical_prototype=str(prototype.relative_to(ROOT)),
                    prototype_sha256=g.sha(prototype),prototype_circuit_sha256=g.sha(prototype.with_suffix('.stim')))
            else:audit=v.study.atlas.audit(full,initial,e.final_code)
            row.update(audit=audit,final_encoded_qubits=2,endpoint_contract_satisfied=True,
                selected_protocol='pre_graft_encoded_state_transport',
                required_xy=v.study.atlas.cmp.xy(e.as_winner_branch().required_qubits))
        row.update(passed=row['audit']['passed'],status='validated' if row['audit']['passed'] else 'single_fault_audit_failed',
                   circuit_sha256=v.study.atlas.cmp.digest(circuit))
        (folder/name.replace('.json','.stim')).write_text(str(circuit)+'\n')
    except Exception as ex:row.update(status='construction_or_audit_failed',error=repr(ex),traceback=traceback.format_exc())
    row.update(completed=True,seconds=time.monotonic()-start)
    g.write(folder/name,row);return row


@pytest.mark.parametrize('D',[15,19,23])
def test_01_validate_routes(D):
    plan=g.read(layout.OUT/f'd5_D{D}/plan.json');done=[]
    assert plan['layout_sha256']==g.sha(LAYOUTS/f'd5_D{D}.json')
    with multiprocessing.get_context('spawn').Pool(4) as pool:
        for row in pool.imap_unordered(route_worker,plan['jobs']):
            done.append(row)
            g.write(OUT/f'd5_D{D}/route_progress.json',dict(completed=len(done),total=len(plan['jobs']),
                passed=sum(r['passed'] for r in done),failures=[dict(job=r['job'],status=r['status']) for r in done if not r['passed']]))
    assert all(r['passed'] for r in done),[(r['job'],r.get('error',r['status'])) for r in done if not r['passed']]


@pytest.mark.parametrize('D',[15,19,23])
def test_02_parallel_ic_million(D,monkeypatch):
    monkeypatch.setattr(v,'OUT',OUT);monkeypatch.setattr(v,'LAYOUTS',LAYOUTS)
    v.test_parallel_ic_million(5,D)


@pytest.mark.parametrize('D',[15,19,23])
def test_03_all_winners_and_selection(D,monkeypatch):
    monkeypatch.setattr(v,'OUT',OUT);monkeypatch.setattr(v,'LAYOUTS',LAYOUTS)
    branches.test_all_winners_in_full_parallel_layout(5,D)
    r=g.read(OUT/f'd5_D{D}/branch_validation.json')
    assert r['all_sites_escape_validated'] and r['unresolved_branches']==0
