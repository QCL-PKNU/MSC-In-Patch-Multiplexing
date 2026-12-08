"""Reuse a fully audited identical circuit if it also fits the reflected allocation."""
import json
import pytest
import ic_site_atlas_20261126 as atlas

def transfers(d,D):
    folder=atlas.OUT/f'd{d}_D{D}'
    inv=json.loads((folder/'inventory.json').read_text())
    jobs={j['job']:json.loads((folder/'jobs'/f"{j['job']:04d}.json").read_text()) for j in inv['jobs']}
    by_origin={(tuple(j['origin_xy']),j['reflected_allocation']):j for j in inv['jobs']}
    c=D-1;A=atlas.cmp.existing_allocation(D);reflected={c+(q-c).conjugate() for q in A}
    found=[]
    for j,r in jobs.items():
        if not r['passed']:continue
        other=by_origin.get((tuple(r['origin_xy']),not r['reflected_allocation']))
        if other is None or jobs[other['job']]['passed']:continue
        required={complex(*q) for q in r['required_xy']}
        target=reflected if other['reflected_allocation'] else A
        if required<=target:found.append(dict(source=j,target=other['job'],origin_xy=r['origin_xy']))
    return found

def test_transfer_inventory():
    rows=[dict(d=d,D=D,transfers=transfers(d,D)) for d in (3,5) for D in (15,19,23)]
    atlas.write(atlas.OUT/'allocation_transfer_inventory.json',rows)

@pytest.mark.parametrize('d,D',[(d,D) for d in (3,5) for D in (15,19,23)],
                         ids=[f'd{d}_D{D}' for d in (3,5) for D in (15,19,23)])
def test_apply_completed_transfer(d,D):
    folder=atlas.OUT/f'd{d}_D{D}'
    assert json.loads((folder/'refinement_summary.json').read_text())['completed']
    inv=json.loads((folder/'inventory.json').read_text());plan=transfers(d,D);applied=[]
    for transfer in plan:
        sp=folder/'jobs'/f"{transfer['source']:04d}.json"
        tp=folder/'jobs'/f"{transfer['target']:04d}.json"
        source=json.loads(sp.read_text());old=json.loads(tp.read_text())
        assert not old['passed'] and source['passed'] and source['audit']['passed']
        circuit=atlas.stim.Circuit(sp.with_suffix('.stim').read_text())
        assert atlas.cmp.digest(circuit)==source['circuit_sha256']
        actual={complex(*p[:2]) for p in circuit.get_final_qubit_coordinates().values()}
        assert actual<={complex(*q) for q in source['required_xy']}
        atlas.write(folder/'before_identical_circuit_transfer'/tp.name,old)
        job=next(j for j in inv['jobs'] if j['job']==transfer['target'])
        row={**source,**job, 'status':'validated',
             'identical_circuit_transfer':dict(source_job=transfer['source'],
                 circuit_sha256=source['circuit_sha256'],
                 reason='Identical canonical circuit and audit; complete support also contained in this allocation.')}
        tp.with_suffix('.stim').write_text(str(circuit)+'\n')
        atlas.write(tp,row);applied.append(transfer)
    atlas.write(folder/'allocation_transfers.json',dict(applied=applied,completed=True))
