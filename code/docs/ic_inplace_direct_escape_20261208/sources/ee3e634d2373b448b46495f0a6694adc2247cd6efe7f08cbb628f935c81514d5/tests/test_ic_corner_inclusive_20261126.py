from collections import Counter
import json
import multiprocessing
import os
import pytest
import ic_corner_inclusive_20261126 as study
from test_ic_distance_rank_diagnosis_20261126 import diagnose


def test_hardware_and_original_corners():
    rows=[]
    for D in (15,19,23):
        A=study.allocation(D);old=study.OLD_ALLOCATION(D);center=D-1
        corners=[]
        for d in (3,5):
            e,initial,final=study.original_corner(d,D)
            audit=study.atlas.audit(e,initial,final)
            rank=diagnose([(t.basis,t.data_set) for t in final.tiles],final.data_set)
            assert rank['encoded_qubits']=={3:1,5:2}[d]
            assert audit['passed'] and not rank['anticommuting_pairs']
            occupied=set();frames=[]
            for turn in range(4):
                placed=study.operational.candidate_isometry(e,turn=turn)
                assert placed.required_qubits<=A
                support=study.atlas._chunk_qubits(placed.ic_chunks)
                assert not occupied & support
                occupied.update(support)
                frames.append(dict(origin_xy=[placed.frame.origin.real,placed.frame.origin.imag],
                    turn=turn,required_xy=study.atlas.cmp.xy(placed.required_qubits),
                    IC_support_xy=study.atlas.cmp.xy(support)))
            p=study.OUT/'original_corners'/f'd{d}_D{D}'
            p.parent.mkdir(parents=True,exist_ok=True)
            p.with_suffix('.stim').write_text(str(e.circuit)+'\n')
            result=dict(d=d,D=D,audit=audit,final_rank=rank,frames=frames,
                circuit_sha256=study.atlas.cmp.digest(e.circuit))
            study.atlas.write(p.with_suffix('.json'),result)
            corners.append(result)
        rows.append(dict(D=D,old_qubits=len(old),new_qubits=len(A),
            added_qubits=len(A-old),added_xy=study.atlas.cmp.xy(A-old),allocation_xy=study.atlas.cmp.xy(A),
            original_d3_and_d5_four_corners_audited=True))
        study.atlas.write(study.OUT/'hardware.json',dict(rows=rows,
            definition='Old allocation union all four original d5 connected IC+Escape supports; identical for d3 and d5.',
            D_data_boundary_unchanged=True,p=1e-4,gap=20,loser_reset='ideal zero-duration'))


def test_inventory():
    study.configure()
    rows=[]
    for d in (3,5):
        for D in (15,19,23):
            inv=study.atlas.inventory(d,D)
            study.atlas.write(study.OUT/f'd{d}_D{D}'/'inventory.json',inv)
            origins={(tuple(s['origin_xy']),s['turn']) for s in inv['sites'] if not s['reflected']}
            center=D-1
            assert all(((float((center-1j**t*center).real),float((center-1j**t*center).imag)),t) in origins for t in range(4))
            rows.append(dict(d=d,D=D,sites=len(inv['sites']),jobs=len(inv['jobs']),
                local_fit=sum(not j['local_missing_xy'] for j in inv['jobs']),all_four_original_corners_present=True))
    study.atlas.write(study.OUT/'inventory_summary.json',rows)


@pytest.mark.parametrize('d,D',[(d,D) for d in (3,5) for D in (15,19,23)],
    ids=[f'd{d}_D{D}' for d in (3,5) for D in (15,19,23)])
def test_search(d,D):
    study.configure()
    folder=study.OUT/f'd{d}_D{D}'
    inv=json.loads((folder/'inventory.json').read_text())
    rows=[]
    workers=int(os.environ.get('IC_CORNER_WORKERS',4))
    with multiprocessing.get_context('spawn').Pool(workers) as pool:
        for row in pool.imap_unordered(study.worker,inv['jobs']):
            rows.append(row)
            study.atlas.write(folder/'status.json',dict(completed=len(rows),total=len(inv['jobs']),
                counts=dict(Counter(r['status'] for r in rows))))
    assert len(rows)==len(inv['jobs'])
    study.atlas.write(folder/'search_summary.json',dict(completed=True,total=len(rows),
        counts=dict(Counter(r['status'] for r in rows))))
