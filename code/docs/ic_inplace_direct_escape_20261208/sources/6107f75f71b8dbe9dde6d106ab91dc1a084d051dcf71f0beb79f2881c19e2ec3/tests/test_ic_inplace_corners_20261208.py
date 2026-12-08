"""Re-run strict physical audits of all 24 frozen corner rotations."""
import json
import hashlib
import time
from pathlib import Path
import gen
import ic_corner_inclusive_20261126 as study
from cultiv._construction._positioned_escape import SiteFrame,make_positioned_escape,_chunk_qubits
from cultiv._construction._surface_code import make_surface_code
from cultiv._construction._color_code import make_color_code
from test_ic_inplace_direct_escape_20261208 import OUT,write


def worker(task):
    study.configure();d,D,site=task;frame=SiteFrame(complex(*site['origin_xy']),1j**site['turn'],site['reflected'])
    start=time.monotonic();ref=make_positioned_escape(dcolor=d,dsurface=D,frame=frame,r_growing=d,r_end=2)
    parts={}
    def collect(chunks):
        for ch in chunks:
            if isinstance(ch,gen.ChunkLoop):collect(ch.chunks)
            elif isinstance(ch,gen.Chunk):parts[f'escape_{len(parts)}']=ch
    collect(ref.escape_chunks)
    e=study.atlas.DirectGraftEscape(frame=frame,ic_chunks=ref.ic_chunks,circuit=ref.connected_circuit(),
        target=make_surface_code(D,D).with_transformed_coords(frame),
        final_checks=tuple((t.basis,t.data_set) for t in ref.final_code.tiles if t.data_set),physical_parts=parts,
        metadata=dict(dcolor=d,target_size=D,original_corner_reference=True,seed_moved=False,intermediate_escape_size=None))
    assert e.required_qubits<=study.allocation(D)
    assert e.target.data_set==make_surface_code(D,D).data_set
    used=set(_chunk_qubits(ref.ic_chunks))
    assert used=={complex(*p) for p in site['support_xy']}
    folder=OUT/f'corner_recheck/d{d}_D{D}'
    previous=folder/f"turn{site['turn']}.json"
    payload=(str(e.circuit.flattened())+'\n').encode()
    if previous.exists():
        old=json.loads(previous.read_text())
        if old['audit']['passed'] and old['circuit_sha256']==hashlib.sha256(payload).hexdigest():return old
    result=study.atlas.audit(e,make_color_code(d,obs_location='all').with_transformed_coords(frame),ref.final_code)
    cp=folder/f"turn{site['turn']}.stim";cp.parent.mkdir(parents=True,exist_ok=True);cp.write_text(str(e.circuit.flattened())+'\n')
    row=dict(d=d,D=D,site_index=site['index'],turn=site['turn'],origin_xy=site['origin_xy'],
        circuit_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),audit=result,seconds=time.monotonic()-start,
        protocol='original Gidney corner rotated at the selected IC position',seed_moved=False,intermediate_escape_size=None)
    write(cp.with_suffix('.json'),row)
    assert result['passed']
    return row


def test_all_corners():
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    contract=json.loads((OUT/'contract.json').read_text());tasks=[]
    for name,layout in contract['layouts'].items():
        for site in layout['sites']:
            job=contract['jobs'][f"{name}_j{site['job']:04d}"]['input']
            if job['location_class']=='corner':tasks.append((job['d'],job['D'],site))
    assert len(tasks)==24
    with ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork')) as pool:rows=list(pool.map(worker,tasks))
    write(OUT/'corner_recheck/summary.json',dict(passed=len(rows),total=24,all_passed=all(r['audit']['passed'] for r in rows),
        scope='actual rotated circuits; signed XYZ, 256 noiseless shots, exhaustive DEM single faults and existing decoder',
        new_parallel_or_million_shots=False))
