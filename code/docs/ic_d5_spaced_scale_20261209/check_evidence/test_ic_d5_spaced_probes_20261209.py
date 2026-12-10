"""Search two new d5 interiors within the unchanged direct-graft measurement family."""
import multiprocessing
from pathlib import Path
import time
import traceback
import test_ic_d5_spaced_scale_20261209 as main
from test_ic_d3_d23_central_refine_20261209 import solve_extended
study=main.study
OUT=main.OUT/'probes'

def worker(task):
    D,j=task;study.configure()
    inv=main.read(main.source(D)/'inventory.json');job=next(r for r in inv['jobs'] if r['job']==j)
    old=main.source(D)/'jobs'/f'{j:04d}.json'
    row=dict(job,completed=False,passed=False,previous_evidence=str(old.relative_to(main.ROOT)),
        previous_sha256=study.sha(old),source_sha256=study.sha(Path(__file__)),
        search_adapter_sha256=study.sha(main.ROOT/'tests/test_ic_d3_d23_central_refine_20261209.py'),
        time_limit_per_solve=180,selected_protocol='previous_direct_graft')
    path=OUT/f'd5_D{D}'/f'{j:04d}.json';study.atlas.write(path,row);started=time.monotonic()
    original=study.atlas.solve_syndrome_preserving_graft
    study.atlas.solve_syndrome_preserving_graft=solve_extended
    try:
        e,initial,final,ev=study.construct(job,seconds=180);row['construction']=ev
        if e is None:row['status']='no_witness_found'
        else:
            from cultiv._construction._surface_code import make_surface_code
            assert e.required_qubits<=make_surface_code(D,D).used_set
            assert ev['grown']['encoded_qubits']==1 and ev['final']['encoded_qubits']==2
            assert ev['grown']['anticommuting_pairs']==ev['final']['anticommuting_pairs']==0
            row['audit']=study.atlas.audit(e,initial,final);row['passed']=row['audit']['passed']
            row['status']='validated' if row['passed'] else 'single_fault_audit_failed'
            circuit=e.circuit.flattened();path.with_suffix('.stim').write_text(str(circuit)+'\n')
            row.update(circuit_sha256=study.atlas.cmp.digest(circuit),required_xy=study.atlas.cmp.xy(e.required_qubits))
    except Exception as ex:
        row.update(status='construction_or_audit_failed',error=repr(ex),traceback=traceback.format_exc())
    finally:study.atlas.solve_syndrome_preserving_graft=original
    row.update(completed=True,seconds=time.monotonic()-started);study.atlas.write(path,row)
    return row

def test_new_interiors():
    with multiprocessing.get_context('spawn').Pool(2) as pool:rows=list(pool.imap_unordered(worker,[(15,118),(23,519)]))
    assert all(r['completed'] for r in rows)
    study.atlas.write(OUT/'summary.json',dict(rows=rows,completed=True,
        passed=[(r['D'],r['job']) for r in rows if r['passed']],
        scope='Search completion; passed flags, not pytest alone, give circuit acceptance.'))
