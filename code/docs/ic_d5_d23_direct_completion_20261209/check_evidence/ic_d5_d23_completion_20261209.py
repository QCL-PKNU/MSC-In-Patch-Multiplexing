"""Longer exact-constraint searches at the fixed d5 D23 orange orbit.

Scientific acceptance remains the original circuit audit. Search witnesses are
saved before physical compilation, and previous reports remain read-only.
"""
from pathlib import Path
import time
import traceback
import test_ic_d5_spaced_scale_20261209 as main
import test_ic_d5_spaced_templates_20261209 as templates
import ic_site_atlas_sat_20261126 as sat
from ic_site_atlas_cryptosat_20261126 import NativeXorSolver
from cultiv._construction._surface_code import make_surface_code
study=main.study
ROOT=main.ROOT
OUT=ROOT/'code/docs/ic_d5_d23_direct_completion_20261209'
STOP=OUT/'accepted_witness.json'


def exact_long(candidate, *, time_limit=1800, tag='native', **kwargs):
    deadline=time.monotonic()+time_limit;started=time.monotonic();progress=OUT/'progress'/f'{tag}.json'
    stats=dict(tag=tag,started=True,sat_calls=0,models=0,added_cuts=0,seconds=0)
    class LongNative(NativeXorSolver):
        def add_clause(self,clause):
            super().add_clause(clause);stats['added_cuts']+=1
        def solve_limited(self, *, assumptions, expect_interrupt):
            while not self.stopped and time.monotonic()<deadline:
                if STOP.exists():
                    stats['stopped_after_other_validated_witness']=True;return None
                remaining=deadline-time.monotonic()
                result,values=self.solver.solve(assumptions=assumptions,time_limit=min(30,remaining))
                stats['sat_calls']+=1;stats['seconds']=time.monotonic()-started
                stats['last_sat_result']=result;stats['models']+=int(result is True)
                study.atlas.write(progress,stats)
                if result is None:continue
                if result:
                    assert all(any((values[abs(v)] if v>0 else not values[abs(v)]) for v in cl) for cl in self.clauses)
                    self.model=[j if value else -j for j,value in enumerate(values) if j]
                return result
            return None
    old=sat.Solver;sat.Solver=LongNative
    try:
        result,init,info=sat.solve_sat(candidate,time_limit=time_limit,**kwargs)
        info.update(engine='Existing native XOR constraints, persistent solver in 30s slices',progress=stats)
        return result,init,info
    finally:sat.Solver=old


def job():
    inv=main.read(main.source(23)/'inventory.json')
    return next(r for r in inv['jobs'] if r['job']==519)


def run(tag,solver,budget):
    study.configure();j=job();path=OUT/'attempts'/f'{tag}.json';start=time.monotonic()
    row=dict(j,tag=tag,completed=False,passed=False,selected_protocol='previous_direct_graft',
        seconds_per_solve=budget,source_sha256=study.sha(Path(__file__)),
        previous_evidence_sha256=study.sha(main.OUT/'probes/d5_D23/0519.json'),
        same_IC_position=True,same_allocation=True,same_measurement_family=True)
    study.atlas.write(path,row)
    def saved_solver(candidate,**kwargs):
        result,init,info=solver(candidate,**kwargs)
        if result is not None:
            stage=OUT/'stages'/f'{tag}.json'
            study.atlas.write(stage,dict(recipe=study.atlas.recipe(result,init),solver=info,diagnosis=result.diagnose(),
                frame_origin=[candidate.frame.origin.real,candidate.frame.origin.imag],
                source_sha256=study.sha(Path(__file__))))
        return result,init,info
    previous=study.atlas.solve_syndrome_preserving_graft;study.atlas.solve_syndrome_preserving_graft=saved_solver
    try:
        e,initial,final,ev=study.construct(j,seconds=budget);row['construction']=ev
        if e is None:row['status']='no_witness_found'
        else:
            assert e.required_qubits<=make_surface_code(23,23).used_set
            assert ev['grown']['encoded_qubits']==1 and ev['final']['encoded_qubits']==2
            assert ev['grown']['anticommuting_pairs']==ev['final']['anticommuting_pairs']==0
            row['status']='physical_audit_running';study.atlas.write(path,row)
            c=e.circuit.flattened();path.with_suffix('.stim').write_text(str(c)+'\n')
            row.update(circuit_sha256=study.atlas.cmp.digest(c),required_xy=study.atlas.cmp.xy(e.required_qubits))
            row['audit']=study.atlas.audit(e,initial,final);row['passed']=row['audit']['passed']
            row['status']='validated' if row['passed'] else 'single_fault_audit_failed'
    except Exception as ex:
        row.update(status='construction_or_audit_failed',error=repr(ex),traceback=traceback.format_exc())
    finally:study.atlas.solve_syndrome_preserving_graft=previous
    row.update(completed=True,seconds=time.monotonic()-start);study.atlas.write(path,row)
    if row['passed']:study.atlas.write(STOP,dict(path=str(path.relative_to(ROOT)),sha256=study.sha(path)))
    return row


def long_worker(mode):
    tag=mode+'_1800'
    if mode=='native':
        solver=lambda candidate,**kwargs:exact_long(candidate,tag=tag,**kwargs)
    else:
        templates.TEMPLATE=int(mode.removeprefix('template'))
        templates.solve_extended=lambda candidate,**kwargs:exact_long(candidate,tag=tag,**kwargs)
        solver=templates.solve_template
    return run(tag,solver,1800)
