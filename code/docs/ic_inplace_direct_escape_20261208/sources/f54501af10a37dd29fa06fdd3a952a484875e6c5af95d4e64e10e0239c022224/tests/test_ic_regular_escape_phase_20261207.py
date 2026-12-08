"""New boundary-aware Escape construction; old evidence remains immutable."""
from dataclasses import replace
from pathlib import Path
import json
import multiprocessing
import time
import traceback

import gen
import pytest
import ic_corner_inclusive_20261126 as study
from cultiv._construction._regular_graft_phase import make_regular_base, logical_choices, target_for_hardware
from cultiv._construction._anchored_graft import make_connected_candidate
from cultiv._construction._direct_graft import solve_syndrome_preserving_graft, ablate_reference_graft, make_direct_graft_round
from cultiv._construction._anchored_matchable import assign_seam_colors
from cultiv._construction._interior_three_boundary import ablate_three_boundary, complete_three_boundary_ablation
from cultiv._construction._staged_three_boundary import code_change
from cultiv._construction._integration import flow_to_extra_coords

ROOT = study.ROOT
OLD = ROOT/'code/docs/ic_edge_first_validation_20261207'
OUT = ROOT/'code/docs/ic_regular_escape_phase_20261207'


from cultiv._construction._regular_graft_phase import ablate_phase as ablate_reference_graft, make_phase_round as make_direct_graft_round, ablate_third_phase as ablate_three_boundary, complete_third_phase as complete_three_boundary_ablation


def construct(job, *, seconds=30):
    d,D = job['d'],job['D']; origin=complex(*job['origin_xy'])
    A=study.allocation(D); center=D-1
    reflected=job['reflected_allocation']
    if reflected:A=frozenset(center+(q-center).conjugate() for q in A)
    attempts=[]
    first=None
    # Try each equivalent target boundary representative, without modifying
    # the encoded target or applying a logical operation to the input.
    for xs,zs,_ in logical_choices(target_for_hardware(D,reflected)):
        attempt=dict(logical_sides=[xs,zs],reflected_target=reflected)
        attempts.append(attempt)
        try:
            base=make_regular_base(d,D,origin,A,reflected=reflected,logical_sides=(xs,zs))
            first,init,info=solve_syndrome_preserving_graft(base,time_limit=seconds,
                require_final_degree_two=True,final_fixed_candidate=ablate_reference_graft(base),require_single_logical=True)
            attempt['first_search']=info
            if first is None:continue
            final=ablate_reference_graft(first)
            attempt.update(grown=first.diagnose(),first_final=final.diagnose())
            colors,_=assign_seam_colors(first)
            if final.diagnose()['encoded_qubits']!={3:1,5:2}[d] or (d==3 and job['location_class']=='interior'):
                if d!=3:raise ValueError('d5 final logical count differs from approved reference')
                base3=make_regular_base(d,D,origin,A,reflected=reflected,logical_sides=(xs,zs),third_interface=True)
                third,init3,info3=solve_syndrome_preserving_graft(base3,time_limit=seconds,
                    require_final_degree_two=True,final_fixed_candidate=ablate_three_boundary(base3),
                    min_degree=1,require_single_logical=True,
                    required_anticommutations=[('X',{origin+2j,origin+1+3j})])
                attempt['third_search']=info3
                if third is None:continue
                final=complete_three_boundary_ablation(third)
                if final.diagnose()['encoded_qubits']!=1:raise ValueError('final d3 k != 1')
                _,parts=make_connected_candidate(first,init,rounds=d,round_factory=make_direct_graft_round,
                    check_colors=colors,preserve_boundary_detectors=True,return_chunks=True,measured_round_records=True)
                chunks=parts.pop('construction_chunks')
                factory=lambda c:make_direct_graft_round(c,seam_first=True)
                reflow,transition,idle,ch=code_change(first,third,initialization=init3,
                    round_factory=factory,old_colors=colors,measured_round_records=True)
                chunks.extend([reflow,transition,idle*(d-1)])
                parts.update(third_attachment=transition,third_idle=idle,third_attachment_channel=ch)
                colors,_=assign_seam_colors(third)
                reflow,transition,idle,ch=code_change(third,final,initialization=init3,
                    round_factory=factory,old_colors=colors,measured_round_records=True)
                chunks.extend([reflow,transition,idle])
                parts.update(transition=transition,final_idle=idle,ablation_channel=ch)
                circuit=gen.compile_chunks_into_circuit(chunks,add_mpp_boundaries=True,
                                                       flow_to_extra_coords_func=flow_to_extra_coords)
                attempt['third_recipe']=study.atlas.recipe(third,init3)
            else:
                circuit,parts=make_connected_candidate(first,init,rounds=d,round_factory=make_direct_graft_round,
                    check_colors=colors,final_candidate=final,final_rounds=2,
                    preserve_boundary_detectors=True,preserve_transition_products=True,measured_round_records=True)
            attempt.update(first_recipe=study.atlas.recipe(first,init),final=final.diagnose())
            factory=study.atlas.make_inject_and_cultivate_chunks_d3 if d==3 else study.atlas.make_inject_and_cultivate_chunks_d5
            e=study.atlas.DirectGraftEscape(frame=first.frame,
                ic_chunks=[ch.with_transformed_coords(first.frame) for ch in factory(style='unitary')],
                circuit=circuit,target=first.target,final_checks=tuple(final.all_checks),physical_parts=parts,
                metadata=dict(dcolor=d,target_size=D,input_channel=parts['input_channel']))
            assert e.required_qubits <= A
            audit=study.atlas.audit(e,first.initial,final.fixed)
            attempt['audit']=audit
            if audit['passed']:return e,first.initial,final.fixed,attempts
        except Exception as ex:
            attempt.update(error=repr(ex),traceback=traceback.format_exc())
    return None,None,None,attempts


def worker(job):
    study.configure()
    from ic_site_atlas_scip_20261126 import scip_milp
    study.atlas.direct_graft_module.milp=scip_milp
    start=time.monotonic()
    row=dict(**job,passed=False)
    try:
        e,initial,final,attempts=construct(job,seconds=20)
        row['attempts']=attempts
        if e is not None:
            row.update(passed=True,output_logicals=[{b:[[q.real,q.imag] for q in final.get_observable_by_basis(0,b).keys()] for b in 'XZ'}],
                       circuit_sha256=study.atlas.cmp.digest(e.circuit.flattened()))
            cp=OUT/f"d{job['d']}_D{job['D']}"/f"{job['job']:04d}.stim"
            cp.parent.mkdir(parents=True,exist_ok=True);cp.write_text(str(e.circuit.flattened())+'\n')
    except Exception as ex:row.update(error=repr(ex),traceback=traceback.format_exc())
    row.update(completed=True,seconds=time.monotonic()-start)
    study.atlas.write(OUT/f"d{job['d']}_D{job['D']}"/f"{job['job']:04d}.json",row)
    return row


def test_new_boundary_representatives():
    """Representative new positions before extending the complete inventory."""
    selected={(3,15):[425,75],(3,19):[364,164],(3,23):[1009],
              (5,15):[280,119],(5,19):[113],(5,23):[62,342]}
    tasks=[]
    for (d,D),jobs in selected.items():
        for j in jobs:
            old=json.loads((OLD/f'd{d}_D{D}'/'jobs'/f'{j:04d}.json').read_text())
            tasks.append({k:old[k] for k in ('d','D','job','origin_xy','reflected_allocation','location_class')})
    study.atlas.write(OUT/'plan.json',dict(jobs=tasks,unchanged_layout=True,unchanged_hardware=True,
        paper='https://arxiv.org/html/2409.17595v1#S2.SS4',
        new_implementation_sha256=study.sha(ROOT/'code/src/cultiv/_construction/_regular_graft_phase.py'),
        runner_sha256=study.sha(Path(__file__))))
    done=[]
    with multiprocessing.get_context('spawn').Pool(4) as pool:
        for row in pool.imap_unordered(worker,tasks):
            done.append(row)
            study.atlas.write(OUT/'progress.json',dict(completed=len(done),total=len(tasks),passed=sum(r['passed'] for r in done)))
    assert len(done)==len(tasks)
    assert all(r['completed'] for r in done)
