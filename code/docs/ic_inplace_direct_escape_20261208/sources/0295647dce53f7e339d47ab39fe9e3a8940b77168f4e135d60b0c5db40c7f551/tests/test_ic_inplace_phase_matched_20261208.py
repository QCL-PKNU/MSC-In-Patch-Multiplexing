"""Check whether rough/smooth orientation accounts for a shifted seam failure."""
from test_ic_inplace_direct_escape_20261208 import OUT,write,study,json,time,traceback
from cultiv._construction._inplace_phase_matched_graft import make_phase_matched_base
from cultiv._construction._direct_graft import solve_syndrome_preserving_graft,ablate_reference_graft,make_direct_graft_round
from cultiv._construction._anchored_graft import make_connected_candidate
from cultiv._construction._anchored_matchable import assign_seam_colors


def test_d3_edge_phase_matched():
    study.configure()
    contract=json.loads((OUT/'contract.json').read_text())
    job=contract['jobs']['d3_D15_j0075']['input']
    A=study.allocation(15)
    row=dict(input=job,scientific_task_complete=False,
             new_design='fixed geometric D boundary; rough/smooth orientation exchanged',passed=False)
    start=time.monotonic()
    try:
        base=make_phase_matched_base(3,15,complex(*job['origin_xy']),A)
        row['base']=base.diagnose()
        first,init,info=solve_syndrome_preserving_graft(base,time_limit=90,
            require_final_degree_two=True,require_single_logical=True)
        row['search']=info
        if first is not None:
            final=ablate_reference_graft(first)
            colors,_=assign_seam_colors(first)
            row['recipe']=study.atlas.recipe(first,init)
            circuit,parts=make_connected_candidate(first,init,rounds=3,round_factory=make_direct_graft_round,
                check_colors=colors,final_candidate=final,final_rounds=2,preserve_boundary_detectors=True,
                preserve_transition_products=True,measured_round_records=True)
            e=study.atlas.DirectGraftEscape(frame=first.frame,
                ic_chunks=[c.with_transformed_coords(first.frame) for c in study.atlas.make_inject_and_cultivate_chunks_d3(style='unitary')],
                circuit=circuit,target=first.target,final_checks=tuple(final.all_checks),physical_parts=parts,
                metadata=dict(dcolor=3,target_size=15))
            assert e.required_qubits<=A
            row['audit']=study.atlas.audit(e,first.initial,final.fixed)
            row['passed']=row['audit']['passed']
            (OUT/'phase_matched_d3_D15_0075.stim').write_text(str(circuit.flattened())+'\n')
    except Exception as ex:row.update(error=repr(ex),traceback=traceback.format_exc())
    row.update(completed=True,seconds=time.monotonic()-start)
    write(OUT/'phase_matched_d3_D15_0075.json',row)
