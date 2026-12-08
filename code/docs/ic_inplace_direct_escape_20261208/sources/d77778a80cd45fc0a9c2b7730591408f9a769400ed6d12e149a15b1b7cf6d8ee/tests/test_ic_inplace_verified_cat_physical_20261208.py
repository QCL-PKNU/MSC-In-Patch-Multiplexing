"""Full gate-level audit; known-Pauli preparation blocks never move the IC."""
import json,time,traceback,hashlib
import gen
import ic_corner_inclusive_20261126 as study
import cultiv._construction._anchored_graft as algebra
from cultiv._construction._inplace_encoded_site import make_encoded_site_graft,code_rank
from cultiv._construction._inplace_encoded_site_circuit import initialization_from_exterior_code,physical_candidate,make_flagged_path_round
from cultiv._construction._inplace_preparation_repetition import candidate,protect_preparations
from cultiv._construction._inplace_surface_ablation import pad_shared_data_domain,padding_resource_prefix
from cultiv._construction._anchored_matchable import assign_seam_colors
from test_ic_inplace_direct_escape_20261208 import OUT,write
from test_ic_inplace_encoded_site_circuit_20261208 import source_snapshot


def run_cat_physical(key):
    from ic_site_atlas_scip_20261126 import scip_milp
    study.configure();algebra.milp=scip_milp
    j=json.loads((OUT/'contract.json').read_text())['jobs'][key]['input'];d,D=j['d'],j['D'];A=study.allocation(D)
    if j['reflected_allocation']:A=frozenset(D-1+(q-(D-1)).conjugate() for q in A)
    folder=OUT/'verified_cat/physical'/key;start=time.monotonic()
    row=dict(input=j,source_snapshot=source_snapshot(),passed=False,stage='static_design')
    def save():row['seconds']=time.monotonic()-start;write(folder/'audit.json',row)
    save()
    try:
        g=make_encoded_site_graft(d,D,complex(*j['origin_xy']),A,reflected=j['reflected_allocation'],reuse_measurement_pair=False,preferred_contraction_basis='X',protect_input_channel=True)
        c=candidate(g);c.dcolor=d;c.dsurface=D
        from test_ic_inplace_compact_preparation_20261208 import search_compact
        best,search=search_compact(g)
        assert best is not None
        score,init,pattern=best
        row.update(preparation_pattern=pattern,preparation_search=search)
        save()
        g,init,info=protect_preparations(g,init,A,distance=d,D=D)
        row['preparation_protection']=info;save()
        g,distances=pad_shared_data_domain(g,A,D)
        for step in g.padding:
            q=complex(*step['extra_xy'])
            if q not in init:init[q]='Z' if step['lengthened_error_basis']=='X' else 'X'
        row.update(distances=distances,grown=code_rank(g.grown),final=code_rank(g.final),stage='physical_rounds');save()
        first=physical_candidate(g,g.grown,A,d=d,D=D,protect_resource_data=False);final=physical_candidate(g,g.final,A,d=d,D=D,protect_resource_data=False)
        from cultiv._construction._inplace_verified_cat import verified_cat_candidate,make_verified_cat_round
        first=verified_cat_candidate(g,first,A);final=verified_cat_candidate(g,final,A)
        raw_first=make_verified_cat_round(first);raw_final=make_verified_cat_round(final)
        row['round_ticks']=[raw_first.circuit.num_ticks,raw_final.circuit.num_ticks];row['stage']='connected_circuit';save()
        prefix=padding_resource_prefix(g,raw_first.q2i)
        colors,info=assign_seam_colors(first,time_limit=30);row['coloring']=info
        circuit,parts=algebra.make_connected_candidate(first,init,rounds=d,round_factory=lambda c:raw_first if c is first else raw_final,
            check_colors=colors,final_candidate=final,final_rounds=2,preserve_boundary_detectors=True,preserve_transition_products=True,
            measured_round_records=True,independent_transition_reflow=True,growth_prefix=lambda c:prefix,growth_prefix_is_resource=True)
        factory=study.atlas.make_inject_and_cultivate_chunks_d3 if d==3 else study.atlas.make_inject_and_cultivate_chunks_d5
        e=study.atlas.DirectGraftEscape(frame=first.frame,ic_chunks=[ch.with_transformed_coords(first.frame) for ch in factory(style='unitary')],
            circuit=circuit,target=first.target,final_checks=tuple(final.all_checks),physical_parts=parts,
            metadata=dict(dcolor=d,target_size=D,direct_to_common_domain=True,seed_moved=False,intermediate_escape_size=None,known_preparation_repetition_distance=d))
        assert e.required_qubits<=A
        cp=folder/'circuit.stim';cp.write_text(str(circuit.flattened())+'\n')
        row.update(stage='physical_fault_audit',ticks=circuit.num_ticks,qubits=circuit.num_qubits,circuit_sha256=hashlib.sha256(cp.read_bytes()).hexdigest());save()
        row['audit']=study.atlas.audit(e,g.initial,final.fixed);row['passed']=row['audit']['passed'];save()
        assert row['passed'],row['audit']
    except Exception as e:row.update(error=repr(e),traceback=traceback.format_exc());raise
    finally:save()


def test_d3_cat_physical():
    run_cat_physical('d3_D15_j0075')

def test_d5_interior_cat_physical():
    run_cat_physical('d5_D15_j0119')

def test_d5_edge_cat_physical():
    run_cat_physical('d5_D15_j0280')
