"""Strict physical audit of the prepared full-D graft and new in-place ablation."""
import json
import hashlib
import traceback
import time
from dataclasses import replace
import gen
import ic_corner_inclusive_20261126 as study
import cultiv._construction._anchored_graft as algebra
from cultiv._construction._anchored_matchable import assign_seam_colors
from cultiv._construction._inplace_projected_graft import make_projected_graft,reduce_check_incidence
from cultiv._construction._inplace_surface_ablation import surface_ablation_target,pad_shared_data_domain,route_changed_checks_generically,padding_resource_prefix
from cultiv._construction._inplace_encoded_site_circuit import physical_candidate,make_flagged_path_round
from cultiv._construction._inplace_encoded_site import code_rank
from test_ic_inplace_direct_escape_20261208 import OUT,write
from test_ic_inplace_encoded_site_circuit_20261208 import source_snapshot


def run_projected_d3_physical(dual_core=False):
    study.configure();key='d3_D15_j0075';j=json.loads((OUT/'contract.json').read_text())['jobs'][key]['input'];A=study.allocation(15)
    folder=OUT/('projected_graft/physical_dual' if dual_core else 'projected_graft/physical')/key;start=time.monotonic()
    row=dict(source_snapshot=source_snapshot(),passed=False,ablation_method='new full-D surface cellulation on the same data coordinates')
    def save():row['seconds']=time.monotonic()-start;write(folder/'audit.json',row)
    try:
        g=make_projected_graft(3,15,complex(*j['origin_xy']),A,seed=5,dual_core=dual_core)
        g=replace(g,grown=reduce_check_incidence(g.grown,3,seed=0 if dual_core else 1,steps=1500),final=surface_ablation_target(g,seed=9))
        g=replace(g,grown=route_changed_checks_generically(g.grown),final=route_changed_checks_generically(g.final))
        g,distances=pad_shared_data_domain(g,A,15)
        row.update(distances=distances,padding=g.padding,grown=code_rank(g.grown),final=code_rank(g.final));save()
        if dual_core:
            prep=next(r['preparation'] for r in json.loads((OUT/'projected_graft/search_dual/d3_D15_j0075.json').read_text())['rows'] if r.get('rgb_basis'))
        else:
            prep=next(r['safe_preparation_candidate'] for r in json.loads((OUT/'preparation_patterns.json').read_text()) if r['key']==key and r['architecture']=='projected' and r['seed']==5)
        init={complex(*r['xy']):r['basis'] for r in prep}
        for step in g.padding:init[complex(*step['extra_xy'])]='Z' if step['lengthened_error_basis']=='X' else 'X'
        first=physical_candidate(g,g.grown,A,d=3,D=15);final=physical_candidate(g,g.final,A,d=3,D=15)
        raw_first=make_flagged_path_round(first);raw_final=make_flagged_path_round(final)
        row.update(round_ticks=[raw_first.circuit.num_ticks,raw_final.circuit.num_ticks],stage='channel')
        prefix=padding_resource_prefix(g,raw_first.q2i)
        cert_round=gen.Chunk(circuit=prefix.circuit+raw_first.circuit,q2i=raw_first.q2i,flows=[])
        row['growth_channel']=algebra.input_channel_certificate(first,cert_round,initialization=init);save()
        assert row['growth_channel']['quantum_channel_preserved']
        colors,info=assign_seam_colors(first,time_limit=30);row['coloring']=info
        circuit,parts=algebra.make_connected_candidate(first,init,rounds=3,round_factory=lambda c:raw_first if c is first else raw_final,
            check_colors=colors,final_candidate=final,final_rounds=2,preserve_boundary_detectors=True,preserve_transition_products=True,measured_round_records=True,independent_transition_reflow=True,growth_prefix=lambda c:prefix,growth_prefix_is_resource=True)
        ic=[c.with_transformed_coords(first.frame) for c in study.atlas.make_inject_and_cultivate_chunks_d3(style='unitary')]
        e=study.atlas.DirectGraftEscape(frame=first.frame,ic_chunks=ic,circuit=circuit,target=first.target,final_checks=tuple(final.all_checks),physical_parts=parts,
            metadata=dict(dcolor=3,target_size=15,direct_to_common_domain=True,seed_moved=False,intermediate_escape_size=None,claimed_circuit_distance=None))
        assert e.required_qubits<=A
        cp=folder/'circuit.stim';cp.write_text(str(circuit.flattened())+'\n')
        row.update(stage='physical_fault_audit',circuit_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),ticks=circuit.num_ticks,qubits=circuit.num_qubits)
        save();row['audit']=study.atlas.audit(e,g.initial,final.fixed);row['passed']=row['audit']['passed'];save()
        assert row['passed'],row['audit']
    except Exception as ex:row.update(error=repr(ex),traceback=traceback.format_exc());raise
    finally:save()


def test_projected_d3_physical():
    run_projected_d3_physical()
