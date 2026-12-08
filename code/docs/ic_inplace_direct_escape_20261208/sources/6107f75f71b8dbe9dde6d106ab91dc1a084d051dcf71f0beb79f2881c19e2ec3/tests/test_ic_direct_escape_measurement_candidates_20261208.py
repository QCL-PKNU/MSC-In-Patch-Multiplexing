"""Compare existing measurement families on pair-separated fixed-D growth.

Every test is a physical acceptance gate, not a bookkeeping success criterion.
Frozen IC coordinates, hardware and the original decoder audit are retained.
"""
import hashlib
import time
import traceback

import pytest
from test_ic_direct_escape_completion_20261208 import OUT, write, prepare_repaired_candidate


@pytest.mark.parametrize('key', ['d3_D15_j0075','d5_D15_j0119','d5_D15_j0280'])
@pytest.mark.parametrize('scheme',['flagged','cat','flagged_knownfirst'])
def test_physical_measurement_candidate(key,scheme):
    import ic_corner_inclusive_20261126 as study
    import cultiv._construction._anchored_graft as algebra
    from ic_site_atlas_scip_20261126 import scip_milp
    from cultiv._construction._inplace_preparation_completion import cat_candidate_without_flag_prerouting
    from cultiv._construction._inplace_encoded_site_circuit import physical_candidate, make_flagged_path_round
    from cultiv._construction._inplace_verified_cat import verified_cat_candidate, make_verified_cat_round
    from cultiv._construction._inplace_surface_ablation import padding_resource_prefix
    from cultiv._construction._anchored_matchable import assign_seam_colors
    from test_ic_inplace_encoded_site_circuit_20261208 import source_snapshot
    study.configure(); algebra.milp=scip_milp
    started=time.monotonic()
    prefix=f'physical_v2/{scheme}/{key}'
    folder=OUT/prefix;folder.mkdir(parents=True,exist_ok=True)
    row=dict(case=key,scheme=scheme,passed=False,stage='preparation_repair',source_snapshot=source_snapshot())
    def save():
        row['seconds']=time.monotonic()-started
        write(f'{prefix}/audit.json',row)
    save()
    try:
        j,A,g,init,preparation=prepare_repaired_candidate(key)
        d,D=j['d'],j['D'];row.update(input=j,preparation=preparation,stage='measurement_layout');save()
        if scheme=='cat':
            first=verified_cat_candidate(g,cat_candidate_without_flag_prerouting(g,g.grown,A,d=d,D=D),A)
            final=verified_cat_candidate(g,cat_candidate_without_flag_prerouting(g,g.final,A,d=d,D=D),A)
            factory=make_verified_cat_round
        else:
            first=physical_candidate(g,g.grown,A,d=d,D=D)
            final=physical_candidate(g,g.final,A,d=d,D=D)
            factory=make_flagged_path_round
        if scheme=='flagged_knownfirst':
            from dataclasses import replace
            def priority(check):
                touches_ic=bool(set(check.data)&g.initial.data_set)
                known=not touches_ic and all(init.get(q)==check.basis for q in check.data)
                return (0 if known else 2 if touches_ic else 1,
                        check.basis,tuple(sorted((q.real,q.imag) for q in check.data)))
            first=replace(first,added=sorted(first.added,key=priority))
            final=replace(final,added=sorted(final.added,key=priority))
        row.update(stage='physical_rounds',generic_checks=[len(first.added),len(final.added)]);save()
        raw_first=factory(first);raw_final=factory(final)
        row.update(stage='connected_circuit',round_ticks=[raw_first.circuit.num_ticks,raw_final.circuit.num_ticks]);save()
        resource=padding_resource_prefix(g,raw_first.q2i)
        colors,info=assign_seam_colors(first,time_limit=30);row['coloring']=info
        circuit,parts=algebra.make_connected_candidate(first,init,rounds=d,
            round_factory=lambda c:raw_first if c is first else raw_final,
            check_colors=colors,final_candidate=final,final_rounds=2,
            preserve_boundary_detectors=True,preserve_transition_products=True,
            measured_round_records=True,independent_transition_reflow=True,
            growth_prefix=lambda c:resource,growth_prefix_is_resource=True)
        ic_factory=study.atlas.make_inject_and_cultivate_chunks_d3 if d==3 else study.atlas.make_inject_and_cultivate_chunks_d5
        e=study.atlas.DirectGraftEscape(frame=first.frame,
            ic_chunks=[ch.with_transformed_coords(first.frame) for ch in ic_factory(style='unitary')],
            circuit=circuit,target=first.target,final_checks=tuple(final.all_checks),physical_parts=parts,
            metadata=dict(dcolor=d,target_size=D,direct_to_common_domain=True,seed_moved=False,
                          intermediate_escape_size=None,preparation_pairs_screened=True))
        assert e.required_qubits<=A
        cp=folder/'circuit.stim';cp.write_text(str(circuit.flattened())+'\n')
        row.update(stage='physical_fault_audit',ticks=circuit.num_ticks,qubits=circuit.num_qubits,
                   circuit_sha256=hashlib.sha256(cp.read_bytes()).hexdigest());save()
        row['audit']=study.atlas.audit(e,g.initial,final.fixed)
        row['passed']=row['audit']['passed']
        row['stage']='single_site_passed' if row['passed'] else 'single_site_rejected';save()
        assert row['passed'],row['audit']
    except Exception as ex:
        row.update(error=repr(ex),traceback=traceback.format_exc());raise
    finally:save()
