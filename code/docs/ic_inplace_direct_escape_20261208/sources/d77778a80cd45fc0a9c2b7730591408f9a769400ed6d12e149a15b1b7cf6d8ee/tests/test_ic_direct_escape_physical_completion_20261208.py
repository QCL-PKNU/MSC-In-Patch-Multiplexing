"""Full physical acceptance gates for repaired direct-D candidates."""
import hashlib
import time
import traceback

import pytest

from test_ic_direct_escape_completion_20261208 import OUT, write, prepare_repaired_candidate


@pytest.mark.parametrize('key', ['d5_D15_j0119', 'd5_D15_j0280'])
def test_repaired_cat_layout(key):
    from cultiv._construction._inplace_preparation_completion import cat_candidate_without_flag_prerouting
    from cultiv._construction._inplace_verified_cat import verified_cat_candidate
    row = dict(case=key,passed=False,scientific_accepted=False)
    try:
        j,A,g,init,_ = prepare_repaired_candidate(key)
        for name,code in [('grown',g.grown),('final',g.final)]:
            base = cat_candidate_without_flag_prerouting(g,code,A,d=j['d'],D=j['D'])
            result = verified_cat_candidate(g,base,A)
            row[name] = dict(generic_checks=len(result.added),
                path_lengths=[len(p) for t in result.added for p in
                    (*t.preparation_paths,*t.verification_paths,*t.data_paths)])
        row['passed'] = True
    except Exception as ex:
        row['error'] = repr(ex)
        raise
    finally:
        write(f'{key}_layout_v2.json',row)


@pytest.mark.parametrize('key', ['d3_D15_j0075', 'd5_D15_j0119', 'd5_D15_j0280'])
def test_repaired_cat_physical(key):
    import ic_corner_inclusive_20261126 as study
    import cultiv._construction._anchored_graft as algebra
    from ic_site_atlas_scip_20261126 import scip_milp
    from cultiv._construction._inplace_preparation_completion import cat_candidate_without_flag_prerouting
    from cultiv._construction._inplace_verified_cat import verified_cat_candidate, make_verified_cat_round
    from cultiv._construction._inplace_surface_ablation import padding_resource_prefix
    from cultiv._construction._anchored_matchable import assign_seam_colors
    from test_ic_inplace_encoded_site_circuit_20261208 import source_snapshot
    study.configure(); algebra.milp = scip_milp
    start = time.monotonic()
    folder = OUT / 'physical' / key
    folder.mkdir(parents=True, exist_ok=True)
    row = dict(case=key, passed=False, stage='preparation_repair', source_snapshot=source_snapshot())
    def save():
        row['seconds'] = time.monotonic()-start
        write(f'physical/{key}/audit.json',row)
    save()
    try:
        j,A,g,init,preparation = prepare_repaired_candidate(key)
        d,D = j['d'],j['D']
        row.update(input=j, preparation=preparation, stage='cat_layout')
        save()
        first = cat_candidate_without_flag_prerouting(g,g.grown,A,d=d,D=D)
        final = cat_candidate_without_flag_prerouting(g,g.final,A,d=d,D=D)
        first = verified_cat_candidate(g,first,A)
        final = verified_cat_candidate(g,final,A)
        row.update(growth_generic_checks=len(first.added),final_generic_checks=len(final.added),stage='physical_rounds')
        save()
        raw_first = make_verified_cat_round(first)
        raw_final = make_verified_cat_round(final)
        row.update(round_ticks=[raw_first.circuit.num_ticks,raw_final.circuit.num_ticks],stage='connected_circuit')
        save()
        prefix = padding_resource_prefix(g,raw_first.q2i)
        colors,info = assign_seam_colors(first,time_limit=30)
        row['coloring'] = info
        circuit,parts = algebra.make_connected_candidate(first,init,rounds=d,
            round_factory=lambda c:raw_first if c is first else raw_final,
            check_colors=colors,final_candidate=final,final_rounds=2,
            preserve_boundary_detectors=True,preserve_transition_products=True,
            measured_round_records=True,independent_transition_reflow=True,
            growth_prefix=lambda c:prefix,growth_prefix_is_resource=True)
        factory = study.atlas.make_inject_and_cultivate_chunks_d3 if d==3 else study.atlas.make_inject_and_cultivate_chunks_d5
        e = study.atlas.DirectGraftEscape(frame=first.frame,
            ic_chunks=[ch.with_transformed_coords(first.frame) for ch in factory(style='unitary')],
            circuit=circuit,target=first.target,final_checks=tuple(final.all_checks),physical_parts=parts,
            metadata=dict(dcolor=d,target_size=D,direct_to_common_domain=True,seed_moved=False,
                          intermediate_escape_size=None,preparation_pairs_screened=True))
        assert e.required_qubits <= A
        cp = folder/'circuit.stim'
        cp.write_text(str(circuit.flattened())+'\n')
        row.update(stage='physical_fault_audit',ticks=circuit.num_ticks,qubits=circuit.num_qubits,
                   circuit_sha256=hashlib.sha256(cp.read_bytes()).hexdigest())
        save()
        row['audit'] = study.atlas.audit(e,g.initial,final.fixed)
        row['passed'] = row['audit']['passed']
        row['stage'] = 'single_site_passed' if row['passed'] else 'single_site_rejected'
        save()
        assert row['passed'], row['audit']
    except Exception as ex:
        row.update(error=repr(ex),traceback=traceback.format_exc())
        raise
    finally:
        save()
