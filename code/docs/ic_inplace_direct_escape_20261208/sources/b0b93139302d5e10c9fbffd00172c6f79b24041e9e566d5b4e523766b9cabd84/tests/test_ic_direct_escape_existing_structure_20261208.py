"""Continue direct Escape under the user's existing-measurement-only constraint."""
import hashlib
import json
from pathlib import Path
import time
import traceback

import pytest

from test_ic_direct_escape_completion_20261208 import prepare_repaired_candidate, ROOT

OUT = ROOT/'code/docs/ic_direct_escape_existing_structure_20261208'
VARIANTS = {
    'syndrome_root': dict(syndrome_root_only=True),
    'avoid_counterexample': dict(avoid=(9-3j,11-3j,10+2j)),
    'syndrome_root_reverse': dict(syndrome_root_only=True,reverse_data_order=True),
}


def save(path, row):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(row,indent=2)+'\n')


@pytest.mark.parametrize('variant',list(VARIANTS))
def test_existing_structure(variant):
    run_candidate('d5_D15_j0119',variant)


def run_candidate(key,variant,*,preparation_factory=None,routing_options=None,round_options=None):
    import ic_corner_inclusive_20261126 as study
    import cultiv._construction._anchored_graft as algebra
    from ic_site_atlas_scip_20261126 import scip_milp
    from cultiv._construction._inplace_existing_structure_search import rerouted_flag_candidate
    from cultiv._construction._inplace_encoded_site_circuit import make_flagged_path_round
    from cultiv._construction._inplace_surface_ablation import padding_resource_prefix
    from cultiv._construction._anchored_matchable import assign_seam_colors
    from test_ic_inplace_encoded_site_circuit_20261208 import source_snapshot
    study.configure();algebra.milp=scip_milp
    started=time.monotonic();folder=OUT/variant/key
    row=dict(case=key,variant=variant,passed=False,stage='preparation',
             source_snapshot=source_snapshot(),user_constraint='existing measurement structure only',
             post_data_cat_verification_added=False)
    def checkpoint():
        row['seconds']=time.monotonic()-started;save(folder/'audit.json',row)
    checkpoint()
    try:
        if preparation_factory is None:
            j,A,g,init,preparation=prepare_repaired_candidate(key,revision=f'existing_{variant}')
        else:
            j,A,g,init,preparation=preparation_factory(key)
        d,D=j['d'],j['D']
        row.update(input=j,stage='measurement_layout',preparation=preparation)
        row['counterexample_qubit_roles']={str(q):dict(initial_IC=q in g.initial.data_set,
            prepared_data=q in init,preparation_basis=init.get(q)) for q in (9-3j,11-3j,10+2j)}
        checkpoint()
        options=VARIANTS[variant] if routing_options is None else routing_options
        first=rerouted_flag_candidate(g,g.grown,A,d=d,D=D,**options)
        final=rerouted_flag_candidate(g,g.final,A,d=d,D=D,**options)
        raw_first=make_flagged_path_round(first,**(round_options or {}))
        raw_final=make_flagged_path_round(final,**(round_options or {}))
        row['round_options']=round_options or {}
        row.update(stage='connected_circuit',generic_checks=[len(first.added),len(final.added)],
            round_measurements=[raw_first.circuit.num_measurements,raw_final.circuit.num_measurements],
            round_ticks=[raw_first.circuit.num_ticks,raw_final.circuit.num_ticks]);checkpoint()
        resource=padding_resource_prefix(g,raw_first.q2i)
        colors,info=assign_seam_colors(first,time_limit=30);row['coloring']=info
        circuit,parts=algebra.make_connected_candidate(first,init,rounds=d,
            round_factory=lambda c:raw_first if c is first else raw_final,check_colors=colors,
            final_candidate=final,final_rounds=2,preserve_boundary_detectors=True,
            preserve_transition_products=True,measured_round_records=True,
            independent_transition_reflow=True,growth_prefix=lambda _:resource,
            growth_prefix_is_resource=True)
        factory=study.atlas.make_inject_and_cultivate_chunks_d3 if d==3 else study.atlas.make_inject_and_cultivate_chunks_d5
        e=study.atlas.DirectGraftEscape(frame=first.frame,
            ic_chunks=[c.with_transformed_coords(first.frame) for c in factory(style='unitary')],
            circuit=circuit,target=first.target,final_checks=tuple(final.all_checks),physical_parts=parts,
            metadata=dict(dcolor=d,target_size=D,direct_to_common_domain=True,seed_moved=False,
                          intermediate_escape_size=None))
        assert e.required_qubits<=A
        cp=folder/'circuit.stim';cp.write_text(str(circuit.flattened())+'\n')
        row.update(stage='physical_audit',ticks=circuit.num_ticks,measurements=circuit.num_measurements,
            circuit_sha256=hashlib.sha256(cp.read_bytes()).hexdigest());checkpoint()
        row['audit']=study.atlas.audit(e,g.initial,final.fixed)
        row['passed']=row['audit']['passed']
        row['stage']='single_site_passed' if row['passed'] else 'single_site_rejected';checkpoint()
        assert row['passed'],row['audit']
    except Exception as ex:
        row.update(error=repr(ex),traceback=traceback.format_exc());raise
    finally:checkpoint()
