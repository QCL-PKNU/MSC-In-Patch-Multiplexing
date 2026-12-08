"""Physical circuit, exact channel and exhaustive single-fault validation."""
from pathlib import Path
import hashlib
import json
import time
import traceback
import stim
import gen
import ic_corner_inclusive_20261126 as study
from test_ic_inplace_direct_escape_20261208 import OUT,write
from cultiv._construction._inplace_encoded_site import make_encoded_site_graft,pad_within_fixed_domain,code_rank
from cultiv._construction._inplace_encoded_site_circuit import physical_candidate,make_flagged_path_round,bridge_indices,initialization_from_exterior_code
from cultiv._construction._anchored_matchable import assign_seam_colors
import cultiv._construction._anchored_graft as algebra


def source_snapshot():
    files=sorted([*(study.ROOT/'code/src').rglob('*.py'),*(study.ROOT/'tests').glob('*.py')])
    payloads={str(p.relative_to(study.ROOT)):p.read_bytes() for p in files}
    hashes={k:hashlib.sha256(v).hexdigest() for k,v in payloads.items()}
    identity=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    folder=OUT/'sources'/identity
    if not folder.exists():
        for name,payload in payloads.items():
            p=folder/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(payload)
        write(folder/'manifest.json',dict(source_sha256=hashes))
    return identity


def test_bridges_are_cnot_and_restore_all_intermediates():
    for length in range(1,48):
        for reverse in (False,True):
            circuit=stim.Circuit()
            for index in bridge_indices(length):
                circuit.append('CX',[index+1,index] if reverse else [index,index+1])
            expected=stim.Circuit()
            expected.append('CX',[length,0] if reverse else [0,length])
            assert stim.Tableau.from_circuit(circuit)==stim.Tableau.from_circuit(expected)


def run_physical(key):
    from ic_site_atlas_scip_20261126 import scip_milp
    study.configure();algebra.milp=scip_milp
    contract=json.loads((OUT/'contract.json').read_text());job=contract['jobs'][key]['input']
    d,D=job['d'],job['D'];A=study.allocation(D)
    if job['reflected_allocation']:A=frozenset(D-1+(q-(D-1)).conjugate() for q in A)
    folder=OUT/'encoded_site/physical'/key
    start=time.monotonic();row=dict(input=job,source_snapshot=source_snapshot(),passed=False,stage='static_code')
    def save():
        row['seconds']=time.monotonic()-start;write(folder/'audit.json',row)
    save()
    try:
        g=make_encoded_site_graft(d,D,complex(*job['origin_xy']),A,
            reflected=job['reflected_allocation'],reuse_measurement_pair=False,preferred_contraction_basis='X',protect_input_channel=True)
        g,distances=pad_within_fixed_domain(g,A,D=D)
        row.update(distances=distances,padding=g.padding,grown=code_rank(g.grown),final=code_rank(g.final),stage='physical_rounds')
        first=physical_candidate(g,g.grown,A,d=d,D=D)
        final=physical_candidate(g,g.final,A,d=d,D=D)
        row.update(growth_flagged_checks=len(first.added),final_flagged_checks=len(final.added));save()
        raw_first=make_flagged_path_round(first);raw_final=make_flagged_path_round(final)
        row.update(growth_round_ticks=raw_first.circuit.num_ticks,final_round_ticks=raw_final.circuit.num_ticks,
                   stage='initialization');save()
        init,info=initialization_from_exterior_code(g,first,time_limit=120)
        row['initialization_search']=info
        assert init is not None,info
        cert=algebra.input_channel_certificate(first,raw_first,initialization=init)
        row['growth_channel']=cert;save()
        assert cert['quantum_channel_preserved']
        colors,color_info=assign_seam_colors(first,time_limit=30)
        row['coloring']=color_info;row['stage']='connected_circuit';save()
        factory=lambda c:raw_first if c is first else raw_final
        circuit,parts=algebra.make_connected_candidate(first,init,rounds=d,round_factory=factory,
            check_colors=colors,final_candidate=final,final_rounds=2,preserve_boundary_detectors=True,
            preserve_transition_products=True,measured_round_records=True)
        ic_factory=(study.atlas.make_inject_and_cultivate_chunks_d3 if d==3 else study.atlas.make_inject_and_cultivate_chunks_d5)
        e=study.atlas.DirectGraftEscape(frame=first.frame,
            ic_chunks=[c.with_transformed_coords(first.frame) for c in ic_factory(style='unitary')],
            circuit=circuit,target=first.target,final_checks=tuple(final.all_checks),physical_parts=parts,
            metadata=dict(dcolor=d,target_size=D,direct_to_common_domain=True,seed_moved=False,
                          intermediate_escape_size=None,claimed_circuit_distance=None))
        assert e.required_qubits<=A
        cp=folder/'circuit.stim';cp.write_text(str(circuit.flattened())+'\n')
        row.update(circuit_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),ticks=circuit.num_ticks,
            physical_qubits=circuit.num_qubits,stage='physical_fault_audit',
            growth_recipe=study.atlas.recipe(first,init),final_recipe=study.atlas.recipe(final,init))
        save()
        row['audit']=study.atlas.audit(e,g.initial,final.fixed)
        row['passed']=row['audit']['passed']
        assert row['passed'],row['audit']
        row['stage']='single_site_passed'
    except Exception as ex:
        row.update(error=repr(ex),traceback=traceback.format_exc())
        raise
    finally:save()


def test_d3_edge_physical_circuit():
    run_physical('d3_D15_j0075')
