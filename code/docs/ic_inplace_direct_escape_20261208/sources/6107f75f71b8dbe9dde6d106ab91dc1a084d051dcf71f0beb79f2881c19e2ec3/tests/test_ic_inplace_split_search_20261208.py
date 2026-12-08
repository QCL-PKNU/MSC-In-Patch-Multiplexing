"""Direct full-D boundary search with corrected ablation pool."""
from test_ic_inplace_direct_escape_20261208 import *
def probe_split(job):
    from cultiv._construction._inplace_graft_20261208 import split_ablation_pool
    from cultiv._construction._routed_regular_graft_v2 import adaptive_base, make_routed_round
    from cultiv._construction._regular_graft_geometry import adaptive_base as geometry_base
    from cultiv._construction._regular_graft_guided import promote_reference
    from cultiv._construction._anchored_graft import make_connected_candidate, input_channel_certificate
    from cultiv._construction._anchored_matchable import assign_seam_colors
    from cultiv._construction._direct_graft import make_direct_graft_round
    from cultiv._construction._regular_layout_graft import logical_choices, target_for_hardware
    import cultiv._construction._regular_graft_search as search
    from ic_site_atlas_scip_20261126 import scip_milp
    study.configure()
    search.milp = scip_milp
    d,D=job['d'],job['D'];o=complex(*job['origin_xy']); reflected=job['reflected_allocation']
    A=study.allocation(D); center=D-1
    if reflected:A=frozenset(center+(q-center).conjugate() for q in A)
    row=dict(input=job, attempts=[], passed=False)
    folder=OUT/'split_search'/f'd{d}_D{D}'
    destination=folder/f"{job['job']:04d}.json"
    started=time.monotonic()
    for family,base_factory in [('routed_graft_geometry',adaptive_base)]:
        for xs,zs,_ in logical_choices(target_for_hardware(D,reflected)):
            a=dict(family=family,logical_sides=[xs,zs]);row['attempts'].append(a)
            try:
                base=base_factory(d,D,o,A,reflected=reflected,logical_sides=(xs,zs),extent=2)
                a['base']=base.diagnose()
                # Only a search restriction is removed. Acceptance still requires
                # actual circuit fault detection, with all real join detectors.
                first,init,info=search.solve_syndrome_preserving_graft(base,time_limit=90,
                    max_degree=3,require_single_logical=True,preserve_all_inputs=False,min_degree=0)
                a['growth_search']=info
                if first is None:continue
                a['growth_recipe']=study.atlas.recipe(first,init)
                first=promote_reference(first)
                raw=make_routed_round(first)
                a['growth_channel']=input_channel_certificate(first,raw,initialization=init)
                if not a['growth_channel']['quantum_channel_preserved']:continue
                colors,color_info=assign_seam_colors(first)
                a['colors']=color_info
                final_base=split_ablation_pool(first,A)
                final,_,info=search.solve_syndrome_preserving_graft(final_base,time_limit=90,
                    max_degree=2,require_single_logical=True,logical_qubits={3:1,5:2}[d],
                    enforce_input_channel=False,min_degree=0)
                a['ablation_search']=info
                if final is None:continue
                a['final_recipe']=study.atlas.recipe(final,init)
                circuit,parts=make_connected_candidate(first,init,rounds=d,
                    round_factory=make_routed_round,check_colors=colors,
                    final_candidate=final,final_rounds=2,preserve_boundary_detectors=True,
                    preserve_transition_products=True,measured_round_records=True)
                factory=(study.atlas.make_inject_and_cultivate_chunks_d3 if d==3 else
                         study.atlas.make_inject_and_cultivate_chunks_d5)
                e=study.atlas.DirectGraftEscape(frame=first.frame,
                    ic_chunks=[ch.with_transformed_coords(first.frame) for ch in factory(style='unitary')],
                    circuit=circuit,target=first.target,final_checks=tuple(final.all_checks),physical_parts=parts,
                    metadata=dict(dcolor=d,target_size=D,input_channel=parts['input_channel']))
                assert e.required_qubits<=A
                folder.mkdir(parents=True,exist_ok=True)
                cp=folder/f"{job['job']:04d}_{family}_{xs}{zs}.stim"
                cp.write_text(str(circuit.flattened())+'\n')
                a.update(circuit_file=str(cp.relative_to(ROOT)),circuit_sha256=sha(cp))
                a['audit']=study.atlas.audit(e,first.initial,final.fixed)
                if a['audit']['passed']:
                    row['passed']=True
                    break
            except Exception as ex:
                a.update(error=repr(ex),traceback=traceback.format_exc())
            finally:
                row['seconds']=time.monotonic()-started
                write(destination,row)
        if row['passed']:break
    row.update(completed=True,seconds=time.monotonic()-started)
    write(destination,row)
    return row



def test_split_search_representatives():
    contract=json.loads((OUT/'contract.json').read_text())
    keys=['d3_D15_j0075','d3_D15_j0425','d5_D15_j0280','d5_D15_j0119']
    tasks=[contract['jobs'][key]['input'] for key in keys]
    results=[]
    with multiprocessing.get_context('spawn').Pool(4) as pool:
        for row in pool.imap_unordered(probe_split,tasks):
            results.append(row)
            write(OUT/'split_search/progress.json',dict(completed=len(results),total=len(tasks),
                validated_candidates=sum(r['passed'] for r in results),scientific_task_complete=False))
    assert len(results)==len(tasks) and all(r['completed'] for r in results)
