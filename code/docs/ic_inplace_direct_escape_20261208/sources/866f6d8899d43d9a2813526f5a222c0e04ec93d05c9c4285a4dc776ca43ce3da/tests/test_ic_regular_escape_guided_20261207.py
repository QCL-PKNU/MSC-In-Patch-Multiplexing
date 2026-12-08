"""Actual new local-boundary search and physical circuit audit."""
from pathlib import Path
import json
import multiprocessing
import time
import traceback

import gen
import ic_corner_inclusive_20261126 as study
from cultiv._construction._adaptive_regular_graft import ablation_pool
from cultiv._construction._regular_graft_guided import adaptive_base, make_routed_round, reference_constraints, promote_reference
from cultiv._construction._regular_layout_graft import logical_choices, target_for_hardware
import cultiv._construction._regular_graft_search as search
from cultiv._construction._anchored_graft import make_connected_candidate
from cultiv._construction._anchored_matchable import assign_seam_colors
from cultiv._construction._direct_graft import make_direct_graft_round

ROOT=study.ROOT
OLD=ROOT/'code/docs/ic_edge_first_validation_20261207'
OUT=ROOT/'code/docs/ic_regular_escape_guided_20261207'


def worker(job):
    study.configure()
    from ic_site_atlas_scip_20261126 import scip_milp
    search.milp=scip_milp
    start=time.monotonic();row=dict(**job,passed=False,attempts=[])
    d,D=job['d'],job['D'];o=complex(*job['origin_xy']);reflected=job['reflected_allocation']
    A=study.allocation(D);c=D-1
    if reflected:A=frozenset(c+(q-c).conjugate() for q in A)
    folder=OUT/f'd{d}_D{D}';folder.mkdir(parents=True,exist_ok=True)
    for xs,zs,_ in logical_choices(target_for_hardware(D,reflected)):
        a=dict(logical_sides=[xs,zs]);row['attempts'].append(a)
        try:
            base=adaptive_base(d,D,o,A,reflected=reflected,logical_sides=(xs,zs),extent=1)
            a['base']=base.diagnose()
            first,init,info=search.solve_syndrome_preserving_graft(base,time_limit=45,
                max_degree=3,require_single_logical=True,required_checks=reference_constraints(base))
            a['first_search']=info
            if first is None:continue
            assert first.diagnose()['encoded_qubits']==1
            first=promote_reference(first)
            colors,color_info=assign_seam_colors(first)
            a.update(first_recipe=study.atlas.recipe(first,init),colors=color_info)
            final_base,required=ablation_pool(first,colors,A)
            final,_,final_info=search.solve_syndrome_preserving_graft(final_base,time_limit=20,
                max_degree=2,require_single_logical=True,logical_qubits={3:1,5:2}[d],
                enforce_input_channel=False,required_checks=required)
            a['final_search']=final_info
            if final is None:continue
            assert final.diagnose()['encoded_qubits']=={3:1,5:2}[d]
            final=promote_reference(final,final=True)
            circuit,parts=make_connected_candidate(first,init,rounds=d,
                round_factory=make_routed_round,check_colors=colors,
                final_candidate=final,final_rounds=2,preserve_boundary_detectors=True,
                preserve_transition_products=True,measured_round_records=True)
            factory=study.atlas.make_inject_and_cultivate_chunks_d3 if d==3 else study.atlas.make_inject_and_cultivate_chunks_d5
            e=study.atlas.DirectGraftEscape(frame=first.frame,
                ic_chunks=[ch.with_transformed_coords(first.frame) for ch in factory(style='unitary')],
                circuit=circuit,target=first.target,final_checks=tuple(final.all_checks),physical_parts=parts,
                metadata=dict(dcolor=d,target_size=D,input_channel=parts['input_channel']))
            assert e.required_qubits<=A
            name=f"{job['job']:04d}_{xs}{zs}"
            (folder/f'{name}.stim').write_text(str(circuit.flattened())+'\n')
            a.update(final_recipe=study.atlas.recipe(final,init),circuit_file=f'{name}.stim')
            a['audit']=study.atlas.audit(e,first.initial,final.fixed)
            if a['audit']['passed']:
                row.update(passed=True,circuit_sha256=study.atlas.cmp.digest(circuit.flattened()),
                    output_logicals={b:study.atlas.cmp.xy(final.fixed.get_observable_by_basis(0,b).keys()) for b in 'XZ'})
                break
        except Exception as ex:a.update(error=repr(ex),traceback=traceback.format_exc())
    row.update(completed=True,seconds=time.monotonic()-start)
    study.atlas.write(folder/f"{job['job']:04d}.json",row)
    return row


def test_adaptive_boundary_graft():
    selection={(3,15):[0,425,75],(3,19):[364],(5,15):[0,280,119],(5,23):[62]}
    tasks=[]
    for (d,D),jobs in selection.items():
        for j in jobs:
            r=(dict(d=d,D=D,job=-1,origin_xy=[0,0],reflected_allocation=False,location_class='corner')
               if j==0 else json.loads((OLD/f'd{d}_D{D}'/'jobs'/f'{j:04d}.json').read_text()))
            tasks.append({k:r[k] for k in ('d','D','job','origin_xy','reflected_allocation','location_class')})
    sources=[Path(__file__),ROOT/'code/src/cultiv/_construction/_adaptive_regular_graft.py',
             ROOT/'code/src/cultiv/_construction/_regular_graft_guided.py',ROOT/'code/src/cultiv/_construction/_routed_regular_graft_v2.py',ROOT/'code/src/cultiv/_construction/_regular_graft_geometry.py',ROOT/'code/src/cultiv/_construction/_regular_graft_search.py',ROOT/'code/src/cultiv/_construction/_regular_layout_graft.py']
    snap=OUT/'sources';snap.mkdir(parents=True,exist_ok=True)
    for p in sources:(snap/p.name).write_bytes(p.read_bytes())
    study.atlas.write(OUT/'plan.json',dict(jobs=tasks,source_sha256={str(p.relative_to(ROOT)):study.sha(p) for p in sources},
        unchanged_layout=True,unchanged_hardware=True,IC_state_never_reset=True,
        status='research prototype; no circuit accepted without complete audit'))
    done=[]
    with multiprocessing.get_context('spawn').Pool(4) as pool:
        for row in pool.imap_unordered(worker,tasks):
            done.append(row)
            study.atlas.write(OUT/'progress.json',dict(completed=len(done),total=len(tasks),passed=sum(r['passed'] for r in done)))
    assert len(done)==len(tasks)
