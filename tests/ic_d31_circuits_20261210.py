"""Build and audit direct-to-D31 circuits using existing seam families."""
from dataclasses import replace
from pathlib import Path
import time,traceback
import ic_d31_extension_20261210 as ex
from cultiv._construction._anchored_graft import _add,_reduce
from cultiv._construction._inplace_preparation_patterns import compatible_preparation,initial_syndromes_recoverable
from cultiv._construction._surface_code import make_surface_code
import ic_site_atlas_sat_20261126 as reference_sat
import ic_d5_d23_free_initialization_sat_20261209 as free_sat
from ic_site_atlas_cryptosat_20261126 import NativeXorSolver
import gen


def construct_generic(job,seconds):
    """The existing atlas stages, without old-size shortcut dispatch."""
    a=ex.study.atlas;d=job['d'];o=complex(*job['origin_xy']);A=ex.study.allocation(31)
    if o==0:return ex.study.construct(job,seconds=seconds)
    base=a.make_base(d,31,o,A)
    first,init,info=a.solve_syndrome_preserving_graft(base,time_limit=seconds,
        require_final_degree_two=True,require_single_logical=True)
    ev=dict(first_search=info)
    if first is None:return None,None,None,ev
    assert first.diagnose()['encoded_qubits']==1
    colors,_=a.assign_seam_colors(first)
    if d==3 and job['location_class']=='interior':
        base3=a.three_base(31,o,A)
        required=[('X',t.data_set) for t in base3.target.tiles if t.basis=='X' and len(t.data_set)==4
            and t.measure_qubit.imag==o.imag+3 and t.measure_qubit.real<=o.real and t.data_set<=set(base3.data)]
        third,init3,info3=a.solve_syndrome_preserving_graft(base3,time_limit=seconds,
            require_final_degree_two=True,final_fixed_candidate=a.ablate_three_boundary(base3),
            min_degree=1,required_checks=required,require_single_logical=True,
            required_anticommutations=[('Z',{o+2j,o+1+3j})])
        ev['third_search']=info3
        if third is None:return None,None,None,ev
        cert=a.three_boundary_certificate(third);ev['three_interfaces']=cert
        assert cert['three_interface_witness_passed']
        final=a.complete_three_boundary_ablation(third)
        assert all(x.diagnose()['encoded_qubits']==1 and not x.diagnose()['anticommuting_pairs'] for x in (third,final))
        _,parts=a.make_connected_candidate(first,init,rounds=3,round_factory=a.make_direct_graft_round,
            check_colors=colors,preserve_boundary_detectors=True,return_chunks=True,measured_round_records=True)
        chunks=parts.pop('construction_chunks');factory=lambda x:a.make_direct_graft_round(x,seam_first=True)
        reflow,transition,idle,ch=a.code_change(first,third,initialization=init3,
            round_factory=factory,old_colors=colors,measured_round_records=True)
        chunks.extend([reflow,transition,idle*2]);parts.update(third_attachment=transition,third_idle=idle,third_attachment_channel=ch)
        colors,_=a.assign_seam_colors(third)
        reflow,transition,idle,ch=a.code_change(third,final,initialization=init3,
            round_factory=factory,old_colors=colors,measured_round_records=True)
        chunks.extend([reflow,transition,idle]);parts.update(transition=transition,final_idle=idle,ablation_channel=ch)
        circuit=gen.compile_chunks_into_circuit(chunks,add_mpp_boundaries=True,flow_to_extra_coords_func=a.flow_to_extra_coords)
        ev.update(third_recipe=a.recipe(third,init3),schedule=[3,3,2])
    else:
        final=a.ablate_reference_graft(first)
        assert final.diagnose()['encoded_qubits']=={3:1,5:2}[d]
        circuit,parts=a.make_connected_candidate(first,init,rounds=d,round_factory=a.make_direct_graft_round,
            check_colors=colors,final_candidate=final,final_rounds=2,
            preserve_boundary_detectors=True,preserve_transition_products=True,measured_round_records=True)
        ev['schedule']=[d,2]
    ev.update(first_recipe=a.recipe(first,init),grown=first.diagnose(),final=final.diagnose())
    factory=a.make_inject_and_cultivate_chunks_d3 if d==3 else a.make_inject_and_cultivate_chunks_d5
    e=a.DirectGraftEscape(frame=first.frame,ic_chunks=[ch.with_transformed_coords(first.frame) for ch in factory(style='unitary')],
        circuit=circuit,target=first.target,final_checks=tuple(final.all_checks),physical_parts=parts,
        metadata=dict(dcolor=d,target_size=31,input_channel=parts['input_channel']))
    assert e.required_qubits<=A
    return e,first.initial,final.fixed,ev


def sources(d):
    base=ex.ROOT/'code/docs'
    folders=([base/'ic_d3_d23_central_escape_20261209/validation/d3_D23',
              base/'ic_d3_spaced_scale_20261209/validation/d3_D19',
              base/'ic_d3_d15_spaced_escape_20261209/mixed/validation/d3_D15'] if d==3 else
             [base/'ic_d5_d23_direct_completion_20261209/validation/d5_D23',
              base/'ic_d5_spaced_scale_20261209/validation/d5_D23',
              base/'ic_d5_spaced_scale_20261209/validation/d5_D19',
              base/'ic_d5_spaced_scale_20261209/center/validation/d5_D15'])
    folders.insert(0,base/('ic_d27_extension_20261210/compatible/validation/d3_D27' if d==3 else 'ic_d27_extension_20261210/validation/d5_D27'))
    result=[]
    for folder in folders:
        for p in sorted((folder/'jobs').glob('*.json')):
            r=ex.read(p)
            if r['passed'] and r.get('construction',{}).get('first_recipe'):result.append((p,r))
    return result


def ranked_sources(job):
    choices=sources(job['d']);origin=complex(*job['origin_xy'])
    if job['d']==3 and job['location_class']=='interior':
        choices=[x for x in choices if x[1]['construction'].get('third_recipe')]
    return sorted(choices,key=lambda x:(x[1].get('location_class')!=job['location_class'],
        abs(origin-complex(*x[1]['origin_xy'])), -x[1]['D'],str(x[0])))


def native_solve(candidate,*,seconds,free,progress,**kwargs):
    module=free_sat if free else reference_sat
    deadline=time.monotonic()+seconds
    class Budgeted(NativeXorSolver):
        def solve_limited(self,*,assumptions,expect_interrupt):
            while not self.stopped and time.monotonic()<deadline:
                found,values=self.solver.solve(assumptions=assumptions,time_limit=min(30,deadline-time.monotonic()))
                ex.write(progress,dict(status='searching',last_sat_result=found,seconds_left=max(0,deadline-time.monotonic())))
                if found is None:continue
                if found:
                    assert all(any((values[abs(v)] if v>0 else not values[abs(v)]) for v in cl) for cl in self.clauses)
                    self.model=[i if value else -i for i,value in enumerate(values) if i]
                return found
            return None
    card=module.CardEnc;old=module.Solver
    class Cardinality:
        @staticmethod
        def atmost(*args,**kw):kw['encoding']=module.EncType.cardnetwrk;return card.atmost(*args,**kw)
        @staticmethod
        def atleast(*args,**kw):kw['encoding']=module.EncType.cardnetwrk;return card.atleast(*args,**kw)
    module.Solver=Budgeted;module.CardEnc=Cardinality
    try:return module.solve_sat(candidate,time_limit=seconds,**kwargs)
    finally:module.Solver=old;module.CardEnc=card


def make_solver(source,folder,seconds,free,local_first=False):
    old=ex.read(source) if source else None
    def solver(candidate,**kwargs):
        kwargs.pop('time_limit',None)
        stage='third_recipe' if kwargs.get('final_fixed_candidate') is not None else 'first_recipe'
        final=kwargs.get('final_fixed_candidate')
        if final is None:final=ex.study.atlas.ablate_reference_graft(candidate)
        final_checks=[(t.basis,t.data_set) for t in final.fixed.tiles if t.data_set]
        pool=[t for t in candidate.pool if not any(t.basis!=b and len(t.data&qs)%2 for b,qs in final_checks)]
        qi={q:i for i,q in enumerate(candidate.data)};n=len(qi)
        bits=lambda b,qs:sum(1<<qi[q] for q in qs)<<(n if b=='Z' else 0)
        pivots={}
        for t in candidate.fixed.tiles:
            if t.data_set:_add(bits(t.basis,t.data_set),pivots)
        keys={(t.basis,t.data) for t in pool}
        fixed={(t.basis,t.data_set) for t in candidate.fixed.tiles}
        required=list(kwargs.pop('required_checks',()))
        translated=[]
        if old and stage in old['construction']:
            delta=candidate.frame.origin-complex(*old['origin_xy'])
            from cultiv._construction._anchored_graft import SeamCheck
            for t in old['construction'][stage]['selected']:
                item=SeamCheck(t['basis'],frozenset(complex(*q)+delta for q in t['data']),tuple(complex(*q)+delta for q in t['ancillas']))
                translated.append(item);key=item.basis,item.data
                if local_first and stage=='first_recipe' and min(abs((q-r).real)+abs((q-r).imag) for q in item.data for r in candidate.initial.data_set)>4:continue
                if key in keys|fixed and key not in required and (key in fixed or _reduce(bits(*key),pivots)):
                    required.append(key)
        kwargs['required_checks']=required
        result=init=None;info={}
        # A frozen seam may already complete the larger surface bulk. Check
        # the full original algebraic constraints before using this shortcut.
        if translated and set(translated)<=set(pool):
            replay=replace(candidate,added=translated)
            ref={q:'Z' if (q-candidate.frame.origin).imag<0 else 'X' for q in set(candidate.data)-candidate.initial.data_set}
            checks=list(replay.all_checks);outchecks=final_checks+[(t.basis,t.data) for t in translated]
            good=(replay.diagnose()['encoded_qubits']==1 and replay.diagnose()['anticommuting_pairs']==0
                and all(key in checks for key in required)
                and all(any(bb!=b and len(set(qs)&ss)%2 for bb,ss in checks) for b,qs in kwargs.get('required_anticommutations',()))
                and all(kwargs.get('min_degree',0)<=sum(bb==b and q in qs for bb,qs in checks)<=kwargs.get('max_degree',3) for b in 'XZ' for q in candidate.data)
                and all(kwargs.get('min_degree',0)<=sum(bb==b and q in qs for bb,qs in outchecks)<=2 for b in 'XZ' for q in candidate.data)
                and not initial_syndromes_recoverable(replay,ref) and compatible_preparation(replay,ref))
            if good:result,init,info=replay,ref,dict(solver_status=0,feasible=True,method='Full frozen seam replay and independent full-D constraints')
        if result is None:
            result,init,info=native_solve(candidate,seconds=seconds,free=free,progress=folder/f'{stage}_progress.json',**kwargs)
        info.update(template_source=None if source is None else str(source.relative_to(ex.ROOT)),
            template_sha256=None if source is None else ex.study.sha(source),required_template_checks=len(required),free_initialization_search=free,local_first_template=local_first)
        if result is not None:
            # Preserve the accepted original product pattern whenever compatible.
            proposed=init
            reference={q:'Z' if (q-result.frame.origin).imag<0 else 'X' for q in set(result.data)-result.initial.data_set}
            if not initial_syndromes_recoverable(result,reference) and compatible_preparation(result,reference):
                init=reference;info['reference_initialization']=True
                info['changed_preparation_choices']=sum(proposed[q]!=init[q] for q in init)
            assert not initial_syndromes_recoverable(result,init) and compatible_preparation(result,init)
            ex.write(folder/f'{stage}.json',dict(recipe=ex.study.atlas.recipe(result,init),solver=info,diagnosis=result.diagnose()))
        return result,init,info
    return solver


def worker(task):
    d,jobid,rank,free,seconds=task;ex.configure()
    inventory=ex.read(ex.OUT/f'd{d}_D31/inventory.json')
    job=next(j for j in inventory['jobs'] if j['job']==jobid)
    tag=f'j{jobid:04d}_t{rank}_{"free" if free else "ref"}'
    folder=ex.OUT/f'attempts/d{d}/{tag}';path=folder/'result.json'
    if path.exists() and ex.read(path).get('completed'):return ex.read(path)
    row=dict(job,completed=False,passed=False,tag=tag,source_sha256=ex.study.sha(__file__),target_size=31)
    start=time.monotonic();ex.write(path,row)
    choices=ranked_sources(job);source=choices[rank%1000][0] if rank>=0 and choices else None
    previous=ex.study.atlas.solve_syndrome_preserving_graft
    ex.study.atlas.solve_syndrome_preserving_graft=make_solver(source,folder,seconds,free,local_first=rank>=1000)
    try:
        e,initial,final,ev=construct_generic(job,seconds);row['construction']=ev
        if e is None:row['status']='no_witness_found'
        else:
            assert e.metadata['target_size']==31
            assert e.required_qubits<=ex.study.allocation(31)
            if job['origin_xy']!=[0,0]:assert e.required_qubits<=make_surface_code(31,31).used_set
            if 'grown' in ev:
                assert ev['grown']['encoded_qubits']==1 and ev['final']['encoded_qubits']=={3:1,5:2}[d]
                assert ev['grown']['anticommuting_pairs']==ev['final']['anticommuting_pairs']==0
            circuit=e.circuit.flattened();path.with_suffix('.stim').write_text(str(circuit)+'\n')
            row.update(circuit_sha256=ex.study.atlas.cmp.digest(circuit),required_xy=ex.study.atlas.cmp.xy(e.required_qubits),status='auditing')
            ex.write(path,row)
            row['audit']=ex.study.atlas.audit(e,initial,final);row['passed']=row['audit']['passed']
            row['status']='validated' if row['passed'] else 'fault_audit_failed'
    except Exception as err:row.update(status='construction_or_audit_failed',error=repr(err),traceback=traceback.format_exc())
    finally:ex.study.atlas.solve_syndrome_preserving_graft=previous
    row.update(completed=True,seconds=time.monotonic()-start);ex.write(path,row)
    return row
