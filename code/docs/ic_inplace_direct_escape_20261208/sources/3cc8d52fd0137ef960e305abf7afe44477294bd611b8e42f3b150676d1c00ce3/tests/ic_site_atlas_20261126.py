"""Complete IC-site inventory and explicit, audited Escape witnesses.

Research-only extension of existing graft constructors. A failed witness is
never a proof that no Escape can exist at that site. Old production files and
raw experiments remain immutable.
"""
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import time
import traceback
import warnings
import os

os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'

import gen
import numpy as np
import stim
from scipy.optimize import milp as scipy_milp

from cultiv import ic_distance_comparison as cmp
from cultiv._construction._positioned_escape import SiteFrame, _chunk_qubits
from cultiv._construction._anchored_graft import (
    make_anchored_graft_candidate, make_connected_candidate, input_channel_certificate, SeamCheck)
from cultiv._construction._direct_graft import (
    reserve_ablation_ancillas, protect_reference_bulk, ablate_reference_graft,
    solve_syndrome_preserving_graft, make_direct_graft_round)
from cultiv._construction._interior_three_boundary import (
    rebuild_pool, ablate_three_boundary, complete_three_boundary_ablation)
from cultiv._construction._three_boundary_certificate import three_boundary_certificate
from cultiv._construction._staged_three_boundary import code_change
from cultiv._construction._anchored_matchable import assign_seam_colors
from cultiv._construction._escape_stage import (
    make_hybrid_color_surface_code, make_post_escape_matchable_code)
from cultiv._construction._cultivation_stage import (
    make_inject_and_cultivate_chunks_d3, make_inject_and_cultivate_chunks_d5)
from cultiv._construction._integration import flow_to_extra_coords
from cultiv.direct_graft_escape import DirectGraftEscape, make_direct_graft_escape
from cultiv.ic_operational_comparison import candidate_isometry
from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
from cultiv._decoding._desaturation_sampler import _DemError
from cultiv._decoding._shared_qubit_sampler import _ic_measurement_count, _split_tick_index

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'code/docs/ic_site_atlas_20261126'
REVISION = 2


def single_thread_milp(*args, **kwargs):
    options=dict(kwargs.get('options',{}))
    options['threads']=1
    kwargs['options']=options
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
        return scipy_milp(*args,**kwargs)


# Parallelize sites, not the internal solver or BLAS work of each site.
import cultiv._construction._direct_graft as direct_graft_module
direct_graft_module.milp=single_thread_milp


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def location(support,D):
    L=D-1
    uv=[((q.real-q.imag)/2,(q.real+q.imag)/2) for q in support]
    touched=[name for name,k,bound in [('u0',0,0),('uL',0,L),('v0',1,0),('vL',1,L)]
             if any(p[k]==bound and 0<=p[1-k]<=L for p in uv)]
    return {0:'interior',1:'edge',2:'corner'}.get(len(touched),'other')


@lru_cache(None)
def local_required(d,D):
    qs=set(cmp.footprint(d))
    for factory in (make_hybrid_color_surface_code,make_post_escape_matchable_code):
        code=(factory(dcolor=d,dsurface=D,obs_location='right') if factory is make_hybrid_color_surface_code
              else factory(dcolor=d,dsurface=D))
        qs.update(gen.Patch([t for t in code.tiles
            if not t.flags & {'cycle=shingle','cycle=shingle-boundary'}]).used_set)
    return frozenset(qs)


def inventory(d,D):
    A=cmp.existing_allocation(D)
    c=D-1
    assert all({c+1j**t*(q-c) for q in A}==A for t in range(4))
    jobs={}
    sites=[]
    for index,(frame,support) in enumerate(cmp.placements(d,D)):
        turn=next(t for t in range(4) if frame.x_axis==1j**t)
        r=frame.reflected
        z=(frame.origin-c)/frame.x_axis
        origin=c+(z.conjugate() if r else z)
        canonical_A=frozenset(c+(q-c).conjugate() for q in A) if r else A
        # Both allocations are explicitly represented; reflection need not be
        # a symmetry of the padding outside the target data diamond.
        key=(origin.real,origin.imag,r)
        if key not in jobs:
            j=len(jobs)
            required={q+origin for q in local_required(d,D)}
            jobs[key]=dict(job=j,d=d,D=D,origin_xy=[origin.real,origin.imag],
                reflected_allocation=r,local_missing_xy=cmp.xy(required-canonical_A),
                location_class=location({origin+q for q in cmp.footprint(d)},D))
        j=jobs[key]['job']
        sites.append(dict(index=index,job=j,turn=turn,reflected=r,
            origin_xy=[frame.origin.real,frame.origin.imag],support_xy=cmp.xy(support),
            location_class=location(support,D)))
        transform=lambda q:c+1j**turn*((q-c).conjugate() if r else q-c)
        assert {transform(origin+q) for q in cmp.footprint(d)}==support
        assert {transform(q) for q in canonical_A}==A
    return dict(d=d,D=D,revision=REVISION,allocation_xy=cmp.xy(A),
                jobs=list(jobs.values()),sites=sites)


def make_base(d,D,o,A):
    base=make_anchored_graft_candidate(dcolor=d,dsurface=D,frame=SiteFrame(origin=o),
                                      local_policy='reference',seam_extent='to_boundaries')
    base=protect_reference_bulk(reserve_ablation_ancillas(base))
    final=ablate_reference_graft(base)
    required=set(base.data)|base.fixed.used_set|final.fixed.used_set|{o+q for q in cmp.footprint(d)}
    if required-A:
        raise ValueError('required fixed graft qubits outside allocation: '+str(cmp.xy(required-A)))
    return replace(base,pool=[t for t in base.pool if set(t.ancillas)<=A],added=[])


def three_base(D,o,A):
    """Same Z-extension geometry as make_three_boundary_base, at origin o."""
    base=make_anchored_graft_candidate(dcolor=3,dsurface=D,frame=SiteFrame(origin=o),
                                      local_policy='reference',seam_extent='to_boundaries')
    local=[];surface=[];extra={o+2j,o+1+3j}
    for t in base.fixed.tiles:
        if t.flags & {'cycle=shingle','cycle=shingle-boundary'}:
            surface.append(t)
        else:
            if 'color=g' in t.flags and len(t.data_set)==4 and t.basis=='Z':
                t=t.with_edits(data_qubits=t.data_set|extra)
            local.append(t)
    lp=gen.Patch(local)
    data=(set(base.data)|extra)-lp.measure_set
    kept=[];dropped=list(base.dropped_surface)
    for t in surface:
        if (not t.data_set<=data or t.measure_qubit in lp.used_set or
                any(t.basis!=a.basis and len(t.data_set&a.data_set)%2 for a in local)):
            dropped.append(t)
        else:kept.append(t)
    fixed=gen.StabilizerCode(stabilizers=[*local,*kept],logicals=base.fixed.logicals)
    fixed.verify()
    base=replace(base,fixed=fixed,data=tuple(sorted(data,key=cmp.order)),
                 dropped_surface=tuple(dropped),added=[])
    final=ablate_three_boundary(base)
    final_local=gen.Patch([t for t in final.fixed.tiles
        if not t.flags & {'cycle=shingle','cycle=shingle-boundary'}])
    if final_local.measure_set & lp.data_set:
        raise ValueError('ablation helper resets grown data')
    removed=final_local.measure_set & set(base.data)
    if removed:
        dropped=[t for t in base.fixed.tiles if t.data_set & removed]
        base=replace(base,data=tuple(q for q in base.data if q not in removed),
            fixed=gen.StabilizerCode(stabilizers=[t for t in base.fixed.tiles if not t.data_set & removed],
                                    logicals=base.fixed.logicals),
            dropped_surface=base.dropped_surface+tuple(dropped))
    base=protect_reference_bulk(rebuild_pool(base))
    if (set(base.data)|base.fixed.used_set)-A:
        raise ValueError('third-interface fixed qubits outside allocation')
    return replace(base,pool=[t for t in base.pool if len(t.data)>=2 and set(t.ancillas)<=A],added=[])


def recipe(candidate,init):
    return dict(selected=[dict(basis=t.basis,data=cmp.xy(t.data),
        ancillas=[[q.real,q.imag] for q in t.ancillas]) for t in candidate.added],
        initialization=[dict(xy=[q.real,q.imag],basis=b) for q,b in init.items()])


def construct(job, seconds=20):
    d,D=job['d'],job['D'];o=complex(*job['origin_xy']);c=D-1
    A=cmp.existing_allocation(D)
    if job['reflected_allocation']:A=frozenset(c+(q-c).conjugate() for q in A)
    known={0j:'corner',6+6j:'edge',8+0j:'interior'}
    if d==3 and o in known:
        e=make_direct_graft_escape(kind=known[o],dsurface=D)
        if not e.required_qubits<=A:raise ValueError('known full circuit outside canonical allocation')
        # The same baseline circuit will still undergo the complete audit.
        from cultiv._construction._color_code import make_color_code
        initial=make_color_code(3,obs_location='all').with_transformed_coords(e.frame)
        final_fixed=gen.StabilizerCode(stabilizers=[],logicals=e.target.logicals)
        # Baseline output representatives are recorded in physical parts.
        return e,initial,None,dict(baseline_kind=known[o])
    if d==5:
        from cultiv.ic_operational_comparison import build_candidate
        old=ROOT/'code/docs/ic_distance_comparison_20261126'
        for name in ('d5_same_hardware_graft_search.json','d5_extended_graft_search.json',
                     'd5_larger_hardware_graft_search.json'):
            for saved in json.loads((old/name).read_text()):
                if saved['origin_xy']!=job['origin_xy'] or 'selected' not in saved or saved['D']>D:
                    continue
                try:
                    e,first,final=build_candidate(saved,D,diagnose_reference_auxiliary_logical=True)
                    if e.required_qubits<=A:
                        return e,first.initial,final.fixed,dict(frozen_recipe_source=name,
                            first_recipe=saved,grown=first.diagnose(),final=final.diagnose())
                except (ValueError,AssertionError):
                    pass
    base=make_base(d,D,o,A)
    first,init,info=solve_syndrome_preserving_graft(base,time_limit=seconds,
        require_final_degree_two=True,require_single_logical=False)
    evidence=dict(first_search=info)
    if first is not None and first.diagnose()['encoded_qubits']!=1:
        first,init,info=solve_syndrome_preserving_graft(base,time_limit=seconds,
            require_final_degree_two=True,require_single_logical=True)
        evidence['rank_constrained_search']=info
    if first is None:return None,None,None,evidence
    if first.diagnose()['encoded_qubits']!=1:raise ValueError('grown k != 1')
    colors,color_info=assign_seam_colors(first)
    if d==3 and job['location_class']=='interior':
        base3=three_base(D,o,A)
        required=[]
        # Continue the existing outward X-check strip to the actual boundary.
        for t in base3.target.tiles:
            if t.basis=='X' and len(t.data_set)==4 and t.measure_qubit.imag==o.imag+3 and t.measure_qubit.real<=o.real:
                if t.data_set<=set(base3.data):required.append(('X',t.data_set))
        third,init3,info3=solve_syndrome_preserving_graft(base3,time_limit=seconds,
            require_final_degree_two=True,final_fixed_candidate=ablate_three_boundary(base3),
            min_degree=1,required_checks=required,require_single_logical=True,
            required_anticommutations=[('Z',{o+2j,o+1+3j})])
        evidence['third_search']=info3
        if third is None:return None,None,None,evidence
        cert=three_boundary_certificate(third)
        evidence['three_interfaces']=cert
        if not cert['three_interface_witness_passed']:raise ValueError('third-interface certificate failed')
        final=complete_three_boundary_ablation(third)
        for x in (third,final):
            if x.diagnose()['encoded_qubits']!=1 or x.diagnose()['anticommuting_pairs']:
                raise ValueError('third/final code k or commutation failed')
        _,parts=make_connected_candidate(first,init,rounds=3,round_factory=make_direct_graft_round,
            check_colors=colors,preserve_boundary_detectors=True,return_chunks=True,measured_round_records=True)
        chunks=parts.pop('construction_chunks')
        factory=lambda x:make_direct_graft_round(x,seam_first=True)
        reflow,transition,idle,ch=code_change(first,third,initialization=init3,
            round_factory=factory,old_colors=colors,measured_round_records=True)
        chunks.extend([reflow,transition,idle*2])
        parts.update(third_attachment=transition,third_idle=idle,third_attachment_channel=ch)
        colors,_=assign_seam_colors(third)
        reflow,transition,idle,ch=code_change(third,final,initialization=init3,
            round_factory=factory,old_colors=colors,measured_round_records=True)
        chunks.extend([reflow,transition,idle])
        parts.update(transition=transition,final_idle=idle,ablation_channel=ch)
        circuit=gen.compile_chunks_into_circuit(chunks,add_mpp_boundaries=True,
                                               flow_to_extra_coords_func=flow_to_extra_coords)
        evidence.update(third_recipe=recipe(third,init3),schedule=[3,3,2])
    else:
        final=ablate_reference_graft(first)
        if final.diagnose()['encoded_qubits']!={3:1,5:2}[d]:
            raise ValueError('final code logical degrees differ from approved reference')
        circuit,parts=make_connected_candidate(first,init,rounds=d,round_factory=make_direct_graft_round,
            check_colors=colors,final_candidate=final,final_rounds=2,
            preserve_boundary_detectors=True,preserve_transition_products=True,measured_round_records=True)
        evidence['schedule']=[d,2]
    evidence.update(first_recipe=recipe(first,init),grown=first.diagnose(),final=final.diagnose())
    factory=make_inject_and_cultivate_chunks_d3 if d==3 else make_inject_and_cultivate_chunks_d5
    e=DirectGraftEscape(frame=first.frame,ic_chunks=[ch.with_transformed_coords(first.frame) for ch in factory(style='unitary')],
        circuit=circuit,target=first.target,final_checks=tuple(final.all_checks),physical_parts=parts,
        metadata=dict(dcolor=d,target_size=D,input_channel=parts['input_channel']))
    if not e.required_qubits<=A:raise ValueError('full circuit outside canonical allocation')
    return e,first.initial,final.fixed,evidence


def audit(e,initial,final_fixed):
    circuit=e.circuit.flattened()
    coordinates={i:complex(*p[:2]) for i,p in circuit.get_final_qubit_coordinates().items()}
    terminal=False;busy=set()
    for inst in circuit:
        if inst.name=='MPP':terminal=True
        if terminal:assert inst.name in ('MPP','DETECTOR','OBSERVABLE_INCLUDE','QUBIT_COORDS','SHIFT_COORDS','TICK')
        if inst.name=='TICK':busy.clear()
        if inst.name=='CX':
            ts=inst.targets_copy()
            for a,b in zip(ts[::2],ts[1::2]):
                assert abs(coordinates[a.value]-coordinates[b.value])==1
                assert a.value not in busy and b.value not in busy
                busy.update((a.value,b.value))
        assert inst.name not in ('SWAP','ISWAP')
    for part in e.physical_parts.values():
        if isinstance(part,gen.Chunk):
            part.verify()
            i2q={i:q for q,i in part.q2i.items()}
            for inst in part.circuit.flattened():
                assert inst.name!='MPP'
                if inst.name in ('R','RZ','RX','RY'):
                    assert not {i2q[t.value] for t in inst.targets_copy()} & initial.data_set
    split=_split_tick_index(circuit,_ic_measurement_count(e.ic_chunks))
    bare=stim.Circuit();terminal=False
    for inst in circuit[split+1:]:
        if inst.name=='MPP':terminal=True
        if terminal or inst.name in ('DETECTOR','OBSERVABLE_INCLUDE','QUBIT_COORDS','SHIFT_COORDS'):continue
        bare.append(inst)
    q2i={q:i for i,q in coordinates.items()}
    if final_fixed is None:
        # Determine the actual output logicals from the terminal MPP boundary:
        # direct baseline target X/Z representatives are the far-right sides
        # in its canonical (unrotated) frame.
        D=e.metadata['target_size']
        final_fixed=gen.StabilizerCode(stabilizers=[],logicals=[(
            gen.PauliMap(xs=[q for q in e.target.data_set if (q.real-q.imag)/2==D-1]),
            gen.PauliMap(zs=[q for q in e.target.data_set if (q.real+q.imag)/2==D-1]))])
    harness=SimpleNamespace(initial=initial,fixed=final_fixed,data=tuple(initial.data_set),frame=e.frame)
    cert=input_channel_certificate(harness,gen.Chunk(circuit=bare,q2i=q2i,flows=[]),initialization={})
    assert cert['quantum_channel_preserved']
    det,obs=circuit.compile_detector_sampler(seed=2026112601).sample(256,separate_observables=True)
    assert not det.any() and not obs.any()
    noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(circuit)
    decoder=AnchoredDesaturationDecoder(noisy)
    faults=[_DemError.from_error_instruction(i) for i in decoder.dem.flattened() if i.type=='error']
    seen={};collisions=undetected=errors=kept=0
    for f in faults:
        if f.det_set in seen and seen[f.det_set]!=f.obs_mask:collisions+=1
        seen[f.det_set]=f.obs_mask
        undetected+=int(not f.det_set and bool(f.obs_mask))
    for start in range(0,len(faults),1024):
        batch=faults[start:start+1024]
        dets=np.zeros((len(batch),decoder.dem.num_detectors),dtype=np.bool_)
        for i,f in enumerate(batch):dets[i,list(f.det_set)]=True
        keep,pred,gaps=decoder.decode(dets)
        actual=np.array([bool(f.obs_mask) for f in batch])
        errors+=int((keep & (pred^actual)).sum());kept+=int(keep.sum())
    result=dict(complete_channel=cert,ideal_256_passed=True,
        single_faults=dict(terms=len(faults),kept=kept,misdecoded=errors,
                          undetected=undetected,opposite_observable_collisions=collisions))
    result['passed']=errors==undetected==collisions==0
    return result


def worker(job):
    folder=OUT/f"d{job['d']}_D{job['D']}"/'jobs'
    path=folder/f"{job['job']:04d}.json"
    if path.exists():
        row=json.loads(path.read_text())
        if row.get('revision')==REVISION and row.get('completed'):return row
    row=dict(**job,revision=REVISION,completed=False,passed=False)
    start=time.monotonic()
    try:
        if job['local_missing_xy']:
            row['status']='reference_local_support_outside_hardware'
        else:
            e,initial,final,evidence=construct(job)
            row['construction']=evidence
            if e is None:
                row['status']='no_witness_found'
            else:
                row['audit']=audit(e,initial,final)
                row['passed']=row['audit']['passed']
                row['status']='validated' if row['passed'] else 'fault_audit_failed'
                if row['passed']:
                    circuit=e.circuit.flattened()
                    folder.mkdir(parents=True,exist_ok=True)
                    path.with_suffix('.stim').write_text(str(circuit)+'\n')
                    row['circuit_sha256']=cmp.digest(circuit)
                    row['required_xy']=cmp.xy(e.required_qubits)
    except Exception as ex:
        row['status']='construction_or_audit_failed'
        row['error']=repr(ex);row['traceback']=traceback.format_exc()
    row.update(completed=True,seconds=time.monotonic()-start)
    write(path,row)
    return row

