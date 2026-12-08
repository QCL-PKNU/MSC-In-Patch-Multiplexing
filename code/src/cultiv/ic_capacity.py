"""Finite IC-only packing in the already allocated common Escape hardware.

The physical IC and noise model are reused unchanged. This module does not
construct Escape for the additional positions or reserve neighboring patches.
"""
from functools import lru_cache
from pathlib import Path
import hashlib
import math
import time

import numpy as np
import stim
import gen
from scipy.optimize import Bounds, LinearConstraint, milp, linprog
from scipy.sparse import coo_matrix

from ._construction._cultivation_stage import make_inject_and_cultivate_chunks_d3
from ._construction._positioned_escape import SiteFrame, _chunk_qubits
from ._ic_packing import ic_support


def order(q):
    return q.real,q.imag


def xy(points):
    return [[q.real,q.imag] for q in sorted(points,key=order)]


def digest(circuit):
    return hashlib.sha256(str(circuit).encode()).hexdigest()


@lru_cache(None)
def existing_allocation(D):
    if D not in (15,19,23):
        raise ValueError('only the previously audited finite D family')
    root=Path(__file__).resolve().parents[2]
    baseline=root/'docs/escape_postselection_fix_20261125/baseline'
    result=set()
    for kind in ('corner','edge','interior'):
        circuit=stim.Circuit((baseline/f'{kind}_D{D}.stim').read_text())
        points=[complex(*p[:2]) for p in circuit.get_final_qubit_coordinates().values()]
        for turn in range(4):
            result.update((D-1)+1j**turn*(q-(D-1)) for q in points)
    expected={15:489,19:761,23:1097}
    assert len(result)==expected[D]
    return frozenset(result)


@lru_cache(None)
def ic_footprint():
    info=ic_support(3)
    declared=_chunk_qubits(make_inject_and_cultivate_chunks_d3(style='unitary'))
    assert info['active']==info['declared']==declared
    assert len(declared)==15
    return declared


def enumerate_placements(available, *, reflections=True):
    """All integer translations and allowed square-lattice isometries.

    Deduplication by support is valid for occupancy; the retained representative
    is an actual isometric IC circuit and is checked after selection.
    """
    base=ic_footprint()
    seen=set()
    result=[]
    for reflected in ([False,True] if reflections else [False]):
        for turn in range(4):
            axis=1j**turn
            linear=lambda q:axis*(q.conjugate() if reflected else q)
            shape=frozenset(linear(q) for q in base)
            anchor=min(shape,key=order)
            for target in sorted(available,key=order):
                origin=target-anchor
                support=frozenset(q+origin for q in shape)
                if support<=available and support not in seen:
                    seen.add(support)
                    result.append((SiteFrame(origin=origin,x_axis=axis,reflected=reflected),support))
    return result


def solve_packing(D, *, time_limit=60, reflections=True):
    start=time.monotonic()
    available=existing_allocation(D)
    candidates=enumerate_placements(available,reflections=reflections)
    qi={q:i for i,q in enumerate(sorted(available,key=order))}
    rows=[];cols=[]
    for j,(_,support) in enumerate(candidates):
        for q in support:
            rows.append(qi[q]);cols.append(j)
    a=coo_matrix((np.ones(len(rows)),(rows,cols)),
        shape=(len(available),len(candidates))).tocsc()
    result=milp(-np.ones(len(candidates)),integrality=np.ones(len(candidates)),
        bounds=Bounds(0,1),constraints=LinearConstraint(a,0,1),
        options={'time_limit':time_limit,'mip_rel_gap':0.0})
    ids=[]
    if result.x is not None:
        rounded=np.rint(result.x)
        assert np.max(np.abs(result.x-rounded))<1e-5
        assert np.all(a@rounded<=1)
        ids=np.flatnonzero(rounded).tolist()
    lower=len(ids)
    dual=getattr(result,'mip_dual_bound',None)
    upper=min(len(available)//15,math.floor(-dual+1e-6) if dual is not None and math.isfinite(dual) else len(available)//15)
    assert lower<=upper
    chosen=[candidates[i] for i in ids]
    occupied=set()
    for frame,support in chosen:
        assert not occupied & support
        assert support==frozenset(frame(q) for q in ic_footprint())
        occupied.update(support)
    return dict(D=D,d1=3,allocation_qubits=len(available),qubits_per_IC=15,
        allocation_xy=xy(available),candidate_count=len(candidates),
        transformations='integer translations, four rotations'+(', and reflections' if reflections else ''),
        disjoint_whole_IC_supports=True,shared_qubits_between_ICs=False,
        crosstalk=False,additional_padding=0,solver_status=int(result.status),
        solver_message=result.message,lower_bound=lower,upper_bound=upper,
        proven_optimal=lower==upper,mip_gap=float(result.mip_gap) if getattr(result,'mip_gap',None) is not None else None,
        elapsed_seconds=time.monotonic()-start,
        placements=[dict(candidate_index=i,origin=[f.origin.real,f.origin.imag],
            quarter_turns=next(t for t in range(4) if 1j**t==f.x_axis),
            reflected=f.reflected,support_xy=xy(s)) for i,(f,s) in zip(ids,chosen)],
        scope='maximum over the stated finite allocation and isometric copies of the unchanged 15-qubit IC; new-site Escape not implemented')


def solve_symmetric_packing(D, *, fold=2,time_limit=90):
    """Find additional witnesses with rotation symmetry, without claiming a
    global upper bound from this restricted problem."""
    assert fold in (2,4)
    available=existing_allocation(D)
    candidates=enumerate_placements(available)
    lookup={s:i for i,(_,s) in enumerate(candidates)}
    orbits=[];seen=set()
    for _,support in candidates:
        orbit=tuple(sorted({lookup[frozenset((D-1)+1j**(turn*4//fold)*(q-(D-1))
            for q in support)] for turn in range(fold)}))
        if orbit in seen:continue
        seen.add(orbit)
        union=set().union(*(candidates[i][1] for i in orbit))
        if len(union)!=15*len(orbit):continue
        orbits.append((orbit,union))
    qi={q:i for i,q in enumerate(sorted(available,key=order))}
    rows=[];cols=[]
    for j,(_,support) in enumerate(orbits):
        for q in support:rows.append(qi[q]);cols.append(j)
    a=coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(len(available),len(orbits))).tocsc()
    costs=np.array([len(ids) for ids,_ in orbits],dtype=float)
    start=time.monotonic()
    result=milp(-costs,integrality=np.ones(len(orbits)),bounds=Bounds(0,1),
        constraints=LinearConstraint(a,0,1),
        options={'time_limit':time_limit,'mip_rel_gap':0.0})
    assert result.x is not None
    rounded=np.rint(result.x)
    assert np.max(np.abs(rounded-result.x))<1e-5
    assert np.all(a@rounded<=1)
    ids=sorted(i for j in np.flatnonzero(rounded) for i in orbits[j][0])
    occupied=set()
    for i in ids:
        assert not occupied & candidates[i][1]
        occupied.update(candidates[i][1])
    return dict(D=D,d1=3,allocation_qubits=len(available),allocation_xy=xy(available),
        qubits_per_IC=15,candidate_count=len(candidates),symmetry_fold=fold,
        symmetry_orbits=len(orbits),lower_bound=len(ids),
        solver_status=int(result.status),solver_message=result.message,
        elapsed_seconds=time.monotonic()-start,
        restricted_symmetry_upper_bound=math.floor(-result.mip_dual_bound+1e-6),
        placements=[dict(candidate_index=i,origin=[candidates[i][0].origin.real,candidates[i][0].origin.imag],
            quarter_turns=next(t for t in range(4) if 1j**t==candidates[i][0].x_axis),
            reflected=candidates[i][0].reflected,support_xy=xy(candidates[i][1])) for i in ids],
        scope='feasible lower bound from a symmetry-restricted search; not a global upper bound')


def refine_packing(packing, *, time_limit=600,log_file=None,cliques=(),fixed_ids=()):
    """Unrestricted solve, warm-started from a previously checked witness.

    HiGHS is the solver shipped inside this SciPy installation. Its local
    binding exposes the feasible-start API not exposed by scipy.optimize.milp.
    """
    from scipy.optimize._highspy import _core as h
    D=packing['D']
    available=existing_allocation(D)
    candidates=enumerate_placements(available)
    qi={q:i for i,q in enumerate(sorted(available,key=order))}
    rows=[];cols=[]
    for j,(_,support) in enumerate(candidates):
        for q in support:rows.append(qi[q]);cols.append(j)
    for k,clique in enumerate(cliques):
        for a in clique:
            for b in clique:
                assert candidates[a][1]&candidates[b][1]
        for j in clique:rows.append(len(available)+k);cols.append(j)
    a=coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(len(available)+len(cliques),len(candidates))).tocsc()
    lp=h.HighsLp()
    lp.num_col_=a.shape[1];lp.num_row_=a.shape[0]
    lp.a_matrix_.num_col_=a.shape[1];lp.a_matrix_.num_row_=a.shape[0]
    lp.a_matrix_.format_=h.MatrixFormat.kColwise
    lower=np.zeros(a.shape[1]);upper_bounds=np.ones(a.shape[1])
    fixed_qubits=set().union(*(candidates[i][1] for i in fixed_ids))
    for i,(_,support) in enumerate(candidates):
        if i in fixed_ids:lower[i]=1
        elif support&fixed_qubits:upper_bounds[i]=0
    lp.col_cost_=-np.ones(a.shape[1]);lp.col_lower_=lower;lp.col_upper_=upper_bounds
    lp.row_lower_=np.zeros(a.shape[0]);lp.row_upper_=np.ones(a.shape[0])
    lp.a_matrix_.start_=a.indptr;lp.a_matrix_.index_=a.indices;lp.a_matrix_.value_=a.data
    lp.integrality_=[h.HighsVarType.kInteger]*a.shape[1]
    solver=h._Highs()
    for key,value in [('time_limit',float(time_limit)),('mip_rel_gap',0.),('mip_abs_gap',0.999999),('threads',1),('log_to_console',False)]:
        assert solver.setOptionValue(key,value)==h.HighsStatus.kOk
    if log_file is not None:assert solver.setOptionValue('log_file',str(log_file))==h.HighsStatus.kOk
    assert solver.passModel(lp)==h.HighsStatus.kOk
    initial=np.zeros(len(candidates))
    for p in packing['placements']:
        i=p['candidate_index']
        assert candidates[i][1]==frozenset(complex(*q) for q in p['support_xy'])
        initial[i]=1
    assert max(a@initial)<=1
    assert solver.setSolution(len(initial),np.arange(len(initial),dtype=np.int32),initial)==h.HighsStatus.kOk
    start=time.monotonic();solver.run()
    sol=solver.getSolution();info=solver.getInfo()
    rounded=np.rint(sol.col_value)
    assert max(abs(rounded-sol.col_value))<1e-5
    assert max(a@rounded)<=1
    ids=np.flatnonzero(rounded).tolist()
    assert len(ids)>=len(packing['placements'])
    upper=min(len(available)//15,math.floor(-info.mip_dual_bound+1e-6))
    return dict(D=D,d1=3,allocation_qubits=len(available),allocation_xy=xy(available),
        qubits_per_IC=15,candidate_count=len(candidates),
        transformations='all integer translations, four rotations and reflections',
        lower_bound=len(ids),upper_bound=None if fixed_ids else upper,proven_optimal=not fixed_ids and len(ids)==upper,
        restricted_upper_bound=upper if fixed_ids else None,
        solver_status=str(solver.getModelStatus()),solver_message=solver.modelStatusToString(solver.getModelStatus()),
        elapsed_seconds=time.monotonic()-start,mip_gap=info.mip_gap,
        extra_clique_constraints=len(cliques),
        placements=[dict(candidate_index=i,origin=[candidates[i][0].origin.real,candidates[i][0].origin.imag],
            quarter_turns=next(t for t in range(4) if 1j**t==candidates[i][0].x_axis),
            reflected=candidates[i][0].reflected,support_xy=xy(candidates[i][1])) for i in ids],
        scope=('local search with fixed placements; lower-bound witness only' if fixed_ids else
               'unrestricted packing of the unchanged 15-qubit IC in the stated finite allocation; new-site Escape not claimed'))


def packing_clique_cover(D, *, iterations=20,seed=20261126,method='highs',progress_path=None):
    """Tighten the packing LP with validated pairwise-overlap cliques.

    The exported integer cover is an independently checkable upper bound:
    every possible IC has weight >= scale and each resource/clique can
    contain at most one selected IC. Rounding weights upwards is conservative.
    """
    from scipy.sparse import vstack
    available=existing_allocation(D);candidates=enumerate_placements(available)
    qi={q:i for i,q in enumerate(sorted(available,key=order))}
    rows=[];cols=[]
    for j,(_,s) in enumerate(candidates):
        for q in s:rows.append(qi[q]);cols.append(j)
    base=coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(len(available),len(candidates))).tocsc()
    conflicts=(base.T@base).tocsr()
    neighbors=[set(conflicts.indices[conflicts.indptr[i]:conflicts.indptr[i+1]])-{i} for i in range(len(candidates))]
    cliques=set();matrix=base
    rng=np.random.default_rng(seed)
    history=[];start=time.monotonic()
    for iteration in range(iterations):
        r=linprog(-np.ones(len(candidates)),A_ub=matrix,b_ub=np.ones(matrix.shape[0]),bounds=(0,None),method=method)
        assert r.success
        active=set(np.flatnonzero(r.x>1e-7).tolist())
        added=set()
        for trial in range(3):
            priority=r.x if trial==0 else r.x*rng.uniform(.6,1.4,len(r.x))
            for first in sorted(active):
                clique=[first];possible=neighbors[first]&active
                while possible:
                    nxt=max(possible,key=lambda j:(priority[j],-j))
                    clique.append(nxt);possible.intersection_update(neighbors[nxt])
                if sum(r.x[j] for j in clique)>1+1e-7:
                    key=tuple(sorted(clique))
                    if key not in cliques:added.add(key)
        history.append(dict(iteration=iteration,LP=-r.fun,cliques=len(cliques),new_cliques=len(added),elapsed_seconds=time.monotonic()-start))
        if progress_path is not None:
            import json
            Path(progress_path).write_text(json.dumps(history,indent=2)+'\n')
        if not added:break
        cliques.update(added)
        rr=[];cc=[]
        for k,c in enumerate(sorted(cliques)):
            for j in c:rr.append(k);cc.append(j)
        ca=coo_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(cliques),len(candidates))).tocsc()
        matrix=vstack([base,ca],format='csc')
    cover=linprog(np.ones(matrix.shape[0]),A_ub=-matrix.T,b_ub=-np.ones(len(candidates)),bounds=(0,None),method=method)
    assert cover.success
    scale=1000000
    weights=np.ceil(np.maximum(cover.x,0)*scale).astype(np.int64)
    assert min(matrix.T@weights)>=scale
    for clique in cliques:
        for a in clique:
            for b in clique:assert candidates[a][1]&candidates[b][1]
    return dict(D=D,LP=cover.fun,upper_bound=int(weights.sum()//scale),
        scale=scale,weights=weights.tolist(),cliques=[list(map(int,c)) for c in sorted(cliques)],
        candidate_count=len(candidates),history=history,elapsed_seconds=time.monotonic()-start)


@lru_cache(None)
def ic_prefix():
    """The actual pre-Escape IC prefix, with unused coordinate declarations removed."""
    from ._decoding._shared_qubit_sampler import _ic_measurement_count,_split_tick_index,_to_physical_frame,_as_circuit
    path=Path(__file__).resolve().parents[2]/'docs/escape_postselection_fix_20261125/baseline/corner_D15.stim'
    full=stim.Circuit(path.read_text()).flattened()
    chunks=make_inject_and_cultivate_chunks_d3(style='unitary')
    split=_split_tick_index(full,_ic_measurement_count(chunks))
    coords={i:complex(*p[:2]) for i,p in full.get_final_qubit_coordinates().items()}
    qi={q:i for i,q in enumerate(sorted(ic_footprint(),key=order))}
    remap={i:qi[q] for i,q in coords.items() if q in qi}
    trimmed=stim.Circuit()
    for inst in full[:split+1]:
        if inst.name=='QUBIT_COORDS' and inst.targets_copy()[0].value not in remap:
            continue
        trimmed.append(inst)
    result=_as_circuit(_to_physical_frame(trimmed.flattened(),remap,0,0))
    assert result.num_qubits==15 and result.num_ticks==41 and result.num_detectors==14
    assert all(i.name!='MPP' for i in result)
    return result


def parallel_prefix(packing):
    """One synchronous physical circuit, with local record indices remapped."""
    from ._decoding._shared_qubit_sampler import _to_physical_frame,_as_circuit,_interleave_with_record_map
    available=existing_allocation(packing['D'])
    master={q:i for i,q in enumerate(sorted(available,key=order))}
    base=ic_prefix()
    circuits=[];maps=[];owner={}
    for site,p in enumerate(packing['placements']):
        frame=SiteFrame(origin=complex(*p['origin']),x_axis=1j**p['quarter_turns'],reflected=p['reflected'])
        support=frozenset(frame(q) for q in ic_footprint())
        assert support==frozenset(complex(*q) for q in p['support_xy'])
        assert support<=available
        placed=gen.stim_circuit_with_transformed_coords(base,frame)
        remap={i:master[complex(*q[:2])] for i,q in placed.get_final_qubit_coordinates().items()}
        for i in remap.values():
            if i in owner:raise ValueError('simultaneous IC supports overlap')
            owner[i]=site
        circuits.append(_to_physical_frame(placed.flattened(),remap,0,site))
        maps.append(remap)
    merged,records=_interleave_with_record_map(circuits)
    out=stim.Circuit()
    for q,i in master.items():out.append('QUBIT_COORDS',[i],[q.real,q.imag])
    out+=_as_circuit(merged)
    assert out.num_ticks==base.num_ticks
    assert out.num_measurements==len(circuits)*base.num_measurements
    return out,maps,owner


def qubit_operation_traces(circuit):
    """Per-wire ordered physical/noise operations, independent of gate grouping.

    Equality of traces preserves every gate and all shared-wire ordering.
    Detector metadata is audited separately using the exact projected DEM.
    """
    from collections import defaultdict
    traces=defaultdict(list)
    tick=0
    annotations={'QUBIT_COORDS','SHIFT_COORDS','DETECTOR','OBSERVABLE_INCLUDE'}
    for inst in circuit.flattened():
        if inst.name=='TICK':
            tick+=1
            continue
        if inst.name in annotations:continue
        assert inst.name!='MPP'
        ts=inst.targets_copy()
        assert all(t.is_qubit_target for t in ts)
        two=stim.gate_data(inst.name).is_two_qubit_gate
        step=2 if two else 1
        args=tuple(inst.gate_args_copy())
        for k in range(0,len(ts),step):
            qs=tuple(t.value for t in ts[k:k+step])
            atom=(tick,inst.name,args,qs)
            for q in qs:traces[q].append(atom)
    return dict(traces)


def dem_entries(dem,detector_map,observable_index=0):
    result={}
    for inst in dem.flattened():
        if inst.type!='error':continue
        ds=tuple(sorted(detector_map[t.val] for t in inst.targets_copy()
                        if t.is_relative_detector_id() and t.val in detector_map))
        obs=sum(t.is_logical_observable_id() and t.val==observable_index for t in inst.targets_copy())%2
        key=(ds,obs)
        if ds or obs:
            p=inst.args_copy()[0]
            old=result.get(key,0.)
            result[key]=old+p-2*old*p
    return result


def audit_parallel_ic(packing, *, shots=20000,p=.0001,seed=20261126):
    ideal,maps,owner=parallel_prefix(packing)
    noise=gen.NoiseModel.uniform_depolarizing(p)
    noisy=noise.noisy_circuit_skipping_mpp_boundaries(ideal)
    standalone=noise.noisy_circuit_skipping_mpp_boundaries(ic_prefix())
    expected_traces=qubit_operation_traces(standalone)
    traces=qubit_operation_traces(noisy)
    coords={i:complex(*q[:2]) for i,q in ideal.get_final_qubit_coordinates().items()}
    busy=set();cx=0
    for inst in ideal:
        if inst.name=='TICK':busy.clear()
        if inst.name=='CX':
            ts=inst.targets_copy()
            for a,b in zip(ts[::2],ts[1::2]):
                assert a.value not in busy and b.value not in busy
                busy.update((a.value,b.value))
                assert owner[a.value]==owner[b.value]
                assert abs(coords[a.value]-coords[b.value])==1
                cx+=1
    # The same noise channels in the same order as one IC, for every wire.
    for mapping in maps:
        for q,trace in expected_traces.items():
            expected=[(t,name,args,tuple(mapping[x] for x in qs)) for t,name,args,qs in trace]
            assert traces[mapping[q]]==expected
    dem=noisy.detector_error_model(allow_gauge_detectors=False)
    det_coords=dem.get_detector_coordinates()
    grouped=[[] for _ in maps]
    det_owner={}
    for d,c in det_coords.items():
        site=int(c[5])
        grouped[site].append(d)
        det_owner[d]=site
    for ds in grouped:assert len(ds)==14
    for inst in dem.flattened():
        if inst.type=='error':
            touched={det_owner[t.val] for t in inst.targets_copy() if t.is_relative_detector_id()}
            touched.update(t.val for t in inst.targets_copy() if t.is_logical_observable_id())
            assert len(touched)<=1
    reference=dem_entries(standalone.detector_error_model(),{i:i for i in range(14)})
    max_delta=0
    for site,ds in enumerate(grouped):
        actual=dem_entries(dem,{d:i for i,d in enumerate(ds)},observable_index=site)
        assert actual.keys()==reference.keys()
        delta=max(abs(actual[k]-reference[k]) for k in actual)
        assert delta<1e-12
        max_delta=max(max_delta,delta)
    det=ideal.compile_detector_sampler(seed=seed).sample(256)
    assert not det.any()
    sampled=noisy.compile_detector_sampler(seed=seed).sample(shots)
    passed=np.array([~sampled[:,ds].any(axis=1) for ds in grouped])
    result=dict(D=packing['D'],parallel_ICs=len(maps),shots=shots,p=p,seed=seed,
        noise_model='uniform_depolarizing including idle, gate, reset and measurement errors',
        simulation='Clifford/Y proxy, actual synchronous IC prefix, no Escape',
        allocation_qubits=len(existing_allocation(packing['D'])),
        active_IC_qubits=len(owner),parallel_ticks=ideal.num_ticks,
        CX_pairs=cx,no_cross_IC_CX=True,no_simultaneous_CX_collision=True,
        all_CX_nearest_neighbor=True,
        per_wire_noisy_operation_trace_matches_standalone=True,
        each_projected_DEM_matches_standalone=True,max_DEM_probability_delta=max_delta,
        no_cross_IC_DEM_mechanisms=True,noiseless_shots=256,noiseless_detector_flips=0,
        IC_attempts=int(passed.size),IC_passes=int(passed.sum()),
        mean_individual_IC_acceptance=float(passed.mean()),
        at_least_one_IC_passed=int(passed.any(axis=0).sum()),
        all_ICs_passed=int(passed.all(axis=0).sum()),
        per_site_passes=passed.sum(axis=1).tolist(),
        passed_count_histogram=np.bincount(passed.sum(axis=0),minlength=len(maps)+1).tolist(),
        ideal_circuit_sha256=digest(ideal),noisy_circuit_sha256=digest(noisy),
        scope='IC-only execution; additional-site Escape is not claimed')
    return result,ideal,noisy
