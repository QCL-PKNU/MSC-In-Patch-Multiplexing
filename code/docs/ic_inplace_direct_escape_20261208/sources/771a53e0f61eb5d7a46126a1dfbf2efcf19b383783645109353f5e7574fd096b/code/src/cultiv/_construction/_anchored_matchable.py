"""Experimental anchored seams constrained by the requirements of decoding.

No physical success is inferred from the optimizer: its outputs still require
signed channel, circuit, detector-model and decoder validation.
"""
from dataclasses import replace
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from ._anchored_graft import _add
import gen
import stim


def solve_degree_limited_seam(candidate, *, time_limit=30, max_degree=3):
    """Jointly select commuting local checks and a logical-channel initialization.

    Unlike the old rank-greedy completion, a check cannot introduce arbitrarily
    many same-basis detection events at a data qubit. Both logical Pauli
    identities are imposed simultaneously, with disjoint X/Z preparations.
    This does not itself prove graphlike circuit noise or three-colorability.
    """
    pool=candidate.pool
    qi={q:i for i,q in enumerate(candidate.data)}
    n=len(qi); m=len(pool)
    masks=[sum(1<<qi[q] for q in t.data) for t in pool]
    columns=[]; lo=[]; hi=[]; objective=[]
    def variable(cost=0,upper=1):
        j=len(columns);columns.append([]);objective.append(cost);hi.append(upper);lo.append(0)
        return j
    select=[variable(-1+len(t.data)*0.0001) for t in pool]
    rows=[]; lower=[]; upper=[]
    def constraint(terms,a,b):
        rows.append(terms);lower.append(a);upper.append(b)
    for i,a in enumerate(pool):
        for j in range(i):
            if a.basis!=pool[j].basis and (masks[i]&masks[j]).bit_count()%2:
                constraint({select[i]:1,select[j]:1},0,1)
    fixed=[(t.basis,t.data_set) for t in candidate.fixed.tiles if t.data_set]
    for b in 'XZ':
        for q in candidate.data:
            fixed_count=sum(bb==b and q in qs for bb,qs in fixed)
            terms={select[j]:1 for j,t in enumerate(pool) if t.basis==b and q in t.data}
            constraint(terms,0,max_degree-fixed_count)
    new=set(candidate.data)-candidate.initial.data_set
    prep={}
    for ib,b in enumerate('XZ'):
        parity=[{} for _ in candidate.data]
        def add_support(j,qs):
            for q in qs: parity[qi[q]][j]=1
        for j,t in enumerate(pool):
            if t.basis==b:
                coefficient=variable()
                add_support(coefficient,t.data)
                constraint({coefficient:1,select[j]:-1},-1,0)
        for bb,qs in fixed:
            if bb==b: add_support(variable(),qs)
        for t in candidate.initial.tiles:
            if t.basis==b: add_support(variable(),t.data_set)
        for q in sorted(new,key=lambda q:(q.real,q.imag)):
            prep[b,q]=variable()
            add_support(prep[b,q],[q])
        start=candidate.initial.get_observable_by_basis(0,b)
        end=candidate.fixed.get_observable_by_basis(0,b)
        difference=set(start.keys())^set(end.keys())
        for q in candidate.data:
            terms=parity[qi[q]]
            terms[variable(upper=len(terms)+1)]=-2
            rhs=int(q in difference)
            constraint(terms,rhs,rhs)
    for q in new:
        constraint({prep['X',q]:1,prep['Z',q]:1},0,1)
    rr=[];cc=[];vv=[]
    for i,terms in enumerate(rows):
        for j,v in terms.items(): rr.append(i);cc.append(j);vv.append(v)
    mat=coo_matrix((vv,(rr,cc)),shape=(len(rows),len(columns))).tocsc()
    result=milp(c=np.array(objective),integrality=np.ones(len(columns)),bounds=Bounds(lo,hi),
        constraints=LinearConstraint(mat,lower,upper),options={'time_limit':time_limit})
    info=dict(solver_status=int(result.status),optimal=bool(result.success),feasible=False)
    if result.x is None: return None,None,info
    vector=np.rint(result.x).astype(int)
    values=mat@vector
    if not (np.all(values>=np.array(lower)-1e-6) and np.all(values<=np.array(upper)+1e-6)
            and np.all(vector>=lo) and np.all(vector<=hi)):
        raise AssertionError('invalid degree-limited seam witness')
    pivots={}
    for b,qs in fixed:
        _add(sum(1<<qi[q] for q in qs) << (n if b=='Z' else 0),pivots)
    selected=[]
    for j,t in enumerate(pool):
        if vector[select[j]] and _add(masks[j] << (n if t.basis=='Z' else 0),pivots):
            selected.append(t)
    c=replace(candidate,added=selected)
    initialization={q:'Z' if vector[prep['Z',q]] else 'X' for q in new}
    info.update(feasible=True,selected_checks=len(selected),diagnosis=c.diagnose())
    return c,initialization,info


def assign_seam_colors(candidate, *, time_limit=10):
    """Three-color actual check incidence near every degree-three data qubit.

    Distant degree-two surface checks remain uncolored. Existing Gidney color
    labels, when retained, are constraints, not overwritten to fool a decoder.
    """
    checks=candidate.all_checks
    colored=set()
    known={}
    for i,t in enumerate(t for t in candidate.fixed.tiles if t.data_set):
        for color in 'rgb':
            if f'color={color}' in t.flags:
                known[i]='rgb'.index(color);colored.add(i)
    incidence=[]
    for b in 'XZ':
        for q in candidate.data:
            touching=[i for i,(bb,qs) in enumerate(checks) if bb==b and q in qs]
            if len(touching)>3:
                raise ValueError(f'{b} data {q} has {len(touching)} checks; RGB doublets insufficient')
            if len(touching)==3: colored.update(touching)
            incidence.append(touching)
    if not colored: return {},dict(colored_checks=0)
    indices={i:k for k,i in enumerate(sorted(colored))}
    rows=[];low=[];high=[]
    def add(terms,a,b): rows.append(terms);low.append(a);high.append(b)
    cost=np.zeros(len(indices)*3)
    for i,k in indices.items():
        add({k*3+c:1 for c in range(3)},1,1)
        cost[k*3+(0 if checks[i][0]=='X' else 1)]=1
        if i in known: add({k*3+known[i]:1},1,1)
    for touching in incidence:
        for color in range(3):
            add({indices[i]*3+color:1 for i in touching if i in indices},0,1)
    rr=[];cc=[];vv=[]
    for r,terms in enumerate(rows):
        for c,v in terms.items():rr.append(r);cc.append(c);vv.append(v)
    mat=coo_matrix((vv,(rr,cc)),shape=(len(rows),len(cost))).tocsc()
    result=milp(c=cost,integrality=np.ones(len(cost)),bounds=Bounds(0,1),
        constraints=LinearConstraint(mat,low,high),options={'time_limit':time_limit})
    if result.x is None: raise ValueError(f'no RGB coloring found, solver status {result.status}')
    vec=np.rint(result.x).astype(int)
    assert np.all(mat@vec>=np.array(low)-1e-6) and np.all(mat@vec<=np.array(high)+1e-6)
    colors={(checks[i][0],frozenset(checks[i][1])):'rgb'[int(np.argmax(vec[3*k:3*k+3]))]
            for i,k in indices.items()}
    return colors,dict(colored_checks=len(colors),solver_status=int(result.status))


def make_parallel_candidate_round(candidate):
    """Batch disjoint parity-check circuits; retain nearest-neighbor gates.

    Each batch has pairwise disjoint data AND ancilla supports. No CNOT order
    within a parity measurement is changed by the batching.
    """
    from ._anchored_graft import SeamCheck,_order
    from ._escape_stage import make_hybrid_code_round_chunk
    from cultiv._decoding._shared_qubit_sampler import _to_physical_frame,_as_circuit
    local=gen.StabilizerCode(stabilizers=[t for t in candidate.fixed.tiles
        if not t.flags & {'cycle=shingle','cycle=shingle-boundary'}])
    fixed=make_hybrid_code_round_chunk(code=local,obs_basis='Y');fixed.verify()
    checks=[SeamCheck(t.basis,t.data_set,(t.measure_qubit,)) for t in candidate.fixed.tiles
        if t.flags & {'cycle=shingle','cycle=shingle-boundary'}]+candidate.added
    qubits=set(candidate.data)|candidate.fixed.used_set
    for t in checks:qubits.update(t.ancillas)
    builder=gen.Builder.for_qubits(qubits)
    remap={i:builder.q2i[q] for q,i in fixed.q2i.items()}
    builder.circuit+=_as_circuit(_to_physical_frame(fixed.circuit,remap,0,0))
    builder.tracker.next_measurement_index=builder.circuit.num_measurements
    builder.append('TICK')
    batches=[];used=[]
    for t in checks:
        support=set(t.data)|set(t.ancillas)
        k=next((k for k,u in enumerate(used) if not support&u),len(used))
        if k==len(used):batches.append([]);used.append(set())
        batches[k].append(t);used[k].update(support)
    for batch in batches:
        for t in batch:
            builder.append('RX' if t.basis=='X' else 'RZ',[t.ancillas[0]])
            if len(t.ancillas)==2:
                builder.append('RZ' if t.basis=='X' else 'RX',[t.ancillas[1]])
        builder.append('TICK')
        for t in batch:
            if len(t.ancillas)==2:
                a,b=t.ancillas;builder.append('CX',[(a,b) if t.basis=='X' else (b,a)])
        builder.append('TICK')
        ordered=[sorted(t.data,key=_order) for t in batch]
        for j in range(max(map(len,ordered))):
            for t,qs in zip(batch,ordered):
                if j<len(qs):
                    q=qs[j];a=next(a for a in t.ancillas if abs(a-q)==1)
                    builder.append('CX',[(a,q) if t.basis=='X' else (q,a)])
            builder.append('TICK')
        for t in batch:
            if len(t.ancillas)==2:
                a,b=t.ancillas;builder.append('CX',[(a,b) if t.basis=='X' else (b,a)])
        builder.append('TICK')
        for t in batch:
            if len(t.ancillas)==2:
                builder.append('MZ' if t.basis=='X' else 'MX',[t.ancillas[1]],measure_key_func=None)
                b=t.ancillas[1]
                builder.circuit.append('DETECTOR',[stim.target_rec(-1)],
                    [b.real,b.imag,0,-1,-9])
            builder.append('MX' if t.basis=='X' else 'MZ',[t.ancillas[0]],measure_key_func=None)
        builder.append('TICK')
    flows=[]
    for b,qs in candidate.all_checks:
        p=gen.PauliMap({q:b for q in qs})
        flows.extend([gen.Flow(start=p,measurement_indices='auto',center=0),
            gen.Flow(end=p,measurement_indices='auto',center=0)])
    flows+=candidate.fixed.auto_obs_passthrough_flows(obs_basis='X')
    flows+=candidate.fixed.auto_obs_passthrough_flows(obs_basis='Z')
    chunk=gen.Chunk(circuit=builder.circuit,q2i=builder.q2i,flows=flows)
    chunk.verify()
    return chunk


def ablate_to_degree_two(candidate, colors):
    """Drop red-X/green-Z checks, then add compatible local two-body checks.

    This is a location-dependent extension of the ablation principle, not the
    original corner layout. It does not assert preservation of code distance.
    Every final single-basis data error has at most two check excitations.
    """
    def drop(b,qs):
        return colors.get((b,frozenset(qs)))==('r' if b=='X' else 'g')
    fixed=[t for t in candidate.fixed.tiles if not drop(t.basis,t.data_set)]
    added=[t for t in candidate.added if not drop(t.basis,t.data)]
    checks=[(t.basis,t.data_set) for t in fixed]+[(t.basis,t.data) for t in added]
    qi={q:i for i,q in enumerate(candidate.data)};n=len(qi);pivots={}
    for b,qs in checks:_add(sum(1<<qi[q] for q in qs)<<(n if b=='Z' else 0),pivots)
    for t in candidate.pool:
        if len(t.data)!=2:continue
        if any(b!=t.basis and len(qs&t.data)%2 for b,qs in checks):continue
        if any(sum(b==t.basis and q in qs for b,qs in checks)>=2 for q in t.data):continue
        if _add(sum(1<<qi[q] for q in t.data)<<(n if t.basis=='Z' else 0),pivots):
            added.append(t);checks.append((t.basis,t.data))
    final=replace(candidate,fixed=gen.StabilizerCode(stabilizers=fixed,logicals=candidate.fixed.logicals),added=added)
    for b in 'XZ':
        for q in final.data:
            if sum(bb==b and q in qs for bb,qs in final.all_checks)>2:
                raise ValueError('ablation left a degree-three data error')
    final.fixed.verify()
    return final


def growth_boundary_flows(circuit, q2i, initial_stabilizers, prepared_flows, center):
    """Retain all available IC-stabilizer and initialization syndrome relations.

    Eliminating the output Pauli variables finds input stabilizer products
    that are measured by this actual growth circuit. Measurement-only flows
    also detect initialization/flag faults, including the cat ancilla flags.
    """
    from ._packed_realisation import split_measurements
    physical=split_measurements(circuit);n=physical.num_qubits
    def bits(p):
        v=0
        for q in p.pauli_indices():
            if p[q] in (1,2):v^=1<<q
            if p[q] in (2,3):v^=1<<(q+n)
        return v
    def record_bits(indices):
        r=0
        for m in indices:r^=1<<(m if m>=0 else physical.num_measurements+m)
        return r
    def indices(r):return [m for m in range(physical.num_measurements) if r>>m&1]
    pivots={};measurement_relations=[]
    for f in physical.flow_generators():
        v=bits(f.input_copy())|(bits(f.output_copy())<<(2*n))
        r=record_bits(f.measurements_copy())
        while v and v.bit_length()-1 in pivots:
            a,b=pivots[v.bit_length()-1];v^=a;r^=b
        if v:pivots[v.bit_length()-1]=(v,r)
        elif r:measurement_relations.append(r)
    residual_pivots={};measured=[];reflow={}
    for k,p in enumerate(initial_stabilizers):
        ps=stim.PauliString(n)
        for q,b in p.items():ps[q2i[q]]=b
        v=bits(ps);r=0;combination=1<<k
        while v and v.bit_length()-1 in pivots:
            a,b=pivots[v.bit_length()-1];v^=a;r^=b
        while v and v.bit_length()-1 in residual_pivots:
            a,b,c=residual_pivots[v.bit_length()-1];v^=a;r^=b;combination^=c
        if v:
            residual_pivots[v.bit_length()-1]=(v,r,combination)
        else:
            product=gen.PauliMap();factors=[]
            for j,s in enumerate(initial_stabilizers):
                if combination>>j&1:product*=s;factors.append(s)
            reflow[product]=factors
            measured.append(gen.Flow(start=product,measurement_indices=indices(r),center=center,
                flags={'stage=cultivation'}))
    # Label recognizable initialized-check detectors by their actual basis/color.
    detector_flows=[];record_pivots={}
    nm=0
    for inst in physical:
        if inst.name=='DETECTOR':
            _add(record_bits([nm+t.value for t in inst.targets_copy()]),record_pivots)
        else:
            one=stim.Circuit();one.append(inst);nm+=one.num_measurements
    for f in prepared_flows:
        if physical.has_flow(stim.Flow(measurements=f.measurement_indices),unsigned=True):
            r=record_bits(f.measurement_indices)
            if r and _add(r,record_pivots):
                detector_flows.append(gen.Flow(measurement_indices=f.measurement_indices,
                    center=f.center,flags=f.flags))
    for r in measurement_relations:
        if _add(r,record_pivots):
            detector_flows.append(gen.Flow(measurement_indices=indices(r),center=center,
                flags={'stage=cultivation'}))
    return reflow,measured,detector_flows
