"""Physical stabilizer measurement circuits for the new in-place graft.

Remote parity couplings are explicit nearest-neighbor CNOT bridges, never SWAP
or logical teleportation. All bridge qubits are uncomputed. Heavy checks use a
flag ancilla around the data couplings. Correct ideal flows are necessary but
NOT sufficient: every finished circuit still requires the full fault audit.
"""
from dataclasses import dataclass
from collections import deque
import gen
import stim
from ._anchored_graft import AnchoredGraftCandidate,SeamCheck
from ._direct_graft import make_direct_graft_round
from ._inplace_encoded_site import _tile_identity


@dataclass(frozen=True)
class FlaggedPathCheck(SeamCheck):
    paths: tuple=()


def shortest_path(a,b,allocation,avoid=()):
    queue=deque([(a,)]);seen={a};allowed=allocation-set(avoid)
    while queue:
        path=queue.popleft()
        if path[-1]==b:return path
        for delta in sorted((1,-1,1j,-1j),key=lambda delta:abs(path[-1]+delta-b)):
            q=path[-1]+delta
            if q in allowed and q not in seen:
                seen.add(q);queue.append((*path,q))
    raise ValueError('no allocated nearest-neighbor parity path')


def bridge_indices(length):
    return [0] if length==1 else [*range(length),*range(length-2,-1,-1),*range(1,length),*range(length-2,0,-1)]


def physical_candidate(graft,code,allocation,*,d,D,protect_resource_data=True):
    data=set(code.data_set);free=allocation-data
    pairs=[(a,a+delta) for a in free for delta in (1,-1,1j,-1j) if a+delta in free]
    if not pairs:raise ValueError('no allocated adjacent measurement/flag pair')
    color=[t for t in code.tiles if _tile_identity(t) is None]
    patch=gen.Patch(color)
    original_color_schedule=(patch.used_set<=allocation and not patch.measure_set&data)
    fixed=list(color) if original_color_schedule else []
    generic=[] if original_color_schedule else [t for t in color if t.data_set]
    for t in code.tiles:
        if _tile_identity(t) is None:continue
        if ('inplace_modified' not in t.flags and t.measure_qubit in free and
                t.measure_qubit not in patch.used_set):
            fixed.append(t.with_edits(flags={f'basis={t.basis}',
                'cycle=shingle' if len(t.data_set)==4 else 'cycle=shingle-boundary'}))
        elif t.data_set:generic.append(t)
    protected=set(graft.initial.data_set)
    if protect_resource_data:protected|=set().union(*graft.preparation_blocks)
    added=[]
    for t in generic:
        def score(pair):
            ds=[min(abs((q-r).real)+abs((q-r).imag) for r in pair) for q in t.data_set]
            a,f=pair
            return (max(ds),sum(ds),a.real,a.imag,f.real,f.imag)
        choices=[]
        for a,f in sorted(pairs,key=score):
            paths=[]
            for q in sorted(t.data_set,key=lambda q:(q.real,q.imag)):
                possibilities=[]
                for root,other in ((a,f),(f,a)):
                    try:
                        path=shortest_path(root,q,allocation,
                            avoid=(protected-{q})|{other})
                        possibilities.append(path)
                    except ValueError:pass
                if not possibilities:break
                paths.append(min(possibilities,key=lambda p:(len(p),tuple((z.real,z.imag) for z in p))))
            if len(paths)==len(t.data_set):
                choices.append(((max(map(len,paths)),sum(map(len,paths))),a,f,tuple(paths)))
                if len(choices)>=8:break
        if not choices:raise ValueError(f'no parity path avoiding protected data for {t.basis} check {sorted(t.data_set,key=lambda q:(q.real,q.imag))}')
        _,a,f,paths=min(choices,key=lambda c:c[0])
        added.append(FlaggedPathCheck(t.basis,t.data_set,(a,f),paths))
    return AnchoredGraftCandidate(graft.target,graft.initial,
        gen.StabilizerCode(stabilizers=fixed,logicals=code.logicals),
        tuple(sorted(data,key=lambda q:(q.real,q.imag))),added,[],graft.frame,(),
        d,D)


def make_flagged_path_round(candidate, *, reverse_bridges=False):
    from dataclasses import replace
    from cultiv._decoding._shared_qubit_sampler import _to_physical_frame,_as_circuit
    fixed=make_direct_graft_round(replace(candidate,added=[]))
    qubits=(set(fixed.q2i)|{q for t in candidate.added for path in t.paths for q in path}|
            {q for t in candidate.added for q in t.ancillas})
    builder=gen.Builder.for_qubits(qubits)
    remap={i:builder.q2i[q] for q,i in fixed.q2i.items()}
    builder.circuit+=_as_circuit(_to_physical_frame(fixed.circuit.flattened(),remap,0,0))
    builder.append('TICK')
    # Serialize overlapping borrowed paths, not only the terminal data support.
    batches=[];occupied=[]
    for t in candidate.added:
        support={q for path in t.paths for q in path}|set(t.ancillas)
        i=next((i for i,s in enumerate(occupied) if not s&support),len(occupied))
        if i==len(occupied):batches.append([]);occupied.append(set())
        batches[i].append(t);occupied[i]|=support
    for batch in batches:
        sequences=[]
        for t in batch:
            a,f=t.ancillas
            seq=[('RX' if t.basis=='X' else 'R',[a]),('R' if t.basis=='X' else 'RX',[f]),
                 ('CX',[(a,f) if t.basis=='X' else (f,a)])]
            for path in t.paths:
                indices=bridge_indices(len(path)-1)
                if reverse_bridges:
                    # Remote CX is self-inverse: reversing this existing CX
                    # network preserves its ideal action and all measurements.
                    indices=list(reversed(indices))
                for index in indices:
                    p,q=path[index:index+2]
                    seq.append(('CX',[(p,q) if t.basis=='X' else (q,p)]))
            seq.extend([('CX',[(a,f) if t.basis=='X' else (f,a)]),
                        ('M' if t.basis=='X' else 'MX',[f]),
                        ('MX' if t.basis=='X' else 'M',[a])])
            sequences.append((t,seq))
        for k in range(max(len(seq) for _,seq in sequences)):
            for t,seq in sequences:
                if k>=len(seq):continue
                name,targets=seq[k]
                builder.append(name,targets,measure_key_func=None)
                if k==len(seq)-2:
                    f=t.ancillas[1]
                    builder.circuit.append('DETECTOR',[stim.target_rec(-1)],[f.real,f.imag,0,-1,-9])
            builder.append('TICK')
    flows=[]
    for b,qs in candidate.all_checks:
        p=gen.PauliMap({q:b for q in qs})
        flows.extend([gen.Flow(start=p,measurement_indices='auto',center=0),
                      gen.Flow(end=p,measurement_indices='auto',center=0)])
    flows+=candidate.fixed.auto_obs_passthrough_flows(obs_basis='X')
    flows+=candidate.fixed.auto_obs_passthrough_flows(obs_basis='Z')
    result=gen.Chunk(circuit=builder.circuit,q2i=builder.q2i,flows=flows)
    result.verify()
    return result


def initialization_from_exterior_code(graft,candidate,*,time_limit=120):
    """Lift a concrete exterior preparation witness through code substitution.

    This avoids re-solving the redundant color-block stabilizer relations.
    Every lifted input stabilizer and both logicals are independently checked
    over GF(2); the caller must additionally verify the actual signed circuit.
    """
    from ._anchored_graft import solve_product_initialization,_add,_reduce
    anchor=graft.anchor
    virtual=gen.StabilizerCode(stabilizers=[],logicals=[(gen.PauliMap(xs=[anchor]),gen.PauliMap(zs=[anchor]))])
    coarse=AnchoredGraftCandidate(graft.target,virtual,graft.coarse,
        tuple(sorted(graft.coarse.data_set,key=lambda q:(q.real,q.imag))),[],[],graft.frame,(),
        candidate.dcolor,candidate.dsurface)
    init,info=solve_product_initialization(coarse,time_limit=time_limit)
    if init is None:raise ValueError('no exterior product initialization witness: '+str(info))
    for step in graft.padding:
        parent=complex(*step['parent_xy']);extra=complex(*step['extra_xy'])
        init[extra]=init[parent]
    assert set(init)==set(candidate.data)-candidate.initial.data_set
    qi={q:i for i,q in enumerate(candidate.data)}
    bits=lambda qs:sum(1<<qi[q] for q in qs)
    cert={}
    for b in 'XZ':
        pivots={}
        for bb,qs in candidate.all_checks:
            if bb==b:_add(bits(qs),pivots)
        for q,bb in init.items():
            if bb==b:_add(1<<qi[q],pivots)
        relations=[set(t.data_set) for t in candidate.initial.tiles if t.basis==b]
        relations.append(set(candidate.initial.get_observable_by_basis(0,b).keys())^
                         set(candidate.fixed.get_observable_by_basis(0,b).keys()))
        assert all(_reduce(bits(qs),pivots)==0 for qs in relations)
        cert[b]=dict(input_syndromes_and_logical_verified=True,relations=len(relations))
    return init,dict(exterior_solver=info,lifted_relation_certificate=cert,
                     method='encoded-site substitution plus exterior edge subdivision')
