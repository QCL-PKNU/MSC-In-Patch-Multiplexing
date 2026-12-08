"""Experimental graft repair with a fixed common surface-code background.

Only the local Gidney graft moves to the IC. Far-field surface checks and
output logicals are anchored. Candidates are NOT accepted escape circuits:
commutation, input channel, distance and physical schedule are separate gates.
"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import stim
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

import gen
from ._color_code import make_color_code
from ._escape_stage import make_hybrid_color_surface_code, make_hybrid_code_round_chunk
from ._positioned_escape import SiteFrame
from ._surface_code import make_surface_code


def _order(q):
    return q.real, q.imag


def _reduce(v, pivots):
    while v and v.bit_length()-1 in pivots:
        v ^= pivots[v.bit_length()-1]
    return v


def _add(v, pivots):
    v = _reduce(v, pivots)
    if not v:
        return False
    pivots[v.bit_length()-1] = v
    return True


def _rank(rows):
    p = {}
    for row in rows:
        _add(row,p)
    return len(p)


@dataclass(frozen=True)
class SeamCheck:
    basis: str
    data: frozenset[complex]
    ancillas: tuple[complex, ...]


@dataclass
class AnchoredGraftCandidate:
    target: gen.StabilizerCode
    initial: gen.StabilizerCode
    fixed: gen.StabilizerCode
    data: tuple[complex, ...]
    added: list[SeamCheck]
    pool: list[SeamCheck]
    frame: SiteFrame
    dropped_surface: tuple[gen.Tile, ...]
    dcolor: int
    dsurface: int

    @property
    def all_checks(self):
        return [(t.basis,t.data_set) for t in self.fixed.tiles if t.data_set] + [
            (t.basis,t.data) for t in self.added]

    def masks(self):
        qi = {q:i for i,q in enumerate(self.data)}
        return [(b,sum(1<<qi[q] for q in data)) for b,data in self.all_checks]

    def diagnose(self):
        rows = self.masks()
        xs = [v for b,v in rows if b=='X']
        zs = [v for b,v in rows if b=='Z']
        conflicts = sum((a&b).bit_count()%2 for a in xs for b in zs)
        n = len(self.data)
        qi = {q:i for i,q in enumerate(self.data)}
        p = {}
        for b,v in rows:
            _add(v << (n if b=='Z' else 0), p)
        for t in self.pool:
            v = sum(1<<qi[q] for q in t.data)
            _add(v << (n if t.basis=='Z' else 0),p)
        return dict(
            status='candidate_only', data_qubits=n, checks=len(rows),
            encoded_qubits=n-_rank(xs)-_rank(zs), anticommuting_pairs=conflicts,
            removed_surface_checks=len(self.dropped_surface), added_checks=len(self.added),
            candidate_pool=len(self.pool), pool_rank_upper_bound=len(p),
            target_distance=self.dsurface,
            initial_data_unchanged=self.initial.data_set <= set(self.data),
        )


def make_anchored_graft_candidate(*, dcolor, dsurface, frame, surface_xz=False, order_seed=0,
                                  local_policy='reference', check_order='short', seam_extent='local'):
    """Retain the common target; replace only the conflicting seam checks.

    Pool: weight 2..6 X/Z parity checks measurable using one ancilla or a
    nearest-neighbour ancilla pair. Ancillas can be reused sequentially.
    A rank-greedy commuting subset is a candidate, not a completeness proof.
    """
    target = make_surface_code(dsurface,dsurface)
    if surface_xz:
        target = target.with_xz_flipped()
    # Far right representatives, equivalent to target boundary logicals.
    right_x = gen.PauliMap(xs=[q for q in target.data_set if (q.real-q.imag)/2==dsurface-1])
    right_z = gen.PauliMap(zs=[q for q in target.data_set if (q.real+q.imag)/2==dsurface-1])
    if surface_xz:
        right_x,right_z = right_z.with_xz_flipped(),right_x.with_xz_flipped()
    logicals = [(right_x,right_z)]
    reference = make_hybrid_color_surface_code(dcolor=dcolor,dsurface=dsurface,obs_location='right')
    full_local = [t.with_transformed_coords(frame) for t in reference.tiles
             if not t.flags & {'cycle=shingle','cycle=shingle-boundary'}]
    initial = make_color_code(dcolor,obs_location='all').with_transformed_coords(frame)
    lp = gen.Patch(full_local)
    def uv(q):
        return (q.real-q.imag)/2,(q.real+q.imag)/2
    bounds_u = [uv(q)[0] for q in lp.used_set]
    bounds_v = [uv(q)[1] for q in lp.used_set]
    u0,u1,v0,v1 = min(bounds_u),max(bounds_u),min(bounds_v),max(bounds_v)
    if seam_extent not in ('local','to_boundaries'):
        raise ValueError(seam_extent)
    def in_corridor(q):
        u,v = uv(q)
        return seam_extent=='to_boundaries' and (
            (0<=u<=u1+1 and v0-1<=v<=v1+1) or
            (0<=v<=v1+1 and u0-1<=u<=u1+1))
    if local_policy=='reference':
        local = full_local
    elif local_policy=='bulk_only':
        # Allow Gidney's corner-specific boundary operators themselves to
        # change. Keep only unchanged six-body color-code bulk checks.
        old = {(t.measure_qubit,t.basis,t.data_set) for t in initial.tiles if len(t.data_set)==6}
        local = [t for t in full_local if (t.measure_qubit,t.basis,t.data_set) in old]
    else:
        raise ValueError(local_policy)
    data = tuple(sorted((target.data_set-lp.measure_set)|lp.data_set,key=_order))
    fixed, dropped = list(local), []
    for t in target.tiles:
        conflict = (in_corridor(t.measure_qubit) or t.measure_qubit in lp.used_set or bool(t.data_set & lp.measure_set)
                    or any(t.basis!=a.basis and len(t.data_set&a.data_set)%2 for a in local))
        if conflict:
            dropped.append(t)
        else:
            fixed.append(t.with_edits(flags={f'basis={t.basis}',
                'cycle=shingle' if len(t.data_set)==4 else 'cycle=shingle-boundary'}))
    fixed_code = gen.StabilizerCode(stabilizers=gen.Patch(fixed),logicals=logicals)
    fixed_code.verify()
    qi = {q:i for i,q in enumerate(data)}
    n = len(data)
    mask = lambda qs: sum(1<<qi[q] for q in qs)
    fx = [mask(t.data_set) for t in fixed if t.basis=='X']
    fz = [mask(t.data_set) for t in fixed if t.basis=='Z']
    lx,lz = mask(right_x.keys()),mask(right_z.keys())
    data_set = set(data)
    neighbourhood = {q+d for q in lp.used_set for d in (0,1,-1,1j,-1j,2,-2,2j,-2j)}
    anc = {q+d for q in data for d in (1,-1,1j,-1j)}-data_set
    anc &= neighbourhood | {t.measure_qubit for t in dropped}
    supports = {}
    for a in sorted(anc,key=_order):
        links = [(a,)] + [(a,b) for b in sorted(anc,key=_order) if _order(a)<_order(b) and abs(a-b)==1]
        for aa in links:
            near = sorted({q for a0 in aa for q in (a0+1,a0-1,a0+1j,a0-1j) if q in data_set},key=_order)
            for size in range(2,min(len(near),6)+1):
                for qs in combinations(near,size):
                    v = mask(qs)
                    for basis,other,logical in [('X',fz,lz),('Z',fx,lx)]:
                        if any((v&r).bit_count()%2 for r in [*other,logical]):
                            continue
                        key = basis,tuple(qs)
                        if key not in supports:
                            supports[key] = SeamCheck(basis,frozenset(qs),aa)
    pool = list(supports.values())
    pivots = {}
    for r in fx:
        _add(r,pivots)
    for r in fz:
        _add(r<<n,pivots)
    rng = np.random.default_rng(order_seed)
    shuffled = list(pool)
    rng.shuffle(shuffled)
    # Short checks first; seeded ties allow alternative commuting completions.
    if check_order not in ('short','long','random'):
        raise ValueError(check_order)
    if check_order!='random':
        shuffled.sort(key=lambda t:len(t.data)*(1 if check_order=='short' else -1))
    added = []
    for t in shuffled:
        v = mask(t.data)
        others = fz if t.basis=='X' else fx
        if any((v&r).bit_count()%2 for r in others):
            continue
        if _add(v << (n if t.basis=='Z' else 0),pivots):
            added.append(t)
            (fx if t.basis=='X' else fz).append(v)
    return AnchoredGraftCandidate(target,initial,fixed_code,data,added,pool,frame,
                                  tuple(dropped),dcolor,dsurface)


def make_candidate_round(candidate):
    """Actual local circuit: original fixed checks, then serial seam checks.

    Serial reuse is explicit (extra TICKs); no nonlocal gates or ideal MPPs
    implement the new seam measurements. This schedule needs its own distance
    assessment and is not presumed equivalent to the reference cycle.
    """
    local_code = gen.StabilizerCode(stabilizers=[t for t in candidate.fixed.tiles
        if not t.flags & {'cycle=shingle','cycle=shingle-boundary'}])
    fixed = make_hybrid_code_round_chunk(code=local_code,obs_basis='Y')
    fixed.verify()
    qubits = set(candidate.data) | candidate.fixed.used_set
    serial_checks = [SeamCheck(t.basis,t.data_set,(t.measure_qubit,))
                     for t in candidate.fixed.tiles
                     if t.flags & {'cycle=shingle','cycle=shingle-boundary'}] + candidate.added
    for check in serial_checks:
        qubits.update(check.ancillas)
    builder = gen.Builder.for_qubits(qubits)
    remap = {i:builder.q2i[q] for q,i in fixed.q2i.items()}
    from cultiv._decoding._shared_qubit_sampler import _to_physical_frame, _as_circuit
    builder.circuit += _as_circuit(_to_physical_frame(fixed.circuit,remap,0,0))
    builder.tracker.next_measurement_index = builder.circuit.num_measurements
    builder.append('TICK')
    for check in serial_checks:
        a = check.ancillas[0]
        builder.append('RX' if check.basis=='X' else 'RZ',[a])
        if len(check.ancillas)==2:
            b = check.ancillas[1]
            builder.append('RZ' if check.basis=='X' else 'RX',[b])
            builder.append('TICK')
            builder.append('CX',[(a,b) if check.basis=='X' else (b,a)])
        builder.append('TICK')
        for q in sorted(check.data,key=_order):
            m = next(m for m in check.ancillas if abs(m-q)==1)
            builder.append('CX',[(m,q) if check.basis=='X' else (q,m)])
            builder.append('TICK')
        if len(check.ancillas)==2:
            builder.append('CX',[(a,b) if check.basis=='X' else (b,a)])
            builder.append('TICK')
            builder.append('MZ' if check.basis=='X' else 'MX',[b],measure_key_func=None)
        builder.append('MX' if check.basis=='X' else 'MZ',[a],measure_key_func=None)
        builder.append('TICK')
    flows = []
    for basis,data in candidate.all_checks:
        p = gen.PauliMap({q:basis for q in data})
        flows += [gen.Flow(start=p,measurement_indices='auto',center=0),
                  gen.Flow(end=p,measurement_indices='auto',center=0)]
    flows += candidate.fixed.auto_obs_passthrough_flows(obs_basis='X')
    flows += candidate.fixed.auto_obs_passthrough_flows(obs_basis='Z')
    chunk = gen.Chunk(circuit=builder.circuit,q2i=builder.q2i,flows=flows)
    chunk.verify()
    return chunk


def input_channel_certificate(candidate, chunk, *, initialization='relative_y'):
    """Exact X/Z/Y Pauli flows from the IC to the fixed output logicals.

    Initial-code MPPs are a verification harness expressing the IC stabilizer
    constraints, never an extra physical preparation at the IC/escape join.
    """
    from ._packed_realisation import split_measurements
    builder = gen.Builder.for_qubits(chunk.q2i.keys())
    # Builder uses the same canonical coordinate/index order as the round.
    assert builder.q2i == chunk.q2i
    for tile in candidate.initial.tiles:
        builder.append('MPP',[tile.to_data_pauli_string()],measure_key_func=None)
        builder.append('TICK')
    initial_basis = {}
    for q in set(candidate.data)-candidate.initial.data_set:
        delta = q-candidate.frame.origin
        if isinstance(initialization,dict):
            if initialization[q] not in ('X','Z'):
                raise ValueError('initialization must specify X or Z')
            z = initialization[q]=='Z'
        elif initialization=='relative_y':
            z = delta.imag<0
        elif initialization=='relative_x':
            z = delta.real<0
        elif initialization=='all_x':
            z = False
        elif initialization=='all_z':
            z = True
        else:
            raise ValueError(initialization)
        initial_basis[q] = 'Z' if z else 'X'
    for basis in 'XZ':
        builder.append('R'+basis,[q for q,b in initial_basis.items() if b==basis])
    builder.append('TICK')
    builder.circuit += chunk.circuit
    circuit = split_measurements(builder.circuit)
    n = len(builder.q2i)
    def ps(pauli):
        out = stim.PauliString(n)
        for q,b in pauli.items():
            out[builder.q2i[q]]=b
        return out
    def bits(p):
        v = 0
        for q in p.pauli_indices():
            if p[q] in (1,2):
                v ^= 1<<q
            if p[q] in (2,3):
                v ^= 1<<(q+n)
        return v
    pivots = {}
    for flow in circuit.flow_generators():
        v = bits(flow.input_copy())|(bits(flow.output_copy())<<(2*n))
        records = 0
        for m in flow.measurements_copy():
            records ^= 1 << (m if m>=0 else circuit.num_measurements+m)
        while v:
            j = v.bit_length()-1
            if j not in pivots:
                pivots[j]=(v,records)
                break
            r,s = pivots[j]
            v ^= r; records ^= s
    result = {'initialization':'solved_product_bases' if isinstance(initialization,dict) else initialization,
              'harness_only':True}
    for basis in 'XYZ':
        inp = ps(candidate.initial.get_observable_by_basis(0,basis))
        out = ps(candidate.fixed.get_observable_by_basis(0,basis))
        v = bits(inp)|(bits(out)<<(2*n))
        records = 0
        while v and v.bit_length()-1 in pivots:
            r,s = pivots[v.bit_length()-1]
            v ^= r; records ^= s
        solved = v==0
        row = {'preserved':solved}
        if solved:
            ms = [i for i in range(circuit.num_measurements) if records>>i&1]
            positive = circuit.has_flow(stim.Flow(input=inp,output=out,measurements=ms))
            if not positive and not circuit.has_flow(stim.Flow(input=inp,output=-out,measurements=ms)):
                raise AssertionError('flow solver witness failed independent signed check')
            row.update(measurement_indices=ms,negative_sign=not positive)
        result[basis]=row
    result['quantum_channel_preserved'] = all(result[b]['preserved'] for b in 'XYZ')
    return result


def solve_product_initialization(candidate, *, time_limit=20):
    """Find compatible new-qubit X/Z preparations for both input logicals.

    For each basis, output logical times final checks must equal input logical
    times input checks times prepared single-qubit Paulis. The X and Z prepared
    supports must be disjoint. A returned assignment is only a candidate until
    checked against the actual circuit with input_channel_certificate.
    """
    data = candidate.data
    qi = {q:i for i,q in enumerate(data)}
    new = sorted(set(data)-candidate.initial.data_set,key=_order)
    n = len(data)
    columns = []
    prep = {}
    for ib,basis in enumerate('XZ'):
        for b,qs in candidate.all_checks:
            if b==basis:
                columns.append([(ib*n+qi[q],1) for q in qs])
        for t in candidate.initial.tiles:
            if t.basis==basis:
                columns.append([(ib*n+qi[q],1) for q in t.data_set])
        for q in new:
            prep[basis,q]=len(columns)
            columns.append([(ib*n+qi[q],1),(2*n+new.index(q),1)])
    binary_count = len(columns)
    for row in range(2*n):
        columns.append([(row,-2)])
    matrix = lil_matrix((2*n+len(new),len(columns)),dtype=float)
    for j,col in enumerate(columns):
        for i,v in col:
            matrix[i,j]=v
    rhs = np.zeros(2*n+len(new))
    for ib,basis in enumerate('XZ'):
        a = candidate.initial.get_observable_by_basis(0,basis)
        b = candidate.fixed.get_observable_by_basis(0,basis)
        for q in set(a.keys())^set(b.keys()):
            rhs[ib*n+qi[q]]=1
    upper=rhs.copy(); upper[2*n:]=1
    result = milp(c=np.zeros(len(columns)),integrality=np.ones(len(columns)),
        bounds=Bounds(np.zeros(len(columns)),np.r_[np.ones(binary_count),np.full(2*n,len(columns))]),
        constraints=LinearConstraint(matrix.tocsc(),rhs,upper),options={'time_limit':time_limit})
    info = {'solver_status':int(result.status),'feasible':False}
    if result.x is None:
        return None,info
    vector = np.rint(result.x).astype(int)
    vals = matrix@vector
    if not (np.all(vals>=rhs-1e-6) and np.all(vals<=upper+1e-6)
            and np.all((vector[:binary_count]==0)|(vector[:binary_count]==1))):
        raise AssertionError('invalid initialization witness')
    assignment = {q:'Z' if vector[prep['Z',q]] else 'X' for q in new}
    info.update(feasible=True,preparations=[{'xy':[q.real,q.imag],'basis':b} for q,b in assignment.items()])
    return assignment,info


def make_connected_candidate(candidate, initialization, *, rounds=3,
                             round_factory=make_candidate_round, check_colors=None,
                             final_candidate=None, final_rounds=2,
                             preserve_boundary_detectors=False,
                             preserve_transition_products=False,
                             measured_round_records=False,
                             growth_prefix=None, return_chunks=False, independent_transition_reflow=False, growth_prefix_is_resource=False):
    """Connect actual unitary IC to the candidate, without a boundary MPP.

    This is a diagnostic circuit, NOT an accepted d2 escape. In particular,
    short-distance candidates must not be passed off as successful escapes.
    """
    from ._cultivation_stage import make_inject_and_cultivate_chunks_d3, make_inject_and_cultivate_chunks_d5
    from ._integration import flow_to_extra_coords
    if rounds<1:
        raise ValueError('rounds must be positive')
    raw_round=round_factory(candidate)
    growth_round=raw_round
    if growth_prefix is not None:
        from cultiv._decoding._shared_qubit_sampler import _to_physical_frame,_as_circuit
        prefix=growth_prefix(candidate)
        if not set(prefix.q2i)<=set(raw_round.q2i):raise ValueError('growth resource preparation requires an unallocated qubit')
        remap={i:raw_round.q2i[q] for q,i in prefix.q2i.items()}
        circuit=_as_circuit(_to_physical_frame(prefix.circuit.flattened(),remap,0,0))+raw_round.circuit
        growth_round=gen.Chunk(circuit=circuit,q2i=raw_round.q2i,
            flows=[f.with_edits(measurement_indices='auto') for f in raw_round.flows
                   if not growth_prefix_is_resource or not f.start])
        growth_round.verify()
    cert=input_channel_certificate(candidate,growth_round,initialization=initialization)
    if not cert['quantum_channel_preserved']:
        raise ValueError('candidate does not preserve the input logical channel')
    stabs=[t.to_data_pauli_string() for t in candidate.initial.tiles]
    ly_in=candidate.initial.get_observable_by_basis(0,'Y')
    ly_out=candidate.fixed.get_observable_by_basis(0,'Y')
    used_stabs=[stabs[i] for i in cert['Y']['measurement_indices'] if i<len(stabs)]
    actual_start=ly_in
    for p in used_stabs:
        actual_start *= p
    reflow=gen.ChunkReflow(out2in={
        **{p:[p] for p in stabs},actual_start.keyed(0):[ly_in.keyed(0),*used_stabs],
    })
    reflow.verify()
    builder=gen.Builder.for_qubits(raw_round.q2i.keys())
    assert builder.q2i==raw_round.q2i
    assert set(initialization)==set(candidate.data)-candidate.initial.data_set
    for b in 'XZ':
        builder.append('R'+b,[q for q,v in initialization.items() if v==b])
    builder.append('TICK')
    builder.circuit += growth_round.circuit
    prepare=[]
    measure=[]
    for b,qs in candidate.all_checks:
        p=gen.PauliMap({q:b for q in qs})
        center=min(qs,key=_order)
        flags={f'basis={b}'}
        if check_colors is not None and (b,frozenset(qs)) in check_colors:
            flags.add('color='+check_colors[b,frozenset(qs)])
        prepare.append(gen.Flow(end=p,measurement_indices='auto',center=center,flags=flags))
        measure.append(gen.Flow(start=p,measurement_indices='auto',center=center,flags=flags))
    growth_prepare=prepare
    if measured_round_records:
        from ._escape_measurement_records import with_round_measurement_records
        # Resolve checks in the measurement round, before new-data resets make
        # an empty record an equally valid ideal preparation flow.
        prepare=with_round_measurement_records(prepare,raw_round)
        measure=with_round_measurement_records(measure,raw_round)
        growth_prepare=with_round_measurement_records(prepare,raw_round,
            measurement_offset=builder.circuit.num_measurements-raw_round.circuit.num_measurements)
    growth=gen.Chunk(circuit=builder.circuit,q2i=builder.q2i,discarded_inputs=stabs,
        flows=[*growth_prepare,gen.Flow(start=actual_start,end=ly_out,measurement_indices='auto',obs_key=0)])
    if preserve_boundary_detectors:
        from ._anchored_matchable import growth_boundary_flows
        prepared=[f for f in growth.flows if f.end and f.obs_key is None]
        products,measured,initialized=growth_boundary_flows(builder.circuit,builder.q2i,stabs,prepared,candidate.frame.origin)
        reflow=gen.ChunkReflow(out2in={**reflow.out2in,**products})
        reflow.verify()
        growth=gen.Chunk(circuit=builder.circuit,q2i=builder.q2i,
            discarded_inputs=set(stabs)-products.keys(),
            flows=[*growth.flows,*measured,*initialized])
    growth.verify()
    idle=gen.Chunk(circuit=raw_round.circuit,q2i=raw_round.q2i,flows=[*prepare,*measure,
        gen.Flow(start=ly_out,end=ly_out,measurement_indices='auto',obs_key=0)])
    idle.verify()
    factory=make_inject_and_cultivate_chunks_d3 if candidate.dcolor==3 else make_inject_and_cultivate_chunks_d5
    ic=[c.with_transformed_coords(candidate.frame) for c in factory(style='unitary')]
    chunks=[*ic,reflow,growth,idle*(rounds-1)]
    parts=dict(input_channel=cert,growth=growth,idle=idle)
    if final_candidate is not None:
        if final_rounds<1:
            raise ValueError('final_rounds must be positive')
        if final_candidate.data!=candidate.data or final_candidate.fixed.logicals!=candidate.fixed.logicals:
            raise ValueError('ablation must keep data coordinates and output logicals')
        final_raw=round_factory(final_candidate)
        previous={gen.PauliMap({q:b for q in qs}) for b,qs in candidate.all_checks}
        final_paulis={gen.PauliMap({q:b for q in qs}) for b,qs in final_candidate.all_checks}
        final_prepare=[];final_measure=[]
        for b,qs in final_candidate.all_checks:
            p=gen.PauliMap({q:b for q in qs});center=min(qs,key=_order);flags={f'basis={b}'}
            final_prepare.append(gen.Flow(end=p,measurement_indices='auto',center=center,flags=flags))
            final_measure.append(gen.Flow(start=p,measurement_indices='auto',center=center,flags=flags))
        if measured_round_records:
            final_prepare=with_round_measurement_records(final_prepare,final_raw)
            final_measure=with_round_measurement_records(final_measure,final_raw)
        obs_flow=gen.Flow(start=ly_out,end=ly_out,measurement_indices='auto',obs_key=0)
        transition=gen.Chunk(circuit=final_raw.circuit,q2i=final_raw.q2i,
            discarded_inputs=previous-final_paulis,
            flows=[*final_prepare,*[f for f in final_measure if f.start in previous],obs_flow])
        if preserve_transition_products:
            from ._anchored_matchable import growth_boundary_flows
            old=list(sorted(previous,key=str))
            products,measured,initialized=growth_boundary_flows(
                final_raw.circuit,final_raw.q2i,old,
                [f for f in transition.flows if f.end and f.obs_key is None],candidate.frame.origin)
            annotated=[]
            for f in measured:
                bases=set(f.start.values())
                flags={f'basis={next(iter(bases))}'} if len(bases)==1 else {'stage=cultivation'}
                if len(bases)==1 and check_colors is not None:
                    color=check_colors.get((next(iter(bases)),frozenset(f.start.keys())))
                    if color is not None:flags.add('color='+color)
                if independent_transition_reflow:
                    from ._inplace_boundary_records import product_color_flags
                    flags=product_color_flags(f.start,products[f.start],check_colors)
                annotated.append(f.with_edits(flags=flags))
            if independent_transition_reflow:
                from ._inplace_boundary_records import complete_reflow_basis
                boundary_basis=complete_reflow_basis(old,products)
            else:
                boundary_basis={**{p:[p] for p in old},**products}
            transition_reflow=gen.ChunkReflow(out2in={
                **boundary_basis,ly_out.keyed(0):[ly_out.keyed(0)]})
            transition_reflow.verify()
            transition=gen.Chunk(circuit=final_raw.circuit,q2i=final_raw.q2i,
                discarded_inputs=set(boundary_basis)-products.keys(),
                flows=[*final_prepare,*annotated,*initialized,obs_flow])
            chunks.append(transition_reflow)
            parts['transition_reflow']=transition_reflow
        transition.verify()
        final_idle=gen.Chunk(circuit=final_raw.circuit,q2i=final_raw.q2i,
            flows=[*final_prepare,*final_measure,obs_flow])
        final_idle.verify()
        chunks.extend([transition,final_idle*(final_rounds-1)])
        parts.update(transition=transition,final_idle=final_idle)
    coordinate_rule=flow_to_extra_coords
    if independent_transition_reflow:
        from ._inplace_boundary_records import inplace_flow_coordinates
        coordinate_rule=inplace_flow_coordinates
    connected=gen.compile_chunks_into_circuit(chunks,
        add_mpp_boundaries=True,flow_to_extra_coords_func=coordinate_rule)
    if return_chunks:
        parts['construction_chunks']=chunks
    return connected,parts


def distance_witness(candidate, basis, *, time_limit=15):
    """MILP minimum-weight protected logical; any returned witness is checked.

    A timeout is not a distance proof. A verified short witness is a valid
    upper bound even if optimality wasn't established.
    """
    qi = {q:i for i,q in enumerate(candidate.data)}
    n = len(qi)
    checks = [v for b,v in candidate.masks() if b!=basis]
    other = candidate.fixed.get_observable_by_basis(0,'Z' if basis=='X' else 'X')
    rows = checks+[sum(1<<qi[q] for q in other.keys())]
    a = lil_matrix((len(rows),n+len(rows)),dtype=float)
    for i,r in enumerate(rows):
        for j in range(n):
            if r>>j&1:
                a[i,j]=1
        a[i,n+i]=-2
    rhs = np.zeros(len(rows));rhs[-1]=1
    result = milp(c=np.r_[np.ones(n),np.zeros(len(rows))],
                  integrality=np.ones(n+len(rows)),
                  bounds=Bounds(np.zeros(n+len(rows)),np.r_[np.ones(n),np.full(len(rows),n)]),
                  constraints=LinearConstraint(a.tocsc(),rhs,rhs),
                  options={'time_limit':time_limit})
    out = dict(solver_status=int(result.status),optimal=bool(result.success))
    if result.x is not None:
        vector = np.rint(result.x).astype(int)
        if not np.allclose(a@vector,rhs) or not np.all((vector[:n]==0)|(vector[:n]==1)):
            raise AssertionError('invalid MILP witness')
        out['weight'] = int(vector[:n].sum())
        out['qubits_xy'] = [[q.real,q.imag] for q,j in qi.items() if vector[j]]
    return out
