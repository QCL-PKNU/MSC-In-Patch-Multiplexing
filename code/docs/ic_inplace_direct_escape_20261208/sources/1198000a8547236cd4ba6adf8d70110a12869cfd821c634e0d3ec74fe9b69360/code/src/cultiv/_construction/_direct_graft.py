"""Direct common-domain graft candidates with explicit input-syndrome support.

This module constructs research candidates, not certified Escape circuits.
The input syndrome constraints are stronger than preserving only two logical
Pauli flows: every input stabilizer must be measured by the first grown check
set, using only the actual product preparations of newly introduced data.
"""
from dataclasses import replace
from itertools import combinations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from ._anchored_graft import _add


def make_direct_graft_round(candidate, *, seam_first=False):
    """Keep the reference superdense/shingle schedule, then measure new seams.

    Single-ancilla checks use the reference basis-dependent CNOT ordering.
    Multi-ancilla checks keep their explicit cat verification measurement.
    """
    import gen
    import stim
    from ._escape_stage import make_hybrid_code_round_chunk
    from ._integration import flow_to_extra_coords
    from cultiv._decoding._shared_qubit_sampler import _to_physical_frame,_as_circuit
    fixed=make_hybrid_code_round_chunk(code=candidate.fixed,obs_basis='Y')
    fixed.verify()
    qubits=set(candidate.data)|candidate.fixed.used_set
    for t in candidate.added:qubits.update(t.ancillas)
    builder=gen.Builder.for_qubits(qubits)
    remap={i:builder.q2i[q] for q,i in fixed.q2i.items()}
    fixed_circuit=_as_circuit(_to_physical_frame(fixed.circuit,remap,0,0))
    def append_fixed():
        builder.circuit+=fixed_circuit
        for f in fixed.flows:
            if not f.start and not f.end and f.obs_key is None:
                builder.circuit.append('DETECTOR',
                    [stim.target_rec(k-fixed.circuit.num_measurements) for k in f.measurement_indices],
                    [f.center.real,f.center.imag,0,*flow_to_extra_coords(f)])
    if not seam_first:append_fixed()
    builder.tracker.next_measurement_index=builder.circuit.num_measurements
    builder.append('TICK')
    batches=[];used=[]
    for t in candidate.added:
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
        ordered=[]
        for t in batch:
            if len(t.ancillas)==1:
                directions=[-1j,-1,1,1j] if t.basis=='X' else [-1j,1,-1,1j]
                ordered.append([t.ancillas[0]+d for d in directions if t.ancillas[0]+d in t.data])
            else:
                ordered.append(sorted(t.data,key=lambda q:(q.real,q.imag)))
            if set(ordered[-1])!=t.data:
                raise ValueError('seam contains a nonlocal data coupling')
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
                b=t.ancillas[1]
                builder.append('MZ' if t.basis=='X' else 'MX',[b],measure_key_func=None)
                builder.circuit.append('DETECTOR',[stim.target_rec(-1)],[b.real,b.imag,0,-1,-9])
            builder.append('MX' if t.basis=='X' else 'MZ',[t.ancillas[0]],measure_key_func=None)
        builder.append('TICK')
    if seam_first:
        append_fixed()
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


def load_direct_graft_candidate(kind, *, protected=False, joint=False, wide=False, halo=False, dsurface=None):
    """Reconstruct a frozen D15/d3 search witness; not a production factory."""
    import json
    from pathlib import Path
    from ._anchored_graft import SeamCheck,make_anchored_graft_candidate
    from ._positioned_escape import SiteFrame
    filename=('_direct_graft_halo_recipes.json' if halo else '_direct_graft_wide_recipes.json' if wide else '_direct_graft_joint_recipes.json' if joint else
              '_direct_graft_protected_recipes.json' if protected else '_direct_graft_recipes.json')
    recipe=json.loads(Path(__file__).with_name(filename).read_text())[kind]
    if dsurface is None:dsurface=recipe['dsurface']
    base=make_anchored_graft_candidate(dcolor=recipe['dcolor'],dsurface=dsurface,
        frame=SiteFrame(origin=complex(*recipe['origin_xy'])),local_policy='reference',
        seam_extent=recipe['extent'])
    base=reserve_ablation_ancillas(base)
    if protected or joint or wide:base=protect_reference_growth_strip(base,half_width=6 if wide else 2)
    if halo:base=protect_reference_bulk(base)
    added=[SeamCheck(t['basis'],frozenset(complex(*q) for q in t['data']),
                     tuple(complex(*q) for q in t['ancillas'])) for t in recipe['selected']]
    if not set(added)<=set(base.pool):
        raise ValueError('frozen seam no longer belongs to the physical candidate pool')
    candidate=replace(base,added=added)
    if candidate.diagnose()['encoded_qubits']!=1 or candidate.diagnose()['anticommuting_pairs']:
        raise ValueError('frozen seam is not a one-qubit commuting code')
    init={complex(*r['xy']):r['basis'] for r in recipe['initialization']}
    for q in set(candidate.data)-candidate.initial.data_set:
        init.setdefault(q,'Z' if (q-candidate.frame.origin).imag<0 else 'X')
    return candidate,init


def reserve_ablation_ancillas(candidate):
    """Reserve the reference ablation's helper sites before direct growth.

    A helper outside the reference corner can coincide with ordinary surface
    data when the color region is in the interior. Its reset must never erase
    that data. Rebuild the affected seam pool instead of relabeling qubits.
    """
    import gen
    from ._anchored_graft import SeamCheck
    from ._escape_stage import make_post_escape_matchable_code
    reference = make_post_escape_matchable_code(
        dcolor=candidate.dcolor, dsurface=candidate.dsurface)
    local = gen.Patch([t.with_transformed_coords(candidate.frame) for t in reference.tiles
                      if not t.flags & {'cycle=shingle', 'cycle=shingle-boundary'}])
    reserved = set(local.measure_set)
    old_local = gen.Patch([t for t in candidate.fixed.tiles
                          if not t.flags & {'cycle=shingle', 'cycle=shingle-boundary'}])
    if reserved & (old_local.data_set | candidate.initial.data_set):
        raise ValueError('ablation helper would erase retained color data')
    removed = reserved & set(candidate.data)
    data = set(candidate.data) - removed
    fixed = [t for t in candidate.fixed.tiles if not t.data_set & removed]
    dropped = list(candidate.dropped_surface) + [t for t in candidate.fixed.tiles if t.data_set & removed]
    fixed_code = gen.StabilizerCode(stabilizers=fixed, logicals=candidate.fixed.logicals)
    fixed_code.verify()
    affected = old_local.used_set | local.used_set
    neighbourhood = {q+d for q in affected for d in (0,1,-1,1j,-1j,2,-2,2j,-2j)}
    ancillas = {q+d for q in data for d in (1,-1,1j,-1j)} - data
    ancillas &= neighbourhood | {t.measure_qubit for t in dropped}
    supports = {}
    order = lambda q: (q.real,q.imag)
    for a in sorted(ancillas,key=order):
        links = [(a,)] + [(a,b) for b in sorted(ancillas,key=order)
                          if order(a)<order(b) and abs(a-b)==1]
        for aa in links:
            near = sorted({q for m in aa for q in (m+1,m-1,m+1j,m-1j) if q in data},key=order)
            for size in range(1,min(len(near),6)+1):
                for qs in combinations(near,size):
                    support = frozenset(qs)
                    for basis in 'XZ':
                        other = 'Z' if basis=='X' else 'X'
                        if any(t.basis==other and len(t.data_set & support)%2 for t in fixed):
                            continue
                        logical = fixed_code.get_observable_by_basis(0,other)
                        if len(set(logical.keys()) & support)%2:
                            continue
                        supports.setdefault((basis,support),SeamCheck(basis,support,aa))
    return replace(candidate, data=tuple(sorted(data,key=order)), fixed=fixed_code,
                   added=[], pool=list(supports.values()), dropped_surface=tuple(dropped))


def protect_reference_growth_strip(candidate, *, half_width=2):
    """Keep the reference stabilizers detecting faults on the outgoing rays.

    The two logical extension rays use different reset bases. Replacing their
    neighboring checks merely to complete the static seam can erase the first
    round's deterministic syndrome, even when all old IC checks survive.
    """
    import gen
    origin=candidate.frame.origin
    fixed=list(candidate.fixed.tiles)
    by_measure={t.measure_qubit:t for t in fixed}
    kept=[]
    for t in candidate.target.tiles:
        delta=t.measure_qubit-origin
        if not (delta.real>=2*candidate.dcolor-2 and -half_width<=delta.imag<=half_width):
            continue
        if not t.data_set<=set(candidate.data) or t.measure_qubit in candidate.data:
            continue
        if t.measure_qubit in by_measure:
            continue
        if any(t.basis!=a.basis and len(t.data_set&a.data_set)%2 for a in fixed):
            continue
        t=t.with_edits(flags={f'basis={t.basis}',
            'cycle=shingle' if len(t.data_set)==4 else 'cycle=shingle-boundary'})
        fixed.append(t);by_measure[t.measure_qubit]=t;kept.append(t)
    pool=[t for t in candidate.pool if not any(t.basis!=a.basis and len(t.data&a.data_set)%2
                                               for a in kept)]
    code=gen.StabilizerCode(stabilizers=fixed,logicals=candidate.fixed.logicals)
    code.verify()
    return replace(candidate,fixed=code,pool=pool,added=[])


def protect_reference_bulk(candidate):
    """Preserve every original inward bulk check fitting the common domain.

    These checks also flag faults propagated by the adjacent pentagon and
    triangle measurement circuits. Protecting only the logical extension rays
    is insufficient. Translated artificial outer boundary checks are excluded.
    """
    import gen
    from ._escape_stage import make_hybrid_color_surface_code
    reference=make_hybrid_color_surface_code(dcolor=candidate.dcolor,
        dsurface=candidate.dsurface,obs_location='right')
    target=candidate.target.stabilizers.m2tile
    fixed=list(candidate.fixed.tiles)
    existing={t.measure_qubit for t in fixed}
    retained=[]
    for original in reference.tiles:
        if 'cycle=shingle' not in original.flags:continue
        t=original.with_transformed_coords(candidate.frame)
        common=target.get(t.measure_qubit)
        if common is None or common.basis!=t.basis or common.data_set!=t.data_set:continue
        if t.measure_qubit in existing or not t.data_set<=set(candidate.data):continue
        if t.measure_qubit in candidate.data:continue
        if any(t.basis!=a.basis and len(t.data_set&a.data_set)%2 for a in fixed):continue
        fixed.append(t);existing.add(t.measure_qubit);retained.append(t)
    pool=[t for t in candidate.pool if not any(t.basis!=a.basis and len(t.data&a.data_set)%2
                                               for a in retained)]
    code=gen.StabilizerCode(stabilizers=fixed,logicals=candidate.fixed.logicals)
    code.verify()
    return replace(candidate,fixed=code,pool=pool,added=[])


def ablate_reference_graft(candidate):
    """Use the original local split/check/flag layout, preserving common checks.

    In particular the empty superdense partner tiles must remain present:
    deleting their entries is not equivalent to stopping a stabilizer check.
    The partner ancilla still participates in the physical flag circuit.
    """
    import gen
    from ._escape_stage import make_post_escape_matchable_code
    reference = make_post_escape_matchable_code(
        dcolor=candidate.dcolor, dsurface=candidate.dsurface)
    tiles = [t.with_transformed_coords(candidate.frame) for t in reference.tiles
             if not t.flags & {'cycle=shingle', 'cycle=shingle-boundary'}]
    tiles.extend(t for t in candidate.fixed.tiles
                 if t.flags & {'cycle=shingle', 'cycle=shingle-boundary'})
    fixed = gen.StabilizerCode(stabilizers=tiles, logicals=candidate.fixed.logicals)
    fixed.verify()
    result = replace(candidate, fixed=fixed)
    if result.diagnose()['anticommuting_pairs']:
        raise ValueError('the reference ablation conflicts with the direct seam')
    return result


def solve_syndrome_preserving_graft(candidate, *, time_limit=30, max_degree=3,
                                    choose_checks=True, preserve_all_inputs=True,
                                    require_single_logical=False,
                                    require_final_degree_two=False,
                                    final_fixed_candidate=None, min_degree=0,
                                    required_checks=(), required_anticommutations=(),
                                    enforce_input_channel=True, preparation_mismatch_cost=.00001,
                                    final_extra_checks=()):
    """Return a checked MILP witness, or an explicit solver non-success.

    A feasible result proves only the specified binary Pauli relations. It
    does not prove signed circuit flow, measurement fault tolerance, unique
    encoded qubit count, or compatibility with the desaturation decoder.
    """
    pool = candidate.pool if choose_checks else candidate.added
    fixed = [(t.basis, t.data_set) for t in candidate.fixed.tiles if t.data_set]
    final_fixed = []
    if require_final_degree_two:
        final_candidate=(ablate_reference_graft(replace(candidate,added=[]))
                         if final_fixed_candidate is None else final_fixed_candidate)
        final_fixed=[(t.basis,t.data_set) for t in final_candidate.fixed.tiles if t.data_set]
        final_fixed.extend((b,frozenset(qs)) for b,qs in final_extra_checks)
        pool=[t for t in pool if not any(t.basis!=b and len(t.data&qs)%2 for b,qs in final_fixed)]
    qi = {q: i for i, q in enumerate(candidate.data)}
    new = sorted(set(qi) - candidate.initial.data_set, key=lambda q: (q.real, q.imag))
    fixed_pivots = {}
    n = len(qi)
    def check_bits(b, qs):
        return sum(1 << qi[q] for q in qs) << (n if b == 'Z' else 0)
    for b, qs in fixed:
        _add(check_bits(b, qs), fixed_pivots)
    if require_single_logical:
        from ._anchored_graft import _reduce
        pool = [t for t in pool if _reduce(check_bits(t.basis,t.data),fixed_pivots)]
    costs, upper = [], []
    rows, lows, highs = [], [], []

    def variable(cost=0, bound=1):
        j = len(costs)
        costs.append(cost)
        upper.append(bound)
        return j

    def constraint(terms, lo, hi):
        rows.append(terms)
        lows.append(lo)
        highs.append(hi)

    selected = [variable(-1 + 0.0001 * len(t.data)) for t in pool]
    for basis,support in required_checks:
        support=frozenset(support)
        if (basis,support) in fixed:continue
        indices=[selected[j] for j,t in enumerate(pool) if t.basis==basis and t.data==support]
        if not indices:raise ValueError('required physical interface check is absent from the candidate pool')
        constraint({j:1 for j in indices},1,1)
    for basis,support in required_anticommutations:
        support=frozenset(support)
        if any(b!=basis and len(qs&support)%2 for b,qs in fixed):continue
        indices=[selected[j] for j,t in enumerate(pool)
                 if t.basis!=basis and len(t.data&support)%2]
        if not indices:raise ValueError('the requested interface parity cannot couple to any allowed check')
        constraint({j:1 for j in indices},1,len(indices))
    if require_single_logical:
        required = n - 1 - len(fixed_pivots)
        constraint({j: 1 for j in selected}, required, required)
    if not choose_checks:
        for j in selected:
            constraint({j: 1}, 1, 1)
    for i, t in enumerate(pool):
        for j in range(i):
            other = pool[j]
            if t.basis != other.basis and len(t.data & other.data) % 2:
                constraint({selected[i]: 1, selected[j]: 1}, 0, 1)
    for b in 'XZ':
        for q in qi:
            count = sum(bb == b and q in qs for bb, qs in fixed)
            constraint({selected[j]: 1 for j, t in enumerate(pool)
                        if t.basis == b and q in t.data}, max(0,min_degree-count), max_degree - count)
            if require_final_degree_two:
                final_count=sum(bb==b and q in qs for bb,qs in final_fixed)
                constraint({selected[j]:1 for j,t in enumerate(pool)
                            if t.basis==b and q in t.data},max(0,min_degree-final_count),2-final_count)

    # Prefer the reference split initialization, avoiding arbitrary islands of
    # X/Z preparation that can create unprotected growth-time logical paths.
    prep = {(b, q): variable(0 if b == ('Z' if (q-candidate.frame.origin).imag < 0 else 'X')
                            else preparation_mismatch_cost) for b in 'XZ' for q in new}
    for q in new:
        constraint({prep['X', q]: 1, prep['Z', q]: 1}, 1, 1)
    relations = []
    if preserve_all_inputs and enforce_input_channel:
        relations.extend((t.basis, set(t.data_set), 'input_stabilizer')
                         for t in candidate.initial.tiles)
    if enforce_input_channel:
        for b in 'XZ':
            inp = candidate.initial.get_observable_by_basis(0, b)
            out = candidate.fixed.get_observable_by_basis(0, b)
            relations.append((b, set(inp.keys()) ^ set(out.keys()), 'logical'))

    for b, support, kind in relations:
        parity = {q: {} for q in qi}

        def factor(j, qs):
            for q in qs:
                parity[q][j] = 1

        for bb, qs in fixed:
            if bb == b:
                factor(variable(), qs)
        for j, t in enumerate(pool):
            if t.basis == b:
                coefficient = variable()
                factor(coefficient, t.data)
                constraint({coefficient: 1, selected[j]: -1}, -1, 0)
        if kind == 'logical' and not preserve_all_inputs:
            for t in candidate.initial.tiles:
                if t.basis == b:
                    factor(variable(), t.data_set)
        for q in new:
            coefficient = variable()
            factor(coefficient, [q])
            constraint({coefficient: 1, prep[b, q]: -1}, -1, 0)
        for q, terms in parity.items():
            terms[variable(bound=len(terms) + 1)] = -2
            rhs = int(q in support)
            constraint(terms, rhs, rhs)

    import time
    started = time.monotonic()
    dependency_cuts = 0
    while True:
        rr, cc, vv = [], [], []
        for i, terms in enumerate(rows):
            for j, v in terms.items():
                rr.append(i); cc.append(j); vv.append(v)
        matrix = coo_matrix((vv, (rr, cc)), shape=(len(rows), len(costs))).tocsc()
        result = milp(c=np.asarray(costs), integrality=np.ones(len(costs)),
                      bounds=Bounds(np.zeros(len(costs)), upper),
                      constraints=LinearConstraint(matrix, lows, highs),
                      options={'time_limit': max(.01, time_limit-(time.monotonic()-started))})
        if result.x is None or not require_single_logical:
            break
        vec = np.rint(result.x).astype(int)
        pivot_rows = {k: (v,0) for k,v in fixed_pivots.items()}
        dependent = []
        for j,t in enumerate(pool):
            if not vec[selected[j]]:
                continue
            v, combination = check_bits(t.basis,t.data),1<<j
            while v and v.bit_length()-1 in pivot_rows:
                a,b=pivot_rows[v.bit_length()-1];v^=a;combination^=b
            if v:
                pivot_rows[v.bit_length()-1]=(v,combination)
            else:
                indices=[k for k in range(len(pool)) if combination>>k&1]
                dependent.append(indices)
        if not dependent:
            break
        if time.monotonic()-started >= time_limit:
            result.x = None
            result.status = 1
            result.message = 'time limit reached before an independent full-rank witness'
            break
        for indices in dependent:
            constraint({selected[k]:1 for k in indices},0,len(indices)-1)
            dependency_cuts += 1
    info = dict(solver_status=int(result.status), solver_message=result.message,
                feasible=False, full_input_syndrome_required=preserve_all_inputs,
                variables=len(costs), constraints=len(rows), candidate_checks=len(pool),
                single_logical_required=require_single_logical, dependency_cuts=dependency_cuts)
    info['final_degree_two_required']=require_final_degree_two
    info['input_channel_constraints']=enforce_input_channel
    if result.x is None:
        return None, None, info
    vector = np.rint(result.x).astype(int)
    values = matrix @ vector
    if not (np.all(values >= np.asarray(lows) - 1e-6)
            and np.all(values <= np.asarray(highs) + 1e-6)
            and np.all(vector >= 0) and np.all(vector <= upper)):
        raise AssertionError('invalid direct graft constraint witness')
    pivots = {}
    n = len(qi)
    for b, qs in fixed:
        _add(sum(1 << qi[q] for q in qs) << (n if b == 'Z' else 0), pivots)
    added = []
    for j, t in enumerate(pool):
        if vector[selected[j]] and _add(
                sum(1 << qi[q] for q in t.data) << (n if t.basis == 'Z' else 0), pivots):
            added.append(t)
    output = replace(candidate, added=added)
    initialization = {q: 'Z' if vector[prep['Z', q]] else 'X' for q in new}
    info.update(feasible=True, diagnosis=output.diagnose())
    return output, initialization, info
