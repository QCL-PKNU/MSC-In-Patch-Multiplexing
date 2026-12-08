"""Direct graft search jointly choosing new seam data/measurement roles.

Input IC data never change coordinates or roles. Exact-rank dependency cuts,
Pauli channel equations, and independent integer-witness checks are retained
from _regular_graft_search. This finds candidates, not fault certificates.
"""
from dataclasses import replace
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from ._anchored_graft import _add
from ._direct_graft import ablate_reference_graft

def solve_variable_geometry_graft(candidate, *, mandatory_data, preferred_data, time_limit=30, max_degree=3,
                                    choose_checks=True, preserve_all_inputs=True,
                                    require_single_logical=False, logical_qubits=1,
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

    # Data/ancilla roles in the opened seam are design variables. Initial IC
    # data and untouched surface data remain pinned to their physical sites.
    data_roles = {q: variable(-0.00001 if q in preferred_data else 0.00001) for q in qi}
    for q in mandatory_data:
        constraint({data_roles[q]:1},1,1)
    for q in candidate.fixed.measure_set:
        if q in data_roles: constraint({data_roles[q]:1},0,0)
    selected = [variable(-1 + 0.0001 * len(t.data)) for t in pool]
    for j,t in enumerate(pool):
        for q in t.data:
            constraint({selected[j]:1,data_roles[q]:-1},-1,0)
        for q in t.ancillas:
            if q in data_roles:constraint({selected[j]:1,data_roles[q]:1},0,1)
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
        required = -logical_qubits - len(fixed_pivots)
        constraint({**{j:1 for j in selected}, **{j:-1 for j in data_roles.values()}}, required, required)
    if not choose_checks:
        for j in selected:
            constraint({j: 1}, 1, 1)
    incidence = {}
    for i,t in enumerate(pool):
        for q in t.data:incidence.setdefault((t.basis,q),[]).append(i)
    for i,t in enumerate(pool):
        opposite='Z' if t.basis=='X' else 'X'
        odd=set()
        for q in t.data:
            odd.symmetric_difference_update(j for j in incidence.get((opposite,q),()) if j<i)
        for j in odd:constraint({selected[i]:1,selected[j]:1},0,1)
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
        constraint({prep['X', q]: 1, prep['Z', q]: 1, data_roles[q]: -1}, 0, 0)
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
    active_data=tuple(q for q in candidate.data if vector[data_roles[q]])
    output = replace(candidate, added=added, data=active_data)
    initialization = {q: 'Z' if vector[prep['Z', q]] else 'X' for q in new if vector[data_roles[q]]}
    assert set(mandatory_data)<=set(active_data)
    assert not set(active_data)&output.fixed.measure_set
    assert all(t.data<=set(active_data) and not set(t.ancillas)&set(active_data) for t in added)
    info.update(feasible=True, diagnosis=output.diagnose())
    return output, initialization, info
