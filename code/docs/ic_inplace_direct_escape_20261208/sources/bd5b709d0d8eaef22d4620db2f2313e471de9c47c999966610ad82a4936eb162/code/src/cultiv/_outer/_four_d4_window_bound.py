"""Exact certificate for a stronger decomposed-mechanism P2 lower bound.

Assign nonnegative weights to a mechanism's graphlike components with sum
at most one. Any undetected physical logical error decomposes into an odd
closed walk of total component weight no greater than its physical weight.
Thus the minimum odd-walk weight is a rigorous lower bound. Unequal weights
improve the existing 1/m relaxation without changing noise or acceptance.

Unit edges are compressed by parity-lifted shortest paths between endpoints
of fractional edges. Every walk using a fractional edge visits one of these
endpoints; unit-only cycles are checked separately by two existing oracles.
The optimizer only proposes weights. A rational integer-scaled shortest-path
calculation and exact source-budget checks certify the returned lower bound.
"""

from collections import deque, Counter
from fractions import Fraction
import heapq
import math

import stim

from cultiv._construction import _packed_certification as cert


def _odd_walk(adj, root, weights, scale, cap):
    start, target = (root, 0), (root, 1)
    distances, parents = {start: 0}, {}
    heap = [(0, start)]
    while heap:
        cost, state = heapq.heappop(heap)
        if cost != distances[state] or cost >= cap:
            continue
        if state == target:
            constant, coefficients = 0, Counter()
            while state != start:
                previous, fixed, variable = parents[state]
                constant += fixed
                if variable is not None:
                    coefficients[variable] += 1
                state = previous
            return cost, constant, dict(coefficients)
        for node, parity, fixed, variable in adj[state[0]]:
            nxt = node, state[1] ^ parity
            step = fixed*scale if variable is None else weights[variable]
            value = cost+step
            if value < cap and value < distances.get(nxt, cap):
                distances[nxt] = value
                parents[nxt] = state, fixed, variable
                heapq.heappush(heap, (value, nxt))
    return None


def optimize_bound(parts, n_det, obs, *, required=15, iterations=30):
    import numpy as np
    from scipy.optimize import linprog
    boundary = n_det
    unit = [[] for _ in range(n_det+1)]
    unit_errors, variables, groups = [], [], []
    terminals = {boundary}
    for source in parts:
        if not source:
            continue
        group = []
        for dets, observables in source:
            if len(dets) > 2:
                return {'status': 'unresolved', 'reason': 'non-graphlike decomposition component'}
            a, b = (list(dets)+[boundary, boundary])[:2]
            parity = int(obs in observables)
            if len(source) == 1:
                unit_errors.append((tuple(dets), tuple(observables)))
                unit[a].append((b, parity))
                if a != b:
                    unit[b].append((a, parity))
            else:
                group.append(len(variables))
                variables.append((a, b, parity))
                terminals.update((a, b))
        if group:
            groups.append(group)
    # Check the entire unit-only graph, including components not touching a
    # fractional endpoint. Merely testing the compressed terminals is unsafe.
    unit_value, _ = cert.bfs_distance(unit_errors, n_det, obs, all_starts=True)
    dem = stim.DetectorErrorModel()
    for dets, observables in unit_errors:
        targets = [stim.target_relative_detector_id(d) for d in dets]
        targets += [stim.target_logical_observable_id(0)] if obs in observables else []
        if targets:
            dem.append('error', [0.001], targets)
    try:
        stim_value = len(dem.shortest_graphlike_error())
    except ValueError:
        stim_value = None
    if unit_value != stim_value:
        raise ValueError('unit-only exact distance oracles disagree')
    terminals = sorted(terminals)
    ti = {q: i for i, q in enumerate(terminals)}
    adj = [[] for _ in terminals]
    for root in terminals:
        start = root, 0
        dist, queue = {start: 0}, deque([start])
        while queue:
            node, parity = queue.popleft()
            length = dist[node, parity]
            if length >= required:
                continue
            for nxt, p in unit[node]:
                state = nxt, parity ^ p
                if state not in dist:
                    dist[state] = length+1
                    queue.append(state)
        for end in terminals:
            for parity in (0, 1):
                length = dist.get((end, parity))
                if length is not None and 0 < length < required:
                    adj[ti[root]].append((ti[end], parity, length, None))
    for i, (a, b, parity) in enumerate(variables):
        adj[ti[a]].append((ti[b], parity, 0, i))
        if a != b:
            adj[ti[b]].append((ti[a], parity, 0, i))
    n = len(variables)
    fractions = [Fraction(0) for _ in variables]
    for group in groups:
        for i in group:
            fractions[i] = Fraction(1, len(group))
    cuts, seen, history = [], set(), []
    report = {'status': 'unresolved', 'required': required, 'unit_only_distance': unit_value,
              'unit_oracles_agree': True, 'n_terminals': len(terminals),
              'n_variable_components': n, 'n_grouped_sources': len(groups), 'history': history}
    for iteration in range(iterations):
        scale = math.lcm(*(v.denominator for v in fractions)) if fractions else 1
        weights = [int(v*scale) for v in fractions]
        if any(v < 0 for v in weights) or any(sum(weights[i] for i in g) > scale for g in groups):
            raise ValueError('proposed weights violate exact physical source budget')
        minimum = required*scale if unit_value is None else min(required, unit_value)*scale
        violations = []
        for root in range(len(terminals)):
            path = _odd_walk(adj, root, weights, scale, required*scale)
            if path is not None:
                minimum = min(minimum, path[0])
                violations.append(path)
        lower = (minimum+scale-1)//scale
        history.append({'iteration': iteration, 'exact_scaled_minimum': minimum,
                        'scale': scale, 'integer_lower_bound': lower, 'cuts': len(cuts)})
        report.update(L=lower, rational_lower_bound=[minimum, scale],
                      component_weights=[weights, scale], component_source_groups=groups)
        if lower >= required:
            report.update(status='certified', passes=True,
                          method='optimized_component_weights_exact_rational_odd_walk')
            return report
        if unit_value is not None and unit_value < required:
            return dict(report, reason='unit-only logical below requested distance')
        for _, constant, coefficients in violations:
            key = constant, tuple(sorted(coefficients.items()))
            if key not in seen:
                seen.add(key)
                cuts.append(key)
        a, b = [], []
        for group in groups:
            row = np.zeros(n+1)
            row[group] = 1
            a.append(row)
            b.append(1)
        for constant, coefficients in cuts:
            row = np.zeros(n+1)
            row[-1] = 1
            for i, coefficient in coefficients:
                row[i] = -coefficient
            a.append(row)
            b.append(constant)
        objective = np.zeros(n+1)
        objective[-1] = -1
        solved = linprog(objective, A_ub=np.array(a), b_ub=np.array(b),
                         bounds=[(0, 1)]*n+[(0, min(required, unit_value) if unit_value is not None else required)],
                         method='highs')
        if not solved.success:
            return dict(report, reason='weight optimization unresolved', optimizer_message=solved.message)
        history[-1]['relaxed_optimum'] = solved.x[-1]
        if solved.x[-1] <= required-1+1e-8:
            return dict(report, reason='this weighted relaxation cannot yet certify the requested bound')
        fractions = [Fraction(float(v)).limit_denominator(10000) for v in solved.x[:-1]]
        # Floating optimization has no authority over certification. If its
        # rationalized proposal exceeds any budget, scale that source down.
        for group in groups:
            total = sum(fractions[i] for i in group)
            if total > 1:
                for i in group:
                    fractions[i] /= total
    return dict(report, reason='weight separation iteration limit')
