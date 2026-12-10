"""Exact threshold certificate for sparse hyperedges plus a unit check graph.

Enumerate every hyperedge subset. Its remaining syndrome is a T-join in the
graphlike fault graph. Pair its defects (or send them to the boundary), with
both observable parities of every shortest path. A separate odd cycle costs
at least the independently enumerated graph distance. This is a threshold
decision, with integer arithmetic throughout; no solver verdict is trusted.
"""

from collections import deque
from functools import lru_cache
from itertools import combinations


def certify_threshold(errors, n_det, *, required=15, max_hyper=20):
    if required < 1 or n_det < 0:
        raise ValueError('invalid threshold problem')
    errors = [(tuple(ds), int(p)) for ds, p in errors]
    if any(p not in (0, 1) or len(set(ds)) != len(ds) or any(not 0 <= d < n_det for d in ds) for ds, p in errors):
        raise ValueError('invalid syndrome column')
    boundary = n_det
    adj = [[] for _ in range(n_det+1)]
    hyper, parity_roots = [], set()
    for j, (ds, p) in enumerate(errors):
        if len(ds) > 2:
            hyper.append(j)
        else:
            a, b = (list(ds)+[boundary, boundary])[:2]
            adj[a].append((b, p, j))
            if a != b:
                adj[b].append((a, p, j))
            if p:
                parity_roots.update((a, b))
    report = {'required': required, 'n_hyper': len(hyper), 'n_errors': len(errors),
              'method': 'exhaustive_hyper_subsets_parity_tjoin', 'status': 'unresolved', 'passes': False}
    if len(hyper) > max_hyper:
        return dict(report, reason='hyperedge enumeration limit')

    def bfs(root):
        dist, parents = {(root, 0): 0}, {}
        queue = deque([(root, 0)])
        while queue:
            state = queue.popleft()
            if dist[state]+1 >= required:
                continue
            for node, p, j in adj[state[0]]:
                nxt = node, state[1] ^ p
                if nxt not in dist:
                    dist[nxt] = dist[state]+1
                    parents[nxt] = state, j
                    queue.append(nxt)
        return dist, parents

    def path(root, end, parity, parents):
        state, out = (end, parity), []
        while state != (root, 0):
            state, j = parents[state]
            out.append(j)
        return out

    def witness(indices):
        selected = set()
        for j in indices:
            selected.symmetric_difference_update([j])
        ds, parity = set(), 0
        for j in selected:
            ds.symmetric_difference_update(errors[j][0])
            parity ^= errors[j][1]
        if ds or parity != 1 or not 0 < len(selected) < required:
            raise ValueError('exact T-join witness does not verify')
        return dict(report, status='below_threshold', projected_witness=sorted(selected),
                    U=len(selected), witness_verified=True)

    # Every odd walk contains a parity-one edge. Checking both endpoints of
    # every such edge covers all unit-only odd cycles, including disconnected
    # components that never touch a hyperedge.
    for root in sorted(parity_roots):
        dist, parents = bfs(root)
        if (root, 1) in dist:
            return witness(path(root, root, 1, parents))
    terminals = sorted({d for j in hyper for d in errors[j][0]})
    distances = {}
    for root in terminals:
        dist, _ = bfs(root)
        distances[root] = {state: v for state, v in dist.items() if state[0] in terminals or state[0] == boundary}
    report.update(unit_graph_ge_required=True, unit_parity_roots=len(parity_roots),
                  n_terminals=len(terminals), enumerated=0, cardinality_pruned=0, matched=0)
    inf = required
    for size in range(1, min(len(hyper), required-1)+1):
        for subset in combinations(hyper, size):
            report['enumerated'] += 1
            syndrome, parity = set(), 1
            for j in subset:
                syndrome.symmetric_difference_update(errors[j][0])
                parity ^= errors[j][1]
            if size+(len(syndrome)+1)//2 >= required:
                report['cardinality_pruned'] += 1
                continue
            defects = sorted(syndrome)
            report['matched'] += 1

            @lru_cache(None)
            def match(mask, need, budget):
                if mask == 0:
                    return () if need == 0 else None
                if (mask.bit_count()+1)//2 > budget:
                    return None
                first = (mask & -mask).bit_length()-1
                root = defects[first]
                rest = mask ^ (1 << first)
                options = [(boundary, rest)]
                for k in range(first+1, len(defects)):
                    if rest >> k & 1:
                        options.append((defects[k], rest ^ (1 << k)))
                choices = sorted((distances[root].get((end, p), inf), end, p, rm)
                                 for end, rm in options for p in (0, 1))
                for cost, end, p, rm in choices:
                    if cost > budget:
                        break
                    suffix = match(rm, need ^ p, budget-cost)
                    if suffix is not None:
                        return ((root, end, p),)+suffix
                return None

            pairs = match((1 << len(defects))-1, parity, required-1-size)
            if pairs is not None:
                chosen = list(subset)
                for root, end, p in pairs:
                    _, parents = bfs(root)
                    chosen.extend(path(root, end, p, parents))
                return witness(chosen)
    # Larger subsets already cost >= required before adding any graph edges.
    return dict(report, status='certified', passes=True, L=required)
