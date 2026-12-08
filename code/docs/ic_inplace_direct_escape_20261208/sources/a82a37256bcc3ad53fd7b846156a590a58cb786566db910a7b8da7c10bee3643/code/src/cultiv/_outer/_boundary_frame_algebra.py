"""Exact classical-frame algebra; does not approve a physical instrument.

Used by the authorized output-frame investigation. No gate/noise mutation.
"""


def bits(v):
    while v:
        b = v & -v
        yield b.bit_length() - 1
        v ^= b


def solve(equations):
    """GF(2) solution or an independently checkable XOR contradiction."""
    pivots = {}
    for i, (mask, rhs) in enumerate(equations):
        if mask < 0 or rhs not in (0, 1):
            raise ValueError('invalid binary equation')
        comb = 1 << i
        while mask:
            p = mask.bit_length() - 1
            if p not in pivots:
                pivots[p] = mask, rhs, comb
                break
            m, r, c = pivots[p]
            mask, rhs, comb = mask ^ m, rhs ^ r, comb ^ c
        if not mask and rhs:
            return {'status': 'infeasible', 'certificate': comb}
    out = 0
    for p, (m, r, _) in sorted(pivots.items()):
        if ((m & out).bit_count() & 1) != r:
            out ^= 1 << p
    return {'status': 'solved', 'solution': out}


def affine_parity(base, kernel, coordinates):
    """Select a signed parity in base + span(kernel), fixing raw coordinates.

coordinates maps raw record indices to required coefficients. Infeasibility
is certified in this entire affine space, not in a searched finite subset.
"""
    m0, s0 = base
    columns = {r: 0 for r in coordinates}
    for i, (m, _) in enumerate(kernel):
        for r in bits(m):
            if r in columns:
                columns[r] |= 1 << i
    locations = sorted(coordinates)
    equations = [(columns[r], coordinates[r] ^ ((m0 >> r) & 1)) for r in locations]
    result = solve(equations)
    if result['status'] == 'infeasible':
        chosen = list(bits(result['certificate']))
        lhs = rhs = 0
        for i in chosen:
            m, b = equations[i]
            lhs ^= m
            rhs ^= b
        assert lhs == 0 and rhs == 1
        return {'status': 'infeasible', 'raw_coordinate_certificate': [locations[i] for i in chosen]}
    m, s = m0, s0
    for i in bits(result['solution']):
        v, b = kernel[i]
        m ^= v
        s ^= b
    assert all(((m >> r) & 1) == b for r, b in coordinates.items())
    return {'status': 'solved', 'mask': m, 'sign': s}


def row_components(rows):
    """Connected components of the binary row/column incidence graph.

Minimum-weight F_j factors over these components: every other component has
zero right-hand side and hence uniquely minimum weight zero. Unused raw
columns likewise contribute zero to any minimum solution.
"""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a

    for m in rows:
        rs = list(bits(m))
        for r in rs:
            union(rs[0], r)
    groups = {}
    for j, m in enumerate(rows):
        root = find(next(bits(m))) if m else ('zero', j)
        group = groups.setdefault(root, {'rows': [], 'columns': set()})
        group['rows'].append(j)
        group['columns'].update(bits(m))
    return [{'rows': g['rows'], 'columns': sorted(g['columns'])} for g in groups.values()]
