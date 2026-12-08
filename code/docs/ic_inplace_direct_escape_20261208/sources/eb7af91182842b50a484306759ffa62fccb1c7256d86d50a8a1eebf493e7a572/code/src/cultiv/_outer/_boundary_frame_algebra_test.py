import itertools

from cultiv._outer._boundary_frame_algebra import affine_parity, row_components, solve


def test_affine_constraints_against_exhaustive_parities():
    kernel = [(0b101, 1), (0b110, 0)]
    base = (0b100, 1)
    for requested in itertools.product((0, 1), repeat=3):
        conditions = dict(enumerate(requested))
        feasible = []
        for choice in range(4):
            m, s = base
            for i, (v, b) in enumerate(kernel):
                if choice >> i & 1:
                    m ^= v
                    s ^= b
            if all(((m >> r) & 1) == b for r, b in conditions.items()):
                feasible.append((m, s))
        result = affine_parity(base, kernel, conditions)
        assert (result['status'] == 'solved') == bool(feasible)
        if feasible:
            assert (result['mask'], result['sign']) in feasible
        else:
            cert = result['raw_coordinate_certificate']
            assert all(sum((v >> r) & 1 for r in cert) % 2 == 0 for v, _ in kernel)
            assert sum(conditions[r] ^ ((base[0] >> r) & 1) for r in cert) % 2 == 1


def test_row_component_minima_against_full_exhaustion():
    rows = [0b000011, 0b000110, 0b110000, 0]
    parts = row_components(rows)
    assert parts == [
        {'rows': [0, 1], 'columns': [0, 1, 2]},
        {'rows': [2], 'columns': [4, 5]},
        {'rows': [3], 'columns': []},
    ]
    for j in range(len(rows)):
        solutions = [x for x in range(64) if all(((m & x).bit_count() & 1) == (i == j) for i, m in enumerate(rows))]
        solved = solve([(m, int(i == j)) for i, m in enumerate(rows)])
        assert (solved['status'] == 'solved') == bool(solutions)
        if solutions:
            best = min(solutions, key=lambda x: (x.bit_count(), [r for r in range(6) if x >> r & 1]))
            part = next(p for p in parts if j in p['rows'])
            assert all(r in part['columns'] for r in range(6) if best >> r & 1)
