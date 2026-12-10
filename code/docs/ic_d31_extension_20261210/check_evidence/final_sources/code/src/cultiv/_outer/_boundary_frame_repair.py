"""Joint signed GF(2) record-frame construction; acceptance is external."""

from cultiv._outer._boundary_frame_algebra import bits, affine_parity


def response_basis(parities, response):
    """Response echelon basis carrying exact raw parities and affine signs."""
    pivots, kernel = {}, []
    for m, s in parities:
        v = response(m)
        while v:
            p = v.bit_length() - 1
            if p not in pivots:
                pivots[p] = v, m, s
                break
            pv, pm, ps = pivots[p]
            v, m, s = v ^ pv, m ^ pm, s ^ ps
        if not v:
            kernel.append((m, s))
    return pivots, kernel


def match_response(pivots, target):
    m = s = 0
    while target:
        p = target.bit_length() - 1
        if p not in pivots:
            return None
        v, r, b = pivots[p]
        target, m, s = target ^ v, m ^ r, s ^ b
    return m, s


def joint_rows(variable, original, equations):
    """Solve shared row equations with signed record vectors as the RHS.

Each equation is (window_record_mask, desired_gate_parity, affine_sign).
Independent detector solutions are not assumed to be mutually consistent.
"""
    J = sum(1 << j for j in variable)
    pivots = {}
    for records, rhs, sign in equations:
        lhs = sum(1 << i for i, j in enumerate(variable) if records >> j & 1)
        for j in bits(records & ~J):
            m, s = original[j]
            rhs ^= m
            sign ^= s
        while lhs:
            p = lhs.bit_length() - 1
            if p not in pivots:
                pivots[p] = lhs, rhs, sign
                break
            m, v, s = pivots[p]
            lhs, rhs, sign = lhs ^ m, rhs ^ v, sign ^ s
        if not lhs and (rhs or sign):
            return {'status': 'inconsistent_candidate_equations'}
    if len(pivots) != len(variable):
        return {'status': 'underdetermined', 'rank': len(pivots)}
    values = [(0, 0)] * len(variable)
    for p, (lhs, rhs, sign) in sorted(pivots.items()):
        for i in bits(lhs ^ (1 << p)):
            rhs ^= values[i][0]
            sign ^= values[i][1]
        values[p] = rhs, sign
    out = dict(original)
    out.update(zip(variable, values))
    return {'status': 'solved', 'rows': out}


def independent_rows(variable, rowmap, kernel, retained):
    """Choose independent affine rows, retaining named actual output records.

Greedy selection is only a construction: failure is not an impossibility
certificate when row-specific coefficient restrictions differ.
"""
    pivots = {}

    def reduce(v):
        while v:
            p = v.bit_length() - 1
            if p not in pivots:
                break
            v ^= pivots[p]
        return v

    def insert(v):
        v = reduce(v)
        if v:
            pivots[v.bit_length() - 1] = v
        return bool(v)

    var = set(variable)
    for j, (m, _) in rowmap.items():
        if j not in var and not insert(m):
            return {'status': 'dependent_fixed_rows', 'row': j}
    out = dict(rowmap)
    order = sorted(variable, key=lambda j: (j not in retained, j))
    for j in order:
        m, s = out[j]
        available = kernel
        if j in retained:
            r = retained[j]
            selected = affine_parity((m, s), kernel, {r: 1})
            if selected['status'] != 'solved':
                return {'status': 'raw_output_retention_infeasible', 'row': j, 'proof': selected}
            m, s = selected['mask'], selected['sign']
            # Entire kernel of the one coordinate functional, including
            # combinations of two vectors that each contain the coordinate.
            pivot, available = None, []
            for k, b in kernel:
                if k >> r & 1:
                    if pivot is None:
                        pivot = k, b
                        continue
                    k, b = k ^ pivot[0], b ^ pivot[1]
                available.append((k, b))
        if not reduce(m):
            choice = next(((k, b) for k, b in available if reduce(k)), None)
            if choice is None:
                return {'status': 'greedy_rank_repair_failed', 'row': j}
            m, s = m ^ choice[0], s ^ choice[1]
        assert insert(m)
        out[j] = m, s
    return {'status': 'solved', 'rows': out, 'rank': len(pivots)}
