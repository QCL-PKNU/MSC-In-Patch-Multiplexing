"""Signed classical projection allowing known and dependent output bits."""

from cultiv._outer._boundary_frame_instrument import projected_flows


def project_affine_records(flows, rowmap, corrections, n, keep_qubits):
    """Retain dependent-row parity constraints instead of discarding them.

    A physical input syndrome can be a known constant, or share raw records
    with another exposed output. Each dependent affine row adds its exact
    record-only relation; the existing independent-map projection handles
    all quantum and unexposed raw-record coordinates without modification.
    """
    pivots, independent, constraints = {}, {}, []
    for j, (mask, sign) in sorted(rowmap.items()):
        if type(j) is not int or j < 0 or type(mask) is not int or mask < 0 or sign not in (0, 1):
            raise ValueError('invalid affine record row')
        raw, ideal, affine = mask, 1 << j, sign
        while raw:
            p = raw.bit_length()-1
            if p not in pivots:
                pivots[p] = raw, ideal, affine
                independent[j] = mask, sign
                break
            m, w, s = pivots[p]
            raw, ideal, affine = raw ^ m, ideal ^ w, affine ^ s
        if not raw:
            constraints.append((0, 0, 0, 0, ideal, affine))
    return projected_flows(flows, independent, corrections, n, keep_qubits)+constraints
