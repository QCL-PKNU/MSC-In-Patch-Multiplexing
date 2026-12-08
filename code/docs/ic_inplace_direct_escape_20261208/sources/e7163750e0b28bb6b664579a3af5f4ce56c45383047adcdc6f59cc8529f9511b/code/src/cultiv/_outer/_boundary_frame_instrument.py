"""Signed flow-span operations for a record-conditioned output Pauli frame."""

from cultiv._outer import _four_seam as fs
from cultiv._outer._boundary_frame_algebra import bits


class SignedSpan:
    """Echelon basis storing products directly, without quadratic combo scans."""

    def __init__(self, flows, n):
        self.n = n
        self.pivots = {}
        for flow in flows:
            f = flow
            v = fs._vec(f, n)
            while v:
                p = v.bit_length() - 1
                if p not in self.pivots:
                    self.pivots[p] = v, f
                    break
                pv, pf = self.pivots[p]
                v ^= pv
                f = fs.flow_mul(f, pf)
            if not v and f[5]:
                raise ValueError('inconsistent signed flow generators')

    def member(self, flow):
        f = flow
        v = fs._vec(f, self.n)
        while v:
            p = v.bit_length() - 1
            if p not in self.pivots:
                return 'absent'
            pv, pf = self.pivots[p]
            v ^= pv
            try:
                f = fs.flow_mul(f, pf)
            except fs.ToolError:
                return 'incompatible_commutation'
        return 'opposite_sign' if f[5] else 'signed'


def mapped_flow(flow, rowmap, corrections):
    """Pull an ideal flow back through classical record/output-frame maps.

corrections contains (Qx,Qz,raw_parity,affine_sign) for Pauli Q^parity.
The actual circuit remains unchanged; only the demanded signed flow changes.
"""
    px, pz, qx, qz, records, sign = flow
    raw = 0
    for j in bits(records):
        m, s = rowmap[j]
        raw ^= m
        sign ^= s
    for x, z, m, s in corrections:
        if fs._anti(qx, qz, x, z):
            raw ^= m
            sign ^= s
    return px, pz, qx, qz, raw, sign


def projected_flows(flows, rowmap, corrections, n, keep_qubits):
    """All observable flows after discarding extra qubits/raw record outputs.

    Eliminate the entire unwanted-coordinate image, carrying signed flow
    products. Merely filtering generators would miss products that cancel
    unwanted coordinates. The classical map must have full row rank.
    """
    rp = {}
    for j, (raw, sign) in sorted(rowmap.items()):
        ideal = 1 << j
        while raw:
            p = raw.bit_length() - 1
            if p not in rp:
                rp[p] = raw, ideal, sign
                break
            m, w, s = rp[p]
            raw, ideal, sign = raw ^ m, ideal ^ w, sign ^ s
        if not raw:
            raise ValueError('record map is not full row rank')

    def records(raw):
        remainder = ideal = sign = 0
        while raw:
            p = raw.bit_length() - 1
            if p in rp:
                m, w, s = rp[p]
                raw, ideal, sign = raw ^ m, ideal ^ w, sign ^ s
            else:
                raw ^= 1 << p
                remainder ^= 1 << p
        return remainder, ideal, sign

    extra = ((1 << n) - 1) ^ ((1 << keep_qubits) - 1)
    pivots, result = {}, []
    for f in flows:
        # Same involution as pullback, now acting on actual raw records.
        px, pz, qx, qz, raw, sign = f
        for x, z, m, s in corrections:
            if fs._anti(qx, qz, x, z):
                raw ^= m
                sign ^= s
        f = px, pz, qx, qz, raw, sign
        rem, _, _ = records(raw)
        unwanted = (px & extra) | ((pz & extra) << n) | ((qx & extra) << (2*n)) | ((qz & extra) << (3*n)) | (rem << (4*n))
        while unwanted:
            p = unwanted.bit_length() - 1
            if p not in pivots:
                pivots[p] = unwanted, f
                break
            v, g = pivots[p]
            unwanted ^= v
            f = fs.flow_mul(f, g)
        if not unwanted:
            rem, ideal, affine = records(f[4])
            assert not rem and not any(v & extra for v in f[:4])
            result.append((*f[:4], ideal, f[5] ^ affine))
    return result
