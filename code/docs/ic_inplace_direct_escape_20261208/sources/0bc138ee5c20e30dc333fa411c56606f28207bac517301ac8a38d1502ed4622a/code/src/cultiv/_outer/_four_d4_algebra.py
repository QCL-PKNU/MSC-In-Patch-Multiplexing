"""Independent measurement-update construction for D4, preserving frozen L1 evidence.

The frozen builder minimizes residual flux vectors modulo the entire flux
kernel. This can erase a required generator (v -> v XOR v = 0). Here the
surviving X group is computed directly from the initial stabilizer space.
The original decision is retained in the report, never rewritten.
"""

import hashlib
from pathlib import Path

from cultiv._construction import _common_interface as ci
from cultiv._outer import _four_interface as fi
from cultiv._outer import _four_seam as fs

SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def tcms_algebra(p, n, strip, z_new):
    historical = fs.tcms_algebra(p, n, strip, z_new)
    if historical.get('status') != 'evaluated':
        return historical
    data = tuple(sorted(set(p.data) | set(n.data) | set(strip)))
    index = {q: i for i, q in enumerate(data)}
    mask = lambda pauli: sum(1 << index[q] for q, _ in pauli)
    old_x = [t for c in (p, n) for t in c.tiles if t.basis == 'X']
    initial_x = [mask(t.pauli) for t in old_x] + [1 << index[q] for q in strip]
    constraints = [sum(((mask(t.pauli) & x).bit_count() % 2) << j
                       for j, x in enumerate(initial_x)) for t in z_new]
    surviving = []
    for combination in ci.gf2_nullspace(constraints, len(initial_x)):
        v = 0
        for j, x in enumerate(initial_x):
            if combination >> j & 1:
                v ^= x
        if v:
            surviving.append(ci.Tile(ci.pauli((q, 'X') for q in data if v >> index[q] & 1), None))
    ztiles = [t for c in (p, n) for t in c.tiles if t.basis == 'Z'] + list(z_new)
    tiles = ztiles + surviving
    lx, lz = ci.auto_css_logicals(data, tiles)
    direct_code = ci.Code('D4_measurement_update', data, tuple(tiles), lx, lz)
    chk = ci.code_check(direct_code)
    space = ci.Space(data)
    span = ci.GF2Basis()
    for t in tiles:
        span.add(space.vec(t.pauli), 0)
    in_span = [f'{a}_P{b}_N' for a, b in fs.LOGICAL_LABELS
               if span.reduce(fs._logical_vec(space, p, a) ^ fs._logical_vec(space, n, b))[0] == 0]

    # A second construction retains each original deformation, and adds an
    # actual independent strip-kernel basis without minimizing it to zero.
    sidx = {q: i for i, q in enumerate(strip)}
    a = [sum(1 << sidx[q] for q, _ in t.pauli if q in sidx) for t in z_new]
    flux = [ci.Tile(ci.pauli((q, 'X') for q in strip if x >> sidx[q] & 1), None)
            for x in ci.gf2_nullspace(a, len(strip))]
    deformed = dict(historical['deformations'])
    repaired_tiles = ztiles + [deformed.get(t, t) for t in old_x] + flux
    # Only compare the deformation construction when none was lost.
    repaired = ci.Code('D4_deformation_update', data, tuple(repaired_tiles), lx, lz)
    agrees = not historical['lost_x_stabilisers'] and fi.same_group(direct_code, repaired)
    decision = (chk['noncommuting_pairs'] == 0 and chk['k'] == 1
                and in_span == ['Z_PZ_N'] and not historical['lost_x_stabilisers'])
    # Recompute the complementary logical-pair condition as well; the frozen
    # value contains its historical k and must not be copied as a new result.
    xx = mask(p.logical_x) ^ mask(n.logical_x)
    rhs = sum(((mask(t.pauli) & xx).bit_count() % 2) << i for i, t in enumerate(z_new))
    extension = fs.solve_gf2(a, rhs, len(strip))
    complementary = False
    if extension is not None and chk['k'] == 1:
        xx_pauli = ci.pauli([(q, 'X') for q in data if xx >> index[q] & 1] +
                            [(q, 'X') for q in strip if extension >> sidx[q] & 1])
        xv, zv = space.vec(xx_pauli), space.vec(p.logical_z)
        complementary = (all(space.commute(xv, space.vec(t.pauli)) and space.commute(zv, space.vec(t.pauli))
                             for t in tiles) and not space.commute(xv, zv)
                         and span.reduce(xv)[0] != 0 and span.reduce(zv)[0] != 0)
    out = dict(historical)
    out.update(code=repaired if agrees else direct_code, k=chk['k'],
               noncommuting_pairs=chk['noncommuting_pairs'], in_span=in_span,
               direct_decision=decision, l1_agrees=decision == historical['l1_prediction'],
               independent_constructions_agree=agrees, flux_tiles=flux,
               e_complement_pair=complementary,
               flux_nonlocal=len(flux), flux_weights=sorted(len(t.pauli) for t in flux),
               historical_decision={k: historical[k] for k in
                                    ('k', 'direct_decision', 'l1_agrees', 'flux_weights')})
    if decision and not agrees:
        raise ValueError('independent measurement-update constructions disagree')
    return out
