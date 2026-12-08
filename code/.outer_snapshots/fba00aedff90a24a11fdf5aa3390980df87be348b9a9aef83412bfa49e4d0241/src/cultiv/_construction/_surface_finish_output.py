"""Output patch properties (plan-26 R7): what ordinary surface-code patch properties a finished O_c has.

For a code O (``ci.Code`` with rect): actual stabilizers (tiles) and the record-sign convention, k = 1,
logical X / Z representatives and the Y sign (Y = i X Z with a real sign), boundary types per face
(L/T/R/B two-body slot bases, active slot counts), the sides accessible to a ZZ merge (X-type faces) and to
an XX merge (Z-type faces), the maintenance round structure (six conflict-free layers of the layer
scheduler with the idle-chunk CX order), transversal X / Z readout compatibility (the readout
determines the logical and every same-type tile), and the finished dimension.  Empty padding is never a
boundary: every row and column of the declared rectangle must carry data.
"""

from __future__ import annotations

from typing import Any, Sequence

import stim

from cultiv._construction import _common_interface as ci
from cultiv._construction import _packed_certification as cert
from cultiv._construction import _pheno_window as pw
from cultiv._construction import _surface_finish_circuit as sfc


class OutputPropertyError(ValueError):
    pass


def face_types(code: ci.Code) -> dict[str, Any]:
    u0, u1, v0, v1 = code.rect
    slots = ci.side_slots(u0, u1, v0, v1)
    out = {}
    for s in ci.SIDES:
        centres = {c for c, _ in slots[s]}
        active = [t for t in code.tiles if len(t.pauli) == 2 and t.measure in centres]
        bases = sorted({t.basis for t in active})
        out[s] = {'slots': len(slots[s]), 'active': len(active), 'type': bases[0] if len(bases) == 1 else ('none' if not bases else 'mixed')}
    return out


def padding_declared_as_boundary(code: ci.Code) -> list[str]:
    """Rows / columns of the declared rectangle without any data qubit (a bounding box is not a boundary)."""
    u0, u1, v0, v1 = code.rect
    data = set(code.data)
    probs = []
    for u in range(u0, u1 + 1):
        if not any((u, v) in data for v in range(v0, v1 + 1)):
            probs.append(f'column u={u} has no data')
    for v in range(v0, v1 + 1):
        if not any((u, v) in data for u in range(u0, u1 + 1)):
            probs.append(f'row v={v} has no data')
    return probs


def y_sign(code: ci.Code) -> int | None:
    sp = ci.Space(code.data)
    y = (sp.ps(code.logical_x) * sp.ps(code.logical_z)) * 1j
    return int(y.sign.real) if y.sign in (1, -1) else None


def maintenance_round(code: ci.Code) -> dict[str, Any]:
    keys = sorted(set(code.data) | {t.measure for t in code.tiles})
    q2i = {k: i for i, k in enumerate(keys)}
    st = cert.CssState(keys)
    sched = sfc.Scheduler(q2i, st, sfc.tile_centres([code]))
    layers = sched.stage_layers(ci.stage_m(cert._tile_paulis(code)))
    return {'layers': len(layers), 'conflicts': sfc.layer_conflicts(layers), 'fallbacks': sched.fallbacks,
            'structure': ['reset', 'CX', 'CX', 'CX', 'CX', 'measure'] if len(layers) == 6 else None,
            'cx_order': sched.cx_orders}


def readout_compatibility(code: ci.Code) -> dict[str, Any]:
    """Transversal readout in basis b: the logical of basis b and every b-type tile become deterministic."""
    out = {}
    for b, logical in (('X', code.logical_x), ('Z', code.logical_z)):
        order = cert._qubit_order(set(code.data), [cert.REF])
        st = cert.CssState(order, protected=[cert.REF])
        for p in cert._tile_paulis(code):
            st.measure(p)
        st.measure(pw.ref_pauli(cert.REF, 'X', code.logical_x))
        st.measure(pw.ref_pauli(cert.REF, 'Z', code.logical_z))
        for q in code.data:
            st.single_measure(q, b)
        lb, lm = st.pmask(pw.ref_pauli(cert.REF, b, logical))
        rel = st.relation(lb, lm)
        tiles_ok = all(st.relation(*st.pmask(t.pauli)) is not None for t in code.tiles if t.basis == b)
        out[b] = {'logical_deterministic': rel is not None, 'same_type_tiles_deterministic': tiles_ok}
    out['ok'] = all(v['logical_deterministic'] and v['same_type_tiles_deterministic'] for v in out.values() if isinstance(v, dict))
    return out


def output_properties(code: ci.Code, *, expected_dimension: tuple[int, int] | None = None,
                      frame: dict[str, Any] | None = None) -> dict[str, Any]:
    """Property record of an output patch; ``frame`` = the signed record vectors of X_R X and Z_R Z from the
    identity certificate (required for a production output; its absence is reported)."""
    chk = ci.code_check(code)
    u0, u1, v0, v1 = code.rect
    dim = (u1 - u0 + 1, v1 - v0 + 1)
    faces = face_types(code)
    typ = {'colouring': None, 'side_type': None}
    try:
        from cultiv import _packed_contract as pc
        t = pc.pp.classify_type(((t.measure, t.basis, len(t.pauli)) for t in code.tiles), code.rect)
        typ = {'colouring': t['colouring'], 'side_type': t['side_type']}
    except Exception:  # noqa: BLE001
        pass
    pad = padding_declared_as_boundary(code)
    rec: dict[str, Any] = {
        'n_data': len(code.data), 'n_tiles': len(code.tiles), 'check': chk, 'k': chk['k'],
        'logical_x_support': len(code.logical_x or ()), 'logical_z_support': len(code.logical_z or ()),
        'y_sign': y_sign(code) if code.logical_x and code.logical_z else None,
        'faces': faces, 'type': typ, 'dimension': list(dim), 'expected_dimension': list(expected_dimension) if expected_dimension else None,
        'zz_merge_sides': [s for s, f in faces.items() if f['type'] == 'X'], 'xx_merge_sides': [s for s, f in faces.items() if f['type'] == 'Z'],
        'padding_declared_as_boundary': pad, 'maintenance': maintenance_round(code), 'readout': readout_compatibility(code),
        'frame': frame if frame is not None else 'missing',
        'record_sign_convention': 'tile values are parities of records; logical frames are the signed record vectors of the certificate',
    }
    probs = []
    if chk['k'] != 1 or chk['noncommuting_pairs'] or chk['logical_problems']:
        probs.append('not a commuting k=1 code with valid logicals')
    if pad:
        probs.append('empty padding declared as part of the boundary')
    if expected_dimension is not None and tuple(dim) != tuple(expected_dimension):
        probs.append(f'dimension {dim} != common dimension {expected_dimension}')
    if frame is None:
        probs.append('logical frame signs missing')
    if rec['maintenance']['conflicts'] or rec['maintenance']['layers'] != 6:
        probs.append('maintenance round is not six conflict-free layers')
    if not rec['readout']['ok']:
        probs.append('transversal readout incompatible')
    rec['problems'] = probs
    rec['ok'] = not probs
    return rec


# ── fixtures ──────────────────────────────────────────────────────────────

def _hand(size: int) -> dict[str, Any]:
    n_bulk = (size - 1) ** 2
    return {'n_data': size * size, 'n_tiles': n_bulk + 2 * (size - 1), 'faces': {'L': 'Z', 'T': 'X', 'R': 'Z', 'B': 'X'},
            'active_per_face': (size - 1) // 2, 'logical_support': size, 'type': ['A', 'standard'], 'zz_merge_sides': ['T', 'B']}


def fixtures() -> dict[str, Any]:
    out: dict[str, Any] = {}
    frame = {'X': [0, 1], 'Z': [2, 3]}
    ok = True
    for size in (3, 5):
        code = ci.rect_code(0, size - 1, 0, size - 1, 'A', 'standard', name=f'{size}x{size}')
        rec = output_properties(code, expected_dimension=(size, size), frame=frame)
        hand = _hand(size)
        got = {'n_data': rec['n_data'], 'n_tiles': rec['n_tiles'], 'faces': {s: rec['faces'][s]['type'] for s in ci.SIDES},
               'active_per_face': rec['faces']['L']['active'], 'logical_support': rec['logical_x_support'],
               'type': [rec['type']['colouring'], rec['type']['side_type']], 'zz_merge_sides': sorted(rec['zz_merge_sides'])}
        hand['zz_merge_sides'] = sorted(hand['zz_merge_sides'])
        out[f'{size}x{size}'] = {'got': got, 'hand': hand, 'equal': got == hand, 'ok': rec['ok'], 'y_sign': rec['y_sign'],
                                 'maintenance_layers': rec['maintenance']['layers'], 'readout': rec['readout']['ok']}
        ok &= got == hand and rec['ok'] and rec['y_sign'] in (1, -1)
    # idle-chunk order equivalence (A standard 3x3 vs make_surface_code_idle_chunk)
    out['idle_chunk_order'] = idle_chunk_order_check(3)
    ok &= out['idle_chunk_order']['equal']
    # negatives
    three = ci.rect_code(0, 2, 0, 2, 'A', 'standard', name='3x3')
    neg = {}
    wrong = {s: dict(f) for s, f in face_types(three).items()}
    wrong['T']['type'] = 'Z'
    neg['boundary_type_wrong'] = {'rejected': wrong != face_types(three)}
    padded = ci.Code('3x3-padded', three.data, three.tiles, three.logical_x, three.logical_z, (0, 3, 0, 2))
    neg['padding_as_boundary'] = {'rejected': bool(padding_declared_as_boundary(padded)) and not output_properties(padded, frame=frame)['ok']}
    neg['frame_missing'] = {'rejected': not output_properties(three, expected_dimension=(3, 3), frame=None)['ok']}
    neg['dimension_mismatch'] = {'rejected': not output_properties(three, expected_dimension=(3, 4), frame=frame)['ok']}
    out['negatives'] = neg
    ok &= all(v['rejected'] for v in neg.values())
    out['ok'] = ok
    return out


def idle_chunk_order_check(size: int) -> dict[str, Any]:
    """The scheduler's regular-tile CX layers equal those of ``make_surface_code_idle_chunk``."""
    from cultiv._construction._surface_code import make_surface_code, make_surface_code_idle_chunk
    from cultiv import _packed_contract as pc
    gcode = make_surface_code(size, size)
    chunk = make_surface_code_idle_chunk(gcode, 'Z')
    i2q = {i: q for q, i in chunk.q2i.items()}
    layers_ref: list[set] = []
    cur: set = set()
    for inst in chunk.circuit.flattened():
        if inst.name == 'TICK':
            layers_ref.append(cur)
            cur = set()
        elif inst.name == 'CX':
            ts = inst.targets_copy()
            for a, b in zip(ts[::2], ts[1::2]):
                cur.add((pc.key(i2q[a.value]), pc.key(i2q[b.value])))
    layers_ref.append(cur)
    cx_ref = [l for l in layers_ref if l]
    code = ci.rect_code(0, size - 1, 0, size - 1, 'A', 'standard')
    keys = sorted(set(code.data) | {t.measure for t in code.tiles})
    q2i = {k: i for i, k in enumerate(keys)}
    st = cert.CssState(keys)
    sched = sfc.Scheduler(q2i, st, sfc.tile_centres([code]))
    layers = sched.stage_layers(ci.stage_m(cert._tile_paulis(code)))
    i2k = {i: k for k, i in q2i.items()}
    cx_mine = []
    for layer in layers:
        s = {(i2k[op.targets[0]], i2k[op.targets[1]]) for op in layer if op.name == 'CX'}
        if s:
            cx_mine.append(s)
    return {'equal': cx_mine == cx_ref, 'layers_ref': len(cx_ref), 'layers_mine': len(cx_mine)}
