"""Translate a verified window Pauli frame to physical output coordinates.

This pure coordinate/record conversion does not grant production acceptance.
Pauli overall phases are irrelevant to classically conditioned corrections;
the affine sign of the classical control is retained exactly.
"""

from cultiv._outer._boundary_frame_algebra import bits


def translate_output_frame(frame, *, keys, window_to_global, record_map, h_qubits, relabel):
    out = []
    for row in frame:
        x, z = int(row['x'], 16), int(row['z'], 16)
        operators = []
        for q in bits(x | z):
            key = keys[q]
            if key[0] == 'R':
                raise ValueError('output correction touches a reference')
            if q not in window_to_global:
                raise ValueError('output correction qubit has no physical map')
            target = window_to_global[q]
            bx, bz = bool(x >> q & 1), bool(z >> q & 1)
            if bool(relabel) != (target in h_qubits):
                bx, bz = bz, bx
            operators.append((target, {(True, False): 'X', (False, True): 'Z', (True, True): 'Y'}[bx, bz]))
        if len({q for q, _ in operators}) != len(operators):
            raise ValueError('output correction qubit map is not injective')
        if row['sign'] not in (0, 1) or len(row['records']) != len(set(row['records'])):
            raise ValueError('invalid classical frame control')
        if any(r not in record_map for r in row['records']):
            raise ValueError('output control record has no physical map')
        records = [record_map[r] for r in row['records']]
        if len(records) != len(set(records)):
            raise ValueError('output control record map is not injective')
        out.append({'row': row['row'], 'pauli': sorted(operators),
                    'records': sorted(records), 'sign': row['sign']})
    return out
