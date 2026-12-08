"""Exact affine record/time transport of an already verified P-N instrument.

This is an equivalence lemma, not a production acceptance judge. The caller
must separately establish the actual new prefix and the original signed
instrument. Every physical body operation and prefix relation is compared.
"""

import copy

import stim


def transport(old_program, new_program, old_body, new_body, old_pn, new_pn,
              old_relations, new_relations, output_frame):
    for program, body in ((old_program, old_body), (new_program, new_body)):
        if program['program_digest'] != body['program_sha256']:
            raise ValueError('body program binding differs')
    dt = new_program['table']['T_success'] - old_program['table']['T_success']
    dr = new_program['n_records'] - old_program['n_records']
    if dt <= 0 or dr <= 0 or dt % 6:
        raise ValueError('retry does not preserve native memory phase')
    for key in ('segments', 'frame', 'contract', 'n_qubits', 'assembly'):
        if old_program[key] != new_program[key]:
            raise ValueError(f'physical assembly differs: {key}')
    if old_body['q2i'] != new_body['q2i']:
        raise ValueError('physical qubit geometry differs')
    if set(old_program['marks']) != set(new_program['marks']) or any(
            new_program['marks'][key] != value + dt for key, value in old_program['marks'].items()):
        raise ValueError('physical boundary times differ')
    if len(old_body['ops']) != len(new_body['ops']):
        raise ValueError('physical body length differs')
    for old, new in zip(old_body['ops'], new_body['ops']):
        expected = dict(old, layer=old['layer']+dt, record_base=old['record_base']+dr)
        if expected != new:
            raise ValueError('physical body gate or record differs')
    # The projection retains absolute empty leading layers. Remove only the
    # explicitly empty added interval; any physical op there must be rejected.
    iterator = iter(new_pn.flattened())
    for _ in range(dt):
        inst = next(iterator, None)
        if inst is None or inst.name != 'TICK':
            raise ValueError('added P-N prefix is not empty')
    shifted = stim.Circuit()
    for inst in iterator:
        shifted.append(inst)
    if shifted != old_pn:
        raise ValueError('complete P-N circuit including H2 differs')
    if len(old_relations) != len(new_relations):
        raise ValueError('input relation count differs')
    for old, new in zip(old_relations, new_relations):
        mask = int(old['records'], 16) if isinstance(old['records'], str) else old['records']
        actual = int(new['records'], 16) if isinstance(new['records'], str) else new['records']
        if dict(old, records=actual) != dict(new, records=actual) or actual != mask << dr:
            raise ValueError('signed input relation differs')
    produced = {op['record_base']+j for op in old_body['ops'] for j in range(op['n_records'])}
    converted = copy.deepcopy(output_frame)
    for row in converted:
        if row['sign'] not in (0, 1) or not set(row['records']) <= produced:
            raise ValueError('output correction is not bound to body records')
        row['records'] = [r+dr for r in row['records']]
    return {'equivalent': True, 'layer_shift': dt, 'record_shift': dr,
            'body_operations_checked': len(old_body['ops']),
            'signed_input_relations_checked': len(old_relations),
            'complete_pn_circuit_equal': True, 'output_frame': converted,
            'source_program_digest': old_program['program_digest'],
            'program_digest': new_program['program_digest'], 'production_acceptance': False}
