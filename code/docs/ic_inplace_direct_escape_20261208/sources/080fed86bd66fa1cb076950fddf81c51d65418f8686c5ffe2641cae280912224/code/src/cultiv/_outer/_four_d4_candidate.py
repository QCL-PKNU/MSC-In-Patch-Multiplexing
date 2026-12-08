"""Rebuild and validate stored D4 local candidates without adopting them."""

import json
from pathlib import Path

from cultiv._construction import _common_interface as ci
from cultiv._outer import _four_d4 as d4
from cultiv._outer import _four_d4_algebra as algebra
from cultiv._outer import _four_interface as fi
from cultiv._outer import _four_seam as fs


def rebuild(path, *, d, c, side, cand):
    record = json.loads(Path(path).read_text())
    if record['status'] not in ('local_candidate', 'static_distance_candidate', 'local_candidate_distance_unresolved'):
        raise ValueError('not a stored local candidate')
    dom = d4.augmented_domain(fs.seam_domain(d, c, side, cand, 'D3'), 'D4b', include_rho=True)
    if fs.domain_digest(dom) != record['domain_digest']:
        raise ValueError('candidate domain digest changed')
    selected = record['selected']
    if selected != sorted(set(selected)) or any(type(j) is not int or not 0 <= j < len(dom['zc']) for j in selected):
        raise ValueError('stored Z selection is not a unique domain-index list')
    alg = d4.Algebra(dom)
    if not alg.roles_ok(selected) or not alg.r_a(selected) or alg.r_b_bad(selected):
        raise ValueError('stored candidate fails exact Z algebra or roles')
    znew = [dom['zc'][j] for j in selected]
    strip = fs.used_strip(dom, znew)
    ar = algebra.tcms_algebra(dom['pw'], dom['nw'], strip, znew)
    if not ar['direct_decision'] or not ar['l1_agrees'] or not ar['e_complement_pair']:
        raise ValueError('stored candidate fails independent merged-code decision')
    deformed = dict(ar['deformations'])
    fixed_x = [t for code in (dom['pw'], dom['nw']) for t in code.tiles
               if t.basis == 'X' and t not in deformed]
    fixed_z = [t for code in (dom['pw'], dom['nw']) for t in code.tiles if t.basis == 'Z']
    xrows = []
    for row in record['selected_x']:
        pauli = ci.pk(row['pauli'])
        centres = tuple(ci.qk(q) for q in row['centres'])
        primitive = None
        if row['kind'] == 'D4':
            matches = [p for p in dom['d4_primitives'] if p.ancillas == frozenset(centres)
                       and p.support == frozenset(q for q, _ in pauli)]
            if len(matches) != 1:
                raise ValueError('stored D4 X row has no unique primitive')
            primitive = matches[0]
            centre = primitive.a_a
        else:
            if len(centres) != 1:
                raise ValueError('single-centre X row has wrong ancilla roles')
            centre = centres[0]
        tile = ci.Tile(pauli, centre)
        if row['kind'] == 'single' and tile not in dom['xc']:
            raise ValueError('stored single-centre X check absent from domain')
        if row['kind'] == 'deformed_native' and not any(
                old.measure == centre and set(old.pauli) < set(pauli)
                and all(q in strip and q in fs._diag(centre) for q, b in set(pauli)-set(old.pauli))
                for old in deformed):
            raise ValueError('stored native X deformation invalid')
        if row['kind'] not in ('D4', 'single', 'deformed_native') or any(b != 'X' for _, b in pauli):
            raise ValueError('unrecognized X generator')
        xrows.append({'tile': tile, 'centres': centres, 'primitive': primitive, 'kind': row['kind']})
    tiles = fixed_z+znew+fixed_x+[row['tile'] for row in xrows]
    code = ci.Code('D4_local', ar['code'].data, tuple(tiles), ar['code'].logical_x, ar['code'].logical_z)
    if ci.code_json(code) != record['code']:
        raise ValueError('stored code does not match reconstructed generators')
    if not fi.same_group(code, ar['code']) or not fs.split_check(code, dom['pw'], dom['nw'], strip, ar['deformations'])['restored']:
        raise ValueError('stored local code changes group or split restoration')
    loads = {}
    for tile in fixed_x+fixed_z:
        if tile.measure is not None:
            q = fs._k(tile.measure)
            loads[q] = loads.get(q, 0)+1
    for centres in [dom['centres_of'][j] for j in selected]+[row['centres'] for row in xrows]:
        for q in centres:
            loads[q] = loads.get(q, 0)+1
    if any(q in code.data or count > (dom['capacity'] if q in set(dom['anc']) else 1) for q, count in loads.items()):
        raise ValueError('stored local code violates joint ancilla roles/capacity')
    return {'dom': dom, 'selected': selected, 'code': code, 'strip': strip, 'algebra': ar,
            'xrows': xrows, 'fixed_x': fixed_x, 'fixed_z': fixed_z, 'physical_acceptance': False}
