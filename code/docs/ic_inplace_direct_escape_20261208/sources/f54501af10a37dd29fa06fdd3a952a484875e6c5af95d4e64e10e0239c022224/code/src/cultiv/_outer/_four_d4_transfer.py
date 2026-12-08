"""Transfer a diagnostic candidate only across exactly equal physical inputs.

Every target check is looked up in its own declared domain and the complete
algebra, local span, roles, capacity and split are rechecked. No adoption.
"""

import json
from cultiv._construction import _common_interface as ci
from cultiv._outer import _four_d4 as d4
from cultiv._outer import _four_d4_algebra as algebra
from cultiv._outer import _four_d4_local as local
from cultiv._outer import _four_interface as fi
from cultiv._outer import _four_seam as fs


class DomainTransferError(ValueError):
    def __init__(self, missing):
        self.missing = missing
        super().__init__(f'{len(missing)} transformed Z checks absent from target domain')


def transfer(built, dom, transform):
    old = built['dom']
    for key in ('pw', 'nw'):
        mapped = fi.transform_code(old[key], transform)
        if set(mapped.data) != set(dom[key].data) or set(mapped.tiles) != set(dom[key].tiles):
            raise ValueError('input physical codes are not exactly isometric')
    def point(q):
        return fs._k(transform(*q))
    def tile(t):
        return ci.Tile(ci.pauli((point(q), b) for q, b in t.pauli),
                       None if t.measure is None else point(t.measure))
    lookup = {}
    for j, (t, centres) in enumerate(zip(dom['zc'], dom['centres_of'])):
        key = (t.pauli, frozenset(centres))
        if key in lookup:
            raise ValueError('ambiguous target Z primitive')
        lookup[key] = j
    selected, missing = [], []
    for j in built['selected']:
        mapped = tile(old['zc'][j])
        centres = frozenset(point(q) for q in old['centres_of'][j])
        key = (mapped.pauli, centres)
        if key in lookup:
            selected.append(lookup[key])
        else:
            missing.append({'source_index': j, 'pauli': ci.pj(mapped.pauli), 'centres': sorted(centres)})
    if missing:
        raise DomainTransferError(missing)
    selected.sort()
    alg = d4.Algebra(dom)
    if not alg.roles_ok(selected) or not alg.r_a(selected) or alg.r_b_bad(selected):
        raise ValueError('transferred selection fails exact target algebra')
    rows = [dom['zc'][j] for j in selected]
    ar = algebra.tcms_algebra(dom['pw'], dom['nw'], fs.used_strip(dom, rows), rows)
    if not ar['direct_decision'] or not ar['l1_agrees'] or not ar['e_complement_pair']:
        raise ValueError('target independent algebra failed')
    xrows = [{'tile': tile(r['tile']), 'centres': tuple(sorted(point(q) for q in r['centres'])),
              'kind': r['kind']} for r in built['xrows']]
    xrows += [{'tile': tile(t), 'centres': () if t.measure is None else (point(t.measure),),
               'kind': 'unchanged'} for t in built['fixed_x']]
    report = local.certify_selected(dom, selected, xrows, ar)
    return {'status': 'local_candidate', 'domain_digest': fs.domain_digest(dom),
            'selected': selected, 'code': ci.code_json(report['code']),
            'selected_x': [{'pauli': ci.pj(r['tile'].pauli), 'centres': r['centres'], 'kind': r['kind']}
                           for r in report['selected_x']],
            'locality': {k: v for k, v in report.items() if k not in ('code', 'selected_x', 'fixed_x', 'algebra')},
            'physical_acceptance': False, 'scope': 'exactly rechecked isometry transfer; target circuit and distance required'}


def seed_isometry_constraints(source, built, model, transform, *, minimum_distance):
    """Reuse only necessary cuts, never missing primitives or a solver verdict.

    Input projection/R-b witnesses transform exactly. Full-span witnesses
    are universally valid for any target ambient vector, so coordinates
    outside the target strip are dropped. Short errors touching unavailable
    sites are omitted entirely. The target seed validator rechecks every cut.
    """
    old, dom = built['dom'], model.dom
    for key in ('pw', 'nw'):
        mapped = fi.transform_code(old[key], transform)
        if set(mapped.data) != set(dom[key].data) or set(mapped.tiles) != set(dom[key].tiles):
            raise ValueError('constraint transfer requires exact physical input isometry')
    a, b = d4.Algebra(old), model.alg
    def mapped_vector(vector, coordinates, index):
        out = 0
        for i in ci._bits(vector):
            q = fs._k(transform(*coordinates[i]))
            if q in index:
                out ^= 1 << index[q]
        return out
    ambient = b.strip+b.pn
    ambient_index = {q: i for i, q in enumerate(ambient)}
    seed = {'domain_digest': fs.domain_digest(dom),
            'x_domain_digest': ci._sha(json.dumps([[ci.pj(r['tile'].pauli), r['centres']] for r in model.xrows])),
            'inputs_digest': ci._sha(json.dumps([ci.code_json(dom['pw']), ci.code_json(dom['nw'])])),
            'projection_witnesses': [mapped_vector(w, a.pn, b.pidx) for w in source.get('projection_witnesses', [])],
            'R_b_witnesses': [mapped_vector(w, a.pn, b.pidx) for w in source.get('R_b_witnesses', [])],
            'full_span_witnesses': [w for w in dict.fromkeys(mapped_vector(w, a.strip+a.pn, ambient_index)
                                                            for w in source.get('full_span_witnesses', []))
                                    if w not in model.full_span_witnesses],
            'distance_witnesses': []}
    known = {(e['basis'], tuple(sorted(map(ci.qk, e['support'])))) for e in model.distance_witnesses}
    for error in source.get('distance_witnesses', []):
        support = [fs._k(transform(*q)) for q in error['support']]
        key = error['basis'], tuple(sorted(support))
        if set(support) <= set(ambient) and key not in known:
            seed['distance_witnesses'].append(dict(error, support=support))
            known.add(key)
    model.seed_constraints(seed, minimum_distance=minimum_distance)
    return {k: len(seed[k]) for k in ('projection_witnesses', 'R_b_witnesses', 'full_span_witnesses', 'distance_witnesses')}


def seed_ambient_constraints(source, old, model, transform, *, minimum_distance):
    """Universal ambient-vector cuts only; no input-algebra equivalence assumed.

    Full-span dual constraints are necessary for every ambient vector. Every
    short Z support must disappear, gain syndrome or commute with the target
    complementary logical. Input projection and R-b witnesses are NOT moved.
    """
    a, b = d4.Algebra(old), model.alg
    coordinates = a.strip+a.pn
    target = {q: i for i, q in enumerate(b.strip+b.pn)}
    counts = {'full_span_witnesses': 0, 'distance_witnesses': 0,
              'projection_witnesses': 0, 'R_b_witnesses': 0}
    for vector in source.get('full_span_witnesses', []):
        mapped = 0
        for i in ci._bits(vector):
            q = fs._k(transform(*coordinates[i]))
            if q in target:
                mapped ^= 1 << target[q]
        if mapped and mapped not in model.full_span_witnesses:
            model.add_full_span_witness(mapped)
            counts['full_span_witnesses'] += 1
    known = {(e['basis'], tuple(sorted(map(ci.qk, e['support'])))) for e in model.distance_witnesses}
    for error in source.get('distance_witnesses', []):
        support = sorted(fs._k(transform(*q)) for q in error['support'])
        key = error['basis'], tuple(support)
        if (error['basis'] == 'Z' and 0 < len(support) < minimum_distance
                and len(set(support)) == len(support) and set(support) <= target.keys() and key not in known):
            model.add_distance_witness('Z', support)
            known.add(key)
            counts['distance_witnesses'] += 1
    return counts
