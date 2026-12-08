"""Regenerate universal algebra/distance conditions across physical X domains.

No SAT clauses, search restrictions, or solver verdicts are imported. The
source Z domain and input codes are independently reconstructed. Capacity and
physical X choices may differ, but the full algebra coordinate order may not.
"""
import json
from cultiv._construction import _common_interface as ci
from cultiv._outer import _four_seam as fs, _four_d4 as d4


def import_conditions(model, state, *, source_domain, minimum_distance=15, append_only_z=False):
    if minimum_distance != 15 or state.get('minimum_distance') != 15:
        raise ValueError('unchanged distance 15 required')
    if state.get('domain_digest') != fs.domain_digest(source_domain):
        raise ValueError('source Z domain binding differs')
    source_inputs = [ci.code_json(source_domain[k]) for k in ('pw', 'nw')]
    target_inputs = [ci.code_json(model.dom[k]) for k in ('pw', 'nw')]
    if source_inputs != target_inputs or state.get('inputs_digest') != ci._sha(json.dumps(source_inputs)):
        raise ValueError('source input binding differs')
    source = d4.Algebra(source_domain)
    target = model.alg
    if append_only_z:
        from cultiv._outer._four_three_ancilla_z import validate_domain
        validate_domain(model.dom)
        stop = model.dom['three_z_start']
        if stop != len(source.a):
            raise ValueError('source is not original Z prefix')
    else:
        stop = len(target.a)
    if (source.strip != target.strip or source.pn != target.pn or
            source.a != target.a[:stop] or source.b != target.b[:stop] or source.u != target.u or source.t != target.t or
            source_domain['centres_of'] != model.dom['centres_of'][:stop]):
        raise ValueError('source algebra coordinates or Z rows differ')
    # Validate the entire batch before adding anything to the live solver.
    rb = state.get('R_b_witnesses', [])
    full = state.get('full_span_witnesses', [])
    for w in rb:
        if (type(w) is not int or not 0 <= w < (1 << len(target.pn)) or
                any((w & u).bit_count() % 2 for u in target.u+[target.t])):
            raise ValueError('invalid R_b vector')
    for w in full:
        if type(w) is not int or not 0 <= w < (1 << (len(target.strip)+len(target.pn))):
            raise ValueError('invalid full-span vector')
    errors = []
    coords = set(target.strip+target.pn)
    old_piv = fs._elim_combos(model.old_vectors)[0]
    for row in state.get('distance_witnesses', []):
        support = tuple(sorted(ci.qk(q) for q in row['support']))
        if (row['basis'] not in ('X', 'Z') or not 0 < len(support) < minimum_distance or
                len(set(support)) != len(support) or not set(support) <= coords):
            raise ValueError('invalid short-error support')
        if row['basis'] == 'X':
            pn = sum(1 << target.pidx[q] for q in support if q in target.pidx)
            if fs._reduce(old_piv, pn)[0] == 0:
                raise ValueError('X vector is an input stabilizer')
        errors.append((row['basis'], support))
    counts = {'R_b': 0, 'full_span': 0, 'distance': 0}
    for w in rb:
        if w not in model.boolean.witnesses:
            model.boolean.add_witness(w); counts['R_b'] += 1
    for w in full:
        if w not in model.full_span_witnesses:
            model.add_full_span_witness(w); counts['full_span'] += 1
    seen = {(r['basis'], tuple(sorted(map(ci.qk, r['support'])))) for r in model.distance_witnesses}
    for basis, support in errors:
        if (basis, support) not in seen:
            model.add_distance_witness(basis, support)
            seen.add((basis, support)); counts['distance'] += 1
    return {'regenerated': counts, 'source_x_domain_digest': state.get('x_domain_digest'),
            'append_only_Z': append_only_z, 'target_Z_rows':len(target.a),
            'copied_solver_clauses': 0, 'copied_search_restrictions': 0,
            'physical_acceptance': False}
