"""Diagnosis-only extension of the exact D4 local judge for three ancillas.

The original D4 localizer is untouched. Extra checks are declared and validated
against the approved three-site geometry; group, capacity and split stay exact.
"""

import itertools
import hashlib
from pathlib import Path

from cultiv._construction import _common_interface as ci
from cultiv._outer import _four_d4 as d4
from cultiv._outer import _four_three_ancilla as three
from cultiv._outer import _four_d4_algebra as algebra
from cultiv._outer import _four_d4_sat as sat
from cultiv._outer import _four_interface as fi
from cultiv._outer import _four_seam as fs

SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def certify_selected(dom, selected, xrows, ar):
    """Check a joint solver's concrete X rows exactly; no second SAT search."""
    if dom.get('three_ancilla_diagnostic') is not True:
        raise ValueError('three-ancilla diagnosis marker required')
    if dom.get('three_z_diagnostic'):
        from cultiv._outer._four_three_ancilla_z import validate_selected
        validate_selected(dom, selected, live_data=ar['code'].data)
    data = set(ar['code'].data)
    ordered = sorted(data)
    idx = {q: i for i, q in enumerate(ordered)}
    mask = lambda t: sum(1 << idx[q] for q, _ in t.pauli)
    target = [mask(t) for t in ar['code'].tiles if t.basis == 'X']
    target_piv, _ = fs._elim_combos(target)
    deformed = dict(ar['deformations'])
    fixed_x = [t for code in (dom['pw'], dom['nw']) for t in code.tiles
               if t.basis == 'X' and t not in deformed]
    fixed_z = [t for code in (dom['pw'], dom['nw']) for t in code.tiles if t.basis == 'Z']
    if not set(fixed_x) <= {r['tile'] for r in xrows}:
        raise ValueError('joint X selection drops a kept input check')
    singles = set(dom['xc'])
    d4_keys = {(p.support, tuple(sorted(p.ancillas))) for p in dom['d4_primitives']}
    strip = fs.used_strip(dom, [dom['zc'][j] for j in selected])
    for row in xrows:
        if not row['tile'].support <= data or set(row['centres']) & data:
            raise ValueError('joint X selection violates active data/ancilla roles')
        if row['tile'].basis != 'X' or fs._reduce(target_piv, mask(row['tile']))[0]:
            raise ValueError('joint X selection measures outside the exact final X group')
        tile, kind = row['tile'], row['kind']
        if kind == 'unchanged':
            valid = tile in fixed_x and row['centres'] == (() if tile.measure is None else (fs._k(tile.measure),))
        elif kind == 'single':
            valid = tile in singles and row['centres'] == (fs._k(tile.measure),)
        elif kind == 'D4':
            valid = ((tile.support, tuple(sorted(row['centres']))) in d4_keys
                     and tile.measure in row['centres'] and int(2*tile.measure[0]) % 2 == 0)
        elif kind == 'three_ancilla_diagnostic':
            primitive = row.get('primitive')
            valid = isinstance(primitive, three.Primitive) and primitive in dom['three_primitives']
            if valid:
                primitive.validate(strip=strip, region=set(dom['region']) | set(dom['pdata']) | set(dom['ndata']),
                                   live_data=data)
                valid = (tile.support == primitive.support and tile.measure == primitive.measure
                         and tuple(sorted(row['centres'])) == tuple(sorted(primitive.ancillas)))
        elif kind == 'deformed_native':
            valid = row['centres'] == (fs._k(tile.measure),) and any(
                old.measure == tile.measure and set(old.pauli) < set(tile.pauli)
                and all(q in strip and q in fs._diag(tile.measure) for q, _ in set(tile.pauli)-set(old.pauli))
                for old in deformed)
        else:
            valid = False
        if not valid:
            raise ValueError('joint X selection is not a declared local check')
    # K remains fixed. Drop only redundant added generators, preserving the
    # measured group and reducing load; no locality or distance is weakened.
    chosen = []
    span, _ = fs._elim_combos([mask(t) for t in fixed_x])
    for row in sorted(xrows, key=lambda r: (len(r['tile'].pauli), r['kind'], r['tile'].pauli, r['centres'])):
        v, _ = fs._reduce(span, mask(row['tile']))
        if v:
            span[v.bit_length()-1] = (v, 0)
            chosen.append(row)
    if len(span) != len(target_piv):
        raise ValueError('joint X selection fails exact full-span check')
    loads = {}
    for tile in fixed_x+fixed_z:
        if tile.measure is not None:
            q = fs._k(tile.measure)
            loads[q] = loads.get(q, 0)+1
    for centres in [dom['centres_of'][j] for j in selected]+[r['centres'] for r in chosen]:
        for q in centres:
            loads[q] = loads.get(q, 0)+1
    if any(q in data or v > (dom['capacity'] if q in set(dom['anc']) else 1) for q, v in loads.items()):
        raise ValueError('joint X/Z selection violates exact capacity')
    code = ci.Code('D4_local', tuple(ordered), tuple(fixed_z+[dom['zc'][j] for j in selected]+fixed_x+[r['tile'] for r in chosen]),
                   ar['code'].logical_x, ar['code'].logical_z)
    split = fs.split_check(code, dom['pw'], dom['nw'], strip, ar['deformations'])
    if not fi.same_group(code, ar['code']) or not split['restored']:
        raise ValueError('joint local code changes the group or split restoration')
    return {'ok': True, 'status': 'local_generators_found', 'verification': 'exact concrete joint selection',
            'dim_x': len(target_piv), 'rank_local': len(span), 'same_group': True, 'split': split,
            'code': code, 'selected_x': chosen, 'fixed_x': fixed_x, 'algebra': ar, 'strip': strip,
            'physical_acceptance': False}


def localise(dom, selected, *, timeout_seconds=30, iterations=100):
    znew = [dom['zc'][j] for j in selected]
    strip = fs.used_strip(dom, znew)
    ar = algebra.tcms_algebra(dom['pw'], dom['nw'], strip, znew)
    if not ar.get('direct_decision') or not ar.get('l1_agrees'):
        return {'ok': False, 'status': 'invalid_algebra'}
    if dom.get('three_ancilla_diagnostic') is not True:
        raise ValueError('three-ancilla diagnosis marker required')
    if dom.get('three_z_diagnostic'):
        from cultiv._outer._four_three_ancilla_z import validate_selected
        validate_selected(dom, selected, live_data=ar['code'].data)
    data = set(ar['code'].data)
    ordered = sorted(data)
    index = {q: i for i, q in enumerate(ordered)}
    mask = lambda tile: sum(1 << index[q] for q, _ in tile.pauli)
    target = [mask(t) for t in ar['code'].tiles if t.basis == 'X']
    piv, _ = fs._elim_combos(target)
    zrows = [mask(t) for t in ar['code'].tiles if t.basis == 'Z']
    deformed = dict(ar['deformations'])
    fixed = [t for code in (dom['pw'], dom['nw']) for t in code.tiles
             if t.basis == 'X' and t not in deformed]
    fixed_z = [t for code in (dom['pw'], dom['nw']) for t in code.tiles if t.basis == 'Z']
    loads = {}
    for tile in fixed + fixed_z:
        if tile.measure is not None:
            q = fs._k(tile.measure)
            loads[q] = loads.get(q, 0)+1
    for j in selected:
        for q in dom['centres_of'][j]:
            loads[q] = loads.get(q, 0)+1
    capacity = lambda q: dom['capacity'] if q in set(dom['anc']) else 1
    if any(v > capacity(q) or q in data for q, v in loads.items()):
        return {'ok': False, 'status': 'fixed_ancilla_conflict', 'loads': [[q, v] for q, v in loads.items()
                if v > capacity(q) or q in data]}
    candidates, identities = [], set()
    def add(tile, centres, primitive=None, kind='single'):
        centres = tuple(sorted(centres))
        identity = (tile.pauli, centres)
        if identity in identities or not all(q in data for q, _ in tile.pauli):
            return
        if set(centres) & data or any(loads.get(q, 0) >= capacity(q) for q in centres):
            return
        v = mask(tile)
        if not v or any((v & z).bit_count() % 2 for z in zrows) or fs._reduce(piv, v)[0]:
            return
        if not any(q in set(strip) for q, _ in tile.pauli):
            return  # Additional P/N-only measurements are not split-restoring.
        identities.add(identity)
        candidates.append({'tile': tile, 'centres': centres, 'primitive': primitive, 'kind': kind, 'vector': v})
    for tile in dom['xc']:
        add(tile, (fs._k(tile.measure),))
    for primitive in dom['d4_primitives']:
        add(ci.Tile(ci.pauli((q, 'X') for q in primitive.support), primitive.a_a),
            primitive.ancillas, primitive, 'D4')
    for primitive in dom['three_primitives']:
        add(ci.Tile(ci.pauli((q, 'X') for q in primitive.support), primitive.measure),
            primitive.ancillas, primitive, 'three_ancilla_diagnostic')
    # Deform existing X checks in place when a single native centre suffices.
    for old in deformed:
        if old.measure is None:
            continue
        centre = fs._k(old.measure)
        neighbours = sorted(set(fs._diag(centre)) & set(strip))
        for bits in itertools.product((False, True), repeat=len(neighbours)):
            support = list(old.pauli) + [(q, 'X') for q, take in zip(neighbours, bits) if take]
            add(ci.Tile(ci.pauli(support), old.measure), (centre,), kind='deformed_native')
    fixed_vectors = [mask(t) for t in fixed]
    full = fixed_vectors + [c['vector'] for c in candidates]
    full_piv, _ = fs._elim_combos(full)
    report = {'ok': False, 'dim_x': len(piv), 'rank_all_local': len(full_piv),
              'n_candidates': len(candidates), 'n_d4_candidates': sum(c['kind'] == 'D4' for c in candidates),
              'n_three_candidates': sum(c['kind'] == 'three_ancilla_diagnostic' for c in candidates),
              'n_fixed': len(fixed), 'physical_acceptance': False}
    missing = next((v for v in target if fs._reduce(full_piv, v)[0]), None)
    if missing is not None:
        witness = fs.solve_gf2(full+[missing], 1 << len(full), len(data))
        assert witness is not None and all(not ((witness & v).bit_count() % 2) for v in full)
        assert (witness & missing).bit_count() % 2
        return dict(report, status='local_span_obstruction', missing_x_rank=len(piv)-len(full_piv),
                    witness={'annihilator': witness, 'target_row': missing,
                             'coordinates': ordered, 'candidate_count': len(candidates)})
    z3 = sat.solver_module()
    ctx = z3.Context()
    solver = z3.Solver(ctx=ctx)
    variables = [z3.Bool(f'x{i}', ctx) for i in range(len(candidates))]
    for q in {q for c in candidates for q in c['centres']}:
        users = [variables[i] for i, c in enumerate(candidates) if q in c['centres']]
        solver.add(z3.PbLe([(x, 1) for x in users], capacity(q)-loads.get(q, 0)))
    for step in range(iterations):
        solver.set(timeout=int(timeout_seconds*1000))
        answer = solver.check()
        if answer != z3.sat:
            return dict(report, status='solver_unsat_unverified' if answer == z3.unsat else 'unresolved',
                        iterations=step+1)
        model = solver.model()
        chosen = [c for v, c in zip(variables, candidates) if z3.is_true(model.eval(v, model_completion=True))]
        span = fixed_vectors+[c['vector'] for c in chosen]
        span_piv, _ = fs._elim_combos(span)
        missing = next((v for v in target if fs._reduce(span_piv, v)[0]), None)
        if missing is None:
            tiles = fixed_z+znew+fixed+[c['tile'] for c in chosen]
            code = ci.Code('D4_local', tuple(ordered), tuple(tiles), ar['code'].logical_x, ar['code'].logical_z)
            split = fs.split_check(code, dom['pw'], dom['nw'], strip, ar['deformations'])
            same = fi.same_group(code, ar['code'])
            assert same and split['restored']
            used_loads = dict(loads)
            for c in chosen:
                for q in c['centres']:
                    used_loads[q] = used_loads.get(q, 0)+1
            assert all(v <= capacity(q) and q not in data for q, v in used_loads.items())
            return dict(report, ok=True, status='local_generators_found', same_group=same,
                        split=split, rank_local=len(span_piv), iterations=step+1,
                        code=code, selected_x=chosen, fixed_x=fixed, algebra=ar, strip=strip)
        witness = fs.solve_gf2(span+[missing], 1 << len(span), len(data))
        assert witness is not None
        eligible = [variables[i] for i, c in enumerate(candidates) if (c['vector'] & witness).bit_count() % 2]
        assert eligible
        solver.add(z3.Or(*eligible))
    return dict(report, status='unresolved', iterations=iterations)
