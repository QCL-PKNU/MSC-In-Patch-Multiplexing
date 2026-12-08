"""Build a diagnosis-only two/three-ancilla merged round from the existing native production adapter.

Only unchanged/deformed native checks enter the base round. Extra single-
centre and two-centre checks are reset and measured in serial blocks. The
frozen hardware oracle checks the complete result on arbitrary data input.
"""

import copy

from cultiv._construction import _common_interface as ci
from cultiv._outer import _four_three_ancilla_round as round4
from cultiv._outer import _four_three_ancilla_z as zdomain
from cultiv._outer import _four_d4 as d4
from cultiv._outer import _four_geometry as fg
from cultiv._outer import _four_interface as fi
from cultiv._outer import _four_seam as fs


def native_rows(built, base_code):
    dom = built['dom']
    rows = fi.frame_rows(dom['prior'], dom['p0'], dom['h_eff'], base_code)
    swap = lambda pauli: ci.pauli((q, {'X': 'Z', 'Z': 'X', 'Y': 'Y'}[b]) for q, b in pauli) if dom['h_eff'] else pauli
    for row in dom['prior']:
        if row['kind'] not in ('measured', 'tracking'):
            continue
        old = swap(row['output'])
        for chosen in built['xrows']:
            if chosen['kind'] != 'deformed_native' or not set(old) < set(chosen['tile'].pauli):
                continue
            extra = set(chosen['tile'].pauli)-set(old)
            if not all(q in built['strip'] for q, b in extra):
                continue
            rows.append({'kind': row['kind'], 'input': swap(row['input']), 'output': chosen['tile'].pauli,
                         'added': list(swap(ci.pauli(row['added'])))+sorted(extra)})
    return rows


def append_singles(base, tiles):
    out = copy.deepcopy(base)
    keys = [out['i2k'][i] for i in range(len(out['i2k']))]
    for op, tile in enumerate(tiles):
        if any(not d4.adjacent(tile.measure, q) for q, _ in tile.pauli):
            # Use the coordinate-only unit-diagonal predicate, not a native
            # edge exception, for these new single-centre primitives.
            raise ValueError('new single-centre check has a nonlocal edge')
        code = ci.Code('D4_extra_single', tuple(q for q, _ in tile.pauli), (tile,), None, None)
        block, records = fs.primitive_round(code, keys)
        if records != [tile]:
            raise ValueError('unexpected primitive record producer')
        offset = out['circuit'].num_measurements
        out['circuit'] += block
        out['primitives'].append({'tile': tile.pauli, 'ancilla': fs._k(tile.measure),
                                  'record': offset, 'op_id': f'D4_single/{op}'})
    out.update(k2i={q: i for i, q in enumerate(keys)}, i2k=dict(enumerate(keys)))
    return out


def realise(built, *, full_instrument=True):
    from cultiv import _packed_contract as pc
    dom, code = built['dom'], built['code']
    zdomain.validate_selected(dom,built['selected'],live_data=code.data,circuits=True)
    # A kept mixed-class native check can lose its original superdense partner
    # during the merge. Preserve the SAME Pauli using the approved V-rev gates
    # on an actual production pair, instead of the native adapter's nonlocal
    # single-centre fallback. No new seam-domain row is introduced here.
    retained = []
    prod_edges = pc.winner_round_edges(dom['d'], dom['c'])
    native_x = [r['tile'] for r in built['xrows'] if r['kind'] == 'deformed_native']
    native_history = []
    def find_pair(tile):
        sa = tuple(q for q, _ in tile.pauli if int(2*q[0]) % 2 == 0)
        sb = tuple(q for q, _ in tile.pauli if int(2*q[0]) % 2 == 1)
        options = []
        for edge in prod_edges:
            if len(edge) != 2:
                continue
            points = sorted(edge)
            if not d4.adjacent(*points) or set(points) & set(code.data):
                continue
            ab = next((q for q in points if int(2*q[0]) % 2), None)
            aa = next((q for q in points if int(2*q[0]) % 2 == 0), None)
            if ab is None or aa is None or not sa or not sb:
                continue
            if all(d4.adjacent(q, ab) for q in sa) and all(d4.adjacent(q, aa) for q in sb):
                options.append(d4.Primitive(ab, aa, sa, sb))
        if not options:
            return None
        return sorted(options, key=lambda p: (p.a_b, p.a_a))[0]
    while True:
        retained_tiles = {t for _, _, t in retained}
        base_code = ci.Code('D4_native_base', code.data,
                            tuple(t for t in built['fixed_z']+built['fixed_x']+native_x if t not in retained_tiles),
                            code.logical_x, code.logical_z)
        extension = native_rows(built, base_code)
        base_gp = {'code': base_code, 'extension': extension, 'h_frame': dom['h_eff']}
        native = fg.realise(dom['d'], dom['c'], base_gp)
        native_history.append({k: native.get(k) for k in ('ok', 'problems', 'bad_edge_examples', 'digest')})
        if native.get('ok'):
            break
        bad_sites = {ci.qk(q) for edge in native.get('bad_edge_examples', []) for q in edge}
        failed = [t for t in built['fixed_z']+built['fixed_x'] if t not in retained_tiles
                  and t.measure is not None and fs._k(t.measure) in bad_sites
                  and any(not d4.adjacent(t.measure, q) for q, _ in t.pauli)]
        if not failed:
            return {'ok': False, 'stage': 'native_base', 'native': native,
                    'native_history': native_history, 'physical_acceptance': False}
        for tile in failed:
            primitive = find_pair(tile)
            if primitive is None:
                return {'ok': False, 'stage': 'retained_native_pair',
                        'reason': 'no existing production pair realizes the failing retained check',
                        'tile': ci.pj(tile.pauli), 'native_history': native_history, 'physical_acceptance': False}
            retained.append((primitive, tile.basis, tile))
    retained_tiles = {t for _, _, t in retained}
    loads = {}
    def consume(centres):
        for q in centres:
            loads[q] = loads.get(q, 0)+1
    for tile in built['fixed_z']+built['fixed_x']:
        if tile not in retained_tiles and tile.measure is not None:
            consume((fs._k(tile.measure),))
    for p, _, _ in retained:
        consume(p.ancillas)
    for j in built['selected']:
        consume(dom['centres_of'][j])
    for row in built['xrows']:
        consume(row['centres'])
    bad_loads = [[q, count] for q, count in sorted(loads.items())
                 if count > (dom['capacity'] if q in set(dom['anc']) else 1)]
    if bad_loads:
        return {'ok': False, 'stage': 'retained_native_capacity', 'overloaded_sites': bad_loads,
                'physical_acceptance': False}
    rebuilt = fs.tcms_round_circuit(dom['d'], dom['c'], base_gp, native)
    if not rebuilt['ok']:
        return {'ok': False, 'stage': 'native_rebuild', 'reason': rebuilt.get('reason'), 'physical_acceptance': False}
    singles = [dom['zc'][j] for j in built['selected'] if j < dom['d4_start']]
    singles += [r['tile'] for r in built['xrows'] if r['kind'] == 'single']
    base = append_singles(rebuilt['rc'], singles)
    checks = [(dom['d4_primitives'][j-dom['d4_start']], 'Z') for j in built['selected'] if dom['d4_start'] <= j < dom['three_z_start']]
    checks += [(dom['three_z_primitives'][j-dom['three_z_start']], 'Z')
               for j in built['selected'] if j >= dom['three_z_start']]
    checks += [(r['primitive'], 'X') for r in built['xrows'] if r['kind'] in ('D4','three_ancilla_diagnostic')]
    composite = round4.compose_round(base, checks, data=code.data, strip=built['strip'],
                                     region=set(dom['region']) | set(dom['pdata']) | set(dom['ndata']),
                                     retained_checks=retained, retained_codes=(dom['pw'], dom['nw']))
    full_gp = dict(base_gp, code=code)
    hardware = fg.realisation(dom['d'], dom['c'], full_gp, rc=composite)
    instrument = round4.compare_to_ideal(base, composite, data=code.data) if hardware['ok'] and full_instrument else None
    return {'ok': bool(hardware['ok'] and (instrument or {}).get('ok')), 'stage': 'full_round',
            'hardware': hardware, 'instrument': instrument,
            'native_digest': native['digest'], 'digest': ci._sha(str(composite['circuit'])),
            'n_single_blocks': len(singles), 'n_d4_blocks': len(checks),
            'n_retained_native_pairs': len(retained),
            'native_history': native_history,
            'rc': composite, 'physical_acceptance': False}
