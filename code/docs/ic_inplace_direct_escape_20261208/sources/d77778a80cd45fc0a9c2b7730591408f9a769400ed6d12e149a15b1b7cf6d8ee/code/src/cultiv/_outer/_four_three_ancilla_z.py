"""Approved X/Z three-ancilla diagnostic domain; never production adoption.

Original D4 rows stay an exact prefix. The manifest binds resource centres and
primitive paths as well as Pauli rows: the legacy domain digest alone does not.
"""
import hashlib
import json
from pathlib import Path
from cultiv._construction import _common_interface as ci
from cultiv._outer import _four_seam as fs, _four_three_ancilla as three, _four_d4 as d4

SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def manifest_digest(dom):
    return ci._sha(json.dumps({
        'domain': fs.domain_digest(dom), 'centres': dom['centres_of'],
        'start': dom['three_z_start'], 'base': dom['three_z_base_digest'],
        'Z': [(p.path, p.supports) for p in dom['three_z_primitives']],
        'X': [(p.path, p.supports) for p in dom['three_primitives']],
        'inputs': [ci.code_json(dom[k]) for k in ('pw', 'nw')],
        'sites': {k: sorted(dom[k]) for k in ('strip','anc','region','pdata','ndata')},
    }, sort_keys=True))


def augment_z(dom, primitives):
    if 'three_z_start' in dom or dom.get('three_ancilla_diagnostic') is not True:
        raise ValueError('unextended three-ancilla diagnostic domain required')
    if dom['capacity'] != 4:
        raise ValueError('approved capacity4 diagnostic required')
    primitives = tuple(sorted(set(primitives), key=lambda p: (p.path, p.supports)))
    region = set(dom['region']) | set(dom['pdata']) | set(dom['ndata'])
    live = set(dom['pdata']) | set(dom['ndata'])
    for p in primitives:
        if not isinstance(p, three.Primitive):
            raise ValueError('declared three-ancilla primitive required')
        p.validate(strip=dom['strip'], region=region, live_data=live)
        if not p.ancillas <= set(dom['anc']):
            raise ValueError('undeclared Z ancilla site')
    out = dict(dom, zc=list(dom['zc']) + [ci.Tile(ci.pauli((q,'Z') for q in p.support), p.measure)
                                        for p in primitives],
               centres_of=list(dom['centres_of']) + [tuple(sorted(p.ancillas)) for p in primitives],
               three_z_start=len(dom['zc']), three_z_primitives=primitives,
               three_z_base_digest=fs.domain_digest(dom), three_z_diagnostic=True)
    out['three_z_manifest_digest'] = manifest_digest(out)
    validate_domain(out)
    return out


def validate_domain(dom):
    if dom.get('three_z_diagnostic') is not True or dom.get('three_ancilla_diagnostic') is not True:
        raise ValueError('three-ancilla Z diagnostic marker required')
    start = dom['three_z_start']
    if (type(start) is not int or start != dom['d4_start']+len(dom['d4_primitives'])
            or len(dom['zc']) != start+len(dom['three_z_primitives'])
            or len(dom['centres_of']) != len(dom['zc']) or dom['capacity'] != 4):
        raise ValueError('invalid Z domain boundaries or capacity')
    base = dict(dom, zc=dom['zc'][:start], centres_of=dom['centres_of'][:start])
    if fs.domain_digest(base) != dom['three_z_base_digest']:
        raise ValueError('original Z prefix changed')
    if manifest_digest(dom) != dom['three_z_manifest_digest']:
        raise ValueError('Z diagnostic manifest binding differs')
    live = set(dom['pdata']) | set(dom['ndata'])
    region = set(dom['region']) | live
    for j, p in enumerate(dom['three_z_primitives'], start):
        p.validate(strip=dom['strip'],region=region,live_data=live)
        if (dom['zc'][j] != ci.Tile(ci.pauli((q,'Z') for q in p.support),p.measure)
                or tuple(dom['centres_of'][j]) != tuple(sorted(p.ancillas))
                or not p.ancillas <= set(dom['anc'])):
            raise ValueError('Z row does not match declared primitive and resources')


def validate_selected(dom, selected, *, live_data=None, circuits=False):
    validate_domain(dom)
    if len(set(selected)) != len(selected) or any(type(j) is not int or not 0 <= j < len(dom['zc']) for j in selected):
        raise ValueError('invalid selected Z indices')
    strip = fs.used_strip(dom, [dom['zc'][j] for j in selected])
    live = set(dom['pdata']) | set(dom['ndata']) | set(strip)
    if live_data is not None and set(live_data) != live:
        raise ValueError('selected Z live data differs from exact algebra')
    loads = {}
    out = []
    for j in selected:
        centres = dom['centres_of'][j]
        if set(centres) & live:
            raise ValueError('Z ancilla resets live data')
        for q in centres:
            loads[q] = loads.get(q,0)+1
        if j < dom['three_z_start']:
            tile = dom['zc'][j]
            if tile.basis != 'Z' or not tile.support <= live:
                raise ValueError('original Z row is not an active CSS check')
            if j < dom['d4_start']:
                if (tuple(centres) != (fs._k(tile.measure),)
                        or any(not d4.adjacent(tile.measure,q) for q in tile.support)):
                    raise ValueError('original single Z physical mapping differs')
            else:
                original = dom['d4_primitives'][j-dom['d4_start']]
                if (tile.support != original.support or tile.measure != original.a_a
                        or tuple(centres) != tuple(sorted(original.ancillas))):
                    raise ValueError('original D4 Z physical mapping differs')
                original.validate(strip=strip,region=set(dom['region']) | live,live_data=live)
            continue
        p = dom['three_z_primitives'][j-dom['three_z_start']]
        args = dict(strip=strip,region=set(dom['region']) | live,live_data=live)
        p.validate(**args)
        row = {'index':j,'path':p.path,'supports':p.supports,'centres':centres}
        if circuits:
            built = p.circuit(basis='Z', **args)
            exact = three.verify_primitive(built)
            if not exact['ok']:
                raise ValueError('Z primitive signed instrument failed')
            row.update(instrument=exact,layers=built['circuit'].num_ticks,
                       measurements=built['circuit'].num_measurements)
        out.append(row)
    if any(n > (dom['capacity'] if q in set(dom['anc']) else 1) for q,n in loads.items()):
        raise ValueError('selected Z capacity exceeded')
    return {'selected_three_Z':out,'manifest_digest':dom['three_z_manifest_digest'],
            'physical_acceptance':False,'adoption_authorized':False}
