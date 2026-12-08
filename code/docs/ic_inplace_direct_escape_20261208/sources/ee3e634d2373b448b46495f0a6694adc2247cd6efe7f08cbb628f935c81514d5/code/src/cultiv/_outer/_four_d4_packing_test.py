"""Physical D4 round packing; full production acceptance remains separate."""

import hashlib
import json
import os
from pathlib import Path
import pytest

from cultiv import _ic_internal_packing as ip
from cultiv._outer import _metrics, _cost
from cultiv._outer import _four_d4_candidate as candidate
from cultiv._outer import _four_d4_realisation as realisation
from cultiv._outer import _four_packing as packing
from cultiv._outer import _four_seam as fs


def check_projection(units, placements, packed):
    circuit = packed['circuit']
    positions = {q: complex(*p) for q, p in circuit.get_final_qubit_coordinates().items()}
    atoms = ip.atomize(circuit.flattened(), positions)
    counts = {}
    for owner, name in enumerate(sorted(units)):
        source = units[name]
        src = ip.atomize(source['circuit'].flattened(), {q: complex(*p) for q, p in source['positions'].items()})
        inv = {r: i for i, r in enumerate(packed['record_maps'][name])}
        det = {r: i for i, r in enumerate(packed['detector_maps'][name])}
        obs = {r: i for i, r in packed['observable_maps'][name].items()}
        shift = complex(*placements[name]['translation'])
        owned = {complex(*p)+shift for p in source['positions'].values()}
        start = placements[name]['start_tick']
        got, want = [], []
        for tick, block in enumerate(atoms['blocks']):
            for atom in block:
                if atom['k'] == 'det':
                    if atom['det'] not in det: continue
                    original = next(a for a in src['blocks'][tick-start] if a.get('det') == det[atom['det']])
                    dim = len(original['args'])
                    assert atom['args'][-1] == owner and not any(atom['args'][dim:-1])
                    payload = [atom['name'], atom['args'][:dim], tuple(inv[r] for r in atom['recs'])]
                elif atom['k'] == 'obs':
                    if int(atom['args'][0]) not in obs: continue
                    payload = [atom['name'], (obs[int(atom['args'][0])],), tuple(inv[r] for r in atom['recs'])]
                else:
                    touched = set(atom['pos'])
                    if not touched & owned: continue
                    assert touched <= owned, 'physical operation crosses units'
                    targets = tuple(('rec', inv[t[1]]) if t[0] == 'rec' else
                                    (t[0], t[1]-shift.real, t[2]-shift.imag, t[3]) for t in atom['t'])
                    payload = [atom['name'], atom['args'], targets]
                    if atom['meas'] is not None: assert atom['meas'] in inv
                got.append((tick-start, payload))
        for tick, block in enumerate(src['blocks']):
            want.extend((tick, [a['name'], a['args'], a['recs'] if a['k'] in ('det', 'obs') else a['t']]) for a in block)
        assert got == want
        assert len(inv) == src['n_meas'] and len(det) == src['n_det']
        counts[name] = {'atoms': len(want), 'records': src['n_meas'], 'detectors': src['n_det']}
    assert sum(row['atoms'] for row in counts.values()) == sum(map(len, atoms['blocks'])), 'unowned packed operation'
    return counts


def test_four_actual_d4_rounds_pack_with_reserved_neighbours(tmp_path):
    units, digests = {}, {}
    reserved = set()
    reservation = fs._cached_reservation(3)
    # The reservation is identical for all four corners; compute it once.
    for s in fs.SIDE_ORDER:
        for colour in ('A', 'B'):
            neighbour = fs.layout_neighbour(3, s, f'g3o0k{colour}', reservation)
            if neighbour['status'] == 'valid':
                reserved.update(neighbour['n'].data)
                reserved.update(t.measure for t in neighbour['n'].tiles if t.measure is not None)
    for c, side, colour in [(0, 'W', 'B'), (1, 'N', 'A'), (2, 'N', 'B'), (3, 'S', 'A')]:
        cand = f'g3o0k{colour}'
        source = Path(__file__).resolve().parents[3] / f'docs/outer/d4_d3c{c}{side}_{cand}_distance_candidate_20261118.json'
        built = candidate.rebuild(source, d=3, c=c, side=side, cand=cand)
        actual = realisation.realise(built, full_instrument=False)
        assert actual['hardware']['ok']
        # Both currently tested neighbour colourings are reserved. This does
        # not assert a common stabilizer layout or full production adoption.
        units[str(c)] = {'circuit': actual['rc']['circuit'], 'positions': actual['rc']['i2k'], 'reserved': reserved}
        digests[str(c)] = actual['digest']
    footprints = {name: packing.circuit_footprint(u['circuit'], u['positions'], u['reserved']) for name, u in units.items()}
    lattice = packing.minimum_rectangular_lattice(footprints)
    px, py = lattice['pitch']
    placement = {str(c): {'translation': (px*(c % 2), py*(c // 2)), 'start_tick': (0, 3, 7, 10)[c]} for c in range(4)}
    packed = packing.pack_circuits(units, placement)
    counts = check_projection(units, placement, packed)
    ledger = packing.activation_ledger(packed)
    assert ledger['activated_per_layer'] == _cost.activation_counts(packing._layers(packed['circuit']))
    assert ledger['K'] == sum(v['K'] for v in ledger['per_unit'].values())
    bad = dict(placement, **{'1': dict(placement['0'])})
    with pytest.raises(ValueError, match='collision'):
        packing.pack_circuits(units, bad)
    tampered = dict(packed, circuit=packed['circuit'].copy())
    extra = tampered['circuit'].num_qubits
    tampered['circuit'].append('QUBIT_COORDS', [extra], [1000000, 1000000])
    tampered['circuit'].append('X', [extra])
    with pytest.raises(AssertionError, match='unowned packed operation'):
        check_projection(units, placement, tampered)
    report = {'scope': 'actual individual D4 rounds with four-neighbour geometric reservation; not full production packing',
              'physical_acceptance': False, 'common_layout_accepted': False, 'round_digests': digests,
              'lattice': lattice, 'placement': placement, 'independent_atom_projection': counts,
              'packed_sha256': hashlib.sha256(str(packed['circuit']).encode()).hexdigest(),
              'n_qubits': packed['circuit'].num_qubits, 'n_records': packed['circuit'].num_measurements,
              'activation_K': ledger['K'], 'collision_negative_rejected': True,
              'unowned_operation_negative_rejected': True}
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    (folder / 'd4_individual_round_packing.json').write_text(json.dumps(report, indent=2)+'\n')
    _metrics.record('four_d4_round_packing_mismatch_count', 'd4_individual_round_packing', [], report)
