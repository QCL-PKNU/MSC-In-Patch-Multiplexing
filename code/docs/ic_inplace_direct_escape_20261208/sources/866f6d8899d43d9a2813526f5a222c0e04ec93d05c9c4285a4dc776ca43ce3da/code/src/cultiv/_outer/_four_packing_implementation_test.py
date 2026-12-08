import itertools
import random

import pytest
import stim

from cultiv._outer import _four_packing as pack
from cultiv._outer import _packing as old


def test_all_lattice_translations_and_exhaustive_minimum():
    sparse = {'a': {(0, 0), (4, 0)}}
    # The historical nearest-neighbour-only test misses the second cell.
    assert not old.collisions(sparse, ((2, 0), (0, 1)))
    assert pack.lattice_collisions(sparse, (2, 1))[0]['cell_offset'] == [2, 0]
    assert pack.minimum_rectangular_lattice(sparse)['pitch'] == [3, 1]
    rng = random.Random(18)
    domain = list(itertools.product(range(-2, 3), repeat=2))
    for _ in range(20):
        units = {str(i): set(rng.sample(domain, 5)) for i in range(2)}
        u = set.union(*units.values())
        for px, py in itertools.product(range(1, 6), repeat=2):
            brute = any(u & {(x+dx*px, y+dy*py) for x, y in u}
                        for dx, dy in itertools.product(range(-4, 5), repeat=2) if dx or dy)
            assert bool(pack.lattice_collisions(units, (px, py))) == brute
        got = pack.minimum_rectangular_lattice(units)
        feasible = [(x*y, x, y) for x, y in itertools.product(range(1, 6), repeat=2)
                    if not pack.lattice_collisions(units, (x, y))]
        assert (got['area'], *got['pitch']) == min(feasible)
    assert not pack.lattice_collisions({'a': {(0, 0), (0.5, 0.5)}}, (1, 1))
    with pytest.raises(ValueError): pack.lattice_collisions({}, (1, 1))
    with pytest.raises(ValueError): pack.lattice_collisions({'a': {(0.1, 0)}}, (1, 1))


def test_parallel_circuit_records_controls_noise_and_coordinates():
    a = stim.Circuit('''
        R 0 1
        X 0
        M !0
        TICK
        CX rec[-1] 1
        M 1
        SHIFT_COORDS(2, 3)
        DETECTOR(1, 4) rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-1]
    ''')
    b = stim.Circuit('''
        RX 0
        Z_ERROR(0.125) 0
        TICK
        MX 0
        DETECTOR(7) rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-1]
    ''')
    units = {'a': {'circuit': a, 'positions': {0: (0, 0), 1: (1, 0)}},
             'b': {'circuit': b, 'positions': {0: (0, 0)}}}
    placements = {'a': {'translation': (0, 0), 'start_tick': 0},
                  'b': {'translation': (3, 0), 'start_tick': 0}}
    r = pack.pack_circuits(units, placements)
    assert r['record_maps'] == {'a': [0, 1], 'b': [2]}
    assert r['observable_maps'] == {'a': {0: 0}, 'b': {0: 1}}
    assert r['circuit'].get_detector_coordinates() == {0: [3, 7, 0], 1: [7, 0, 1]}
    dem = r['circuit'].detector_error_model()
    errors = [x for x in dem.flattened() if x.type == 'error']
    assert len(errors) == 1 and errors[0].args_copy() == [0.125]
    assert [str(t) for t in errors[0].targets_copy()] == ['D1', 'L1']
    # Move a noisy measurement between a producer and its record consumer.
    placements['a']['start_tick'] = 1
    r = pack.pack_circuits(units, placements)
    assert r['record_maps'] == {'a': [0, 2], 'b': [1]}
    assert any(i.name == 'CX' and i.targets_copy()[0] == stim.target_rec(-2) for i in r['circuit'])
    assert r['circuit'].detector_error_model().num_errors == 1
    placements['b']['translation'] = (1, 0)
    with pytest.raises(ValueError, match='collision'):
        pack.pack_circuits(units, placements)


def test_noise_padding_and_constant_records_are_not_dropped():
    c = stim.Circuit('R 0\nDEPOLARIZE1(0.001) 1\nMPAD 0 1\nM 0\nDETECTOR rec[-1]')
    u = {'circuit': c, 'positions': {0: (0, 0), 1: (0.5, 0.5)}, 'reserved': [(1, 0)]}
    assert pack.circuit_footprint(c, u['positions'], u['reserved']) == frozenset({(0, 0), (0.5, 0.5), (1, 0)})
    r = pack.pack_circuits({'a': u}, {'a': {'translation': (0, 0), 'start_tick': 2}})
    assert r['circuit'].num_measurements == 3
    assert r['record_maps']['a'] == [0, 1, 2]
    assert any(i.name == 'DEPOLARIZE1' for i in r['circuit'])
    with pytest.raises(ValueError, match='no position'):
        pack.circuit_footprint(c, {0: (0, 0)})
    with pytest.raises(ValueError, match='collision'):
        pack.pack_circuits({'a': u, 'b': u}, {
            'a': {'translation': (0, 0), 'start_tick': 0},
            'b': {'translation': (1, 0), 'start_tick': 100}})


def test_sweep_inputs_are_independent_and_reported():
    c = stim.Circuit('R 0\nCX sweep[0] 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]')
    units = {k: {'circuit': c, 'positions': {0: (0, 0)}} for k in ('a', 'b')}
    r = pack.pack_circuits(units, {
        'a': {'translation': (0, 0), 'start_tick': 0},
        'b': {'translation': (2, 0), 'start_tick': 1}})
    assert r['sweep_maps'] == {'a': {0: 0}, 'b': {0: 1}}
    # A sweep value is an input to the packed channel, not shared randomness.
    assert r['circuit'].num_sweep_bits == 2
    assert [t.value for i in r['circuit'] for t in i.targets_copy()
            if t.is_sweep_bit_target] == [0, 1]


def test_conditional_noise_chains_are_not_shared():
    c = stim.Circuit('R 0\nE(0.125) X0\nELSE_CORRELATED_ERROR(0.25) X0\nM 0\nDETECTOR rec[-1]')
    units = {k: {'circuit': c, 'positions': {0: (0, 0)}} for k in ('a', 'b')}
    placements = {k: {'translation': (2*i, 0), 'start_tick': 0} for i, k in enumerate(units)}
    r = pack.pack_circuits(units, placements)
    dem = r['circuit'].detector_error_model(approximate_disjoint_errors=True)
    # Stim's disjoint-error approximation is not the exact branch probability.
    # Compare each packed component to the unchanged single-unit DEM.
    reference = next(e.args_copy() for e in c.detector_error_model(
        approximate_disjoint_errors=True) if e.type == 'error')
    assert [(e.args_copy(), [str(t) for t in e.targets_copy()])
            for e in dem if e.type == 'error'] == [(reference, ['D0']), (reference, ['D1'])]
    units['a']['circuit'] = stim.Circuit('R 0\nE(0.125) X0\nTICK\nELSE_CORRELATED_ERROR(0.25) X0\nM 0')
    with pytest.raises(ValueError, match='chain crosses'):
        pack.pack_circuits(units, placements)


def test_cumulative_activation_does_not_release_finished_units():
    from cultiv._outer import _cost
    units = {
        'a': {'circuit': stim.Circuit('R 0\nTICK\nM 0'), 'positions': {0: (0, 0)},
              'reserved': [(1, 0)]},
        'b': {'circuit': stim.Circuit('RX 0\nTICK\nTICK\nMX 0'), 'positions': {0: (0, 0)}}}
    r = pack.pack_circuits(units, {
        'a': {'translation': (0, 0), 'start_tick': 0},
        'b': {'translation': (3, 0), 'start_tick': 1}})
    ledger = pack.activation_ledger(r)
    assert ledger['activated_per_layer'] == [1, 2, 2, 2]
    assert ledger['K'] == 7
    assert ledger['per_unit']['a']['K'] == 4
    assert ledger['per_unit']['a']['tail_K'] == 2
    assert ledger['per_unit']['b']['K'] == 3
    assert ledger['per_unit']['b']['tail_K'] == 0
    assert ledger['activated_per_layer'] == _cost.activation_counts(pack._layers(r['circuit']))


@pytest.mark.parametrize('d', [3, 5])
@pytest.mark.parametrize('boundary', ['read', 'open'])
def test_actual_internal_circuits_project_exactly(d, boundary):
    """Independent existing atomizer checks all operations, noise and records.

    Four full reference ICs, both noiseless and noisy, with staggered starts.
    This is a composition test; it does not certify an external logical seam.
    """
    from cultiv import _ic_internal_packing as ip

    refs, placements, padding = {}, {}, {}
    for corner in range(4):
        p = ip.paper_placement(d, corner)
        refs[str(corner)] = (ip.reference_read if boundary == 'read' else ip.reference_open)(
            p, noise_strength=0.001)
        placements[str(corner)] = {'translation': (100*corner, 0), 'start_tick': corner}
        padding[str(corner)] = [(q.real, q.imag) for q in ip.ic_support(p)['padding']]
    for variant in ('noiseless', 'noisy'):
        units = {}
        for name, ref in refs.items():
            raw = ref[variant]
            circuit = raw if isinstance(raw, stim.Circuit) else ip.as_circuit(raw)
            units[name] = {'circuit': circuit,
                           'positions': {q: (p.real, p.imag) for q, p in ref['pos_of'].items()},
                           'reserved': padding[name]}
        result = pack.pack_circuits(units, placements)
        packed = result['circuit']
        from cultiv._outer import _cost
        ledger = pack.activation_ledger(result)
        assert ledger['activated_per_layer'] == _cost.activation_counts(pack._layers(packed))
        assert ledger['K'] == sum(u['K'] for u in ledger['per_unit'].values())
        packed_positions = {q: complex(*p) for q, p in packed.get_final_qubit_coordinates().items()}
        atoms = ip.atomize(packed.flattened(), packed_positions)
        for owner, name in enumerate(sorted(units)):
            ref = refs[name]
            src = ip.atomize(units[name]['circuit'].flattened(), ref['pos_of'])
            rec_inv = {g: i for i, g in enumerate(result['record_maps'][name])}
            obs_inv = {g: i for i, g in result['observable_maps'][name].items()}
            det_inv = {g: i for i, g in enumerate(result['detector_maps'][name])}
            shift = complex(*placements[name]['translation'])
            positions = {complex(*p)+shift for p in units[name]['positions'].values()}
            got, want = [], []
            for tick, block in enumerate(atoms['blocks']):
                for atom in block:
                    if atom['k'] == 'det':
                        if atom['det'] not in det_inv:
                            continue
                        local = src['blocks'][tick-placements[name]['start_tick']]
                        original = next(a for a in local if a.get('det') == det_inv[atom['det']])
                        assert atom['args'][-1] == owner
                        dim = len(original['args'])
                        assert not any(atom['args'][dim:-1])
                        args = atom['args'][:dim]
                        payload = [atom['name'], args, tuple(rec_inv[r] for r in atom['recs'])]
                    elif atom['k'] == 'obs':
                        if int(atom['args'][0]) not in obs_inv:
                            continue
                        payload = [atom['name'], (obs_inv[int(atom['args'][0])],),
                                   tuple(rec_inv[r] for r in atom['recs'])]
                    else:
                        touched = set(atom['pos'])
                        if not touched & positions:
                            continue
                        assert touched <= positions, 'operation crosses two units'
                        targets = []
                        for t in atom['t']:
                            if t[0] == 'rec':
                                targets.append(('rec', rec_inv[t[1]]))
                            else:
                                targets.append((t[0], t[1]-shift.real, t[2]-shift.imag, t[3]))
                        payload = [atom['name'], atom['args'], tuple(targets)]
                        if atom['meas'] is not None:
                            assert atom['meas'] in rec_inv
                    got.append((tick-placements[name]['start_tick'], payload))
            for tick, block in enumerate(src['blocks']):
                for atom in block:
                    payload = [atom['name'], atom['args'],
                               atom['recs'] if atom['k'] in ('det', 'obs') else atom['t']]
                    want.append((tick, payload))
            assert got == want
            assert len(result['record_maps'][name]) == src['n_meas']
            assert len(result['detector_maps'][name]) == src['n_det']
