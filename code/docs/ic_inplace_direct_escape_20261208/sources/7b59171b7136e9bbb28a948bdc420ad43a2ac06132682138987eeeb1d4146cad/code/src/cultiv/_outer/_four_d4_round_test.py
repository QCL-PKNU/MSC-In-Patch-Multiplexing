import copy
import pytest
import stim

from cultiv._construction import _common_interface as ci
from cultiv._outer import _four_d4 as d4
from cultiv._outer import _four_d4_round as round4
from cultiv._outer import _four_geometry as fg
from cultiv._outer import _four_seam as fs
from cultiv._outer import _metrics
from cultiv._outer import _four_d4_realisation as realisation4
from cultiv._outer._boundary_frame_instrument import SignedSpan


def test_single_block_record_producer_and_signed_flows():
    tile = ci.Tile(ci.pauli([((0, 0), 'Z'), ((1, 1), 'Z')]), (.5, .5))
    base = {'circuit': stim.Circuit(), 'i2k': {0: (0, 0), 1: (1, 1)},
            'k2i': {(0, 0): 0, (1, 1): 1}, 'primitives': []}
    composed = realisation4.append_singles(base, [tile])
    assert composed['circuit'].num_measurements == 1
    assert composed['primitives'][0]['record'] == 0
    assert composed['primitives'][0]['tile'] == tile.pauli
    flows = fs.flow_space(composed['circuit'])
    assert flows['status'] == 'complete'
    for path in ('flows', 'stim_flows'):
        span = SignedSpan(flows[path], 3)
        for flow in [(0, 3, 0, 0, 1, 0), (0, 0, 0, 3, 1, 0), (3, 0, 3, 0, 0, 0)]:
            assert span.member(flow) == 'signed'


def test_retained_native_check_is_bound_to_original_code():
    primitive = d4.Primitive((.5, .5), (0, 0), ((0, 1),), ((-.5, -.5),))
    tile = ci.Tile(ci.pauli((q, 'Z') for q in primitive.support), primitive.a_b)
    code = ci.Code('original_native_check', tuple(sorted(primitive.support)), (tile,), None, None)
    indices = {q: i for i, q in enumerate(code.data)}
    base = {'circuit': stim.Circuit(), 'i2k': {i: q for q, i in indices.items()},
            'k2i': indices, 'primitives': []}
    composed = round4.compose_round(base, [], data=code.data, strip=[], region=primitive.support | primitive.ancillas,
                                    retained_checks=[(primitive, 'Z', tile)], retained_codes=[code])
    assert round4.compare_to_ideal(base, composed, data=code.data)['ok']
    with pytest.raises(ValueError, match='original input-code check'):
        round4.compose_round(base, [], data=code.data, strip=[], region=primitive.support | primitive.ancillas,
                             retained_checks=[(primitive, 'Z', tile)], retained_codes=[])


def test_actual_gpad_composite_round_and_record_producers():
    dom = fs.seam_domain(3, 0, 'W', 'g1o0kA', 'D3')
    primitives = d4.enumerate_primitives(dom, 'D4b')
    free = set(dom['strip'])
    p = next(p for p in primitives if p.support <= free and len(p.support) == 2)
    gp = fg.candidate_patch(3, 0, 0, 0)
    wrapper, base = fs.adopted_gpad_round(3, 0, gp)
    before = str(base['circuit'])
    data = set(gp['code'].data) | p.support
    checks = [(p, 'Z'), (p, 'X')]
    composed = round4.compose_round(base, checks, data=data, strip=p.support,
                                    region=set(dom['region']) | set(dom['pdata']))
    assert str(base['circuit']) == before
    assert composed['rec_map'] == base['rec_map']
    assert composed['circuit'].num_measurements == base['circuit'].num_measurements+4
    assert len({row['record'] for row in composed['d4_blocks']}) == 2
    assert [row['auxiliary_record']-row['record'] for row in composed['d4_blocks']] == [1, 1]
    m = gp['code']
    full = ci.Code('Gpad+D4_strip_checks', tuple(sorted(data)),
                   m.tiles + tuple(ci.Tile(ci.pauli((q, b) for q in p.support), p.a_a) for b in ('Z', 'X')),
                   m.logical_x, m.logical_z, m.rect)
    hardware = fg.realisation(3, 0, dict(gp, code=full), rc=composed)
    assert hardware['ok'], hardware['problems']
    instrument = round4.compare_to_ideal(base, composed, data=data)
    assert instrument['ok'], instrument
    # Production record provenance cannot be exchanged between the two checks.
    bad = copy.deepcopy(composed)
    bad['d4_blocks'][0]['record'] = bad['d4_blocks'][1]['record']
    try:
        wrong = round4.compare_to_ideal(base, bad, data=data)
    except ValueError:
        wrong = {'ok': False}
    assert not wrong['ok']
    _metrics.record('four_d4_round_mismatch_count', 'd4_actual_gpad_round', [],
                    {'base_digest': wrapper['digest'], 'composite_digest': composed['d4_digest'],
                     'new_records': 4, 'base_records_preserved': base['circuit'].num_measurements,
                     'hardware': hardware, 'instrument': instrument,
                     'scope': 'actual Gpad plus two free-strip D4 checks; not a seam or full production certificate'})
