import itertools
import pytest

from cultiv._construction import _common_interface as ci
from cultiv._outer import _four_d4_distance as distance


def test_short_errors_against_exhaustive_logical_cosets():
    code = ci.rect_code(0, 2, 0, 2)
    for basis in ('X', 'Z'):
        for threshold in (3, 4, 6):
            exhaustive = set()
            for weight in range(1, threshold):
                for support in itertools.combinations(code.data, weight):
                    if ci.verify_logical_witness(code, basis, support)['ok']:
                        exhaustive.add(frozenset(support))
            found = distance.short_errors(code, basis, threshold)
            assert bool(found) == bool(exhaustive)
            assert all(frozenset(error) in exhaustive for error in found)
            assert len({frozenset(error) for error in found}) == len(found)
            if threshold > 3:
                assert len(found) > 1
            assert len(distance.short_errors(code, basis, threshold, limit=1)) <= 1


def test_non_graphlike_is_not_a_distance_certificate():
    code = ci.rect_code(0, 2, 0, 2)
    tile = next(t for t in code.tiles if t.basis == 'X')
    redundant = ci.Code('redundant', code.data, code.tiles + (tile, tile), code.logical_x, code.logical_z)
    assert distance.short_errors(redundant, 'Z', 15) == []
    assert ci.code_distances(code, brute=True, stim_cross=False)['Z']['value'] == 3
    seed = ci.code_distances(code, brute=True, stim_cross=False)['Z']['witness']
    found = distance.nearby_errors(redundant, 'Z', [ci.qk(q) for q in seed], 6)
    assert len(found) > 1
    assert all(len(error) < 6 and ci.verify_logical_witness(redundant, 'Z', error)['ok'] for error in found)
    with pytest.raises(ValueError, match='not a verified'):
        distance.nearby_errors(code, 'Z', [code.data[0]], 6)
