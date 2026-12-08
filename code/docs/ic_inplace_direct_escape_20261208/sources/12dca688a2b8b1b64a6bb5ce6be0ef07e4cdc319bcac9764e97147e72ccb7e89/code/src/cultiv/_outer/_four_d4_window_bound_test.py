from cultiv._outer import _four_d4_window_bound as bound


def _exact(parts):
    best = None
    for choice in range(1, 1 << len(parts)):
        detectors, parity = set(), 0
        for j, components in enumerate(parts):
            if choice >> j & 1:
                for dets, obs in components:
                    detectors.symmetric_difference_update(dets)
                    parity ^= int(0 in obs)
        if not detectors and parity:
            best = min(best if best is not None else len(parts), choice.bit_count())
    return best


def test_weighted_bound_never_exceeds_exhaustive_physical_distance():
    fixtures = [
        [[((0,), (0,))], [((0, 1), ())], [((1,), ())]],
        [[((0,), (0,)), ((1,), ())], [((0,), ())], [((1,), ())]],
        [[((0, 1), (0,)), ((2, 3), ())], [((0, 2), ())], [((1, 3), ())]],
        [[((), (0,))], [((0,), ())]],
        [[((0, 1), (0,))], [((0, 1), ())]],
        [[((0, 1), (0,))], [((0, 1), ())], [((2,), ()), ((3,), ())]],
    ]
    for parts in fixtures:
        exact = _exact(parts)
        assert exact is not None
        for required in (exact, exact+1):
            result = bound.optimize_bound(parts, 4, 0, required=required)
            assert result['L'] <= exact
            if result.get('passes'):
                assert exact >= required
            if required > exact:
                assert result['status'] != 'certified'


def test_unequal_weights_strengthen_a_fractional_bound():
    # Three physical faults close an odd triangle and a disjoint even one.
    # Equal 1/2 component weights prove only ceil(3/2)=2. Allocating weight
    # to the odd triangle proves the exact physical distance three.
    parts = [[((0, 1), (0,)), ((3, 4), ())],
             [((1, 2), ()), ((4, 5), ())],
             [((0, 2), ()), ((3, 5), ())]]
    assert _exact(parts) == 3
    result = bound.optimize_bound(parts, 6, 0, required=3)
    assert result['status'] == 'certified' and result['L'] == 3
    assert result['history'][0]['integer_lower_bound'] == 2


def test_actual_d4_unresolved_observable_weighted_bound(tmp_path):
    import hashlib
    import json
    import os
    from pathlib import Path
    import stim
    from cultiv._outer import REPO_ROOT, _metrics
    from cultiv._construction import _pheno_window as pwin
    path = REPO_ROOT / '.collab/checks/20261118-105005-136691/pytest-outer-diagnostic/d4_window_ideal.stim'
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == '279838f1fc35587591b6a63b81b6de8997498ead4975f234c547d1bbcfccb04f'
    circuit = stim.Circuit(raw.decode())
    dem = pwin._dem(circuit, decompose=True)
    parts = pwin.decomposed_components(dem)
    result = bound.optimize_bound(parts, dem.num_detectors, 3, required=15)
    result.update(window_sha256=hashlib.sha256(raw).hexdigest(), observable=3,
                  decomposition_sha256=hashlib.sha256(json.dumps(parts).encode()).hexdigest(),
                  physical_acceptance=False, scope='same P2 physical mechanisms; optimized rigorous lower bound only')
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    (folder / 'd4_g3B_weighted_window_bound.json').write_text(json.dumps(result, indent=2)+'\n')
    _metrics.record('four_d4_p2_distance_mismatch_count', 'd4_g3B_weighted_window_bound',
                    [] if result.get('passes') else ['weighted lower bound not certified >=15'], result)
