import itertools
import random

from cultiv._outer import _four_d4_exact_bound as bound


def exhaustive(errors):
    for weight in range(1, len(errors)+1):
        for choice in itertools.combinations(errors, weight):
            syndrome, parity = set(), 0
            for ds, p in choice:
                syndrome.symmetric_difference_update(ds)
                parity ^= p
            if not syndrome and parity:
                return weight
    return None


def test_sparse_hyper_tjoin_matches_exhaustive_fault_subsets():
    rng = random.Random(8712)
    fixtures = [[((0, 1, 2), 0), ((0,), 1), ((1, 2), 0)],
                [((0, 1, 2), 1), ((0, 1, 3), 0), ((2, 3), 0)],
                [((0, 1, 2), 0), ((0,), 0), ((1, 2), 0), ((3, 4), 1), ((3, 4), 0)],
                [((), 1)], [((0,), 1), ((0,), 0)]]
    for _ in range(60):
        fixtures.append([(tuple(sorted(rng.sample(range(5), rng.randrange(5)))), rng.randrange(2)) for _ in range(8)])
    for errors in fixtures:
        exact = exhaustive(errors)
        for required in range(1, 6):
            result = bound.certify_threshold(errors, 5, required=required)
            assert result['passes'] == (exact is None or exact >= required), (errors, exact, required, result)
            if not result['passes']:
                assert result['witness_verified'] and result['U'] < required


def test_actual_d4_projected_p2_exact_bound(tmp_path):
    import hashlib
    import json
    import os
    from pathlib import Path
    import stim
    from cultiv._outer import REPO_ROOT, _metrics
    from cultiv._outer._boundary_frame_algebra import bits
    from cultiv._construction import _pheno_window as pwin
    origin = REPO_ROOT / '.collab/checks/20261118-105005-136691/pytest-outer-diagnostic'
    raw = (origin / 'd4_window_ideal.stim').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == '279838f1fc35587591b6a63b81b6de8997498ead4975f234c547d1bbcfccb04f'
    meta = json.loads((origin / 'd4_window_metadata.json').read_text())
    errors = pwin.dem_errors(pwin._dem(stim.Circuit(raw.decode()), decompose=False))
    kept = [i for i, d in enumerate(meta['detectors'])
            if any(b == 'Z' for j in bits(d['records']) for _, b in meta['recmeta'][j]['pauli'])]
    idx = {q: i for i, q in enumerate(kept)}
    projected = sorted({(tuple(idx[d] for d in ds if d in idx), int(3 in obs)) for ds, obs in errors})
    projected = [(ds, p) for ds, p in projected if ds or p]
    result = bound.certify_threshold(projected, len(kept), required=15)
    result.update(window_sha256=hashlib.sha256(raw).hexdigest(),
                  projected_errors_sha256=hashlib.sha256(json.dumps(projected).encode()).hexdigest(),
                  observable=3, physical_acceptance=False,
                  scope='necessary syndrome projection of every unchanged physical P2 mechanism; exact threshold lower bound')
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    (folder / 'd4_g3B_projected_exact_p2_bound.json').write_text(json.dumps(result, indent=2)+'\n')
    _metrics.record('four_d4_p2_distance_mismatch_count', 'd4_g3B_projected_exact_p2_bound',
                    [] if result['passes'] else ['projected exact lower bound not certified >=15'], result)
