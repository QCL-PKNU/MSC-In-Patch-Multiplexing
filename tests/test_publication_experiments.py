"""Publication numerical regression and genuinely interrupted execution."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from msc_multiplexing import experiments as exp
from msc_multiplexing import statistics
from msc_multiplexing import _sampling
from msc_multiplexing._models import ModelStore
from msc_multiplexing.circuits import load_case


def _array_sha(value):
    return hashlib.sha256(json.dumps(value.tolist(), separators=(',', ':')).encode()).hexdigest()


def test_all_published_means_intervals_and_attempt_counts():
    import csv
    rows, comparisons, report = exp.analyze()
    assert len(rows) == 80 and len(comparisons) == 40
    assert sum(r['attempts'] for r in rows) == 3681341440
    for filename, actual in [('expected_records.csv', rows), ('expected_comparisons.csv', comparisons)]:
        with (exp.DATA/filename).open() as stream:
            expected = list(csv.DictReader(stream))
        keys = ('d', 'D', 'p', 'method') if 'records' in filename else ('d', 'D', 'p')
        def key(row):
            return tuple(str(row[k]) if k == 'method' else float(row[k]) for k in keys)
        mapping = {key(r): r for r in expected}
        for row in actual:
            old = mapping[key(row)]
            for name, value in row.items():
                if name not in old or old[name] == '' or not isinstance(value, (float, int)) or isinstance(value, bool):
                    continue
                assert math.isclose(value, float(old[name]), rel_tol=2e-13, abs_tol=1e-13), (key(row), name)
    d3 = [r for r in report['rows'] if r['d'] == 3]
    assert len(d3) == 20 and all(r['target_met'] for r in d3)
    assert not report['all_targets_met']  # Real d5 target misses remain visible.


def test_integer_statistics_merge_and_zero_acceptance():
    q = np.array([13, 19, 27, 105, 205, 17, 39], dtype=np.int64)
    t = np.array([1, 2, 3, 25, 26, 2, 4], dtype=np.int16)
    a = np.array([False, False, False, True, True, False, False])
    bounds = dict(q_min=13, q_max=41367, t_min=1, t_max=26)
    whole = statistics.block_stats(q, t, a, **bounds)
    split = statistics.merge_stats([statistics.block_stats(q[:3], t[:3], a[:3], **bounds),
                                    statistics.block_stats(q[3:], t[3:], a[3:], **bounds)])
    assert split == whole
    result = statistics.finalize_record(statistics.block_stats(q, t, np.zeros(len(q), bool), **bounds))
    assert result['qr'] is None and result['rounds'] is None
    assert result['qr_upper_unbounded'] and result['rounds_upper_unbounded']


def test_uniform_winner_selection_preserves_rng_stream():
    passed = np.array([[True, False, False, True], [False, False, True, True], [True, False, True, True]])
    rng = np.random.default_rng(923)
    actual = _sampling.select_passing_site(passed, rng)
    comparison = np.random.default_rng(923)
    ranks = comparison.integers(np.maximum(passed.sum(axis=0), 1))
    expected = np.array([np.flatnonzero(passed[:, j])[ranks[j]] if passed[:, j].any() else -1
                         for j in range(passed.shape[1])])
    assert np.array_equal(actual, expected)
    assert rng.bit_generator.state == comparison.bit_generator.state


def test_invalid_grid_and_existing_plan_arguments_are_rejected(tmp_path):
    with pytest.raises(SystemExit):
        exp.main(['prepare', '--d', '3', '7', '--shots', '16', '--out', str(tmp_path/'invalid')])
    with pytest.raises(ValueError, match='Unsupported d'):
        exp.prepare(tmp_path/'invalid', distances=[3, 7], shots=16)
    folder = tmp_path/'existing'
    exp.write(folder/'plan.json', {'placeholder': True})
    with pytest.raises(SystemExit):
        exp.main(['run', '--shots', '32', '--out', str(folder)])
    with pytest.raises(SystemExit):
        exp.main(['run', '--d', '3', '--out', str(folder)])


@pytest.mark.parametrize('case_index', range(4))
def test_sampler_and_decoder_reproduce_original_native_batch(case_index, tmp_path):
    fixture = exp.read(exp.DATA/'sampling_regression.json')['cases'][case_index]
    case = load_case(fixture['d'], fixture['D'], fixture['p'], fixture['method'])
    store = ModelStore(case, tmp_path/'models')
    seed = _sampling.block_seed(fixture['root_seed'], case, 0)
    assert seed == fixture['block_seed']
    raw = _sampling.sample(case, store, fixture['count'], seed)
    assert set(raw) == set(fixture['raw_sha256'])
    for name, expected in fixture['raw_sha256'].items():
        assert list(raw[name].shape) == fixture['raw_shapes'][name]
        assert _array_sha(raw[name]) == expected, name
    decoded = _sampling.decode(case, store, raw)
    for name, expected in fixture['decoded_sha256'].items():
        assert _array_sha(decoded[name]) == expected, name
    stats, stages = _sampling.account(case, raw, decoded)
    assert stats['n'] == fixture['count']
    assert stages['ic'] >= stages['escape'] >= stages['memory'] >= stats['k']


def test_fixed_plan_partial_write_stop_and_resume(tmp_path, monkeypatch):
    output = tmp_path/'run'
    exp.prepare(output, distances=[3], final_distances=[15], rates=[.001],
                methods=['Gidney'], shots=128, block_size=64, seed='a23')
    plan_bytes = (output/'plan.json').read_bytes()
    saved = exp.save_arrays
    interrupted = False
    def interrupt_after_raw(path, arrays):
        nonlocal interrupted
        saved(path, arrays)
        if not interrupted and Path(path).name == 'raw.npz':
            interrupted = True
            raise OSError('simulated interruption before durable completion marker')
    with monkeypatch.context() as patch:
        patch.setattr(exp, 'save_arrays', interrupt_after_raw)
        with pytest.raises(OSError, match='simulated interruption'):
            exp.run(output)
    assert not list(output.glob('cells/**/committed.json'))
    raw_path, = output.glob('cells/**/raw.npz')
    first_bytes = raw_path.read_bytes()
    exp.write(output/'STOP_REQUESTED', {'reason': 'test pause'})
    assert exp.run(output) == 75
    assert exp.run(output, resume=True) == 0
    assert (output/'plan.json').read_bytes() == plan_bytes
    assert raw_path.read_bytes() == first_bytes
    assert exp.status(output)['completed_blocks'] == 2
    completed_bytes = (output/'completed.json').read_bytes()
    def forbidden(*args, **kwargs):
        raise AssertionError('Completed data must not be sampled twice')
    with monkeypatch.context() as patch:
        patch.setattr(_sampling, 'sample', forbidden)
        assert exp.run(output, resume=True) == 0
    assert (output/'completed.json').read_bytes() == completed_bytes
    cell = exp.read(output/'plan.json')['cells'][0]
    raw_path.write_bytes(first_bytes[:-1])
    with pytest.raises(ValueError, match='Checkpoint integrity failure'):
        exp._verify_block(output, cell, 0, exp.digest(output/'plan.json'))
