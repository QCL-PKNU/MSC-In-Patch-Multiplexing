"""Small fixed-count large-patch execution; never a precision experiment.

The D15 native-batch regression separately checks exact historical outcomes.
This test exercises frozen large-D inputs, durable blocks, raw reaccounting and
undefined estimates when no magic states are accepted in a tiny run.
"""
import json
from pathlib import Path
import time

from msc_multiplexing import experiments as exp
from msc_multiplexing import _models


def test_large_patch_low_and_high_error_fixed_count_resume(tmp_path, monkeypatch):
    distances = [3, 5]
    final_distances = [31]
    rates = [.001, .004]
    methods = ['Gidney', 'Multiplexing']
    shots = 4
    output = tmp_path/'large_patch_smoke'
    compile_calls = []
    original_compile = _models.compile_model

    def measured_compile(case, rep, directory):
        cached = (Path(directory)/'verified.json').exists()
        start = time.monotonic()
        result = original_compile(case, rep, directory)
        compile_calls.append(dict(d=case['d'], D=case['D'], p=case['p'],
            method=case['method'], rep=rep, cached=cached,
            seconds=time.monotonic()-start))
        return result

    monkeypatch.setattr(_models, 'compile_model', measured_compile)
    started = time.monotonic()
    plan = exp.prepare(output, distances=distances, final_distances=final_distances,
        rates=rates, methods=methods, shots=shots, block_size=2, seed='30cafe')
    expected = {(d, D, p, method) for d in distances for D in final_distances
                for p in rates for method in methods}
    assert len(plan['cells']) == len(expected)
    assert {(c['d'], c['D'], c['p']/10000, c['method']) for c in plan['cells']} == expected
    assert plan['small_run'] and plan['fixed_N'] and plan['total_attempts'] == shots*len(expected)
    assert not plan['pooled_with_published'] and not plan['outcome_dependent_extension']
    plan_hash = exp.digest(output/'plan.json')

    # Stop at a completed cell, then continue the exact immutable plan.
    assert exp.run(output, workers=1, max_cells=1) == 75
    first_blocks = {path: exp.digest(path) for path in (output/'cells').glob('**/committed.json')}
    assert len(first_blocks) == 2
    assert exp.run(output, workers=1, resume=True) == 0
    assert exp.digest(output/'plan.json') == plan_hash
    assert all(exp.digest(path) == value for path, value in first_blocks.items())

    completed = exp.read(output/'completed.json')
    assert completed['raw_reaccounting_verified'] and completed['small_run']
    assert completed['total_attempts'] == shots*len(expected)
    assert completed['total_blocks'] == 2*len(expected)
    rows, comparisons, report = exp.analyze(output/'release')
    assert len(rows) == len(expected) and len(comparisons) == len(expected)//2
    assert {(r['d'], r['D'], r['p'], r['method']) for r in rows} == expected
    assert all(r['attempts'] == shots for r in rows)
    empty = [r for r in rows if not r['accepted']]
    assert empty, 'Tiny fixed-count high-error runs must retain their zero-acceptance outcomes'
    for row in empty:
        assert row['qr'] is None and row['rounds'] is None
        assert row['qr_upper_unbounded'] and row['rounds_upper_unbounded']
        assert not row['estimate_defined']
    for pair in comparisons:
        if not pair['gidney_accepted'] or not pair['mux_accepted']:
            assert pair['cost_ratio'] is None and pair['speedup'] is None
            assert not pair['estimate_defined']
    assert not report['all_targets_met']
    summary = dict(arms=len(rows), comparisons=len(comparisons), attempts=shots*len(expected),
        zero_acceptance_arms=len(empty), seconds=time.monotonic()-started,
        model_calls=compile_calls, precision_claimed=False,
        scope='Large patch D31, d3/d5, p0.1%/0.4%, both methods; 4 fixed shots per arm')
    exp.write(tmp_path/'smoke_summary.json', summary)
    print(json.dumps(summary))
