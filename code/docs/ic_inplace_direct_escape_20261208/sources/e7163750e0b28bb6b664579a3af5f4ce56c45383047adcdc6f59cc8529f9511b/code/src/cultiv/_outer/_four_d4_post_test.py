"""Approved post cadence, independent schedule controls and actual production."""

import ast
import inspect
import json
import os
from pathlib import Path

import pytest

from cultiv._construction import _surface_finish_circuit as sfc
from cultiv._outer import _four_seam as fs
from cultiv._outer import _four_d4_post as post


def test_explicit_assembly_preserves_every_other_statement():
    old = inspect.getsource(fs._actual_instance).replace('def _actual_instance(', 'def _run(', 1)
    old = old.replace("exp = tl.boundary_states_selected(tb['A'], k, seg, ba=ba, selected=side, offsets=off)",
                      "exp = expected_states(tb['A'], k, seg, ba=ba, selected=side, offsets=off)")
    assert ast.dump(ast.parse(old)) == ast.dump(ast.parse(inspect.getsource(post._run)))


@pytest.mark.parametrize('selected', fs.SIDE_ORDER)
def test_post_schedule_has_exact_idle_intervals_and_keeps_spectators(selected):
    qs = dict(zip(fs.SIDE_ORDER, range(4)))
    prod = post.PostProduction({}, {s: fs._toy_memory(q) for s, q in qs.items()}, dict.fromkeys(qs, 0))
    prod.idle(6, 'before')
    prod.stop(selected)
    prod.idle(3, 'merge')
    prod.resume(selected, fs._toy_memory(qs[selected]))
    # An independent P round with reset, ten gate-free layers, measurement.
    p_round = [[fs.sfc_op('R', [4])]] + [[] for _ in range(10)] + [[fs.sfc_op('M', [4])]]
    own = prod.add_layers(p_round, 'post_round')
    assert prod.layer() == 33 and len(own) == 2
    assert prod.post_idle_intervals == [[15, 21], [27, 33]]
    assert prod.mem[selected].layers_done == 12
    assert prod.mem[selected].completions == [6, 12]
    for t in range(9, 33):
        assert (selected in prod.active[t]) == (t in range(9, 15) or t in range(21, 27))
        for s in qs:
            if s != selected:
                assert s in prod.active[t]
    prod.add_layers([[fs.sfc_op('H', [4])]], 'h2')
    got = fs.derived_states(prod, {'T0': 0, 'T_success': 0}, {'B_split_end': 33, 'B_H2': 34})
    assert got['B_split_end']['neighbours'][selected]['layers'] == 12
    assert got['B_split_end']['neighbours'][selected]['completed_rounds'] == 2
    assert got['B_H2']['neighbours'][selected]['phase'] == 1
    for s in qs:
        if s != selected:
            assert prod.mem[s].layers_done == 34
    # No duplicate/stale symbol targets, and the resulting Clifford circuit is valid.
    assert prod.circuit().num_measurements == 2 + 3*5 + 1 + 2
    assert not sfc.layer_conflicts(prod.stream.blocks)


def test_unapproved_cadences_fail_closed():
    prod = post.PostProduction({}, {'N': fs._toy_memory(0)}, {'N': 0})
    with pytest.raises(ValueError, match='freshly resumed'):
        prod.add_layers([[] for _ in range(12)], 'post_round')
    prod.stop('N')
    prod.resume('N', fs._toy_memory(0))
    with pytest.raises(ValueError, match='12-layer'):
        prod.add_layers([[] for _ in range(6)], 'post_round')
    prod.add_layers([[] for _ in range(12)], 'post_round')
    with pytest.raises(ValueError, match='freshly resumed'):
        prod.add_layers([[] for _ in range(12)], 'post_round')


def test_actual_c0w_post_two_by_two(tmp_path, monkeypatch):
    from cultiv._outer._four_d4_production_test import run_computational_adapters
    monkeypatch.setattr(fs, 'actual_instance', post.actual_instance)
    result = run_computational_adapters(tmp_path, monkeypatch, factorized=True, verified_prefix=True)
    ledger = result['production_window_correspondence']['ledger']
    lo, hi = ledger['interval']
    assert hi-lo == 24
    assert ledger['p_post_rounds'] == ledger['n_rounds_completed_in_post'] == 2
    assert ledger['n_completions'] == [lo+6, lo+18]
    assert ledger['selected_idle_intervals'] == [[lo+6, lo+12], [lo+18, lo+24]]
    assert not ledger['n_phase_at_split_end']
    assert not result['production_window_correspondence']['gap']['differences']
    assert not result['boundary_state_problems']
    assert result['program_flow']['ok']
    result['post_cadence_source_sha256'] = post.SOURCE_SHA256
    result['post_cadence_authorization'] = 'd4_post_cadence_authorization_20261118.json'
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    (folder/'d4_actual_post_two_by_two.json').write_text(json.dumps(result, indent=2)+'\n')
