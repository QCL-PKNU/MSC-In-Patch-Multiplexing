"""Post-cadence boundaries across retries, offsets, BA and selected sides."""

from functools import partial
import pytest
from cultiv._outer import _four_seam as fs, _four_timeline as timeline, _four_d4_post as post
from cultiv._outer._four_d4_flow import _with_globals
from cultiv._outer import _metrics


@pytest.mark.parametrize('stage', [12, 16])
def test_post_boundaries_across_retry_and_phase_combinations(stage):
    schedule = _with_globals(fs.production_schedule, FourProduction=partial(post.PostProduction, post_stage_layers=stage))
    cases = 0
    for offsets in fs.TOY_OFFSETS:
        for k in (0, 1, 2):
            for ba in (False, True):
                for selected in fs.SIDE_ORDER:
                    fx = fs._toy_fixed()
                    sch = schedule(fx, {s: fs._toy_memory(q) for s, q in fs.TOY_SIDE_Q.items()}, offsets, k,
                                   side_qubits={s: {q} for s, q in fs.TOY_SIDE_Q.items()})
                    assert not fs.schedule_problems(sch, fx, offsets, k)
                    prod, table = sch['prod'], sch['table']
                    marks = {'B_open': table['B_open_global'], 'B_prep': table['B_prep_global']}
                    segments = {'prefix': table['A'], 'escape': fx['n_layers']-table['A']}
                    layer = lambda gate: [[fs.sfc_op(gate, [0, 1])]]
                    prod.add_layers(layer('I')*2, 'g_pad')
                    segments['g_pad'], marks['B_P'] = 2, prod.layer()
                    if ba:
                        prod.add_layers(layer('H'), 'h1')
                        segments['h1'], marks['B_H1'] = 1, prod.layer()
                    prod.add_layers(layer('I')*3, 'pre_merge')
                    wait = fs.wait_layers(prod.layer(), prod.start[selected])
                    prod.idle(wait, 'wait')
                    segments['pre_merge'], marks['B_merge_start'] = 3+wait, prod.layer()
                    prod.stop(selected)
                    prod.add_layers(layer('I')*7, 'merge')
                    segments['merge'], marks['B_merge_end'] = 7, prod.layer()
                    prod.resume(selected, fs._toy_memory(fs.TOY_SIDE_Q[selected]))
                    prod.add_layers(layer('I')*stage, 'post_round')
                    prod.idle(fs.wait_layers(prod.layer(), prod.start[selected]), 'post_wait')
                    segments['split'], marks['B_split_end'] = 2*stage, prod.layer()
                    if ba:
                        prod.add_layers(layer('H'), 'h2')
                        segments['h2'], marks['B_H2'] = 1, prod.layer()
                    in_h = {'B_H1', 'B_merge_start', 'B_merge_end', 'B_split_end'} if ba else set()
                    actual = fs.derived_states(prod, table, marks, frame_of=lambda b: 'H' if b in in_h else 'original')
                    expected = post.expected_states(table['A'], k, segments, ba=ba, selected=selected, offsets=offsets,
                                                    post_stage_layers=stage)
                    assert not timeline.state_problems(expected, actual), (offsets, k, ba, selected)
                    assert prod.mem[selected].layers_done == 12+int(ba)
                    assert prod.mem[selected].completions == [6, 12]
                    cases += 1
    assert cases == 72
    _metrics.record('four_d4_post_boundary_mismatch_count', f'post_retry_offsets_ba_stage{stage}', [], {'cases': cases})
