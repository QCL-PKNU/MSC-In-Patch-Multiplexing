"""Real four-neighbour retry prefixes, bound to the extracted k=0 programs.

This proves schedule/reset/record premises and unchanged spatial support.
It does not certify a retry's complete D4 instrument or its noise policy.
"""

import hashlib
import json
import os
from itertools import zip_longest
from pathlib import Path

import pytest
import stim

from cultiv import _packed_contract as pc
from cultiv._construction import _surface_finish_circuit as sfc
from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs
from cultiv._outer import _four_d4_memory as memory
from cultiv._outer._four_d4_restart import reset_dominance
from cultiv._outer import _four_geometry as geometry
from cultiv._outer._four_d4_full_program_test import CASES


def file_prefix(path, n_layers):
    lines, ticks = [], 0
    with path.open() as f:
        for line in f:
            if line.strip() == 'TICK':
                ticks += 1
                if ticks == n_layers:
                    break
            lines.append(line)
    assert ticks == n_layers
    return stim.Circuit(''.join(lines))


@pytest.mark.parametrize('c,side,colour,check,program_name,pin', CASES, ids=['c0', 'c1', 'c2', 'c3'])
def test_real_retry_prefixes(tmp_path, c, side, colour, check, program_name, pin):
    original = json.loads((REPO_ROOT/f'.collab/checks/{check}/pytest-outer-diagnostic'/program_name).read_text())
    assert original['program_digest'] == pin
    capture = '20261118-212400-350370' if c < 2 else '20261118-212401-664355'
    source = REPO_ROOT/f'.collab/checks/{capture}/pytest-outer-diagnostic/d3c{c}{side}'
    meta = json.loads((source/'program.json').read_text())
    with (source/'program_noisy.stim').open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == meta['noisy_program_digest']
    expected = file_prefix(source/'program_noisy.stim', original['table']['B_prep_global'])
    fx = sfc.fixed_stream(3, c)
    first, resets = {}, {}
    for tick, block in enumerate(fx['stream'].blocks[:fx['n_ic_layers']]):
        for op in block:
            if op.tag in sfc._ANN_TAGS:
                continue
            for target in op.targets:
                if isinstance(target, int):
                    first.setdefault(target, {'gate': op.name, 'tick': tick})
                    if op.name in ('R', 'RX', 'RY'):
                        resets.setdefault(target, {'gate': op.name, 'tick': tick})
    failures = {q: dict(event, first_reset=resets.get(q)) for q, event in first.items()
                if not (stim.gate_data(event['gate']).is_reset and not stim.gate_data(event['gate']).produces_measurements)}
    diagnostic_folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    (diagnostic_folder/f'd3c{c}{side}_restart_diagnostic.json').write_text(json.dumps({
        'restart_rule': fs._restart_rule_of(fx), 'nonreset_first_touch': failures,
        'attempt_layers': fx['n_ic_layers'], 'physical_acceptance': False}, indent=2)+'\n')
    # The literal legacy first-touch check includes idle noise on unused
    # master sites. Prove erasure on the entire actual success circuit before
    # exercising retries; merely deleting noise from the check is unsound.
    physical = json.loads((REPO_ROOT/f'.collab/checks/{check}/pytest-outer-diagnostic/d4_actual_body_records.json').read_text())
    qmap = {tuple(q): i for q, i in physical['q2i']}
    output = {qmap[fs._k(q)] for q in geometry.candidate_patch(3, c, 0, 0)['code'].data}
    success = stim.Circuit.from_file(source/'program_noisy.stim')
    dominance = reset_dominance(success, tracked=first, retained_outputs=output)
    dominance.update(source_program_digest=pin, source_noisy_digest=meta['noisy_program_digest'])
    (diagnostic_folder/f'd3c{c}{side}_reset_dominance.json').write_text(json.dumps(dominance, indent=2)+'\n')
    assert dominance['ok'], dominance['violations'][:3]
    assert fx['n_ic_layers'] == original['table']['A']
    codes = {s: fs.layout_neighbour(3, s, cand, fs._cached_reservation(3))['n']
             for s, cand in original['ctx_layout'].items()}
    factory = memory.factory(fs.neighbour_memory, cache_rounds=True, unbounded_symbols=True)
    rows, footprint = [], None
    for k in range(7):
        q2i = {pc.key(q): i for q, i in sfc.production_sampler(3).master_q2i.items()}
        mems, sideq = {}, {}
        for slot, s in enumerate(fs.SIDE_ORDER):
            mems[s], sideq[s] = factory(codes[s], q2i, slot, c, local_symbols=True)
        sch = fs.production_schedule(fx, mems, fs.ACTUAL_OFFSETS, k, q2i=q2i, side_qubits=sideq)
        assert not fs.schedule_problems(sch, fx, fs.ACTUAL_OFFSETS, k,
            n_measured={s: len(code.tiles) for s, code in codes.items()})
        prod, table = sch['prod'], sch['table']
        if k == 0:
            actual = prod.circuit(noiseless=False)
            # Stim's text form rounds detector coordinates (e.g. 15/7 to
            # 2.14286). The source hash pins that text form. Preserve every
            # gate/noise probability and target exactly; only annotation
            # coordinate round-trips use the canonical text representation.
            coordinate_roundtrips = 0
            for a, b in zip_longest(actual, expected):
                if a == b:
                    continue
                assert a is not None and b is not None
                assert a.name == b.name == 'DETECTOR' and a.targets_copy() == b.targets_copy()
                assert str(a) == str(b)
                coordinate_roundtrips += 1
            mismatch = next(({'instruction': j, 'actual': str(a), 'expected': str(b)}
                             for j, (a, b) in enumerate(zip_longest(actual, expected)) if a != b), None)
            (diagnostic_folder/f'd3c{c}{side}_prefix_difference.json').write_text(json.dumps({
                'first_difference': mismatch, 'actual_ticks': actual.num_ticks,
                'expected_ticks': expected.num_ticks, 'actual_records': actual.num_measurements,
                'expected_records': expected.num_measurements}, indent=2)+'\n')
            assert str(actual) == str(expected), mismatch
            footprint = set(q2i)
        assert set(q2i) == footprint
        failed = {r for block in sch['failed'] for r in block['gmap']}
        owners = {q: s for s, qs in sideq.items() for q in qs}
        data = {q2i[fs._k(q)]: s for s, code in codes.items() for q in code.data}
        data_resets = {s: set() for s in codes}
        cursor = 0
        references = 0
        for tick, block in enumerate(prod.stream.blocks):
            for op in block:
                qs, refs = set(), []
                for t in op.targets:
                    if isinstance(t, int):
                        qs.add(t)
                    elif t[0] == 'rec':
                        refs.append(t[1])
                    elif t[0] in ('x', 'y', 'z'):
                        qs.add(t[1])
                assert all(0 <= r < cursor for r in refs)
                if tick >= table['T_success']:
                    assert not failed.intersection(refs)
                if op.name not in ('DETECTOR', 'OBSERVABLE_INCLUDE', 'QUBIT_COORDS', 'SHIFT_COORDS'):
                    assert len({owners.get(q, 'internal') for q in qs}) <= 1
                if op.name in ('R', 'RX'):
                    for q in qs & data.keys():
                        data_resets[data[q]].add(tick)
                cursor += sfc._n_meas(op.name, op.targets)
                references += len(refs)
        # The preserved native memory takes its existing data state as input;
        # its resets are on check ancillas. No data reset may be inserted at
        # a failed IC attempt boundary (or elsewhere in this prefix).
        assert data_resets == {s: set() for s in codes}
        assert cursor == prod.stream.n_meas
        if k:
            lo = sch['failed'][0]['layers'][0]
            op = next(o for block in prod.stream.blocks[lo:lo+fx['n_ic_layers']]
                      for o in block if o.tag == 'fixed' and o.name in ('R', 'RX'))
            old = op.name
            try:
                op.name = 'X'
                assert fs.schedule_problems(sch, fx, fs.ACTUAL_OFFSETS, k)
            finally:
                op.name = old
        rows.append({'k': k, 'layers': prod.layer(), 'records': cursor,
                     'record_references_checked': references, 'failed_internal_records': len(failed),
                     'neighbour_data_not_restarted': True, 'failed_records_not_used_after_success': True,
                     'no_mixed_physical_ops': True, 'fixed_prefix_negative_rejected': bool(k)})
    report = {'case': f'd3c{c}{side}', 'source_program_digest': pin,
              'source_noisy_digest': meta['noisy_program_digest'], 'rows': rows,
              'attempt_layers': fx['n_ic_layers'], 'literal_first_touch_rule': fs._restart_rule_of(fx),
              'full_success_reset_dominance': dominance,
              'k0_exact_whole_program_prefix': True, 'unchanged_geometry_all_retries': True,
              'exact_gate_noise_and_record_arguments': True,
              'detector_coordinate_text_roundtrips': coordinate_roundtrips,
              'production_acceptance': False,
              'scope': 'real IC/Escape/four-neighbour retry prefix only; full merge/output/P2/noise-policy acceptance separate'}
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    (folder/f'd3c{c}{side}_actual_retry_prefixes.json').write_text(json.dumps(report, indent=2)+'\n')
    _metrics.record('four_d4_actual_retry_prefix_mismatch_count', f'd3c{c}{side}', [], report)
