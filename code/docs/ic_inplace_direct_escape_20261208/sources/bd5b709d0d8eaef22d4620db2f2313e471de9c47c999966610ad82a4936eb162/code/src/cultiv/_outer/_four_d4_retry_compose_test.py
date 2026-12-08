"""Check native continuation and a full independent k1 assembly digest."""

import hashlib
import json
import os
from pathlib import Path

import pytest
import stim

from cultiv import _packed_contract as pc
from cultiv._construction import _surface_finish_circuit as sfc
from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs
from cultiv._outer import _four_d4_memory as memory
from cultiv._outer._four_d4_full_program_test import CASES
from cultiv._outer._four_d4_retry_compose import compose
from cultiv._outer._four_d4_retry_transport_test import RETRY_CHECKS


@pytest.mark.parametrize('c,side,colour,check,name,pin', CASES, ids=['c0', 'c1', 'c2', 'c3'])
def test_actual_retry_suffix_compiler(tmp_path, c, side, colour, check, name, pin):
    original = json.loads((REPO_ROOT/f'.collab/checks/{check}/pytest-outer-diagnostic'/name).read_text())
    actual_path = REPO_ROOT/f'.collab/checks/{RETRY_CHECKS[c]}/pytest-outer-diagnostic'
    actual = json.loads((actual_path/f'd4_d3c{c}{side}_retry1.json').read_text())
    assert original['program_digest'] == pin and actual['program_flow']['ok']
    codes = {s: fs.layout_neighbour(3, s, cand, fs._cached_reservation(3))['n']
             for s, cand in original['ctx_layout'].items()}
    fx = sfc.fixed_stream(3, c)
    factory = memory.factory(fs.neighbour_memory, cache_rounds=True, unbounded_symbols=True)
    references, baselines, prefixes, rows = None, None, {}, []
    for k in range(7):
        q2i = {pc.key(q): i for q, i in sfc.production_sampler(3).master_q2i.items()}
        mems, sideq = {}, {}
        for slot, s in enumerate(fs.SIDE_ORDER):
            mems[s], sideq[s] = factory(codes[s], q2i, slot, c, local_symbols=True)
        sch = fs.production_schedule(fx, mems, fs.ACTUAL_OFFSETS, k, q2i=q2i, side_qubits=sideq)
        assert not fs.schedule_problems(sch, fx, fs.ACTUAL_OFFSETS, k)
        prod = sch['prod']
        dt = k*fx['n_ic_layers']
        states = {s: memory._freeze(vars(m._mem.state)) for s, m in mems.items()}
        clocks = {s: m._mem.sched.time-k*fx['n_ic_layers']//6 for s, m in mems.items()}
        phases = {s: m.layers_done % 6 for s, m in mems.items()}
        prefix = prod.circuit(noiseless=False)
        prefixes[k] = prefix
        if k == 0:
            baselines = states, clocks, phases
            base_records = prefix.num_measurements
        assert (states, clocks, phases) == baselines
        dr = prefix.num_measurements-base_records
        lo = prod.layer()
        prod.idle(12, 'continuation_probe')
        emitted = []
        for block in prod.stream.blocks[lo:]:
            normalized = []
            for op in block:
                args = list(op.args)
                if op.name == 'DETECTOR': args[2] -= dt//6
                targets = [('rec', t[1]-dr) if isinstance(t, tuple) and t[0] == 'rec' else t for t in op.targets]
                normalized.append((op.name, targets, args, op.tag))
            emitted.append(normalized)
        if k == 0: references = emitted
        assert emitted == references
        rows.append({'k': k, 'layer_shift': dt, 'record_shift': dr,
                     'native_states_equal': True, 'two_round_continuation_equal': True})
    capture = '20261118-212400-350370' if c < 2 else '20261118-212401-664355'
    source = REPO_ROOT/f'.collab/checks/{capture}/pytest-outer-diagnostic/d3c{c}{side}'
    meta = json.loads((source/'program.json').read_text())
    raw = (source/'program_noisy.stim').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == meta['noisy_program_digest']
    baseline = stim.Circuit(raw.decode())
    del raw
    rebuilt, proof = compose(baseline, prefixes[1], boundary=original['table']['B_prep_global'],
        layer_shift=fx['n_ic_layers'], side_qubits=sideq, selected=side, resume_layer=original['marks']['B_merge_end'])
    noiseless = str(rebuilt.without_noise())
    assert hashlib.sha256(noiseless.encode()).hexdigest() == actual['program_digest']
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    text = str(rebuilt)
    (folder/f'd3c{c}{side}_retry1_noisy.stim').write_text(text)
    proof.update(source_program_digest=pin, program_digest=actual['program_digest'],
                 noisy_program_digest=hashlib.sha256(text.encode()).hexdigest(),
                 continuation_checks=rows, exact_independent_full_assembly_digest_equal=True,
                 scope='k1 full noisy composition, exact native tracker/clock and two-round continuation for k0..6')
    (folder/f'd3c{c}{side}_retry_compose.json').write_text(json.dumps(proof, indent=2)+'\n')
    _metrics.record('four_d4_retry_composition_mismatch_count', f'd3c{c}{side}', [], proof)
