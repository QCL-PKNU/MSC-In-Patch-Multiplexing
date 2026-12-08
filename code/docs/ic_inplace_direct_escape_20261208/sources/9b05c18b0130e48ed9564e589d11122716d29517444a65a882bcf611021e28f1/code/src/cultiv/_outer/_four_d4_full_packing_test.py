"""Pack entire hash-bound individual programs, including their IC and spectators."""

import hashlib
import json
import os
import time
from pathlib import Path

import pytest
import stim

from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs
from cultiv._outer import _four_packing as packing
from cultiv._outer._four_packing_projection import verify_projection, verify_frame_projection
from cultiv._outer._four_d4_full_program_test import CASES


@pytest.mark.parametrize('mode', ['pair_noiseless', 'all_noisy'])
def test_full_actual_program_packing(tmp_path, mode):
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    started = time.monotonic()
    def progress(stage, **details):
        (folder/'full_packing_progress.json').write_text(json.dumps(
            dict(stage=stage, elapsed_seconds=time.monotonic()-started, **details), indent=2)+'\n')
    progress('loading_sources', mode=mode)
    units, records, frames = {}, {}, {}
    reservation = fs._cached_reservation(3)
    reserved = set()
    for side in fs.SIDE_ORDER:
        for colour in ('A', 'B'):
            n = fs.layout_neighbour(3, side, f'g3o0k{colour}', reservation)
            if n['status'] == 'valid':
                reserved.update(n['n'].data)
                reserved.update(t.measure for t in n['n'].tiles if t.measure is not None)
    for c, side, colour, old_check, program_name, digest in CASES:
        if mode == 'pair_noiseless' and c not in (0, 2):
            continue
        if mode == 'pair_noiseless':
            check = '20261118-211751-980523' if c < 2 else '20261118-211753-537308'
        else:
            check = '20261118-212400-350370' if c < 2 else '20261118-212401-664355'
        source = REPO_ROOT/f'.collab/checks/{check}/pytest-outer-diagnostic/d3c{c}{side}'
        meta = json.loads((source/'program.json').read_text())
        raw = (source/('program.stim' if mode == 'pair_noiseless' else 'program_noisy.stim')).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == meta['program_digest' if mode == 'pair_noiseless' else 'noisy_program_digest']
        assert meta['program_digest'] == digest
        assert meta['prior_complete_program_check'] == old_check
        circuit = stim.Circuit(raw.decode())
        assert hashlib.sha256(str(circuit.without_noise()).encode()).hexdigest() == digest
        assert circuit.num_measurements == meta['n_records']
        assert circuit.num_ticks+1 == len(meta['activation']['profile'])
        # Production keeps an early q2i copy. Its suffix adds merge ancillas
        # to the live map recorded by the complete body audit. Bind that final
        # map to this exact full circuit; never invent missing coordinates.
        geometry_path = REPO_ROOT/f'.collab/checks/{old_check}/pytest-outer-diagnostic/d4_actual_body_records.json'
        geometry = json.loads(geometry_path.read_text())
        assert geometry['program_sha256'] == digest
        positions = {i: tuple(q) for q, i in geometry['q2i']}
        assert all(positions[int(i)] == tuple(q) for i, q in meta['positions'].items())
        assert set(positions) == set(range(circuit.num_qubits))
        assert len(set(positions.values())) == len(positions)
        meta['geometry_audit_sha256'] = hashlib.sha256(geometry_path.read_bytes()).hexdigest()
        name = f'd3c{c}{side}'
        units[name] = {'circuit': circuit,
            'positions': positions, 'reserved': reserved}
        records[name] = meta
        if c == 0:
            frame_path = REPO_ROOT/'code/docs/outer/d4_d3c0W_actual_global_frame_candidate_20261118.json'
            frame_key = 'physical_output_frame'
        else:
            frame_check = {1: '20261118-185023-449007', 2: '20261118-210039-842562',
                           3: '20261118-210629-979776'}[c]
            frame_path = REPO_ROOT/f'.collab/checks/{frame_check}/pytest-outer-diagnostic/d4_actual_physical_output_frame.json'
            frame_key = 'output_frame'
        frame = json.loads(frame_path.read_text())
        assert frame['program_digest'] == digest
        frames[name] = frame[frame_key]
        meta['frame_sha256'] = hashlib.sha256(frame_path.read_bytes()).hexdigest()
        progress('source_loaded', unit=name)
    footprints = {name: packing.circuit_footprint(u['circuit'], u['positions'], reserved)
                  | frozenset(u['positions'].values()) for name, u in units.items()}
    lattice = packing.minimum_rectangular_lattice(footprints)
    px, py = lattice['pitch']
    placements = {name: {'translation': (px*(c % 2), py*(c // 2)), 'start_tick': (0, 3, 7, 10)[c]}
                  for c, name in enumerate(sorted(units))}
    (folder/'full_packing_input_manifest.json').write_text(json.dumps({
        'programs': {n: r['program_digest'] for n, r in records.items()},
        'lattice': lattice, 'placements': placements}, indent=2)+'\n')
    progress('assembling', pitch=lattice['pitch'])
    packed = packing.pack_circuits(units, placements, collect_origins=False)
    progress('checking_all_operation_atoms', records=packed['circuit'].num_measurements)
    projection = verify_projection(units, placements, packed)
    progress('checking_output_frames_and_cost', atoms=projection['atoms'])
    output_frames = packing.pack_output_frames(frames, packed)
    frame_projection = verify_frame_projection(frames, output_frames, packed)
    (folder/'full_packed_output_frames.json').write_text(json.dumps(output_frames, indent=2)+'\n')
    ledger = packing.activation_ledger(packed)
    tails = {}
    for name, meta in records.items():
        start = placements[name]['start_tick']
        profile = meta['activation']['profile']
        tail = ledger['n_layers']-start-len(profile)
        expected = [0]*start + profile + [profile[-1]]*tail
        assert ledger['per_unit'][name]['activated_per_layer'] == expected
        assert ledger['per_unit'][name]['tail_K'] == profile[-1]*tail
        tails[name] = profile[-1]*tail
    assert ledger['K'] == sum(r['activation']['K'] for r in records.values())+sum(tails.values())
    a, b = sorted(units)[:2]
    q_a = next(iter(packed['qubit_maps'][a].values()))
    q_b = next(iter(packed['qubit_maps'][b].values()))
    crossed = dict(packed, circuit=stim.Circuit(f'CX {q_a} {q_b}')+packed['circuit'])
    with pytest.raises(ValueError, match='crosses units'):
        verify_projection(units, placements, crossed)
    duplicate = dict(placements, **{b: dict(placements[a])})
    with pytest.raises(ValueError, match='collision'):
        packing.pack_circuits(units, duplicate)
    circuit_text = str(packed['circuit'])
    progress('writing_full_artifact')
    (folder/'full_packed_program.stim').write_text(circuit_text)
    report = {'scope': 'complete individual d3 programs: internal preparation, all four neighbour memories, merge/post and H2 when present; k=0 schedules',
        'mode': mode,
        'source_programs': {n: {'program_digest': r['program_digest'], 'prior_complete_program_check': r['prior_complete_program_check'],
                              'layout': r['layout'], 'geometry_audit_sha256': r['geometry_audit_sha256'],
                              'frame_sha256': r['frame_sha256']} for n, r in records.items()},
        'lattice': lattice, 'placements': placements, 'projection': projection,
        'frame_projection': frame_projection,
        'packed_digest': hashlib.sha256(circuit_text.encode()).hexdigest(),
        'n_qubits': packed['circuit'].num_qubits, 'n_records': packed['circuit'].num_measurements,
        'n_layers': ledger['n_layers'], 'activation_K': ledger['K'], 'tail_K': tails,
        'activation_label': ledger['label'], 'collision_negative_rejected': True,
        'cross_unit_gate_negative_rejected': True, 'production_acceptance': False,
        'common_layout_accepted': False, 'full_goal_complete': False,
        'remaining': 'common layout/d5/all32 cases/retry-policy/noise-policy/final production acceptance'}
    (folder/'full_actual_packing.json').write_text(json.dumps(report, indent=2)+'\n')
    _metrics.record('four_d4_full_program_packing_mismatch_count', mode, [], report)
    progress('complete', packed_digest=report['packed_digest'])
