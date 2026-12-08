"""Four complete actual k1 programs: prefix, merge, post, output frame."""

import hashlib
import json
import os
from pathlib import Path

import pytest
import stim

from cultiv._outer import REPO_ROOT, _metrics, _cost, _four_seam as fs
from cultiv._outer import _four_packing as packing
from cultiv._outer._four_packing_projection import verify_projection, verify_frame_projection
from cultiv._outer._four_d4_full_program_test import CASES
from cultiv._outer._four_d4_retry_transport_test import RETRY_CHECKS
from cultiv._outer._four_d4_post_audit_test import circuit_layers

COMPOSE_CHECKS = ['20261118-230130-719211', '20261118-230242-293183',
                  '20261118-230243-226768', '20261118-230243-751038']


def test_four_complete_retry_program_packing(tmp_path):
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    def progress(stage):
        (folder/'retry_full_packing_progress.json').write_text(json.dumps({'stage': stage})+'\n')
    units, frames, profiles, sources = {}, {}, {}, {}
    reserved = set()
    for side in fs.SIDE_ORDER:
        for colour in ('A', 'B'):
            item = fs.layout_neighbour(3, side, f'g3o0k{colour}', fs._cached_reservation(3))
            if item['status'] == 'valid':
                reserved.update(item['n'].data)
                reserved.update(t.measure for t in item['n'].tiles if t.measure is not None)
    for c, side, _, _, _, _ in CASES:
        name = f'd3c{c}{side}'
        origin = REPO_ROOT/f'.collab/checks/{COMPOSE_CHECKS[c]}/pytest-outer-diagnostic'
        meta = json.loads((origin/f'{name}_retry_compose.json').read_text())
        raw = (origin/f'{name}_retry1_noisy.stim').read_bytes()
        assert hashlib.sha256(raw).hexdigest() == meta['noisy_program_digest']
        circ = stim.Circuit(raw.decode())
        del raw
        assert hashlib.sha256(str(circ.without_noise()).encode()).hexdigest() == meta['program_digest']
        physical = json.loads((REPO_ROOT/f'.collab/checks/{RETRY_CHECKS[c]}/pytest-outer-diagnostic/d4_actual_body_records.json').read_text())
        assert physical['program_sha256'] == meta['program_digest']
        positions = {i: tuple(q) for q, i in physical['q2i']}
        frame_check = '20261118-225730-922117' if c == 0 else '20261118-230238-217337'
        frame_path = REPO_ROOT/f'.collab/checks/{frame_check}/pytest-outer-diagnostic/{name}_retry1_signed_transport.json'
        frame = json.loads(frame_path.read_text())
        assert frame['program_digest'] == meta['program_digest'] and frame['equivalent']
        units[name] = {'circuit': circ, 'positions': positions, 'reserved': reserved}
        frames[name] = frame['output_frame']
        profiles[name] = _cost.independent_activation(circuit_layers(circ))
        sources[name] = {'program_digest': meta['program_digest'], 'noisy_digest': meta['noisy_program_digest'],
                         'signed_frame_sha256': hashlib.sha256(frame_path.read_bytes()).hexdigest(),
                         'independent_assembly_check': RETRY_CHECKS[c], 'compose_check': COMPOSE_CHECKS[c]}
        progress('loaded '+name)
    footprints = {u: frozenset(v['positions'].values()) | frozenset(reserved) for u, v in units.items()}
    lattice = packing.minimum_rectangular_lattice(footprints)
    px, py = lattice['pitch']
    places = {name: {'translation': (px*(c % 2), py*(c//2)), 'start_tick': (0, 3, 7, 10)[c]}
              for c, name in enumerate(sorted(units))}
    progress('packing')
    packed = packing.pack_circuits(units, places, collect_origins=False)
    progress('exact operation projection')
    projection = verify_projection(units, places, packed)
    converted = packing.pack_output_frames(frames, packed)
    frame_projection = verify_frame_projection(frames, converted, packed)
    progress('activation ledger')
    ledger = packing.activation_ledger(packed)
    for name, profile in profiles.items():
        start = places[name]['start_tick']
        tail = ledger['n_layers']-start-len(profile)
        assert ledger['per_unit'][name]['activated_per_layer'] == [0]*start+profile+[profile[-1]]*tail
    a, b = sorted(units)[:2]
    qa, qb = next(iter(packed['qubit_maps'][a].values())), next(iter(packed['qubit_maps'][b].values()))
    with pytest.raises(ValueError, match='crosses units'):
        verify_projection(units, places, dict(packed, circuit=stim.Circuit(f'CX {qa} {qb}')+packed['circuit']))
    with pytest.raises(ValueError, match='collision'):
        packing.pack_circuits(units, dict(places, **{b: dict(places[a])}))
    text = str(packed['circuit'])
    (folder/'four_retry1_packed.stim').write_text(text)
    (folder/'four_retry1_output_frames.json').write_text(json.dumps(converted, indent=2)+'\n')
    report = {'scope': 'all four complete individual d3 k1 programs and exact physical output frames',
              'production_acceptance': False, 'common_layout_accepted': False, 'full_goal_complete': False,
              'sources': sources, 'lattice': lattice, 'placements': places,
              'projection': projection, 'frame_projection': frame_projection,
              'packed_sha256': hashlib.sha256(text.encode()).hexdigest(),
              'n_qubits': packed['circuit'].num_qubits, 'n_records': packed['circuit'].num_measurements,
              'n_layers': ledger['n_layers'], 'activation_K': ledger['K'], 'cost_label': ledger['label'],
              'cross_unit_negative_rejected': True, 'overlap_negative_rejected': True}
    (folder/'four_retry1_full_packing.json').write_text(json.dumps(report, indent=2)+'\n')
    progress('complete')
    _metrics.record('four_d4_full_retry_packing_mismatch_count', 'four_k1', [], report)
