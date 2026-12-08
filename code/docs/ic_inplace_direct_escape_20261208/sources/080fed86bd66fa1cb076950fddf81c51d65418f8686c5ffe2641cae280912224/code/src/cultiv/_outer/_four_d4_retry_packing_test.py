"""All 28 actual retry prefixes packed with complete-program reservations.

The infinite-lattice geometric proof uses every full-program coordinate and
both native colour reservations. Operation projection covers actual prefixes;
full retry suffix instrument/acceptance remains separately required.
"""

import hashlib
import json
import os
from pathlib import Path

import stim

from cultiv import _packed_contract as pc
from cultiv._construction import _surface_finish_circuit as sfc
from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs, _cost
from cultiv._outer import _four_d4_memory as memory, _four_packing as packing
from cultiv._outer._four_packing_projection import verify_projection
from cultiv._outer._four_d4_full_program_test import CASES
from cultiv._outer._four_d4_post_audit_test import circuit_layers


def test_all_actual_retry_prefix_packing(tmp_path):
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    units, profiles, sources = {}, {}, {}
    reserved = set()
    for side in fs.SIDE_ORDER:
        for colour in ('A', 'B'):
            layout = fs.layout_neighbour(3, side, f'g3o0k{colour}', fs._cached_reservation(3))
            if layout['status'] == 'valid':
                reserved.update(layout['n'].data)
                reserved.update(t.measure for t in layout['n'].tiles if t.measure is not None)
    for c, side, colour, check, name, pin in CASES:
        origin = REPO_ROOT/f'.collab/checks/{check}/pytest-outer-diagnostic'
        program = json.loads((origin/name).read_text())
        body = json.loads((origin/'d4_actual_body_records.json').read_text())
        assert program['program_digest'] == body['program_sha256'] == pin
        positions = {i: tuple(q) for q, i in body['q2i']}
        assert len(positions) == program['n_qubits']
        codes = {s: fs.layout_neighbour(3, s, cand, fs._cached_reservation(3))['n']
                 for s, cand in program['ctx_layout'].items()}
        fx = sfc.fixed_stream(3, c)
        factory = memory.factory(fs.neighbour_memory, cache_rounds=True, unbounded_symbols=True)
        for k in range(7):
            q2i = {pc.key(q): i for q, i in sfc.production_sampler(3).master_q2i.items()}
            mems, sideq = {}, {}
            for slot, s in enumerate(fs.SIDE_ORDER):
                mems[s], sideq[s] = factory(codes[s], q2i, slot, c, local_symbols=True)
            sch = fs.production_schedule(fx, mems, fs.ACTUAL_OFFSETS, k, q2i=q2i, side_qubits=sideq)
            assert not fs.schedule_problems(sch, fx, fs.ACTUAL_OFFSETS, k,
                n_measured={s: len(code.tiles) for s, code in codes.items()})
            assert all(positions[i] == tuple(q) for q, i in q2i.items())
            circuit = sch['prod'].circuit(noiseless=False)
            unit = f'c{c}k{k}'
            units[unit] = {'circuit': circuit, 'positions': positions, 'reserved': reserved}
            profiles[unit] = _cost.independent_activation(circuit_layers(circuit))
            sources[unit] = {'program_digest': pin, 'prefix_sha256': hashlib.sha256(str(circuit).encode()).hexdigest(),
                'records': circuit.num_measurements, 'layers': circuit.num_ticks+1,
                'full_program_reserved_qubits': len(positions)}
    footprints = {u: frozenset(v['positions'].values()) | frozenset(reserved) for u, v in units.items()}
    lattice = packing.minimum_rectangular_lattice(footprints)
    px, py = lattice['pitch']
    placements = {f'c{c}k{k}': {'translation': (px*c, py*k), 'start_tick': c*3+k*5}
                  for c in range(4) for k in range(7)}
    packed = packing.pack_circuits(units, placements, collect_origins=False)
    projection = verify_projection(units, placements, packed)
    ledger = packing.activation_ledger(packed)
    for unit, profile in profiles.items():
        start = placements[unit]['start_tick']
        tail = ledger['n_layers']-start-len(profile)
        assert ledger['per_unit'][unit]['activated_per_layer'] == [0]*start+profile+[profile[-1]]*tail
    report = {'scope': 'all28 real noisy retry prefixes; every complete-program coordinate reserved',
              'full_retry_suffix_projection_verified': False, 'production_acceptance': False,
              'sources': sources, 'lattice': lattice, 'projection': projection,
              'placements': placements, 'n_qubits': packed['circuit'].num_qubits,
              'n_records': packed['circuit'].num_measurements, 'n_layers': ledger['n_layers'],
              'activation_K': ledger['K'], 'cost_label': ledger['label'],
              'packed_sha256': hashlib.sha256(str(packed['circuit']).encode()).hexdigest()}
    (folder/'all28_retry_prefix_packing.json').write_text(json.dumps(report, indent=2)+'\n')
    _metrics.record('four_d4_retry_prefix_packing_mismatch_count', 'all28', [], report)
