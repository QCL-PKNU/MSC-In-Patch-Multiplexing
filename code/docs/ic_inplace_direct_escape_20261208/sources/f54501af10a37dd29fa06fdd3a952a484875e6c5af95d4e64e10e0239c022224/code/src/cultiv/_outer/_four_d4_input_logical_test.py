"""Actual logical input transport, conditioned on certified prefix relations."""

import hashlib
import json
import os
from pathlib import Path

import stim

from cultiv._construction import _surface_finish as sf
from cultiv._outer import REPO_ROOT, _four_seam as fs
from cultiv._outer import _four_d4_body_context as body, _four_d4_flow as fast, _four_d4_prefix as prefix
from cultiv._outer._boundary_frame_algebra import bits
from cultiv._outer._four_response_constraints import flow_generator_circuit


def certify_logical_input(folder, *, origin, program_name, snapshot_name, mapping, c, side, candidate,
                          prefix_certificate=None):
    actual = json.loads((origin/'d4_actual_body_records.json').read_text())
    program = json.loads((origin/program_name).read_text())
    assert mapping['program_digest'] == actual['program_sha256'] == program['program_digest']
    qmap = {int(q): r for q, r in mapping['qubit_map'].items()}
    rmap = {int(q): r for q, r in mapping['record_map'].items()}
    q2i = {tuple(q): i for q, i in actual['q2i'] if isinstance(q, list)}
    relations = json.loads((origin/'actual_prefix_relations.json').read_text())
    # Bind to the independently certified whole-prefix circuit and all225
    # relations, rather than trusting a caller-provided list of input signs.
    from cultiv._outer import _four_d4_prefix_cache as cache
    full_prefix = stim.Circuit((origin/'actual_prefix.stim').read_text())
    prepared = [dict(r, records=int(r['records'], 16)) for r in relations]
    if prefix_certificate is None:
        assert cache.lookup(full_prefix, prepared)['status'] == 'certified'
    else:
        from cultiv._outer._four_d4_prefix_evidence import verified_prefix_evidence
        path, digest = prefix_certificate
        verified_prefix_evidence(full_prefix, prepared, certificate=path, sha256=digest)
    pn = stim.Circuit((origin/snapshot_name).read_text())
    boundary = program['marks']['B_merge_start']
    pre = prefix.cut_layers(pn, boundary)
    comparison = stim.Circuit()
    conditioned_data = set()
    for row in relations:
        targets = []
        for q, basis in row['pauli']:
            index = qmap[q]
            conditioned_data.add(index)
            if targets:
                targets.append(stim.target_combiner())
            targets.append({'X': stim.target_x, 'Y': stim.target_y, 'Z': stim.target_z}[basis](index))
        comparison.append('MPP', targets)
    # The P relation is certified at B_prep. Any earlier retained P-N ops
    # must be on disjoint N wires, so moving the formal P projection is exact.
    initial = prefix.cut_layers(pn, program['table']['B_prep_global'])
    touched = {t.value for inst in initial for t in inst.targets_copy() if t.is_qubit_target}
    assert not touched & conditioned_data
    comparison += pre
    # The preserved bundled-MPP Stim flow-generator issue also affects this
    # formal comparison. Use the already verified annotation-only splitting
    # path; keep the physical comparison and record indices unchanged.
    normalized = flow_generator_circuit(comparison)
    assert sorted(fast.flows_symbolic(comparison)['flows']) == sorted(fast.flows_symbolic(normalized)['flows'])
    snapshot = fast.flow_space(normalized)
    (folder/'d4_input_logical_comparison.stim').write_text(str(comparison))
    (folder/'d4_input_logical_snapshot.json').write_text(json.dumps(
        {k: v for k, v in snapshot.items() if k not in ('flows', 'stim_flows')}, indent=2)+'\n')
    assert snapshot['status'] == 'complete', snapshot.get('reason')
    n = comparison.num_qubits
    vector = lambda f: f[0] | f[1] << n | f[2] << (2*n) | f[3] << (3*n)
    pivots = {}
    for f in snapshot['flows']:
        value = vector(f)
        while value:
            bit = value.bit_length()-1
            if bit not in pivots:
                pivots[bit] = value, f
                break
            v, other = pivots[bit]
            value ^= v
            f = fs.flow_mul(f, other)
    source = sf.actual_input_code(3, c)
    target = fs._cached_patch(3, c)['code']
    neighbour = fs.layout_neighbour(3, side, candidate)['n']
    def pauli_bits(pauli, *, h=False):
        x = z = 0
        for q, basis in pauli:
            index = qmap[q2i[fs._k(q)]]
            if h:
                basis = {'X': 'Z', 'Z': 'X', 'Y': 'Y'}[basis]
            x ^= int(basis in 'XY') << index
            z ^= int(basis in 'ZY') << index
        return x, z
    witnesses = {}
    for label, inp, out, h in [
        ('X_P', source.logical_x, target.logical_x, program['frame']['ba']),
        ('Z_P', source.logical_z, target.logical_z, program['frame']['ba']),
        ('X_N', neighbour.logical_x, neighbour.logical_x, False),
        ('Z_N', neighbour.logical_z, neighbour.logical_z, False),
    ]:
        desired = (*pauli_bits(inp), *pauli_bits(out, h=h), 0, 0)
        value, flow = vector(desired), (0, 0, 0, 0, 0, 0)
        while value:
            entry = pivots.get(value.bit_length()-1)
            assert entry is not None, label
            v, f = entry
            value ^= v
            flow = fs.flow_mul(flow, f)
        assert flow[:4] == desired[:4]
        assert fs.flow_holds(comparison, flow)
        assert not fs.flow_holds(comparison, flow[:5]+(flow[5]^1,))
        records, sign = 0, flow[5]
        for r in bits(flow[4]):
            if r < len(relations):
                records ^= int(relations[r]['records'], 16)
                sign ^= relations[r]['b']
            else:
                records ^= 1 << rmap[r-len(relations)]
        witnesses[label] = {'input_x': hex(flow[0]), 'input_z': hex(flow[1]),
                            'output_x': hex(flow[2]), 'output_z': hex(flow[3]),
                            'comparison_records': list(bits(flow[4])), 'comparison_sign': flow[5],
                            'global_records': list(bits(records)), 'sign': sign}
    report = {'scope': 'logical isometry of actual pre-merge P-N circuit conditioned on certified physical prefix',
              'program_digest': program['program_digest'], 'witnesses': witnesses,
              'comparison_sha256': hashlib.sha256(str(comparison).encode()).hexdigest(),
              'formal_prefix_projections': len(relations), 'physical_circuit_changed': False,
              'flow_analysis': 'existing measurement splitting with zero SHIFT_COORDS; same records, gates and TICKs',
              'snapshot': {k: v for k, v in snapshot.items() if k not in ('flows', 'stim_flows')},
              'production_acceptance': False, 'full_program_signed_frame_adopted': False}
    (folder/'d4_actual_input_logical_isometry.json').write_text(json.dumps(report, indent=2)+'\n')


def test_actual_logical_input_isometry_with_global_signs(tmp_path):
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    mapping = json.loads((REPO_ROOT/'.collab/checks/20261118-142740-140449/pytest-outer-diagnostic/d4_actual_global_record_map.json').read_text())
    certify_logical_input(folder, origin=body.BODY_ORIGIN, program_name='d4_body_audited_program.json',
        snapshot_name='actual_snapshot_0.stim', mapping=mapping, c=0, side='W', candidate='g3o0kB')
