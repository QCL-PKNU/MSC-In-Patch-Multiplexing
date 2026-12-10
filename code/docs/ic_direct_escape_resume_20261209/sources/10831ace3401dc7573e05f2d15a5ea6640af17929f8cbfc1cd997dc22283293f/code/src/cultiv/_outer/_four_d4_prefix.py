"""Early prefix extraction with the unchanged exact prefix-contract judges."""

import stim
import hashlib
from pathlib import Path

from cultiv._outer import _four_seam as fs

SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def cut_layers(circuit, count):
    """Exactly ``fs.join(fs.layers(circuit)[:count])``, stopping at the cut."""
    if type(count) is not int or count < 0:
        raise ValueError('nonnegative layer count required')
    out = stim.Circuit()
    if count == 0:
        return out
    ticks, pending = 0, False
    for op in circuit.flattened():
        out.append(op)
        pending = op.name != 'TICK'
        if not pending:
            ticks += 1
            if ticks == count:
                return out
    if pending:
        out.append('TICK')
    return out


def prefix_contract(d, c, circuit, gmap, key2idx, *, b_prep, snapshot=True, max_snapshot_qubits=4000):
    # Same relation builder, full two-path snapshot and exact two-decider
    # per-relation judge. Only extraction avoids traversing the later body.
    try:
        rels = fs.prefix_relations(d, c, fs.connected_to_master(d, c, gmap), key2idx)
        pre = cut_layers(circuit, b_prep)
        snap = None
        if snapshot:
            if pre.num_qubits > max_snapshot_qubits:
                raise fs.BlockedPath('blocked_prefix_map', f'snapshot of {pre.num_qubits} qubits above the limit {max_snapshot_qubits}')
            snap = fs.flow_space(pre)
            if snap['status'] != 'complete':
                raise fs.BlockedPath('blocked_prefix_map', f'boundary snapshot not complete: {snap.get("reason")}')
        result = fs.verify_prefix_relations(pre, rels, snapshot=snap)
    except fs.BlockedPath as ex:
        return {'ok': False, 'status': ex.status, 'reason': ex.reason}
    except (fs.ci.ToolError, KeyError, IndexError, ValueError) as ex:
        return {'ok': False, 'status': 'blocked_prefix_map', 'reason': f'{type(ex).__name__}: {str(ex)[:200]}'}
    return dict(result, status='certified' if result['ok'] else 'blocked_prefix_map',
                reason=None if result['ok'] else 'a moved relation fails its exact decision or the snapshot comparison')
