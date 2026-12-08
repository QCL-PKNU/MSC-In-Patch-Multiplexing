"""Exact backward prefix decisions factored across disjoint circuit components.

The original exact backward decider is applied to each nontrivial tensor
factor; component signs are multiplied. The global Stim checks of BOTH signs
and global complete snapshot membership remain unchanged. Controlled circuits
fall back to the original unfactored verifier.
"""
import stim
from cultiv._construction import _exact_flow as ef
from cultiv._outer import _four_d4_factor as factor, _four_d4_flow as flow


def verify_prefix_relations(circuit, relations, *, snapshot=None):
    partition = factor.factor(circuit)
    if partition is None:
        return flow.verify_prefix_relations(circuit, relations, snapshot=snapshot)
    parts, _ = partition
    n = circuit.num_qubits
    qmap, rmap = {}, {}
    for j, part in enumerate(parts):
        qmap.update({q:(j,i) for i,q in enumerate(part['qubits'])})
        rmap.update({r:(j,i) for i,r in enumerate(part['records'])})
    if set(qmap) != set(range(n)) or set(rmap) != set(range(circuit.num_measurements)):
        raise ValueError('factorization omits qubits or measurement records')
    sp = flow.SparseSpan(snapshot['flows'], n) if snapshot is not None and snapshot.get('status') == 'complete' else None
    failed, snap_bad = [], []
    calls = 0
    for row in relations:
        local, x, z, ps = {}, 0, 0, stim.PauliString(n)
        invalid = False
        for q,basis in row['pauli']:
            if type(q) is not int or not 0 <= q < n:
                invalid = True; break
            j,i = qmap[q]
            item = local.setdefault(j,[stim.PauliString(parts[j]['circuit'].num_qubits),[]])
            item[0][i] = basis
            ps[q] = basis
            x |= (basis in 'XY') << q
            z |= (basis in 'ZY') << q
        if invalid:
            failed.append(row['name']); continue
        recs, mask = [], row['records']
        if type(mask) is not int or mask < 0:
            raise ValueError('nonnegative record parity required')
        while mask:
            bit = mask & -mask
            r = bit.bit_length()-1
            if r not in rmap: raise ValueError('record outside prefix')
            recs.append(r)
            j,i = rmap[r]
            local.setdefault(j,[stim.PauliString(parts[j]['circuit'].num_qubits),[]])[1].append(i)
            mask ^= bit
        sign, possible = 0, True
        for j,(pauli, records) in sorted(local.items()):
            exact = ef.exact_flow(parts[j]['circuit'],stim.PauliString(len(pauli)),pauli,records)
            calls += 1
            if exact['status'] == 'no_flow':
                possible = False; break
            sign ^= exact['opposite_holds']
        holds, opposite = possible and sign == row['b'], possible and sign != row['b']
        out = -ps if row['b'] else ps
        one = stim.PauliString(n)
        hf = bool(circuit.has_flow(stim.Flow(input=one,output=out,measurements=recs),unsigned=False))
        hn = bool(circuit.has_flow(stim.Flow(input=one,output=-out,measurements=recs),unsigned=False))
        if not (holds and not opposite and holds == hf and opposite == hn):
            failed.append(row['name'])
        if sp is not None and sp.member((0,0,x,z,row['records'],row['b'])) != 'signed':
            snap_bad.append(row['name'])
    snap_status = None if snapshot is None else (snapshot.get('status') if sp is None else ('agree' if not snap_bad else 'disagree'))
    return {'ok':not failed and (snapshot is None or (sp is not None and not snap_bad)),
            'n_relations':len(relations),'failed':failed[:8],'n_failed':len(failed),
            'snapshot':snap_status,'snapshot_mismatch':snap_bad[:8],
            'exact_backward_components':len(parts),'exact_backward_calls':calls,
            'global_both_signs_cross_checked':True}
