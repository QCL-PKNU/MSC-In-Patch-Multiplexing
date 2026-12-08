"""Fail-closed restart proof over the complete emitted physical stream.

Failed attempts remain in the stream. Neighbours continue without a data
reset. Every internal output/influence is reset-dominated; earlier internal
records cannot control any operation or annotation after success starts.
"""

import stim

from cultiv._construction import _surface_finish_circuit as sfc
from cultiv._outer import _four_seam as fs
from cultiv._outer._four_d4_restart import LOCAL_NOISE, ANNOTATIONS


def qubits(op):
    return {t if isinstance(t, int) else t[1] for t in op.targets
            if isinstance(t, int) or (isinstance(t, tuple) and t[0] in ('x', 'y', 'z'))}


def certify_restart(sch, fx, *, retained_outputs, neighbour_data):
    prod, table = sch['prod'], sch['table']
    neighbour_data = set(neighbour_data)
    problems = list(fs.schedule_problems(sch, fx, table['offsets'], table['k']))
    start = table['T_success']
    tracked = set().union(*(qubits(op) for block in fx['stream'].blocks[:fx['n_ic_layers']]
                           for op in block if op.name not in ANNOTATIONS))
    neighbours = {q for qs in prod.side_qubits.values() for q in qs}
    if tracked & neighbours:
        problems.append('internal and neighbour qubits overlap')
    failed_records = {r for row in sch['failed'] for r in row['gmap']}
    if len(failed_records) != sum(len(row['gmap']) for row in sch['failed']):
        problems.append('failed record maps overlap')
    if failed_records & set(sch['gmap']):
        problems.append('success and failed record maps overlap')
    initialized, record = set(), 0
    local_noise, references, bad_count = 0, 0, 0
    def bad(message):
        nonlocal bad_count
        bad_count += 1
        if len(problems) < 20:
            problems.append(message)
    for tick, block in enumerate(prod.stream.blocks):
        for op in block:
            qs = qubits(op)
            refs = [t[1] for t in op.targets if isinstance(t, tuple) and t[0] == 'rec']
            references += len(refs)
            if any(r < 0 or r >= record for r in refs):
                bad(f'noncausal record at layer {tick}')
            if tick >= start and failed_records.intersection(refs):
                bad(f'failed internal record reused at layer {tick}')
            if op.name not in ANNOTATIONS:
                if tick < start and qs & tracked and qs - tracked:
                    bad(f'internal prefix couples to another subsystem at layer {tick}')
                if tick < start and qs & neighbours and failed_records.intersection(refs):
                    bad(f'failed internal record controls neighbour at layer {tick}')
                gd = stim.gate_data(op.name)
                if gd.is_reset and qs & neighbour_data:
                    bad(f'neighbour data restarted at layer {tick}')
                if tick >= start:
                    pending = (qs & tracked) - initialized
                    if gd.is_reset and not gd.produces_measurements:
                        initialized |= qs & tracked
                    elif op.name in LOCAL_NOISE:
                        local_noise += len(pending)
                    elif pending:
                        bad(f'uninitialized internal influence {op.name} at layer {tick}')
            record += sfc._n_meas(op.name, op.targets)
    missing = (set(retained_outputs) & tracked) - initialized
    if missing:
        problems.append(f'{len(missing)} retained internal outputs never reset')
    if record != prod.stream.n_meas:
        problems.append('record count differs from emitted stream')
    if not 0 <= start < len(prod.stream.blocks):
        problems.append('success interval is absent')
    return {'ok': not problems, 'problems': problems, 'violation_count': bad_count,
            'rule': 'complete_success_reset_dominance_and_failed_record_isolation',
            'k': table['k'], 'tracked_qubits': len(tracked),
            'initialized_qubits': len(initialized), 'unretained_noise_only_qubits': len(tracked-initialized),
            'local_noise_before_reset': local_noise, 'failed_records': len(failed_records),
            'record_references_checked': references, 'full_layers': len(prod.stream.blocks),
            'physical_circuit_changed': False, 'production_acceptance': False}
