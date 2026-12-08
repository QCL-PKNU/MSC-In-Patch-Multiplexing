"""Exact reset-dominance premise for discarding earlier internal attempts.

A single-qubit, unobserved trace-preserving channel before that qubit's first
reset is erased by the reset. A qubit never subsequently used can be traced
out. Require a reset before every other operation and every retained output;
reject measurements, controls and correlated channels before initialization.
No physical gate or noise channel is removed by this diagnostic proof.
"""

import stim


LOCAL_NOISE = frozenset(('DEPOLARIZE1', 'X_ERROR', 'Y_ERROR', 'Z_ERROR', 'PAULI_CHANNEL_1'))
ANNOTATIONS = frozenset(('TICK', 'QUBIT_COORDS', 'SHIFT_COORDS', 'DETECTOR', 'OBSERVABLE_INCLUDE', 'MPAD'))


def reset_dominance(circuit, *, tracked, retained_outputs=()):
    tracked = set(tracked)
    initialized, touched = set(), set()
    noise_before_reset, violations = 0, []
    for index, inst in enumerate(circuit.flattened()):
        if inst.name in ANNOTATIONS:
            continue
        targets = {t.value for t in inst.targets_copy()
                   if t.is_qubit_target or t.is_x_target or t.is_y_target or t.is_z_target}
        targets &= tracked
        touched |= targets
        pending = targets-initialized
        gd = stim.gate_data(inst.name)
        if gd.is_reset and not gd.produces_measurements:
            initialized |= targets
        elif inst.name in LOCAL_NOISE:
            noise_before_reset += len(pending)
        elif pending:
            violations.append({'instruction': index, 'gate': inst.name, 'qubits': sorted(pending)})
    missing_outputs = set(retained_outputs) & tracked-initialized
    return {'ok': not violations and not missing_outputs,
            'tracked_qubits': len(tracked), 'initialized': sorted(initialized),
            'noise_only_unobserved': sorted(touched-initialized),
            'local_noise_before_reset': noise_before_reset,
            'violations': violations, 'uninitialized_retained_outputs': sorted(missing_outputs),
            'physical_circuit_changed': False, 'production_acceptance': False}
