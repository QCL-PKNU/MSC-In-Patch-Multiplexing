"""Cost-only analysis of saved circuits; no proposed circuit is constructed."""
import hashlib
import json

import stim

from test_ic_direct_escape_completion_20261208 import OUT, write


def test_existing_verification_cost():
    rows = []
    for key in ('d3_D15_j0075', 'd5_D15_j0119', 'd5_D15_j0280'):
        folder = OUT/'physical_v2/cat'/key
        path = folder/'circuit.stim'
        saved = json.loads((folder/'audit.json').read_text())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == saved['circuit_sha256']
        c = stim.Circuit(path.read_text())
        resets = {}; last_measurement = None
        tick = cx = flags = verification_cx = verification_ticks = 0
        for inst in c.flattened():
            if inst.name == 'TICK':
                tick += 1
            elif inst.name == 'CX':
                cx += len(inst.targets_copy())//2
            elif inst.name in ('R','RX','RZ'):
                for target in inst.targets_copy():
                    resets[target.value] = (tick,cx)
            elif inst.name in ('M','MX','MZ'):
                last_measurement = inst.targets_copy()[-1].value
            elif (inst.name == 'DETECTOR' and inst.gate_args_copy()[-2:] == [-1,-9]
                  and inst.targets_copy() == [stim.target_rec(-1)]):
                # Transition-product detectors can share these coordinates;
                # actual verifier flags are the immediate single measurement.
                before_tick,before_cx = resets[last_measurement]
                flags += 1
                verification_cx += cx-before_cx
                # One TICK follows the verifier measurement and detector.
                verification_ticks += tick-before_tick+1
        assert flags > 0
        assert flags%2 == verification_cx%2 == verification_ticks%2 == 0
        rows.append(dict(case=key,circuit_sha256=digest,original_ticks=c.num_ticks,
            current_preverification_rounds=2,proposed_postverification_rounds=1,
            added_CX=verification_cx//2,added_resets=flags//2,
            added_measurements=flags//2,added_ticks=verification_ticks//2,
            proposed_total_ticks=c.num_ticks+verification_ticks//2))
    write('post_data_verification_cost_proposal.json',dict(
        implemented=False,scientific_accepted=False,user_decision_required=True,
        scope='Cost of repeating one existing cat verification round after data coupling, with identical paths',
        caveat='No circuit synthesized or audited; costs do not imply fault tolerance or acceptance rate',
        rows=rows))
