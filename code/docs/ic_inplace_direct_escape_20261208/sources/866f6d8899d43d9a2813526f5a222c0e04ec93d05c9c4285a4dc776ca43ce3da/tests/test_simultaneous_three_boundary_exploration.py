"""Record schedule experiments; passing this diagnostic is NOT acceptance."""
import hashlib
import itertools
import json
import os
import time
from pathlib import Path

import gen
import numpy as np

from cultiv._construction._simultaneous_three_boundary import (
    candidates, make_simultaneous_three_boundary_escape, make_simultaneous_round)
from cultiv._construction._direct_graft import make_direct_graft_round
from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
from cultiv._decoding._desaturation_sampler import _DemError


def test_separate_simultaneous_order_experiments():
    out = Path(os.environ['COLLAB_METRICS_FILE']).parent
    c, f, _, cert = candidates()
    assert cert['three_interface_witness_passed']
    for code in (c, f):
        for first in (False, True):
            assert make_simultaneous_round(code, seam_first=first).circuit == \
                   make_direct_graft_round(code, seam_first=first).circuit
    inventory = dict(
        added=[dict(basis=t.basis, data=[str(q) for q in t.data],
                    ancillas=[str(q) for q in t.ancillas]) for t in c.added],
        fixed_local=[dict(basis=t.basis, data=[str(q) for q in t.data_set],
                          ancilla=str(t.measure_qubit), flags=sorted(t.flags))
                     for t in c.fixed.tiles if any(abs(q-(8+2j))<6 for q in t.data_set)])
    (out/'simultaneous_inventory.json').write_text(json.dumps(inventory, indent=2)+'\n')
    rows = []
    orders = list(itertools.permutations((-1j, -1, 1, 1j)))
    modes = [(True, p) for p in orders] + [(False, p) for p in orders]
    for index, (first, order) in enumerate(modes):
        start = time.monotonic()
        row = dict(index=index, seam_first=first, x_order=[str(q) for q in order],
                   scientific_gate_passed=False)
        try:
            circuit, parts = make_simultaneous_three_boundary_escape(
                seam_first=first, x_order=order)
            row.update(input_channel=parts['input_channel'], ticks=circuit.num_ticks,
                       qubits=circuit.num_qubits,
                       circuit_sha256=hashlib.sha256(str(circuit).encode()).hexdigest())
            noisy = gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(circuit)
            dem = noisy.detector_error_model(allow_gauge_detectors=False)
            faults = [_DemError.from_error_instruction(i)
                      for i in dem.flattened() if i.type == 'error']
            seen, pairs = {}, []
            for fault in faults:
                if fault.det_set in seen and seen[fault.det_set] != fault.obs_mask:
                    pairs.append(dict(detectors=sorted(fault.det_set), obs=fault.obs_mask))
                seen[fault.det_set] = fault.obs_mask
            row.update(single_terms=len(faults), collisions=pairs,
                       undetected_logicals=sum(not e.det_set and bool(e.obs_mask) for e in faults))
            # Only first baseline and collision-free candidates need full MWPM
            # during exploration. All accepted candidates are audited separately.
            if index == 0 or not pairs:
                decoder = AnchoredDesaturationDecoder(noisy)
                errors = kept = 0
                for s in range(0, len(faults), 1024):
                    batch = faults[s:s+1024]
                    dets = np.zeros((len(batch), dem.num_detectors), dtype=np.bool_)
                    for i, e in enumerate(batch):
                        dets[i, list(e.det_set)] = True
                    keep, pred, gaps = decoder.decode(dets)
                    assert np.isfinite(gaps[keep]).all()
                    actual = np.array([bool(e.obs_mask) for e in batch])
                    errors += int(np.count_nonzero(pred[keep] ^ actual[keep]))
                    kept += int(keep.sum())
                row.update(misdecoded=errors, kept=kept, doublets=decoder.num_doublets)
                row['scientific_gate_passed'] = not (errors or pairs or row['undetected_logicals'])
            (out/f'simultaneous_order_{index}.stim').write_text(str(circuit)+'\n')
        except Exception as ex:
            row['exception'] = dict(type=type(ex).__name__, message=str(ex))
        row['seconds'] = time.monotonic()-start
        rows.append(row)
        (out/'simultaneous_order_search.json').write_text(json.dumps(rows, indent=2)+'\n')
        print(json.dumps({k:v for k,v in row.items() if k != 'input_channel'}), flush=True)
        if row['scientific_gate_passed']:
            break
    assert rows and rows[0]['collisions'], 'baseline changed; review before interpreting'
