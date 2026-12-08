import json
import os
from pathlib import Path
from cultiv.ic_capacity import audit_parallel_ic


def test_first_D15_witness():
    root=Path(__file__).resolve().parents[1]
    packing=json.loads((root/'.collab/checks/20261126-095728-327441/pytest-outer-diagnostic/packing_D15.json').read_text())
    r,ideal,noisy=audit_parallel_ic(packing,shots=20000,seed=202611260015)
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/'pilot_execution_D15.json').write_text(json.dumps(r,indent=2)+'\n')
    (out/'pilot_D15_ideal.stim').write_text(str(ideal))
    (out/'pilot_D15_noisy.stim').write_text(str(noisy))
