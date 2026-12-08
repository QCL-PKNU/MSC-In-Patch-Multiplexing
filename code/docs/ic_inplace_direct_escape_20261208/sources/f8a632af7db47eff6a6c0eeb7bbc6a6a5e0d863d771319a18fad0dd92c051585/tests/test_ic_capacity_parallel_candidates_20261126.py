import json
import os
from pathlib import Path
import pytest
from cultiv.ic_capacity import audit_parallel_ic


@pytest.mark.parametrize('D',[19,23])
def test_known_witness(D):
    root=Path(__file__).resolve().parents[1]
    path=root/f'.collab/checks/20261126-100044-479553/pytest-outer-diagnostic/symmetric_D{D}.json'
    packing=json.loads(path.read_text())
    r,ideal,noisy=audit_parallel_ic(packing,shots=20000,seed=202611260000+D)
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/f'execution_D{D}.json').write_text(json.dumps(r,indent=2)+'\n')
    (out/f'D{D}_ideal.stim').write_text(str(ideal))
    (out/f'D{D}_noisy.stim').write_text(str(noisy))
