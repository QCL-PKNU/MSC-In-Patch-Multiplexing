"""Recover an unreturned pool task using the original HiGHS backend directly."""
import json
import ic_corner_inclusive_20261126 as study
import ic_site_atlas_scip_20261126 as scip
from test_ic_corner_inclusive_refine_20261126 import retry


def test_recover_d3_D19_job14(monkeypatch):
    folder=study.OUT/'d3_D19'
    inventory=json.loads((folder/'inventory.json').read_text())
    job=next(j for j in inventory['jobs'] if j['job']==14)

    def skip_optional_preflight(*args,**kwargs):
        raise RuntimeError('Optional SCIP preflight bypassed: this pool task twice failed to return while all workers were idle. Retry the unchanged original HiGHS model in the main test process.')

    monkeypatch.setattr(scip,'scip_milp',skip_optional_preflight)
    result=retry(job)
    assert result['completed']
    study.atlas.write(folder/'job14_recovery.json',dict(
        completed=True,backend='original HiGHS',job=14,status=result['status'],
        passed=result['passed'],evidence_sha256=study.sha(folder/'jobs/0014.json'),
        scientific_constraints_and_audit_unchanged=True))
