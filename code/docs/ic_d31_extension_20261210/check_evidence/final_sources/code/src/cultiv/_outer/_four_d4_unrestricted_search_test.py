"""Full declared capacity2 D4 domain with necessary cuts only.

No direct-hit, template-change, local-radius, regular-strip or syndrome-only
heuristic restriction is imported. Solver timeout/UNSAT is not a formal
physical impossibility certificate.
"""
import hashlib
import json
import os
from pathlib import Path
from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs
from cultiv._outer import _four_d4 as d4
from cultiv._outer._four_d4_joint_grouped import GroupedCompletionModel


def test_d5_unrestricted_necessary_constraints(tmp_path):
    source=REPO_ROOT/'.collab/checks/20261118-231050-612608/pytest-outer-diagnostic/d5_resume_candidate.json'
    raw=source.read_bytes();seed=json.loads(raw)
    dom=d4.augmented_domain(fs.seam_domain(5,0,'W','g3o0kB','D3'),'D4b',include_rho=True)
    assert dom['capacity']==2
    model=GroupedCompletionModel(dom,backend='finite_domain')
    model.seed_constraints(seed,minimum_distance=15)
    folder=Path(os.environ['COLLAB_METRICS_FILE']).parent
    scope={'capacity':2,'minimum_distance':15,'heuristic_restrictions':[],
           'physical_acceptance':False,'source_sha256':hashlib.sha256(raw).hexdigest()}
    (folder/'d5_unrestricted_scope.json').write_text(json.dumps(scope,indent=2)+'\n')
    result=model.solve(timeout_seconds=300,iterations=12,minimum_distance=15,
                       checkpoint=folder/'d5_unrestricted_candidate.json')
    _metrics.record('four_d4_unrestricted_search_mismatch_count','d5',[],dict(scope,result=result))
