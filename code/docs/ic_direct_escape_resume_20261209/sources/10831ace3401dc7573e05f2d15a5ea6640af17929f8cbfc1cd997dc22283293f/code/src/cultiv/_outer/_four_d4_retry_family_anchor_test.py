"""Join complete family artifacts to the independent maximum-retry assemblies."""
import hashlib
import json
import os
from pathlib import Path
from cultiv._outer import REPO_ROOT, _metrics
from cultiv._outer._four_d4_retry_family_test import K6
from cultiv._outer._four_d4_full_program_test import CASES

FAMILY_CHECKS = ['20261119-012459-970490','20261119-012503-729849',
                 '20261119-013344-435261','20261119-013350-180171']


def test_all_four_family_maximum_anchors():
    root = REPO_ROOT/'.collab/checks'
    rows = []
    for c,side,*_ in CASES:
        origin = root/FAMILY_CHECKS[c]/'pytest-outer-diagnostic'
        family_path = origin/f'd3c{c}{side}_complete_retry_family.json'
        family = json.loads(family_path.read_text())
        actual_path = root/K6[c]/'pytest-outer-diagnostic'/f'd4_d3c{c}{side}_retry6.json'
        actual = json.loads(actual_path.read_text())
        six = family['programs'][6]
        assert [r['k'] for r in family['programs']] == list(range(7))
        assert six['program_digest'] == actual['program_digest']
        assert actual['program_flow']['ok'] and actual['restart_certificate']['ok'] and actual['prefix_contract']['ok']
        assert not actual['boundary_state_problems']
        with (origin/f'd3c{c}{side}_retry6_noisy.stim').open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest() == six['noisy_program_digest']
        rows.append({'case':[3,c,side], 'family_check':FAMILY_CHECKS[c],'independent_k6_check':K6[c],
                     'family_sha256':hashlib.sha256(family_path.read_bytes()).hexdigest(),
                     'actual_sha256':hashlib.sha256(actual_path.read_bytes()).hexdigest(),
                     'program_digest':six['program_digest'],'noisy_program_digest':six['noisy_program_digest']})
    report = {'all_four_maximum_retry_independent_equal':True,'families':rows,
              'complete_programs_constructed':28,'production_acceptance':False}
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    (folder/'all_four_retry_family_anchors.json').write_text(json.dumps(report,indent=2)+'\n')
    _metrics.record('four_d4_retry_family_anchor_mismatch_count','all_four',[],report)
