"""Fresh optimized certificates must equal completed original-oracle decisions.

The original checks were stopped after these positive certificates were
written, during redundant negative controls. They are not claimed as passed
checks; the new certificates are freshly generated. Completion of the full k2..5
checks remains separately required.
"""
import hashlib
import json
import os
from pathlib import Path
from cultiv._outer import REPO_ROOT, _metrics


def test_actual_factored_prefix_agrees_with_original_completed_positive_decisions():
    rows = []
    for c,side,old,new in [(0,'W','20261119-013148-909602','20261119-014346-442566'),
                           (1,'N','20261119-013152-550602','20261119-014350-158058')]:
        name = f'd3c{c}{side}_retry2_prefix_certificate.json'
        old_path = REPO_ROOT/f'.collab/checks/{old}/pytest-outer-diagnostic'/name
        new_path = REPO_ROOT/f'.collab/checks/{new}/pytest-outer-diagnostic'/name
        a,b = (json.loads(p.read_text()) for p in (old_path,new_path))
        assert a['inputs'] == b['inputs'] and a['snapshot'] == b['snapshot']
        assert a['contract']['ok'] and b['contract']['ok']
        assert {k:b['contract'][k] for k in a['contract']} == a['contract']
        assert a['source_program_digest'] == b['source_program_digest']
        rows.append({'case':[3,c,side,2],'old_positive_certificate_sha256':hashlib.sha256(old_path.read_bytes()).hexdigest(),
                     'new_certificate_sha256':hashlib.sha256(new_path.read_bytes()).hexdigest(),
                     'exact_inputs_snapshot_and_decision_equal':True})
    report = {'cases':rows,'production_acceptance':False}
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    (folder/'factored_actual_prefix_comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    _metrics.record('four_d4_factored_actual_prefix_mismatch_count','two_actual_prefixes',[],report)
