"""Necessary syndrome projections for the unresolved P2 observable."""

import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import stim

from cultiv._outer import REPO_ROOT, _metrics
from cultiv._outer._boundary_frame_algebra import bits
from cultiv._construction import _pheno_window as pwin


def test_actual_d4_css_syndrome_projections(tmp_path):
    origin = REPO_ROOT / '.collab/checks/20261118-105005-136691/pytest-outer-diagnostic'
    raw = (origin / 'd4_window_ideal.stim').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == '279838f1fc35587591b6a63b81b6de8997498ead4975f234c547d1bbcfccb04f'
    meta = json.loads((origin / 'd4_window_metadata.json').read_text())
    errors = pwin.dem_errors(pwin._dem(stim.Circuit(raw.decode()), decompose=False))
    bases = [{b for j in bits(d['records']) for _, b in meta['recmeta'][j]['pauli']} for d in meta['detectors']]
    reports = {}
    for basis in ('X', 'Z'):
        kept = [i for i, b in enumerate(bases) if basis in b]
        idx = {q: i for i, q in enumerate(kept)}
        projected = sorted({(tuple(idx[d] for d in ds if d in idx), int(3 in obs)) for ds, obs in errors})
        projected = [(ds, p) for ds, p in projected if ds or p]
        reports[basis] = {'original_detector_indices': kept, 'n_detectors': len(kept),
                         'errors': projected, 'n_errors': len(projected),
                         'degree_counts': dict(Counter(len(ds) for ds, _ in projected)),
                         'n_hyper': sum(len(ds) > 2 for ds, _ in projected),
                         'observable': 3, 'physical_acceptance': False,
                         'scope': 'necessary projected syndrome problem; lower bound only'}
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    (folder / 'd4_g3B_css_syndrome_projections.json').write_text(json.dumps(reports)+'\n')
    _metrics.record('four_d4_joint_tool_mismatch_count', 'd4_g3B_css_syndrome_projections', [],
                    {b: {k: v for k, v in r.items() if k not in ('errors', 'original_detector_indices')} for b, r in reports.items()})
