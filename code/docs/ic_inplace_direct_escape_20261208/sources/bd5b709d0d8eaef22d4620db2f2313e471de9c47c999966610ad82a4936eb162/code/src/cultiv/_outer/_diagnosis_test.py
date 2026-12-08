"""R3 A3 diagnosis acceptance (part of ``outer_draft_audit_mismatch_count``).

* d3 c0 (draft check passes): the independent recomputation agrees with the draft check (consistent).
* d5 c2 and d5 c3 (draft check fails): the first divergence is located, the verdict is reproduced from a second
  build, and a ``timeline_model_defect`` is accepted only if the fork's production layer counts reproduce the
  production event signature (otherwise it is reported as unexplained).
* The independent recomputation never contradicts the draft check (a draft 'ok' with a divergence, or a draft
  failure without one, is a tool mismatch).
* Fork registry: original digests equal the byte-frozen draft files.
"""

import hashlib
from pathlib import Path

from cultiv._outer import _diagnosis
from cultiv._outer import _forks_v2
from cultiv._outer import _metrics

CELLS = ((3, 0), (5, 2), (5, 3))


def test_diagnosis():
    probs, rep = [], {}
    for d, c in CELLS:
        r = _diagnosis.diagnose(d, c)
        rep[f'd{d}c{c}'] = {k: r[k] for k in ('verdict', 'first_count_divergence', 'n_count_divergences', 'nt_rounds', 'merge_wait',
                                              'draft_check', 'fork_model_equals_production', 'reproduced',
                                              'model_signature_equal_full', 'model_signature_equal_in_production_scope',
                                              'model_events_beyond_b_conv')}
        if not r['reproduced']:
            probs.append(f'd{d} c{c}: diagnosis not reproduced by an independent build')
        draft_ok = bool(r['draft_check']['model_equals_production'])
        if r['verdict'] == 'unexplained':
            probs.append(f'd{d} c{c}: draft timeline check fails for an unexplained reason')
        if draft_ok != (r['verdict'] == 'consistent'):
            probs.append(f'd{d} c{c}: recomputation contradicts the draft check ({r["verdict"]}, draft {draft_ok})')
        if r['verdict'] == 'check_scope_defect_no_interface' and not (
                r['model_signature_equal_in_production_scope'] and r['model_events_beyond_b_conv']
                and r['merge_wait']['interface_built'] is False):
            probs.append(f'd{d} c{c}: scope-defect verdict without its evidence')
        if r['verdict'] == 'timeline_model_defect' and r['fork_model_equals_production'] is not True:
            probs.append(f'd{d} c{c}: model defect claimed but the fork counts do not reproduce production')
    root = Path(_diagnosis.__file__).resolve().parents[2]
    for name, f in _forks_v2.FORKS.items():
        if hashlib.sha256((root / f['original_file']).read_bytes()).hexdigest() != f['original_sha256']:
            probs.append(f'fork {name}: original digest differs from the frozen draft')
    _metrics.record('outer_draft_audit_mismatch_count', 'diagnosis', probs, rep)
