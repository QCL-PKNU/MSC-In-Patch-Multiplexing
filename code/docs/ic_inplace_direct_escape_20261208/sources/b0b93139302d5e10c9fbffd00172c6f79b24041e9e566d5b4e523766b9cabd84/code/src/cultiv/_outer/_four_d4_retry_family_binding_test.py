"""Fresh constructor checks for all four real sources after binding hardening."""
import json
import os
from pathlib import Path
import pytest
from cultiv._outer import _metrics
from cultiv._outer._four_d4_full_program_test import CASES
from cultiv._outer._four_d4_retry_family_test import load_family


@pytest.mark.parametrize('case',CASES,ids=['c0','c1','c2','c3'])
def test_all_actual_source_prefix_bindings(case):
    c, side, *_ = case
    family = load_family(case)
    assert family.prefix_binding['exact_physical_prefix_equal']
    report = dict(family.prefix_binding, source_digest=family.source_digest,
                  source_noisy_digest=family.source_noisy_digest, production_acceptance=False)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    (folder/f'd3c{c}{side}_family_source_binding.json').write_text(json.dumps(report,indent=2)+'\n')
    _metrics.record('four_d4_retry_source_binding_mismatch_count',f'd3c{c}{side}',[],report)
