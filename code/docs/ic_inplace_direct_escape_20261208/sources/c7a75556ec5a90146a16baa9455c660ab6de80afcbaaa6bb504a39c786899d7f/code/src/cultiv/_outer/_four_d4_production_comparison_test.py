"""Whole-program equality of two independently checked computational paths."""

import json
import pytest
from cultiv._outer import REPO_ROOT, _metrics


@pytest.mark.parametrize('paths', [
    [('20261118-124335-342246', 'exact_adapters'), ('20261118-130640-837509', 'factorized_cached_prefix')],
    [('20261118-140039-258563', 'exact_adapters'), ('20261118-135555-451060', 'factorized_cached_prefix')],
])
def test_actual_production_computational_paths_agree(paths):
    reports = [json.loads((REPO_ROOT / '.collab/checks' / check / 'pytest-outer-diagnostic' /
                          f'd4_d3c0W_actual_production_program_{adapter}.json').read_text()) for check, adapter in paths]
    a, b = reports
    fields = ['table', 'segments', 'wait', 'marks', 'boundary_state_problems', 'ledger', 'frame', 'contract',
              'n_qubits', 'n_records', 'program_digest', 'assembly', 'production_window_correspondence',
              'decomposition', 'pn_keys', 'pn_part', 'physical_round_flows', 'ctx_layout', 'd4_round_digest']
    problems = [f'physical program field differs: {field}' for field in fields if a[field] != b[field]]
    for row in reports:
        pf = row['program_flow']
        if not (pf['ok'] and pf['flow_space']['status'] == 'complete' and pf['target_claim']['ok']
                and pf['logical_instrument']['ok'] and row['prefix_contract']['status'] == 'certified'):
            problems.append('one complete program check is not certified')
        if row['production_acceptance'] or row['common_layout_accepted']:
            problems.append('diagnostic was incorrectly promoted to production acceptance')
    if a['program_flow']['logical_instrument'] != b['program_flow']['logical_instrument']:
        problems.append('logical instrument differs')
    _metrics.record('four_d4_actual_program_path_mismatch_count', 'actual_program_computational_paths', problems,
                    {'checks': [r[0] for r in paths], 'compared_fields': fields,
                     'program_digest': a['program_digest'], 'full_program_identical': not problems,
                     'scope': 'two computational adapters; original global-symbol run not included',
                     'production_acceptance': False})
