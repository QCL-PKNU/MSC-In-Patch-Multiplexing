"""Fresh frame synthesis and complete two-path instruments for other cells."""

import os
import json
from pathlib import Path

import pytest

from cultiv._outer import REPO_ROOT
from cultiv._outer._four_d4_frame_repair_test import synthesize_frame_candidate
from cultiv._outer._four_d4_frame_instrument_test import certify_complete_frame, certify_frame_negatives


@pytest.mark.parametrize('case,digest', [
    ('d3c1N_g3o0kA', '26ba24cdc0d105260253a7177c648e2201753564acc970eeb6860b5928a68dbc'),
    ('d3c2N_g3o0kB', '665c3e1ddfe798fda28f4d3a1ee5cb860e3c6889256fc1b0c05c98e8130f89e6'),
    ('d3c3S_g3o0kA', '040ad53bab644fa2de38aacc85352387848b61c2fb8d3d979e70ce726953ff33'),
])
def test_other_cell_complete_frame(tmp_path, case, digest):
    origin = REPO_ROOT / '.collab/checks/20261118-113838-411257/pytest-outer-diagnostic' / case
    parent = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    folder = parent / case
    folder.mkdir(exist_ok=True)
    synthesize_frame_candidate(origin, folder, round_digest=digest)
    for preterminal in (True, False):
        certify_complete_frame(folder, preterminal=preterminal, origin=origin, path=folder / 'd4_frame_candidate.json')


@pytest.mark.parametrize('case,check', [
    ('d3c1N_g3o0kA', '20261118-114651-747803'),
    ('d3c2N_g3o0kB', '20261118-115410-023237'),
    ('d3c3S_g3o0kA', '20261118-115410-023237'),
])
def test_other_frame_negative_controls(case, check):
    origin = REPO_ROOT / '.collab/checks/20261118-113838-411257/pytest-outer-diagnostic' / case
    path = REPO_ROOT / '.collab/checks' / check / 'pytest-outer-diagnostic' / case / 'd4_frame_candidate.json'
    candidate = json.loads(path.read_text())
    row = min(set(candidate['variable_rows'])-set(candidate['output_rows']))
    certify_frame_negatives(origin=origin, path=path, sign_row=row)
