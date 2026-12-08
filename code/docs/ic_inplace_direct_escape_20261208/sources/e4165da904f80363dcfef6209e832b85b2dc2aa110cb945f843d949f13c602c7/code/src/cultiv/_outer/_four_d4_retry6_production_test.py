"""Actual complete retry assembly and unchanged exact prefix/instrument judges."""

import json
import os
from pathlib import Path

import pytest

from cultiv._outer import _four_seam as fs, _four_d4_post as post
from cultiv._outer._four_d4_production_test import run_computational_adapters
from cultiv._outer._four_d4_body_audit_test import install_body_capture


@pytest.mark.parametrize('c,side,colour', [(0, 'W', 'B'), (1, 'N', 'A'), (2, 'N', 'B'), (3, 'S', 'A')])
def test_actual_complete_retry_six(tmp_path, monkeypatch, c, side, colour):
    folder = install_body_capture(tmp_path, monkeypatch)
    def assemble(*args, **kwargs):
        kwargs['k'] = 6
        return post.actual_instance(*args, **kwargs)
    monkeypatch.setattr(fs, 'actual_instance', assemble)
    result = run_computational_adapters(tmp_path, monkeypatch, factorized=True, verified_prefix=False,
                                        case=(3, c, side, f'g3o0k{colour}'))
    (folder/f'd4_d3c{c}{side}_retry6.json').write_text(json.dumps(result, indent=2)+'\n')
    assert result['program_flow']['ok'] and result['prefix_contract']['ok']
    assert result['restart_certificate']['ok'] and result['restart_certificate']['k'] == 6
    assert not result['boundary_state_problems']
    assert not result['production_window_correspondence']['gap']['differences']
    assert not result['production_acceptance']
