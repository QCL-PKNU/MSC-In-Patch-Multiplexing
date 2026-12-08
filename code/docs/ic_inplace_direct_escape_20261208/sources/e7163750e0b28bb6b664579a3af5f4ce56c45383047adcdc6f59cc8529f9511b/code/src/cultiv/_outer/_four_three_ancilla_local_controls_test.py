"""Mutation controls on a real three-ancilla local completion, not a toy code."""
import json
import pytest
from cultiv._construction import _common_interface as ci
from cultiv._outer import REPO_ROOT, _four_seam as fs, _four_d4 as d4
from cultiv._outer import _four_three_ancilla_local as local
from cultiv._outer._four_three_ancilla_diagnostic_test import augment


def test_real_three_ancilla_geometry_and_group_mutations():
    seed=json.loads((REPO_ROOT/'.collab/checks/20261118-224117-827964/pytest-outer-diagnostic/d5_resume_candidate.json').read_text())
    selected=next(h['selected'] for h in reversed(seed['history']) if h['solver']['status']=='sat')
    dom=augment(dict(d4.augmented_domain(fs.seam_domain(5,0,'W','g3o0kB','D3'),
                      'D4b',include_rho=True),capacity=4),selected)
    complete=local.localise(dom,selected,timeout_seconds=30,iterations=200)
    assert complete['ok']
    rows=list(complete['selected_x'])+[{'tile':t,'centres':(() if t.measure is None else (fs._k(t.measure),)),'kind':'unchanged'}
                                      for t in complete['fixed_x']]
    assert local.certify_selected(dom,selected,rows,complete['algebra'])['ok']
    i=next(i for i,r in enumerate(rows) if r['kind']=='three_ancilla_diagnostic')
    row=rows[i]
    for replacement in (dict(row,centres=row['centres'][:-1]),
                        dict(row,primitive=None),
                        dict(row,tile=ci.Tile(row['tile'].pauli,row['primitive'].path[1]))):
        changed=list(rows);changed[i]=replacement
        with pytest.raises(ValueError,match='declared local'):
            local.certify_selected(dom,selected,changed,complete['algebra'])
    with pytest.raises(ValueError,match='declared local'):
        local.certify_selected(dict(dom,three_primitives=[]),selected,rows,complete['algebra'])
    with pytest.raises(ValueError,match='span'):
        local.certify_selected(dom,selected,[r for r in rows if r['kind']!='three_ancilla_diagnostic'],
                               complete['algebra'])
    with pytest.raises(ValueError,match='marker'):
        local.certify_selected(dict(dom,three_ancilla_diagnostic=False),selected,rows,complete['algebra'])
