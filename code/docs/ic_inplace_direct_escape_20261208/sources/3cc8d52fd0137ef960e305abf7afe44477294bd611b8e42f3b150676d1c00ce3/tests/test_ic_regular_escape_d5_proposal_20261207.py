"""PROPOSAL ONLY: test new d5 k=1 branches in the full parallel IC layouts.

The new protocols remain explicitly identified. d5 k=1 candidates are not
inserted into the approved k=2 branch family. Unresolved winners are never
reselected or silently counted as a rejection.
"""
from pathlib import Path
import json
import shutil
import pytest
import ic_regular_escape_branch_audit_20261207 as branches
import test_ic_edge_first_validation_20261207 as v

ROOT=v.ROOT
OLD=ROOT/'code/docs/ic_edge_first_validation_20261207'
OUT=ROOT/'code/docs/ic_regular_escape_d5_proposal_20261207'
NEW=[ROOT/'code/docs'/f'ic_regular_escape_{name}_20261207' for name in ('deformation','allocated','transport')]


def prepare(d,D):
    folder=OUT/f'd{d}_D{D}';folder.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(OLD/f'd{d}_D{D}'/'ic_million.json',folder/'ic_million.json')
    entries=[]
    for old in sorted((OLD/f'd{d}_D{D}'/'jobs').glob('*.json')):
        row=v.read(old);selected=old;protocol='previous_direct_graft'
        if not row['passed']:
            for source in NEW:
                p=source/f'd{d}_D{D}'/'jobs'/old.name
                if not p.exists():continue
                r=v.read(p)
                if r.get('audit',{}).get('passed') and r.get('final_encoded_qubits')==1:
                    assert d==5 and not r['endpoint_contract_satisfied']
                    r=dict(r,passed=True,passed_under_proposed_k1_contract=True,approved_endpoint_contract_satisfied=False,adopted=False)
                    row=r;selected=p;protocol=source.name;break
        row=dict(row,selected_protocol=protocol,
                 selected_source=str(selected.relative_to(ROOT)),selected_source_sha256=v.study.sha(selected))
        (folder/'jobs').mkdir(parents=True,exist_ok=True)
        if row['passed']:shutil.copyfile(selected.with_suffix('.stim'),folder/'jobs'/old.with_suffix('.stim').name)
        v.write(folder/'jobs'/old.name,row)
        entries.append(dict(job=row['job'],passed=row['passed'],protocol=protocol,
                            source=row['selected_source'],sha256=row['selected_source_sha256']))
    v.write(folder/'selection.json',dict(entries=entries,layout_sha256=v.study.sha(v.LAYOUTS/f'd{d}_D{D}.json'),
        source_wrapper_sha256=v.study.sha(Path(__file__)),new_layout_is_fixed=True,
        original_IC_prefix_unchanged=True,d5_endpoint_contract='UNAPPROVED proposal: k=1 for newly added branches; original k=2 branches retained'))


@pytest.mark.parametrize('d,D',[(5,D) for D in (19,23)],ids=[f'd5_D{D}' for D in (19,23)])
def test_all_selected_protocols_in_full_parallel_layout(d,D):
    # The alternative endpoint is deliberately isolated from the approved
    # d5 results. Every selected source is complete and physically audited.
    prepare(d,D)
    original=v.OUT
    try:
        v.OUT=OUT
        branches.test_all_winners_in_full_parallel_layout(d,D)
    finally:v.OUT=original
