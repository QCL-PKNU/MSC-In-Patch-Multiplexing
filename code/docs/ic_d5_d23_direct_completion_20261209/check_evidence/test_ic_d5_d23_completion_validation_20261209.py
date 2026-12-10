"""Validate the same complete 16-site parallel layout after an accepted witness."""
from pathlib import Path
import shutil
import ic_d5_d23_completion_20261209 as c
import ic_d5_spaced_branches_20261209 as branches


def test_01_prepare_validated_witness():
    pointer=c.main.read(c.STOP);source=c.ROOT/pointer['path']
    assert c.study.sha(source)==pointer['sha256']
    row=c.main.read(source);assert row['completed'] and row['passed']
    assert row['origin_xy']==[24.0,-2.0] and row['D']==23 and row['d']==5
    assert row['construction']['schedule']==[5,2]
    original=c.main.OUT/'sixteen';old_layout=original/'layouts/d5_D23.json'
    layout=c.OUT/'layouts/d5_D23.json';layout.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(old_layout,layout);assert c.study.sha(layout)==c.study.sha(old_layout)
    vp=c.OUT/'validation/d5_D23';vp.mkdir(parents=True,exist_ok=True)
    inputs={str(source.relative_to(c.ROOT)):c.study.sha(source),str(old_layout.relative_to(c.ROOT)):c.study.sha(old_layout)}
    # The IC prefix is unchanged; retain the exact existing million-shot result.
    for name in ('ic_million.json','ic_ideal.stim','ic_noisy.stim'):
        p=original/'validation/d5_D23'/name
        shutil.copyfile(p,vp/name);inputs[str(p.relative_to(c.ROOT))]=c.study.sha(p)
    for j in (1,38,77,519):
        src=source if j==519 else original/f'validation/d5_D23/jobs/{j:04d}.json'
        r=c.main.read(src);assert r['completed'] and r['passed']
        dst=vp/'jobs'/f'{j:04d}.json'
        c.study.atlas.write(dst,dict(r,completion_source=str(src.relative_to(c.ROOT)),completion_source_sha256=c.study.sha(src)))
        shutil.copyfile(src.with_suffix('.stim'),dst.with_suffix('.stim'))
        inputs[str(src.relative_to(c.ROOT))]=c.study.sha(src)
        inputs[str(src.with_suffix('.stim').relative_to(c.ROOT))]=c.study.sha(src.with_suffix('.stim'))
    c.study.atlas.write(c.OUT/'validation_inputs.json',dict(source_sha256=inputs,
        selected_witness=str(source.relative_to(c.ROOT)),same_16_positions=True,IC_million_reused_unchanged=True,
        new_adaptive_trials=10000))


def test_02_all_sixteen_winners(monkeypatch):
    monkeypatch.setattr(c.main.validation,'LAYOUTS',c.OUT/'layouts')
    monkeypatch.setattr(c.main.validation,'OUT',c.OUT/'validation')
    branches.test_all_winners_in_full_parallel_layout(5,23)
    result=c.main.read(c.OUT/'validation/d5_D23/branch_validation.json')
    assert result['completed'] and result['validated_branches']==16 and result['unresolved_branches']==0
    assert result['trials_with_unresolved_winner']==0 and all(r['passed'] for r in result['sites'])
