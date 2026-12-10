"""Parallel IC and complete same-state winner validation for fixed D27 layouts."""
from pathlib import Path
import shutil
import pytest
import stim
import ic_d27_extension_20261210 as ex
import ic_d5_spaced_branches_20261209 as branches
import test_ic_edge_first_validation_20261207 as v
from test_ic_d5_d23_recheck_20261209 import exact_channel

def test_01_freeze_layouts():
    for d in (3,5):
        source=ex.OUT/f'proposals/d{d}_D27.json';dest=ex.OUT/f'layouts/d{d}_D27.json'
        dest.parent.mkdir(exist_ok=True)
        if dest.exists():assert ex.study.sha(dest)==ex.study.sha(source)
        else:shutil.copyfile(source,dest)

@pytest.mark.parametrize('d',[3,5])
def test_02_parallel_ic(d,monkeypatch):
    ex.configure();monkeypatch.setattr(v,'LAYOUTS',ex.OUT/'layouts');monkeypatch.setattr(v,'OUT',ex.OUT/'validation')
    v.test_parallel_ic_million(d,27)

@pytest.mark.parametrize('d',[3,5])
def test_03_accept_canonical(d):
    ex.configure();layout=ex.read(ex.OUT/f'layouts/d{d}_D27.json');sources={};exact={}
    for jobid in layout['canonical_jobs']:
        choices=[]
        for p in (ex.OUT/f'attempts/d{d}').glob(f'j{jobid:04d}_*/result.json'):
            r=ex.read(p)
            if r.get('completed') and r.get('passed'):choices.append((p,r))
        assert choices,f'd{d} job{jobid} still unvalidated'
        p,row=sorted(choices,key=lambda x:str(x[0]))[0]
        cp=p.with_suffix('.stim');circ=stim.Circuit(cp.read_text())
        assert ex.study.atlas.cmp.digest(circ)==row['circuit_sha256']
        e,initial,final=v.saved_example(row,circ)
        exact[str(jobid)]=exact_channel(e,initial,final,row['audit']['complete_channel'])
        for site in layout['layout']['selected']:
            if site['job']!=jobid:continue
            used={26+1j**site['turn']*(q-26) for q in e.required_qubits}
            assert used<=ex.study.allocation(27)
            if row['origin_xy']!=[0,0]:assert used<=ex.make_surface_code(27,27).used_set
        dest=ex.OUT/f'validation/d{d}_D27/jobs/{jobid:04d}.json'
        ex.write(dest,dict(row,accepted_source=str(p.relative_to(ex.ROOT)),accepted_source_sha256=ex.study.sha(p)))
        shutil.copyfile(cp,dest.with_suffix('.stim'))
        sources[str(p.relative_to(ex.ROOT))]=ex.study.sha(p);sources[str(cp.relative_to(ex.ROOT))]=ex.study.sha(cp)
    ex.write(ex.OUT/f'validation/d{d}_D27/canonical_acceptance.json',dict(completed=True,
        exact_signed_channels=exact,source_sha256=sources,source_script_sha256=ex.study.sha(__file__)))

@pytest.mark.parametrize('d',[3,5])
def test_04_all_winners(d,monkeypatch):
    ex.configure();monkeypatch.setattr(v,'LAYOUTS',ex.OUT/'layouts');monkeypatch.setattr(v,'OUT',ex.OUT/'validation')
    assert ex.read(ex.OUT/f'validation/d{d}_D27/canonical_acceptance.json')['completed']
    branches.test_all_winners_in_full_parallel_layout(d,27)
    r=ex.read(ex.OUT/f'validation/d{d}_D27/branch_validation.json')
    assert r['validated_branches']==r['N'] and r['unresolved_branches']==0 and r['trials_with_unresolved_winner']==0
