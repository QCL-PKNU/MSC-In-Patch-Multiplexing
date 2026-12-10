"""Retain the 48-site subset after rejecting the unsupported boundary orbit."""
from collections import Counter
from pathlib import Path
from itertools import combinations
import shutil
import stim
import ic_d27_extension_20261210 as ex
import test_ic_edge_first_validation_20261207 as v
import ic_d5_spaced_branches_20261209 as branches
from test_ic_d5_d23_recheck_20261209 import exact_channel

OUT=ex.OUT/'compatible'

def test_01_compatible_layout():
    p=ex.OUT/'layouts/d3_D27.json';old=ex.read(p)
    rejected=ex.read(ex.OUT/'attempts/d3/j1189_t0_ref/result.json')
    assert rejected['completed'] and not rejected['passed'] and 'anticommutes with obs' in rejected['error']
    sites=[s for s in old['layout']['selected'] if s['job']!=1189]
    assert len(sites)==48 and min(ex.distance(a,b) for a,b in combinations(sites,2))>=2
    counts=Counter(s['location_class'] for s in sites)
    r=dict(old,layout=dict(N=48,selected=sites,**{k:counts[k] for k in ('corner','edge','interior')}),
        canonical_jobs=[j for j in old['canonical_jobs'] if j!=1189],finite_geometry_optimal=False,
        subset_of=str(p.relative_to(ex.ROOT)),subset_source_sha256=ex.study.sha(p),
        excluded_orbit_job=1189,exclusion_reason='Current fixed output logical anticommutes with a local stabilizer; this constructor failed, not a global impossibility proof.')
    ex.write(OUT/'layouts/d3_D27.json',r)

def test_02_parallel_ic(monkeypatch):
    ex.configure();monkeypatch.setattr(v,'LAYOUTS',OUT/'layouts');monkeypatch.setattr(v,'OUT',OUT/'validation')
    v.test_parallel_ic_million(3,27)

def test_03_accept_canonical():
    ex.configure();layout=ex.read(OUT/'layouts/d3_D27.json');sources={};exact={}
    for job in layout['canonical_jobs']:
        choices=[]
        for p in (ex.OUT/'attempts/d3').glob(f'j{job:04d}_*/result.json'):
            r=ex.read(p)
            if r.get('completed') and r.get('passed'):choices.append((p,r))
        assert choices,f'd3 job{job} still unvalidated'
        p,row=sorted(choices,key=lambda t:str(t[0]))[0];cp=p.with_suffix('.stim')
        e,initial,final=v.saved_example(row,stim.Circuit(cp.read_text()))
        assert ex.study.atlas.cmp.digest(e.circuit)==row['circuit_sha256']
        exact[str(job)]=exact_channel(e,initial,final,row['audit']['complete_channel'])
        for site in layout['layout']['selected']:
            if site['job']!=job:continue
            used={26+1j**site['turn']*(q-26) for q in e.required_qubits}
            assert used<=ex.study.allocation(27)
            if job!=1:assert used<=ex.make_surface_code(27,27).used_set
        dest=OUT/f'validation/d3_D27/jobs/{job:04d}.json'
        ex.write(dest,dict(row,accepted_source=str(p.relative_to(ex.ROOT)),accepted_source_sha256=ex.study.sha(p)))
        shutil.copyfile(cp,dest.with_suffix('.stim'))
        sources[str(p.relative_to(ex.ROOT))]=ex.study.sha(p);sources[str(cp.relative_to(ex.ROOT))]=ex.study.sha(cp)
    ex.write(OUT/'validation/d3_D27/canonical_acceptance.json',dict(completed=True,
        exact_signed_channels=exact,source_sha256=sources,source_script_sha256=ex.study.sha(__file__)))

def test_04_all_winners(monkeypatch):
    ex.configure();monkeypatch.setattr(v,'LAYOUTS',OUT/'layouts');monkeypatch.setattr(v,'OUT',OUT/'validation')
    assert ex.read(OUT/'validation/d3_D27/canonical_acceptance.json')['completed']
    branches.test_all_winners_in_full_parallel_layout(3,27)
    r=ex.read(OUT/'validation/d3_D27/branch_validation.json')
    assert r['validated_branches']==48 and r['unresolved_branches']==r['trials_with_unresolved_winner']==0
