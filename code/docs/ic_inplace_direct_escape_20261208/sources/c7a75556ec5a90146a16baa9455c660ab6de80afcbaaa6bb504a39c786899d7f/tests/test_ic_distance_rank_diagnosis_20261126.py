"""Rank diagnosis relative to unchanged d5 reference; no acceptance relaxation."""
from dataclasses import replace
import json
import os
from pathlib import Path
from cultiv._construction._anchored_graft import _rank,make_anchored_graft_candidate,SeamCheck
from cultiv._construction._direct_graft import reserve_ablation_ancillas,protect_reference_bulk,ablate_reference_graft
from cultiv._construction._positioned_escape import SiteFrame
from cultiv._construction._escape_stage import make_hybrid_color_surface_code,make_post_escape_matchable_code
from cultiv.ic_distance_comparison import xy

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'code/docs/ic_distance_comparison_20261126'


def diagnose(checks,declared=None):
    checks=[(b,set(qs)) for b,qs in checks if qs]
    data=set().union(*(qs for b,qs in checks))
    qi={q:i for i,q in enumerate(data)}
    masks={b:[sum(1<<qi[q] for q in qs) for bb,qs in checks if bb==b] for b in 'XZ'}
    rx,rz=_rank(masks['X']),_rank(masks['Z'])
    return dict(active_data=len(data),rank_X=rx,rank_Z=rz,encoded_qubits=len(data)-rx-rz,
        anticommuting_pairs=sum((a&b).bit_count()%2 for a in masks['X'] for b in masks['Z']),
        unused_declared_data=xy(set(declared or [])-data))


def test_reference_rank_diagnosis():
    rows=[]
    for d in (3,5):
        for stage,f in [('grown',lambda:make_hybrid_color_surface_code(dcolor=d,dsurface=15,obs_location='right')),
                        ('final',lambda:make_post_escape_matchable_code(dcolor=d,dsurface=15))]:
            code=f()
            rows.append(dict(d=d,source='unchanged_reference',stage=stage,
                diagnosis=diagnose([(t.basis,t.data_set) for t in code.tiles],code.data_set)))
    r=json.loads((OUT/'d5_same_hardware_graft_search.json').read_text())[0]
    c=make_anchored_graft_candidate(dcolor=5,dsurface=15,frame=SiteFrame(origin=4),
        local_policy='reference',seam_extent='to_boundaries')
    c=protect_reference_bulk(reserve_ablation_ancillas(c))
    c=replace(c,added=[SeamCheck(t['basis'],frozenset(complex(*q) for q in t['data']),
        tuple(complex(*q) for q in t['ancillas'])) for t in r['selected']])
    for stage,candidate in [('grown',c),('final',ablate_reference_graft(c))]:
        rows.append(dict(d=5,source='origin_4_candidate',stage=stage,
            diagnosis=diagnose(candidate.all_checks,candidate.data)))
    text=json.dumps(rows,indent=2)+'\n'
    (OUT/'final_code_rank_diagnosis.json').write_text(text)
    (Path(os.environ['COLLAB_METRICS_FILE']).parent/'final_code_rank_diagnosis.json').write_text(text)

