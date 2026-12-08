"""Control: the generalized ablation family must contain Gidney's original.

This is pool coverage plus actual round flow verification, not an acceptance
claim about any newly designed edge/interior Escape.
"""
from dataclasses import replace
import json
from pathlib import Path
import pytest
import gen
import ic_corner_inclusive_20261126 as study
from cultiv._construction._anchored_graft import AnchoredGraftCandidate
from cultiv._construction._color_code import make_color_code
from cultiv._construction._escape_stage import make_hybrid_color_surface_code,make_post_escape_matchable_code
from cultiv._construction._positioned_escape import SiteFrame
from cultiv._construction._surface_code import make_surface_code
from cultiv._construction._inplace_graft_20261208 import split_ablation_pool
from cultiv._construction._routed_regular_graft_v2 import make_routed_round
from test_ic_inplace_direct_escape_20261208 import OUT,write


@pytest.mark.parametrize('d',[3,5])
def test_reference_ablation_is_in_candidate_family(d):
    D=15
    grown=make_hybrid_color_surface_code(dcolor=d,dsurface=D,obs_location='right')
    final=make_post_escape_matchable_code(dcolor=d,dsurface=D)
    base=AnchoredGraftCandidate(target=make_surface_code(D,D),initial=make_color_code(d,obs_location='all'),
        fixed=grown,data=tuple(sorted(grown.data_set,key=lambda q:(q.real,q.imag))),
        added=[],pool=[],frame=SiteFrame(),dropped_surface=(),dcolor=d,dsurface=D)
    pool=split_ablation_pool(base,study.allocation(D))
    by_key={(t.basis,t.data):t for t in pool.pool}
    kept=set(pool.all_checks)
    missing=[t for t in final.tiles if t.data_set and (t.basis,t.data_set) not in by_key and
             (t.basis,t.data_set) not in kept]
    write(OUT/f'ablation_control/d{d}.json',dict(missing=[repr(t) for t in missing],
        pool_size=len(pool.pool),grown=base.diagnose(),passed=not missing))
    assert not missing
    selected=[by_key[t.basis,t.data_set] for t in final.tiles
              if t.data_set and (t.basis,t.data_set) not in kept]
    reconstructed=replace(pool,added=selected)
    assert set(reconstructed.all_checks)=={(t.basis,t.data_set) for t in final.tiles if t.data_set}
    reconstructed.fixed.verify()
    raw=make_routed_round(reconstructed)
    raw.verify()
    write(OUT/f'ablation_control/d{d}.json',dict(pool_size=len(pool.pool),grown=base.diagnose(),
        final=reconstructed.diagnose(),signed_round_flows_verified=True,passed=True,
        note='Reference support coverage only. Routed schedule fault audit is separate.'))
