"""Optimize endpoint placement within the existing preverified-cat circuit."""
import pytest

from test_ic_direct_escape_completion_20261208 import prepare_repaired_candidate
from test_ic_direct_escape_existing_structure_20261208 import OUT,save


@pytest.mark.parametrize('key',['d3_D15_j0075','d5_D15_j0119','d5_D15_j0280'])
def test_nearby_cat_layout(key):
    from cultiv._construction._inplace_preparation_completion import cat_candidate_without_flag_prerouting
    from cultiv._construction._inplace_nearby_cat import nearby_cat_candidate
    from cultiv._construction._inplace_verified_cat import make_verified_cat_round
    j,A,g,init,report=prepare_repaired_candidate(key,revision='nearby_cat_layout')
    row=dict(case=key,post_data_cat_verification_added=False,scientific_accepted=False)
    for name,code in [('grown',g.grown),('final',g.final)]:
        c=nearby_cat_candidate(g,cat_candidate_without_flag_prerouting(g,code,A,d=j['d'],D=j['D']),A)
        raw=make_verified_cat_round(c)
        row[name]=dict(checks=len(c.added),ticks=raw.circuit.num_ticks,measurements=raw.circuit.num_measurements,
            data_path_edges=[len(p)-1 for t in c.added for p in t.data_paths],
            borrowed_data_uses=sum(q in code.data_set for t in c.added for p in t.data_paths for q in p[1:-1]))
        save(OUT/'nearby_cat'/key/'layout.json',row)
