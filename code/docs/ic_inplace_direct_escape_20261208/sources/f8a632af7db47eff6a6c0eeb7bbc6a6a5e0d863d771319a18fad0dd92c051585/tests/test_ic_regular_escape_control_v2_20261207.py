import json
from dataclasses import replace
import gen
import ic_corner_inclusive_20261126 as study
from cultiv._construction._escape_stage import make_hybrid_color_surface_code
from cultiv._construction._regular_graft_geometry import adaptive_base as geometry
from cultiv._construction._routed_regular_graft_v2 import adaptive_base as routed
from cultiv._construction._regular_graft_search import solve_syndrome_preserving_graft
from cultiv._construction._anchored_graft import _rank


def test_control_representation():
    study.configure();rows=[]
    for d in (3,5):
        ref=make_hybrid_color_surface_code(dcolor=d,dsurface=15,obs_location='right')
        for name,factory in [('geometry',geometry),('routed',routed)]:
            b=factory(d,15,0j,study.allocation(15))
            existing=set(b.all_checks)|{(t.basis,t.data) for t in b.pool}
            missing=[t for t in ref.tiles if t.data_set and (t.basis,t.data_set) not in existing]
            ref_checks={(t.basis,t.data_set) for t in ref.tiles if t.data_set}
            fixed_extras=[t for t in b.fixed.tiles if t.data_set and (t.basis,t.data_set) not in ref_checks]
            rows.append(dict(d=d,builder=name,missing_checks=[dict(basis=t.basis,data=study.atlas.cmp.xy(t.data_set),
                ancilla=[t.measure_qubit.real,t.measure_qubit.imag],flags=sorted(t.flags)) for t in missing],
                extra_fixed=[dict(basis=t.basis,data=study.atlas.cmp.xy(t.data_set)) for t in fixed_extras],
                data_extra=study.atlas.cmp.xy(set(b.data)-ref.data_set),data_missing=study.atlas.cmp.xy(ref.data_set-set(b.data)),
                base=b.diagnose()))
    study.atlas.write(study.ROOT/'code/docs/ic_regular_escape_control_v2_20261207.json',rows)
