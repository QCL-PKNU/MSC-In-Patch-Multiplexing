"""Geometry-aware product-preparation diagnostics, not circuit acceptance."""
from test_ic_inplace_direct_escape_20261208 import OUT,write,study,json,traceback
from cultiv._construction._routed_regular_graft_v2 import adaptive_base
from cultiv._construction._inplace_known_preparation_search import preparation_diagnostics


def test_preparation_geometry_diagnostics():
    study.configure()
    c=json.loads((OUT/'contract.json').read_text())
    keys=['d3_D15_j0075','d3_D15_j0425','d5_D15_j0280','d5_D15_j0119']
    rows=[]
    for key in keys:
        job=c['jobs'][key]['input'];d,D=job['d'],job['D'];o=complex(*job['origin_xy'])
        A=study.allocation(D)
        if job['reflected_allocation']:A=frozenset(D-1+(q-(D-1)).conjugate() for q in A)
        base=adaptive_base(d,D,o,A,reflected=job['reflected_allocation'])
        row=dict(key=key,preparations={});rows.append(row)
        xr=2*D-2;tip=o.real+2*d-2
        patterns={
            'relative_horizontal':lambda q:q.imag<o.imag,
            'global_horizontal':lambda q:q.imag<0,
            'bent_to_right_corner':lambda q:q.imag<o.imag*(xr-max(tip,q.real))/max(1,xr-tip),
            'relative_vertical':lambda q:q.real<o.real+2*d-2,
            'diagonal_up':lambda q:q.imag-o.imag<q.real-tip,
            'diagonal_down':lambda q:q.imag-o.imag<tip-q.real,
        }
        for name,zwhen in patterns.items():
            init={q:'Z' if zwhen(q) else 'X' for q in set(base.data)-base.initial.data_set}
            row['preparations'][name]=preparation_diagnostics(base,init)
        write(OUT/'preparation_diagnostics.json',rows)
