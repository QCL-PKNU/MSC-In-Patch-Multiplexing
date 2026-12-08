"""Independent positive controls and stage isolation for product preparation."""
from dataclasses import replace
import gen
import pytest
import ic_corner_inclusive_20261126 as study
from test_ic_inplace_direct_escape_20261208 import OUT,write
from cultiv._construction._inplace_encoded_site import make_encoded_site_graft,pad_within_fixed_domain
from cultiv._construction._inplace_encoded_site_circuit import physical_candidate
from cultiv._construction._surface_code import make_surface_code
from cultiv._construction._escape_stage import make_hybrid_color_surface_code
from cultiv._construction._color_code import make_color_code
from cultiv._construction._positioned_escape import SiteFrame
import cultiv._construction._anchored_graft as algebra


def candidate(initial,code,d=3,D=15):
    return algebra.AnchoredGraftCandidate(code,initial,code,tuple(sorted(code.data_set,key=lambda q:(q.real,q.imag))),
        [],[],SiteFrame(),(),d,D)


def test_original_corner_preparation_positive_control():
    from ic_site_atlas_scip_20261126 import scip_milp
    study.configure();algebra.milp=scip_milp
    for d in [3,5]:
        code=make_hybrid_color_surface_code(dcolor=d,dsurface=15,obs_location='right')
        c=candidate(make_color_code(d,obs_location='all'),code,d)
        init,info=algebra.solve_product_initialization(c,time_limit=20)
        write(OUT/f'encoded_site/preparation_control/original_d{d}.json',dict(search=info,passed=init is not None))
        assert init is not None,info


def test_single_surface_data_preparation_positive_control():
    from ic_site_atlas_scip_20261126 import scip_milp
    study.configure();algebra.milp=scip_milp
    code=make_surface_code(15,15);q=7+5j
    initial=gen.StabilizerCode(stabilizers=[],logicals=[(gen.PauliMap(xs=[q]),gen.PauliMap(zs=[q]))])
    init,info=algebra.solve_product_initialization(candidate(initial,code),time_limit=20)
    write(OUT/'encoded_site/preparation_control/single_surface.json',dict(search=info,passed=init is not None))
    assert init is not None,info


def test_isolate_encoded_site_preparation_stages():
    from ic_site_atlas_scip_20261126 import scip_milp
    study.configure();algebra.milp=scip_milp
    A=study.allocation(15)
    g=make_encoded_site_graft(3,15,7+5j,A,protect_input_channel=True,preferred_contraction_basis='X')
    initial=gen.StabilizerCode(stabilizers=[],logicals=[(gen.PauliMap(xs=[g.anchor]),gen.PauliMap(zs=[g.anchor]))])
    rows=[]
    for name,c in [('coarse_surface',candidate(initial,g.coarse)),('encoded_graft',candidate(g.initial,g.grown))]:
        init,info=algebra.solve_product_initialization(c,time_limit=30)
        rows.append(dict(stage=name,search=info,passed=init is not None))
        write(OUT/'encoded_site/preparation_control/stages.json',rows)
    g,distances=pad_within_fixed_domain(g,A,D=15)
    pc=physical_candidate(g,g.grown,A,d=3,D=15)
    assert set(pc.all_checks)=={(t.basis,t.data_set) for t in g.grown.tiles if t.data_set}
    assert pc.fixed.logicals==g.grown.logicals
    for name,c in [('padded_graft',candidate(g.initial,g.grown)),('physical_candidate',pc)]:
        init,info=algebra.solve_product_initialization(c,time_limit=30)
        rows.append(dict(stage=name,search=info,passed=init is not None))
        write(OUT/'encoded_site/preparation_control/stages.json',rows)


def test_encoded_substitution_preserves_coarse_preparation_witness():
    from ic_site_atlas_scip_20261126 import scip_milp
    study.configure();algebra.milp=scip_milp
    g=make_encoded_site_graft(3,15,7+5j,study.allocation(15),protect_input_channel=True,preferred_contraction_basis='X')
    initial=gen.StabilizerCode(stabilizers=[],logicals=[(gen.PauliMap(xs=[g.anchor]),gen.PauliMap(zs=[g.anchor]))])
    init,info=algebra.solve_product_initialization(candidate(initial,g.coarse),time_limit=30)
    assert init is not None
    assert g.coarse.data_set&g.initial.data_set=={g.anchor}
    assert set(init)==g.grown.data_set-g.initial.data_set
    qi={q:i for i,q in enumerate(sorted(g.grown.data_set,key=lambda q:(q.real,q.imag)))}
    bits=lambda qs:sum(1<<qi[q] for q in qs)
    rows=[]
    for b in 'XZ':
        ip={};gp={}
        for t in g.initial.tiles:
            if t.basis==b:algebra._add(bits(t.data_set),ip)
        for t in g.grown.tiles:
            if t.basis==b:algebra._add(bits(t.data_set),gp)
        logical=set(g.initial.get_observable_by_basis(0,b).keys())
        for port in g.initial_ports[b]:assert algebra._reduce(bits(logical^set(port)),ip)==0
        for tile in g.coarse.tiles:
            if tile.basis!=b:continue
            qs=set(tile.data_set)
            if g.anchor in qs:qs.remove(g.anchor);qs^=logical
            assert algebra._reduce(bits(qs),gp)==0,(b,tile)
        for q,basis in init.items():
            if basis==b:algebra._add(bits([q]),gp)
        desired=logical^set(g.grown.get_observable_by_basis(0,b).keys())
        residue=algebra._reduce(bits(desired),gp)
        rows.append(dict(basis=b,residue_xy=[[q.real,q.imag] for q,i in qi.items() if residue>>i&1]))
        write(OUT/'encoded_site/preparation_control/substitution.json',dict(rows=rows,coarse_initialization=info))
        assert residue==0
