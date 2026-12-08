"""Independent bounded enumeration checks, including a bent path/shared neighbour."""
import itertools
import pytest
from cultiv._outer import _four_three_ancilla as three, _four_d4 as d4


@pytest.mark.parametrize('path', [((0,0),(.5,.5),(1,1)), ((0,0),(.5,.5),(0,1)),
                                 ((.5,.5),(1,1),(1.5,1.5))])
def test_complete_small_geometry_against_exhaustive_assignment(path):
    anc = set(path)
    neighbours = lambda q: {(q[0]+x,q[1]+y) for x,y in itertools.product((-.5,.5),repeat=2)}
    data = set.union(*(neighbours(q) for q in path))-anc
    dom = {'strip':data | anc,'prod':set(),'pdata':set(),'ndata':set(),
           'anc':anc,'capacity':2,'region':data | anc,'include_rho':False}
    got = three.enumerate_primitives(dom,data=data)
    assert all(p.path == path for p in got)
    # Independent assignment of each data site to no ancilla or exactly one adjacent ancilla.
    ordered = sorted(data)
    expected = set()
    choices = [[None]+[i for i,a in enumerate(path) if d4.adjacent(q,a)] for q in ordered]
    for assignment in itertools.product(*choices):
        supports = tuple(tuple(q for q,a in zip(ordered,assignment) if a==i) for i in range(3))
        if 0 < sum(map(len,supports)) <= 8:
            expected.add(supports)
    assert {p.supports for p in got} == expected
    assert len(got) == len(expected)
    assert not three.enumerate_primitives(dom,data=data,loads={path[1]:2})
    assert len(three.enumerate_primitives(dom,data=data,loads={path[1]:1})) == len(expected)
    for p in got:
        p.validate(strip=data,region=data | anc,live_data=data)
    # Exercise a bent/shared-neighbour realization as well as enumeration.
    largest = max(got,key=lambda p:len(p.support))
    for basis in ('X','Z'):
        built = largest.circuit(basis=basis,strip=data,region=data | anc,live_data=data)
        assert three.verify_primitive(built)['ok']
