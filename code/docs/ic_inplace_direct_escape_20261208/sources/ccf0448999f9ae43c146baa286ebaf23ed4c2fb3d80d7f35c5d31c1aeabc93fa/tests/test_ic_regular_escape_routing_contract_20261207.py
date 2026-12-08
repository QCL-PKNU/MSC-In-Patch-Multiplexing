"""Check the actual routed measurement on arbitrary input and bridge states."""
import gen
import stim
import pytest
from cultiv._construction._anchored_graft import AnchoredGraftCandidate
from cultiv._construction._positioned_escape import SiteFrame
from cultiv._construction._routed_regular_graft_v2 import PathCheck, make_routed_round


@pytest.mark.parametrize('basis',['X','Z'])
@pytest.mark.parametrize('length',[2,3,4])
def test_routed_parity_preserves_arbitrary_bridges(basis,length):
    empty=gen.StabilizerCode(stabilizers=[],logicals=[])
    path=tuple(complex(k) for k in range(length+1))
    check=PathCheck(basis,frozenset([path[-1]]),(path[0],),(path,))
    candidate=AnchoredGraftCandidate(empty,empty,empty,path[1:],[check],[],SiteFrame(),(),3,15)
    actual=make_routed_round(candidate)
    actual.verify()
    n=len(actual.q2i)
    for q in path[1:-1]:
        for b in 'XZ':
            p=stim.PauliString(n);p[actual.q2i[q]]=b
            assert actual.circuit.has_flow(stim.Flow(input=p,output=p,measurements=[]))
    p=stim.PauliString(n);p[actual.q2i[path[-1]]]=basis
    assert actual.circuit.has_flow(stim.Flow(input=p,measurements=[actual.circuit.num_measurements-1]))
    assert actual.circuit.has_flow(stim.Flow(output=p,measurements=[actual.circuit.num_measurements-1]))
