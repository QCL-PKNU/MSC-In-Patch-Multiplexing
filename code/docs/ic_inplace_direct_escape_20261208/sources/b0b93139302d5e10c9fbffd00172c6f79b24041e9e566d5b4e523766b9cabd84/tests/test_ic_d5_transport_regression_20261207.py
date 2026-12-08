"""The optional endpoint parity must not change an existing d3 circuit."""
import stim
import test_ic_edge_first_validation_20261207 as v
from cultiv._construction._transported_boundary_escape import make_transported_boundary_escape


def test_existing_d3_transport_unchanged():
    v.study.configure()
    folder=v.ROOT/'code/docs/ic_d3_d19_inward_20261207/d3_D19/jobs'
    row=v.read(folder/'0599.json')
    A=frozenset(q.conjugate() for q in v.study.allocation(19))
    e=make_transported_boundary_escape(dsurface=19,dcolor=3,origin=4+2j,allocation=A,
                                       r_growing=3,r_local=2,r_deform=3)
    actual=e.circuit().flattened()
    saved=stim.Circuit((folder/'0599.stim').read_text())
    assert v.study.atlas.cmp.digest(actual)==v.study.atlas.cmp.digest(saved)==row['circuit_sha256']
