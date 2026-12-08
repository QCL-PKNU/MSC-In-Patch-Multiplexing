"""Controls and negative tests for the anchored-candidate verifier itself."""
import stim
import gen
from cultiv._construction._anchored_graft import (
    make_anchored_graft_candidate,make_candidate_round,input_channel_certificate,distance_witness,
)
from cultiv._construction._escape_stage import make_hybrid_color_surface_code
from cultiv._construction._color_code import make_color_code
from cultiv._construction._positioned_escape import SiteFrame


def _signature(code):
    return {(t.measure_qubit,t.basis,t.data_set) for t in code.tiles}


def test_target_is_fixed_and_canonical_control_is_reference():
    origins=[0,7+5j,9-1j]
    candidates=[make_anchored_graft_candidate(dcolor=3,dsurface=15,frame=SiteFrame(origin=q)) for q in origins]
    assert all(_signature(c.target)==_signature(candidates[0].target) for c in candidates)
    reference=make_hybrid_color_surface_code(dcolor=3,dsurface=15,obs_location='right')
    assert _signature(candidates[0].fixed)==_signature(reference)
    assert not candidates[0].added
    for q,c in zip(origins,candidates):
        expected=make_color_code(3,obs_location='all').with_transformed_coords(lambda p:p+q)
        assert _signature(c.initial)==_signature(expected)


def test_channel_certificate_accepts_reference_and_rejects_erased_input():
    c=make_anchored_graft_candidate(dcolor=3,dsurface=15,frame=SiteFrame())
    chunk=make_candidate_round(c)
    cert=input_channel_certificate(c,chunk)
    assert cert['quantum_channel_preserved']
    reset=stim.Circuit()
    reset.append('R',[chunk.q2i[q] for q in c.initial.data_set])
    reset.append('TICK')
    bad=gen.Chunk(circuit=reset+chunk.circuit,q2i=chunk.q2i,flows=[])
    bad_cert=input_channel_certificate(c,bad)
    assert not bad_cert['quantum_channel_preserved']
    assert not any(bad_cert[b]['preserved'] for b in 'XYZ')


def test_short_logical_witness_is_a_real_undetected_operator():
    c=make_anchored_graft_candidate(dcolor=3,dsurface=15,frame=SiteFrame(origin=7+5j))
    w=distance_witness(c,'X',time_limit=10)
    assert w.get('weight',15)<15
    error=gen.PauliMap(xs=[complex(*xy) for xy in w['qubits_xy']])
    for basis,data in c.all_checks:
        assert error.commutes(gen.PauliMap({q:basis for q in data}))
    assert error.anticommutes(c.fixed.get_observable_by_basis(0,'Z'))
    assert len(error)==w['weight']
