import pytest
import stim

from cultiv._outer._four_d4_restart import reset_dominance


def test_reset_dominance_erases_initial_state_and_local_noise():
    source = stim.Circuit('DEPOLARIZE1(0.1) 0 1\nR 0\nH 0\nM 0')
    report = reset_dominance(source, tracked={0, 1}, retained_outputs={0})
    assert report['ok'] and report['noise_only_unobserved'] == [1]
    assert report['local_noise_before_reset'] == 2
    # All six stabilizer inputs and every deterministic Pauli branch of the
    # local noise produce the same retained state after reset and preparation.
    for preparation in ('I', 'X', 'H', 'H\nS', 'H\nZ', 'H\nS_DAG'):
        for error in ('I', 'X', 'Y', 'Z'):
            sim = stim.TableauSimulator()
            for gate in preparation.splitlines():
                sim.do(stim.Circuit(f'{gate} 0'))
            sim.do(stim.Circuit(f'{error} 0\nR 0\nH 0'))
            assert sim.peek_x(0) == 1
    assert not reset_dominance(source, tracked={0, 1}, retained_outputs={1})['ok']


@pytest.mark.parametrize('text', ['H 0\nR 0', 'M 0\nR 0', 'MR 0',
                                  'DEPOLARIZE2(0.1) 0 1\nR 0 1',
                                  'E(0.1) X0 X1\nR 0 1', 'CX 0 1\nR 0 1'])
def test_reset_dominance_rejects_uninitialized_influence(text):
    assert not reset_dominance(stim.Circuit(text), tracked={0, 1})['ok']
