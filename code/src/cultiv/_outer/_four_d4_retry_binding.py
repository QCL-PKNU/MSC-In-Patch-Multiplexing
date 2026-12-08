"""Bind a regenerated native prefix to the exact captured noisy source."""
from itertools import zip_longest
import stim


def verify_source_prefix(source, prefix, *, boundary):
    expected = stim.Circuit()
    tick = 0
    for inst in source:
        if isinstance(inst, stim.CircuitRepeatBlock) or inst.name == 'SHIFT_COORDS':
            raise ValueError('flat, shift-free source prefix required')
        if inst.name == 'TICK':
            tick += 1
            if tick == boundary:
                break
        expected.append(inst)
    if tick != boundary:
        raise ValueError('source body boundary absent')
    roundtrips = 0
    for actual, reference in zip_longest(prefix, expected):
        if actual == reference:
            continue
        # Captured Stim text rounds detector coordinates. Do not round gates,
        # noise probabilities, qubit coordinates, or record targets.
        if (actual is None or reference is None or actual.name != 'DETECTOR' or reference.name != 'DETECTOR'
                or actual.targets_copy() != reference.targets_copy() or str(actual) != str(reference)):
            raise ValueError('source prefix gates, noise, or records differ')
        roundtrips += 1
    return {'exact_physical_prefix_equal':True, 'detector_text_roundtrips':roundtrips}
