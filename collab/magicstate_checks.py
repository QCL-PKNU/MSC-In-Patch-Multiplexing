"""Seeded IC diagnostic. Acceptance comes only from a user-approved numeric baseline."""
import json
import os
from pathlib import Path


def main():
    import numpy as np
    import cultiv
    import gen
    criteria = json.loads(os.environ.get('COLLAB_RESEARCH_CRITERIA', '[]'))
    shots, seed = (criteria[0]['shots'], criteria[0]['seed']) if criteria else (200_000, 0)
    circuit = cultiv.make_inject_and_cultivate_circuit(dcolor=3, inject_style='unitary', basis='Y')
    noisy = gen.NoiseModel.uniform_depolarizing(0.0005).noisy_circuit_skipping_mpp_boundaries(circuit)
    indices = sorted(d for d, c in noisy.get_detector_coordinates().items() if len(c) >= 5 and c[4] == -9)
    if not indices:
        raise RuntimeError('IC detector set is empty; cannot measure discard rate')
    sampler = noisy.compile_detector_sampler(seed=seed)
    discarded = 0
    for offset in range(0, shots, 10_000):
        dets = sampler.sample(min(10_000, shots - offset))
        discarded += int(np.any(dets[:, indices], axis=1).sum())
    result = {'metrics': {'ic_discard_rate': discarded / shots}, 'shots': shots, 'seed': seed,
              'discarded': discarded, 'dcolor': 3, 'noise_strength': 0.0005,
              'diagnostic_only': not bool(criteria)}
    Path(os.environ['COLLAB_METRICS_FILE']).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
