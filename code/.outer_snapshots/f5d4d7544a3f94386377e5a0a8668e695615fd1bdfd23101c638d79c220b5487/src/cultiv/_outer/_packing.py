"""R9 simultaneous space-time packing of the four ICs and the outer patch.

A unit U_d(c, k) is one TICK schedule (winner c, retry k); its footprint is the union over the WHOLE schedule
of every qubit position it touches (with or without the fixed neighbour N_T: both are reported, including N_T
is an implementation choice).  Units are placed on a lattice with translation vectors (pitch); a packing is
valid only if, for every lattice-neighbour pair and EVERY time offset, the footprints are disjoint and no gate /
noise mechanism acts across two units.  The explicit check covers the 4 x 4 winner pairs x retry pairs
(k_A, k_B).  Projection differences (a unit's schedule different from its certified R2 schedule) force a
recomputation.  Area / active-qubit x time-block / yield-cost comparisons are made only for configurations
whose R2 / R4 / R7 / R8 evidence is complete (``_resources``).
"""

from __future__ import annotations

import itertools
from typing import Any, Iterable, Sequence


def footprint(layers: Sequence[Sequence[Any]], pos_of: dict[int, tuple[float, float]], *, exclude: Iterable[int] = ()) -> frozenset:
    ex = set(exclude)
    out = set()
    for L in layers:
        for inst in L:
            for t in inst.targets_copy():
                if t.is_combiner or t.is_measurement_record_target:
                    continue
                if t.qubit_value not in ex:
                    out.add(pos_of[t.qubit_value])
    return frozenset(out)


def shifted(fp: frozenset, v: tuple[float, float]) -> frozenset:
    return frozenset((x + v[0], y + v[1]) for x, y in fp)


def collisions(units: dict[Any, frozenset], pitch: tuple[tuple[float, float], tuple[float, float]]) -> list[str]:
    """Every ordered pair of unit kinds placed at lattice-neighbour sites (+/- each pitch vector and the
    diagonal sum) must be disjoint (time offset arbitrary => full-schedule footprints)."""
    probs = []
    a, b = pitch
    neigh = [a, b, (a[0] + b[0], a[1] + b[1]), (a[0] - b[0], a[1] - b[1])]
    for (ka, fa), (kb, fb) in itertools.product(units.items(), repeat=2):
        for v in neigh:
            if fa & shifted(fb, v):
                probs.append(f'{ka} x {kb} at offset {v}: {len(fa & shifted(fb, v))} shared positions')
    return probs


def cross_unit_gates(gate_pairs: Iterable[tuple[tuple[float, float], tuple[float, float]]], fa: frozenset, fb: frozenset) -> int:
    return sum(1 for p, q in gate_pairs if (p in fa and q in fb) or (p in fb and q in fa))


def bbox_pitch(units: dict[Any, frozenset]) -> tuple[tuple[float, float], tuple[float, float]]:
    xs = [x for f in units.values() for x, _ in f]
    ys = [y for f in units.values() for _, y in f]
    return (max(xs) - min(xs) + 1, 0.0), (0.0, max(ys) - min(ys) + 1)


def fixtures() -> dict[str, Any]:
    u1 = frozenset({(0, 0), (1, 0), (0, 1)})
    u2 = frozenset({(0, 0), (1, 1)})
    units = {'A': u1, 'B': u2}
    ok = collisions(units, bbox_pitch(units))
    bad = collisions(units, ((1.0, 0.0), (0.0, 1.0)))
    gates = [((1, 0), (2, 0))]
    return {'bbox_pitch_collision_free': not ok, 'tight_pitch_collision_detected': bool(bad),
            'cross_unit_gate_detected': cross_unit_gates(gates, u1, shifted(u2, (2, 0))) == 1}
