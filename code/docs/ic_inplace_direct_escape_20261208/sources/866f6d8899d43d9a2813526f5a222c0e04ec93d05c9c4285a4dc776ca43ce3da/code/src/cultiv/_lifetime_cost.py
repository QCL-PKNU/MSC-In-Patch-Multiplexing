"""Original Fig.15 activated-qubit lifetime cost (plan R1).

Reference (lifetime-cost reference ONLY; byte identity with the local copy
says nothing about the current Escape modifications):

    upstream commit  871e68ff6df2f75190b1bfd6351459d1b5a037e3
    file             https://github.com/Strilanc/magic-state-cultivation/blob/871e68ff6df2f75190b1bfd6351459d1b5a037e3/src/cultiv/make_lifetime_plot.py
    SHA-256          02952e828abb4d798031d3eb577b0c446cb322ba2ac5935b3ce1fbe3af829a98
    local copy       code/src/cultiv/make_lifetime_plot.py (byte identical; ``local_reference_sha256``)

Upstream semantics reproduced here
----------------------------------
* ``circuit_to_layers`` (upstream lines 14-44) is imported unchanged.
* ``qs[k]`` (upstream 51-58): size of the CUMULATIVE set of qubits that have
  been targeted by an ``R`` or ``RX`` instruction in layers ``1..k+1``.  A
  repeated reset of an already activated qubit contributes nothing.  Note that
  stim canonicalises ``RZ`` to ``R`` and ``MZ`` to ``M``; ``activated_sets``
  asserts that only the names ``R``/``RX`` occur as resets.
* ``ts[k]`` (upstream 66-84): number of shots whose postselected detectors are
  all silent through layer ``k`` (``ts[0] = num_shots``).
* cost (upstream 125-134, reproduced verbatim in ``fig15_cost_integral``):
  ``ts[L]`` and ``ts[L-1]`` are overwritten by ``num_shots * success_rate``
  (upstream: a hard-coded acceptance rate; here: the measured kept count of a
  gap threshold) and the cost is ``sum_k ts[k] * qs[min(k, len(qs)-1)] /
  num_shots / success_rate``.  Index convention: ``ts[k]`` (survivors AFTER
  layer k) is paired with ``qs[k]`` (activated THROUGH layer k+1); this
  off-by-one pairing is the upstream choice and is kept.

Per-shot form (used by the raw-record analysis)
------------------------------------------------
``cost_total = sum_shots per_shot_cost(eff_s) / kept`` with
``per_shot_cost(eff) = sum_{k=0}^{eff-1} qs[min(k, len(qs)-1)]`` and
``eff = effective_first_fail(...)``:
* kept shot                        -> L + 1          (all terms k = 0..L)
* not kept, original mode          -> min(F, L - 1)  (the last two layer terms are
  replaced by the kept count; a shot rejected by the final gap has F = L + 1 and
  therefore contributes k <= L - 2)
* not kept, ``full_rounds`` mode   -> F              (every executed layer is charged)
where ``F`` is the first layer whose postselected detector fired (``L + 1`` if
none).  The replacement is applied at the END OF THE FULL E2E PATH only.  An
attempt whose corners all fail in the IC has ``F <= L_ic < L - 1`` and hence
contributes exactly its executed IC layers (``min(F, L-1) == F``); the IC cost
already spent is never removed retroactively and no Escape cost is charged.
The separate IC-only accounting (``ic_only_cost``) uses ``L = L_ic`` and
``kept = any_pass``; under the original mode a shot that fails at the last
IC layer then contributes ``L_ic - 1`` terms, which is why the two formulas
must not be interchanged.
"""

from __future__ import annotations

import collections
import hashlib
import pathlib
from typing import Iterable, Literal, Sequence

import numpy as np
import stim

from cultiv.make_lifetime_plot import circuit_to_layers  # upstream lines 14-44, unchanged

UPSTREAM_COMMIT = '871e68ff6df2f75190b1bfd6351459d1b5a037e3'
UPSTREAM_URL = ('https://github.com/Strilanc/magic-state-cultivation/blob/'
                '871e68ff6df2f75190b1bfd6351459d1b5a037e3/src/cultiv/make_lifetime_plot.py')
UPSTREAM_SHA256 = '02952e828abb4d798031d3eb577b0c446cb322ba2ac5935b3ce1fbe3af829a98'
UPSTREAM_COST_LINES = '125-134'
UPSTREAM_LAYER_LINES = '14-44'
UPSTREAM_QS_TS_LINES = '47-86'
LOCAL_REFERENCE = pathlib.Path(__file__).with_name('make_lifetime_plot.py')

CostMode = Literal['original_last_two_layers', 'full_rounds']
COST_MODES = ('original_last_two_layers', 'full_rounds')
ACTIVATION_NAMES = ('R', 'RX')


def local_reference_sha256() -> str:
    return hashlib.sha256(LOCAL_REFERENCE.read_bytes()).hexdigest()


def upstream_reference() -> dict[str, str]:
    return {'commit': UPSTREAM_COMMIT, 'url': UPSTREAM_URL, 'sha256': UPSTREAM_SHA256,
            'local_sha256': local_reference_sha256(), 'cost_lines': UPSTREAM_COST_LINES,
            'layer_lines': UPSTREAM_LAYER_LINES, 'qs_ts_lines': UPSTREAM_QS_TS_LINES,
            'scope': 'lifetime-cost reference only'}


# ── activated sets (upstream qs) ─────────────────────────────────────────

def activated_sets(layers: Sequence[stim.Circuit | Iterable[stim.CircuitInstruction]],
                   initial: Iterable[int] = ()) -> tuple[list[frozenset[int]], list[frozenset[int]]]:
    """Cumulative (A_k) and newly activated (N_k) qubit index sets per layer.

    ``A_k`` = qubits targeted by ``R``/``RX`` in layers 1..k+1 (plus ``initial``),
    i.e. ``len(A_k) == qs[k]`` of upstream ``sample_times``.  Any other reset
    name (``RY``, ``MR*``) raises so that an alias is never silently dropped.
    """
    used: set[int] = set(initial)
    cumulative: list[frozenset[int]] = []
    new: list[frozenset[int]] = []
    for layer in layers:
        fresh: set[int] = set()
        for inst in layer:
            name = inst.name
            if name in ACTIVATION_NAMES:
                for t in inst.targets_copy():
                    q = t.qubit_value
                    if q not in used:
                        fresh.add(q)
                        used.add(q)
            elif name in ('RY', 'RZ', 'MR', 'MRX', 'MRY', 'MRZ'):
                raise ValueError(f'reset alias {name} is outside the upstream R/RX accounting')
        cumulative.append(frozenset(used))
        new.append(frozenset(fresh))
    return cumulative, new


def qs_from_layers(layers) -> list[int]:
    return [len(a) for a in activated_sets(layers)[0]]


# ── upstream cost integral (verbatim) ────────────────────────────────────

def fig15_cost_integral(ts: dict[int, float], qs: Sequence[int], num_shots: int, success_rate: float) -> float:
    """Upstream make_lifetime_plot.py lines 125-134, verbatim (on a copy of ``ts``)."""
    ts = dict(ts)
    ts[max(ts.keys())] = num_shots * success_rate
    ts[max(ts.keys()) - 1] = ts[max(ts.keys())]
    cost = 0
    for k in range(max(ts.keys()) + 1):
        cost += (ts[k] * qs[min(k, len(qs) - 1)] / num_shots) / success_rate
    return cost


# ── per-shot accounting ──────────────────────────────────────────────────

def passed_sentinel(n_layers: int) -> int:
    """First-fail value of a shot whose postselected detectors never fired."""
    return n_layers + 1


def effective_first_fail(first_fail: int, n_layers: int, *, kept: bool,
                         mode: CostMode = 'original_last_two_layers') -> int:
    """Number of ``ts``-terms (k = 0 .. eff-1) a shot contributes to the cost sum.

    ``first_fail``: first layer (1-based) with a fired postselected detector,
    or ``passed_sentinel(n_layers)``.  ``kept``: finally accepted (detectors
    silent AND final gap selection passed).  See the module docstring.
    """
    if mode not in COST_MODES:
        raise ValueError(mode)
    if not (1 <= first_fail <= n_layers + 1):
        raise ValueError(f'first_fail {first_fail} outside 1..{n_layers + 1}')
    if kept:
        if first_fail != n_layers + 1:
            raise ValueError('a kept shot cannot have a fired postselected detector')
        return n_layers + 1
    if mode == 'full_rounds':
        return first_fail
    return min(first_fail, n_layers - 1)


def per_shot_cost(eff_first_fail: int, qs: Sequence[int]) -> float:
    """``sum_{k=0}^{eff-1} qs[min(k, len(qs)-1)]`` (upstream pairing of ts[k] with qs[k])."""
    n = len(qs)
    total = 0
    for k in range(eff_first_fail):
        total += qs[min(k, n - 1)]
    return float(total)


def survival_counts(first_fails: Iterable[int], n_layers: int) -> dict[int, int]:
    """``ts`` of upstream ``sample_times`` from first-fail layers (sentinel = passed)."""
    ff = np.asarray(list(first_fails), dtype=np.int64)
    return {k: int(np.count_nonzero(ff > k)) for k in range(n_layers + 1)}


def summarize_shots(
    *,
    first_fail: np.ndarray,
    branch: np.ndarray,
    kept: np.ndarray,
    n_layers: int,
    q_curves: dict[int, Sequence[int]],
    mode: CostMode = 'original_last_two_layers',
) -> dict:
    """Cost per kept output from per-shot records.

    ``first_fail[s]``: first failing layer or sentinel ``n_layers + 1``.
    ``branch[s]``: key into ``q_curves`` (winner corner; the IC-only curve key
    for attempts that never reached the Escape).  ``kept[s]``: final
    acceptance for the threshold being summarised.  Returns ``None`` costs when
    nothing is kept (never a finite cost per success with zero successes).
    """
    first_fail = np.asarray(first_fail, dtype=np.int64)
    branch = np.asarray(branch)
    kept = np.asarray(kept, dtype=bool)
    n = len(first_fail)
    total = 0.0
    eff_all = np.zeros(n, dtype=np.int64)
    for s in range(n):
        eff = effective_first_fail(int(first_fail[s]), n_layers, kept=bool(kept[s]), mode=mode)
        eff_all[s] = eff
        total += per_shot_cost(eff, q_curves[int(branch[s])])
    n_kept = int(kept.sum())
    return {
        'mode': mode,
        'shots': n,
        'kept': n_kept,
        'cost_sum_qubit_rounds': total,
        'qubit_rounds_per_kept': (total / n_kept) if n_kept else None,
        'attempts_per_kept': (n / n_kept) if n_kept else None,
        'survival_raw': survival_counts(first_fail, n_layers),
        # survival_effective[k] = number of shots contributing the term k (k < eff), i.e.
        # the upstream ``ts`` after the last-two-layer replacement; cost_sum ==
        # sum_k survival_effective[k] * qs[min(k, len(qs)-1)] for a single q-curve.
        'survival_effective': survival_counts(eff_all, n_layers),
    }


def ic_only_cost(*, ic_first_fail: np.ndarray, any_pass: np.ndarray, n_ic_layers: int,
                 qs_ic: Sequence[int], mode: CostMode = 'original_last_two_layers') -> dict:
    """IC-only accounting: L = L_ic, kept = any_pass (distinct from the E2E final-gap policy)."""
    ff = np.asarray(ic_first_fail, dtype=np.int64)
    ap = np.asarray(any_pass, dtype=bool)
    ff = np.where(ap, n_ic_layers + 1, ff)
    out = summarize_shots(first_fail=ff, branch=np.zeros(len(ff), dtype=np.int64), kept=ap,
                          n_layers=n_ic_layers, q_curves={0: list(qs_ic)}, mode=mode)
    out['denominator'] = 'any_pass attempts (IC-only; not the E2E kept count)'
    return out


def attempt_first_fail_ic(corner_first_fail: np.ndarray, n_ic_layers: int) -> tuple[np.ndarray, np.ndarray]:
    """4-corner attempt: any-survivor during the IC.

    ``corner_first_fail`` (n_corners, shots): first failing IC layer per corner
    or ``n_ic_layers + 1`` if the corner passed.  Returns ``(any_pass,
    attempt_first_fail)`` where the attempt fails at the layer in which its LAST
    surviving corner failed (``max`` over corners) and passes if any corner
    passed (sentinel ``n_ic_layers + 1``).
    """
    cff = np.asarray(corner_first_fail, dtype=np.int64)
    any_pass = np.any(cff > n_ic_layers, axis=0)
    attempt = cff.max(axis=0)
    attempt = np.where(any_pass, n_ic_layers + 1, attempt)
    return any_pass, attempt
