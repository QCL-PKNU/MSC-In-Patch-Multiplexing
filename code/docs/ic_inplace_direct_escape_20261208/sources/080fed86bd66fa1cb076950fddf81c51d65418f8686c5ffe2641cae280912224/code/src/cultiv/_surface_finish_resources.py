"""Resource ledger of the surface finish (plan-26 R10, section 9).

Everything is computed from the actual layer schedule of a production stream (``_surface_finish_circuit``)
and its TimeMaps; geometry candidates are never charged as cost.

Quantities
----------
* ``reserved``: site counts of the declared regions -- the finished exterior ``E_fin`` (data + tile ancillas
  of O_c), the block workspace ``E_peak`` (every site the block touches between B_prep and the end of the
  normalisation, including measured-out strips and transient ancillas), the neighbour ``N_T`` (an already
  existing computational resource, counted separately), the seam strip and interface ancillas, and the
  classical constant bits (not qubits).
* ``activated``: upstream R/RX first-use accounting (``cultiv._lifetime_cost.activated_sets``): a qubit is
  activated the first time it is reset; a repeated reset adds nothing; a site never reset is never cost.
* ``live span``: a qubit is live in layer k iff first_use(q) <= k <= last_use(q) (gate ops only; noise and
  annotations excluded); ``peak_live`` = max_k |live(k)|; ``qubit_layers`` = sum_k |live(k)|;
  ``active_qubit_rounds`` = qubit_layers / 6 (six layers per memory round).
* per segment (fixed IC prefix, loser reset, Escape suffix, conversion, normalisation, merge wait, merge,
  split, post rounds, maintenance): layers, partial rounds, qubits touched, newly activated, peak live,
  qubit-layers; the neighbour's layers and waits (TimeMap: completed rounds, phase, cumulative wait of
  failed attempts) are listed separately and never double counted with the block.
* retries: a failed IC attempt (no corner passed) costs its prefix layers for the block and the same layers
  of neighbour waiting; ``retry_ledger(n_failed, prefix_layers)`` adds them once per failed attempt.

Baselines: 449 = sites of the standard 15x15 patch (225 data + 196 bulk + 28 boundary ancillas); 485 / 510
= union of the connected d3 / d5 IC+Escape positions (``_ic_packing.h4e2e``).
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

from cultiv._construction import _common_interface as ci

LAYERS_PER_ROUND = 6
BASELINE_STANDARD_15 = 449
BASELINE_UNION = {3: 485, 5: 510}
_NOISE = frozenset({'DEPOLARIZE1', 'DEPOLARIZE2', 'X_ERROR', 'Y_ERROR', 'Z_ERROR', 'PAULI_CHANNEL_1',
                    'PAULI_CHANNEL_2', 'E', 'ELSE_CORRELATED_ERROR', 'HERALDED_ERASE', 'HERALDED_PAULI_CHANNEL_1'})
_ANN = frozenset({'DETECTOR', 'OBSERVABLE_INCLUDE', 'QUBIT_COORDS', 'SHIFT_COORDS', 'TICK'})


def standard_patch_sites(d: int = 15) -> int:
    code = ci.rect_code(0, d - 1, 0, d - 1, 'A', 'standard')
    return len(code.data) + len(code.tiles)


def _op_qubits(op) -> list[int]:
    out = []
    for t in op.targets:
        if isinstance(t, int):
            out.append(t)
        elif isinstance(t, tuple) and t[0] in ('x', 'y', 'z'):
            out.append(t[1])
    return out


def layer_usage(blocks: Sequence[Sequence[Any]]) -> dict[str, Any]:
    """Per layer: touched qubits (gate ops), R/RX targets; first / last use per qubit."""
    touched: list[set[int]] = []
    resets: list[set[int]] = []
    first: dict[int, int] = {}
    last: dict[int, int] = {}
    for k, block in enumerate(blocks):
        t: set[int] = set()
        r: set[int] = set()
        for op in block:
            if op.name in _ANN or op.name in _NOISE:
                continue
            qs = _op_qubits(op)
            t.update(qs)
            if op.name in ('R', 'RX'):
                r.update(qs)
            elif op.name in ('RY', 'RZ', 'MR', 'MRX', 'MRY', 'MRZ'):
                raise ValueError(f'reset alias {op.name} is outside the upstream R/RX accounting')
        for q in t:
            first.setdefault(q, k)
            last[q] = k
        touched.append(t)
        resets.append(r)
    return {'touched': touched, 'resets': resets, 'first': first, 'last': last}


def activated_per_layer(usage: dict[str, Any], initial: Iterable[int] = ()) -> list[set[int]]:
    used: set[int] = set(initial)
    out = []
    for r in usage['resets']:
        used |= r
        out.append(set(used))
    return out


def live_per_layer(usage: dict[str, Any], n_layers: int) -> list[set[int]]:
    out = [set() for _ in range(n_layers)]
    for q, a in usage['first'].items():
        b = usage['last'][q]
        for k in range(a, b + 1):
            out[k].add(q)
    return out


def segment_rows(blocks: Sequence[Sequence[Any]], segments: Sequence[dict[str, Any]], usage: dict[str, Any],
                 live: Sequence[set[int]], activated: Sequence[set[int]], exclude: Iterable[int] = ()) -> list[dict[str, Any]]:
    """One row per segment (qubits in ``exclude`` -- the neighbour's -- are reported separately)."""
    ex = set(exclude)
    rows = []
    prev_act: set[int] = set()
    for seg in segments:
        a, b = seg['layers']
        touched: set[int] = set()
        for k in range(a, b):
            touched |= usage['touched'][k]
        act_end = activated[b - 1] if b > a else prev_act
        new = (act_end - prev_act)
        ql = sum(len(live[k] - ex) for k in range(a, b))
        peak = max((len(live[k] - ex) for k in range(a, b)), default=0)
        rows.append({'label': seg['label'], 'kind': seg.get('kind'), 'layers': b - a, 'rounds': (b - a) / LAYERS_PER_ROUND,
                     'partial_round': (b - a) % LAYERS_PER_ROUND != 0, 'qubits_touched': len(touched - ex),
                     'neighbour_qubits_touched': len(touched & ex), 'newly_activated': len(new - ex),
                     'neighbour_newly_activated': len(new & ex), 'peak_live': peak, 'qubit_layers': ql,
                     'active_qubit_rounds': ql / LAYERS_PER_ROUND})
        prev_act = act_end
    return rows


def ledger(prod, *, roles: dict[str, Iterable[int]], dcolor: int | None = None, retry: dict[str, int] | None = None,
           classical_constants: int = 0) -> dict[str, Any]:
    """Ledger of a ``Production`` (``_surface_finish_circuit.Production``): ``roles`` maps region names
    (``E_fin``, ``E_peak``, ``N_T``, ``seam``, ``interface_ancillas``) to qubit index sets."""
    blocks = prod.stream.blocks
    n = len(blocks)
    usage = layer_usage(blocks)
    live = live_per_layer(usage, n)
    activated = activated_per_layer(usage)
    nt = set(roles.get('N_T', ()))
    rows = segment_rows(blocks, prod.segments, usage, live, activated, exclude=nt)
    total_ql = sum(len(live[k] - nt) for k in range(n))
    nt_ql = sum(len(live[k] & nt) for k in range(n))
    all_touched: set[int] = set()
    for t in usage['touched']:
        all_touched |= t
    reserved = {name: len(set(qs)) for name, qs in roles.items()}
    reserved['classical_constant_bits'] = classical_constants
    out: dict[str, Any] = {
        'layers_total': n, 'rounds_total': n / LAYERS_PER_ROUND,
        'reserved': reserved,
        'block': {'qubits_touched': len(all_touched - nt), 'activated_final': len(activated[-1] - nt) if n else 0,
                  'peak_live': max((len(live[k] - nt) for k in range(n)), default=0), 'qubit_layers': total_ql,
                  'active_qubit_rounds': total_ql / LAYERS_PER_ROUND},
        'neighbour': {'qubits': len(nt), 'qubits_touched': len(all_touched & nt), 'qubit_layers': nt_ql,
                      'active_qubit_rounds': nt_ql / LAYERS_PER_ROUND,
                      'time_maps': {k: v.get('time_map') for k, v in prod.boundaries.items()}},
        'segments': rows,
        'identity_sum_of_segments_equals_total': sum(r['qubit_layers'] for r in rows) == total_ql,
        'baselines': {'standard_15x15_sites': BASELINE_STANDARD_15, 'union_sites': BASELINE_UNION.get(dcolor)},
        'double_counting': 'neighbour qubit-layers excluded from every block row; segments partition the layers',
    }
    if retry:
        out['retry'] = retry_ledger(retry['failed_attempts'], retry['prefix_layers'], block_qubits=retry.get('block_qubits', 0),
                                    neighbour_qubits=len(nt))
    return out


def retry_ledger(failed_attempts: int, prefix_layers: int, *, block_qubits: int, neighbour_qubits: int) -> dict[str, Any]:
    """Cost of ``failed_attempts`` IC attempts that passed no corner: the block repeats its prefix, the
    neighbour keeps its memory running (cumulative wait = failed_attempts * prefix_layers layers)."""
    wait = failed_attempts * prefix_layers
    return {'failed_attempts': failed_attempts, 'prefix_layers': prefix_layers, 'cumulative_wait_layers': wait,
            'cumulative_wait_rounds': wait / LAYERS_PER_ROUND, 'block_extra_qubit_layers': wait * block_qubits,
            'neighbour_wait_qubit_layers': wait * neighbour_qubits, 'neighbour_counted_separately': True}


# ── fixtures ──────────────────────────────────────────────────────────────

def fixtures() -> dict[str, Any]:
    """3x3 toy ledger (hand values), identity, baseline 449, determinism, retry / partial rounds."""
    from cultiv._construction import _surface_finish_circuit as sfc
    from cultiv._construction import _surface_finish_interface as sfi
    out: dict[str, Any] = {}
    prod = sfc.toy_production_stream(prefix_layers=14)
    pcode, n = sfi.toy_patches(3, 1)
    q2i = prod['q2i']
    nt_idx = {q2i[q] for q in n.data} | {q2i[t.measure] for t in n.tiles}
    p_idx = {q2i[q] for q in pcode.data} | {q2i[t.measure] for t in pcode.tiles}
    strip_idx = {q2i[q] for q in sfi.seam_region(pcode, n)['sites']}

    class _P:
        pass
    pr = _P()
    pr.stream = prod['stream']
    pr.segments = prod['segments']
    pr.boundaries = prod['boundaries']
    led = ledger(pr, roles={'E_fin': p_idx, 'E_peak': p_idx, 'N_T': nt_idx, 'seam': strip_idx}, dcolor=3,
                 retry={'failed_attempts': 2, 'prefix_layers': 14, 'block_qubits': len(p_idx)})
    led2 = ledger(pr, roles={'E_fin': p_idx, 'E_peak': p_idx, 'N_T': nt_idx, 'seam': strip_idx}, dcolor=3)
    hand = {'N_T_sites': 9 + 4 + 4, 'P_sites': 17, 'strip_sites': 3, 'prefix_layers': 14, 'prefix_partial_round': True,
            'prefix_rounds': 14 / 6}
    seg0 = led['segments'][0]
    got = {'N_T_sites': led['reserved']['N_T'], 'P_sites': led['reserved']['E_fin'], 'strip_sites': led['reserved']['seam'],
           'prefix_layers': seg0['layers'], 'prefix_partial_round': seg0['partial_round'], 'prefix_rounds': seg0['rounds']}
    out['toy'] = {'hand': hand, 'got': got, 'equal': got == hand, 'identity': led['identity_sum_of_segments_equals_total'],
                  'segments': [{k: r[k] for k in ('label', 'layers', 'rounds', 'partial_round', 'qubits_touched', 'peak_live', 'qubit_layers')} for r in led['segments']],
                  'neighbour': {k: v for k, v in led['neighbour'].items() if k != 'time_maps'}}
    # neighbour qubit-layers are excluded from every block row and counted once
    nt_total = led['neighbour']['qubit_layers']
    block_total = led['block']['qubit_layers']
    usage = layer_usage(prod['stream'].blocks)
    live = live_per_layer(usage, len(prod['stream'].blocks))
    all_total = sum(len(s) for s in live)
    out['no_double_counting'] = {'block': block_total, 'neighbour': nt_total, 'all': all_total,
                                 'ok': block_total + nt_total == all_total}
    out['baseline_449'] = {'computed': standard_patch_sites(15), 'ok': standard_patch_sites(15) == BASELINE_STANDARD_15}
    strip = lambda d: {k: v for k, v in d.items() if k != 'neighbour'}
    out['determinism'] = {'ok': strip(led2) == strip({k: v for k, v in led.items() if k != 'retry'})}
    out['retry'] = {'row': led['retry'], 'ok': led['retry']['cumulative_wait_layers'] == 28 and led['retry']['neighbour_counted_separately']
                    and led['retry']['neighbour_wait_qubit_layers'] == 28 * len(nt_idx)}
    # partial round: the merge wait and the boundary time map phases are consistent
    tm = prod['boundaries']['B_prep']['time_map']
    out['partial_round'] = {'time_map_b_prep': tm, 'ok': tm['layers'] == 14 and tm['phase'] == 2 and tm['pending_round']}
    out['ok'] = all(v['ok'] for k, v in out.items() if isinstance(v, dict) and 'ok' in v) and out['toy']['equal'] and out['toy']['identity']
    return out
