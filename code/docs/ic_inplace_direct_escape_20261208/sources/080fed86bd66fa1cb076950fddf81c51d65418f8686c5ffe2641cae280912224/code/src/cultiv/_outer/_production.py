"""Read-only access to the existing production circuits (sampler, outer draft builder) as layered circuits.

Only read-only functions of the draft are used (``production_sampler``, ``default_chain``,
``build_production``); no writer and no SF_DIR reader (R0).  ``layered`` turns a built production into a list
of TICK layers of plain ``stim.CircuitInstruction`` (noiseless; annotations kept separately) with the named
boundaries in layer numbering:

* B_open  end of the merged four-IC connected prefix (fixed segment ``IC_prefix``)
* B_prep  end of the Escape suffix (draft mark ``B_prep``)
* B_conv  end of conversion + normalisation (draft mark ``B_conv``)
* B_if    IF-3 boundary: after ``merge_wait``, before the strip reset (draft mark ``merge``)
* B_out   end of the production stream (draft mark ``end``)
"""

from __future__ import annotations

import functools
from typing import Any

import stim

from cultiv import _ic_internal_packing as ip
from cultiv import _ic_packing as geo
from cultiv._construction import _surface_finish_circuit as sfc

BOUNDARY_MARKS = {'B_prep': 'B_prep', 'B_conv': 'B_conv', 'B_if': 'merge', 'B_out': 'end'}


class InjectionInLayeredView(RuntimeError):
    """A probability-1 test injection reached the noiseless layered view (never silently dropped; audit A1)."""


@functools.lru_cache(maxsize=None)
def sampler(d: int):
    return sfc.production_sampler(d)


def evaluation_chain(d: int, c: int) -> dict[str, Any]:
    """The draft's labelled evaluation chain (never an adopted construction)."""
    return sfc.default_chain(d, c)


def build(d: int, c: int, chain: dict[str, Any] | None = None, *, interface: bool = True) -> dict[str, Any]:
    return sfc.build_production(d, c, chain, harness=False, noise=False, interface=interface)


def ic_output_logicals(d: int, c: int) -> dict[str, list[int]]:
    """X_in / Z_in supports (master indices) of the open colour-code output of IC c at B_open: the qubits of
    the IC's observable flow at the end of its last chunk (transversal X / Z on the colour-code data)."""
    s = sampler(d)
    q2i = {geo.canon(q): i for q, i in s.master_q2i.items()}
    p = ip.paper_placement(d, c)
    leaves = list(geo._leaves(ip.placement_chunks(p)))
    flows = [f for f in leaves[-1].flows if f.obs_key is not None and len(f.end.qubits)]
    if len(flows) != 1:
        raise RuntimeError(f'd{d} c{c}: {len(flows)} open observable flows at the end of the IC')
    qs = sorted(q2i[geo.canon(q)] for q in flows[0].end.qubits)
    letters = sorted(set(flows[0].end.qubits.values()))
    return {'X': qs, 'Z': qs, 'letters': letters}


def layered(built: dict[str, Any]) -> dict[str, Any]:
    """Noiseless layers (gate ops only), annotation layers (production DETECTOR / OBSERVABLE_INCLUDE with
    absolute records) and boundaries of a built production."""
    noisy = built['noisy']
    if any(op.tag == sfc.INJECT_TAG for block in noisy.blocks for op in block):
        raise InjectionInLayeredView('the layered (noiseless) view would drop a deliberate injection')
    circ = sfc.stream_to_circuit(noisy, keep_annotations=True)
    layers: list[list[stim.CircuitInstruction]] = [[]]
    anns: list[list[tuple[str, list[int], list[float]]]] = [[]]
    n = 0
    for inst in circ.flattened():
        if inst.name == 'TICK':
            layers.append([])
            anns.append([])
            continue
        if inst.name in ('QUBIT_COORDS', 'SHIFT_COORDS'):
            continue
        if inst.name in ('DETECTOR', 'OBSERVABLE_INCLUDE'):
            anns[-1].append((inst.name, [n + t.value for t in inst.targets_copy() if t.is_measurement_record_target],
                             list(inst.gate_args_copy())))
            continue
        gd = stim.gate_data(inst.name)
        if gd.is_noisy_gate and not gd.produces_measurements:
            continue
        if gd.produces_measurements and inst.gate_args_copy():
            inst = stim.CircuitInstruction(inst.name, inst.targets_copy())
        layers[-1].append(inst)
        n += inst.num_measurements
    seg = next(s for s in built['segments'] if s['label'] == 'IC_prefix')
    bounds = {'B_open': seg['layers'][1]}
    for k, mark in BOUNDARY_MARKS.items():
        if mark in built['boundaries']:
            bounds[k] = built['boundaries'][mark]['layer']
    return {'layers': layers, 'annotations': anns, 'boundaries': bounds, 'n_records': n,
            'num_qubits': circ.num_qubits}
