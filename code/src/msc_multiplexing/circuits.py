"""Load the paper's adopted, frozen IC and same-site Escape circuits.

The bundles reproduce selected circuits, not the historical search that found
those circuits. The reference circuits are decoder inputs, never additional
physical operations. The four-corner Figure 7 protocol has its own module.
"""
from __future__ import annotations

import copy
from functools import lru_cache
import hashlib
import json
import lzma
import math
import os
from pathlib import Path

import stim

DISTANCES = (15, 19, 23, 27, 31)
RATES = (.0005, .001, .002, .003, .004, .005)
SITE_COUNTS = {3: (12, 20, 24, 48, 72), 5: (5, 8, 16, 20, 28)}


def data_directory() -> Path:
    """Resolve checked-in assets, with an explicit override for custom installs."""
    override = os.environ.get('MSC_REPRODUCTION_DIR')
    return (Path(override) if override else Path(__file__).resolve().parents[3] / 'reproduction') / 'circuits'


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=1)
def _bundle(directory: str, d: int, D: int) -> dict:
    base = Path(directory)
    manifest = json.loads((base / 'manifest.json').read_text())
    info = manifest['bundles'][f'd{d}/D{D}']
    path = base / info['file']
    packed = path.read_bytes()
    if _sha(packed) != info['sha256']:
        raise ValueError(f'Circuit bundle digest mismatch: {path}')
    result = json.loads(lzma.decompress(packed))
    if (result['d'], result['D']) != (d, D) or result['format'] != 'msc-publication-circuits-v1':
        raise ValueError('Circuit bundle identity mismatch')
    mux, control = result['multiplexing'], result['gidney']
    texts = {'mux/prefix': mux['prefix'], 'control/full': control['full_circuit']}
    if mux.get('coordinates'):
        texts['mux/coordinates'] = mux['coordinates']
    for r, text in mux['references'].items():
        texts[f'mux/reference/{r}'] = text
    for j, tail in enumerate(mux['tails']):
        texts[f'mux/tail/{j}'] = tail['circuit']
    for name in ('prefix', 'tail'):
        if name in control:
            texts[f'control/{name}'] = control[name]
    if {k: _sha(v.encode()) for k, v in texts.items()} != result['circuit_sha256']:
        raise ValueError('Embedded circuit text digest mismatch')
    return result


def measurement_layers(circuit: stim.Circuit) -> list[stim.Circuit]:
    """The archived cost convention: measurement cycles, not Stim TICKs.

    This is the original cultiv.make_lifetime_plot.circuit_to_layers grouping.
    Coordinates are metadata and are omitted from the returned execution layers.
    """
    current = stim.Circuit()
    result = []
    saw_two_qubit = saw_measurement = False
    for operation in circuit.flattened():
        data = stim.GateData(operation.name)
        if operation.name == 'QUBIT_COORDS':
            continue
        if data.is_two_qubit_gate:
            if saw_measurement:
                saw_measurement = False
                result.append(current)
                current = stim.Circuit()
            saw_two_qubit = True
        elif data.produces_measurements:
            saw_measurement = True
        elif data.is_reset:
            if saw_two_qubit:
                saw_two_qubit = saw_measurement = False
                result.append(current)
                current = stim.Circuit()
        current.append(operation)
    if len(current):
        result.append(current)
    return result


def detector_layers(circuit: stim.Circuit) -> list[int]:
    return [k + 1 for k, layer in enumerate(measurement_layers(circuit))
            for operation in layer if operation.name == 'DETECTOR']


def _join(layers) -> stim.Circuit:
    result = stim.Circuit()
    for layer in layers:
        result += layer
    return result


def load_case(d: int, D: int, p: float, method: str = 'Multiplexing') -> dict:
    """Return one fixed protocol, its actual branches and frozen decoder policy.

    ``p`` is a probability (0.001 means 0.1%). Only the six validated rates
    are supported. Both methods include the archived Memory10 endpoint and
    their actual stage profiles; the sampling API fixes the confidence gap.
    """
    if d not in SITE_COUNTS or D not in DISTANCES:
        raise ValueError('Supported distances: d=3 or 5 and D=15,19,23,27,31')
    p = float(p)
    if not math.isfinite(p) or not any(math.isclose(p, q, rel_tol=0, abs_tol=1e-15) for q in RATES):
        raise ValueError(f'Noise must be one of {RATES}, as a probability')
    key = str(round(p * 10000))
    p = int(key) / 10000
    methods = {'gidney': 'Gidney', 'control': 'Gidney', 'original': 'Gidney',
               'multiplexing': 'Multiplexing', 'mux': 'Multiplexing', 'extended': 'Multiplexing'}
    try:
        method = methods[method.lower()]
    except (KeyError, AttributeError):
        raise ValueError('method must be Gidney or Multiplexing') from None
    bundle = _bundle(str(data_directory()), d, D)
    source = bundle['gidney' if method == 'Gidney' else 'multiplexing']
    def circuit(text):
        return stim.Circuit(text.replace('(0.001)', f'({p})'))
    metadata = {int(r): copy.deepcopy(m) for r, m in source['decoder_metadata'][key].items()}
    case = dict(d=d, D=D, p=p, method=method, decoder_metadata=metadata,
                layout=copy.deepcopy(bundle['layout']),
                bundle_sha256=json.loads((data_directory() / 'manifest.json').read_text())['bundles'][f'd{d}/D{D}']['sha256'])
    if method == 'Gidney':
        full = circuit(source['full_circuit'])
        profile = copy.deepcopy(source['profile'])
        I = profile['I']
        if 'prefix' in source:
            prefix, tail = circuit(source['prefix']), circuit(source['tail'])
        else:
            layers = measurement_layers(full)
            prefix, tail = _join(layers[:I]), _join(layers[I:])
        coordinates = stim.Circuit()
        for operation in full:
            if operation.name == 'QUBIT_COORDS':
                coordinates.append(operation)
        metadata[0]['original']['nd'] = full.num_detectors
        case.update(N=1, I=I, prefix=prefix, coordinates=coordinates,
                    groups=copy.deepcopy(source['groups']), timing=list(source['timing']),
                    tails=[dict(circuit=tail, profile=profile, rep=0)],
                    references={0: full}, full_circuit=full)
    else:
        refs = {int(r): circuit(text) for r, text in source['references'].items()}
        prefix = circuit(source['prefix'])
        tails = []
        for row in source['tails']:
            profile = copy.deepcopy(row['profile'])
            if 'dl' not in profile:
                profile['dl'] = detector_layers(refs[row['rep']])[89:]
            tails.append(dict(circuit=circuit(row['circuit']), rep=row['rep'], profile=profile))
        case.update(N=len(tails), I=source['I'], prefix=prefix,
                    coordinates=circuit(source.get('coordinates', '')),
                    groups=copy.deepcopy(source['groups']),
                    timing=list(source.get('timing', detector_layers(prefix))),
                    tails=tails, references=refs)
    return case


def branch_circuit(case: dict, winner: int) -> stim.Circuit:
    """Return an inspectable branch with only the winner observable at index 0.

    This conditional circuit is not a replacement for uniform winner selection
    after actually executing the shared IC prefix.
    """
    if not 0 <= winner < case['N']:
        raise IndexError(winner)
    if case['method'] == 'Gidney':
        return case['full_circuit'].copy()
    output = case['coordinates'].copy()
    for operation in (case['prefix'] + case['tails'][winner]['circuit']).flattened():
        if operation.name != 'OBSERVABLE_INCLUDE':
            output.append(operation)
        elif operation.gate_args_copy() == [winner]:
            output.append(operation.name, operation.targets_copy(), 0)
    return output
