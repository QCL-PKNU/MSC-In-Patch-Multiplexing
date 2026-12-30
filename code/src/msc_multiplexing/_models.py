"""Compile and verify the paper's fixed decoder policy from frozen circuits.

Generated DEMs are a local cache, not publication inputs. Their byte hashes must
match the independently archived experiment before any samples are accepted.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pymatching
import sinter
import stim

from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder, canonicalize_triplet_frame
from cultiv._decoding._desaturation_sampler import CompiledDesaturationSampler, _DemError
from . import _upstream_desaturation
from ._conditioned import Conditioned


def _sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def _props(compiled):
    return dict(compiled=compiled.num_dets, db=compiled.decibels_per_w,
                byte=compiled._obs_det_byte)


def _atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with temporary.open('wb') as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _verify_properties(actual, expected):
    for key in ('nd', 'compiled', 'byte', 'post', 'soft', 'fixed'):
        if key in expected and key in actual and actual[key] != expected[key]:
            raise ValueError(f'Decoder property differs from frozen result: {key}')
    if 'db' in expected and not math.isclose(actual['db'], expected['db'], rel_tol=1e-14):
        raise ValueError('Decoder weight normalization changed')


def compile_model(case, rep, directory):
    """Reproduce one archived representative, preserving circuit representation."""
    frozen = case['decoder_metadata'][rep]
    circuit = case['full_circuit'] if case['method'] == 'Gidney' else case['references'][rep]
    if case['method'] == 'Multiplexing' and case['d'] == 3:
        circuit = circuit.flattened()
    policy = frozen['policy']
    identity = _sha_bytes(json.dumps(dict(circuit=str(circuit), metadata=frozen),
                                    sort_keys=True).encode())
    folder = Path(directory)
    marker = folder / 'verified.json'
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved['identity'] != identity:
            raise ValueError('Model cache belongs to a different circuit or policy')
        for name, digest in saved['sha256'].items():
            if _sha_bytes((folder / name).read_bytes()) != digest:
                raise ValueError(f'Model cache integrity failure: {folder/name}')
        return saved

    raw = circuit.detector_error_model(allow_gauge_detectors=False)
    if case['method'] == 'Gidney':
        compiled = _upstream_desaturation.CompiledDesaturationSampler.from_task(
            sinter.Task(circuit=circuit, detector_error_model=raw))
    elif case['d'] == 5:
        decoder = AnchoredDesaturationDecoder(circuit)
        if decoder.observable_gauge:
            raise ValueError('Frozen experiment requires an empty observable gauge')
        compiled = decoder.compiled
    else:
        raw = raw.flattened()
        coords = raw.get_detector_coordinates()
        needs_gauge = False
        for error in raw:
            if error.type != 'error':
                continue
            targets = error.targets_copy()
            if len(targets) != 4 or not targets[-1].is_logical_observable_id():
                continue
            if any(not target.is_relative_detector_id() for target in targets[:-1]):
                continue
            labels = {int(coords[t.val][4]) if len(coords[t.val]) > 4 else -9
                      for t in targets[:-1]}
            needs_gauge |= labels in ({0, 1, 2}, {3, 4, 5})
        if needs_gauge:
            circuit, raw, gauge = canonicalize_triplet_frame(circuit, raw)
            if gauge:
                raise ValueError('Frozen d3 experiment requires an empty observable gauge')
        compiled = CompiledDesaturationSampler.from_task(
            sinter.Task(circuit=circuit, detector_error_model=raw))

    post = sorted(compiled.postselected_detectors)
    soft, fixed = list(policy['soft']), list(policy['fixed'])
    if post != list(policy['post']) or set(soft) | set(fixed) != set(post) or set(soft) & set(fixed):
        raise ValueError('Archived compulsory/decoded flag policy changed')
    original = dict(nd=circuit.num_detectors, post=post, soft=soft, fixed=fixed,
                    gauge=[], r=-1 if case['method'] == 'Gidney' else rep,
                    **_props(compiled))
    _verify_properties(original, frozen['original'])
    original_bytes = (str(compiled.gap_dem) + '\n').encode()
    if _sha_bytes(original_bytes) != frozen['expected_original_sha256']:
        raise ValueError('Regenerated original DEM differs from frozen experiment')
    _atomic(folder / 'original.dem', original_bytes)
    hashes = {'original.dem': _sha_bytes(original_bytes)}
    conditioned = None
    mechanisms = []
    if soft:
        residual = stim.DetectorErrorModel()
        soft_set, fixed_set = set(soft), set(fixed)
        for operation in raw.flattened():
            if operation.type == 'error':
                term = _DemError.from_error_instruction(operation)
                if term.det_set & soft_set:
                    if not term.det_set & fixed_set:
                        if len(term.det_set & soft_set) != 1:
                            raise ValueError('Uncertified multiple-flag physical mechanism')
                        mechanisms.append([sorted(term.det_set), term.obs_mask, term.p])
                    continue
            residual.append(operation)
        sub = CompiledDesaturationSampler.from_task(
            sinter.Task(circuit=circuit, detector_error_model=residual))
        if sorted(sub.postselected_detectors) != post:
            raise ValueError('Residual decoder postselection changed')
        conditioned = dict(original, **_props(sub))
        if frozen.get('conditioned'):
            _verify_properties(conditioned, frozen['conditioned'])
        residual_bytes = (str(sub.gap_dem) + '\n').encode()
        if _sha_bytes(residual_bytes) != frozen['expected_residual_sha256']:
            raise ValueError('Regenerated conditioned DEM differs from frozen experiment')
        _atomic(folder / 'conditioned.dem', residual_bytes)
        hashes['conditioned.dem'] = _sha_bytes(residual_bytes)
        checker = Conditioned(conditioned, sub.gap_decoder, mechanisms)
        audit = checker.single_check()
        if audit['wrong'] or audit['bad_after']:
            raise ValueError('Single-flag validation failed')
    saved = dict(identity=identity, original=original, conditioned=conditioned,
                 mechanisms=mechanisms, sha256=hashes)
    _atomic(marker, (json.dumps(saved, indent=2) + '\n').encode())
    return saved


class ModelStore:
    """Bound the number of live matching graphs for large physical patches."""
    def __init__(self, case, cache):
        self.case = case
        self.cache = Path(cache)
        self.loaded = OrderedDict()

    def get(self, rep):
        if rep in self.loaded:
            self.loaded.move_to_end(rep)
            return self.loaded[rep]
        folder = self.cache / f'r{rep}'
        saved = compile_model(self.case, rep, folder)
        meta = saved['original']
        graph = pymatching.Matching.from_detector_error_model(
            stim.DetectorErrorModel.from_file(folder / 'original.dem'))
        original = SimpleNamespace(m=meta, gap_decoder=graph,
            decibels_per_w=meta['db'], _obs_det_byte=meta['byte'])
        conditional, factory = None, None
        if saved['conditioned'] is not None:
            dem = stim.DetectorErrorModel.from_file(folder / 'conditioned.dem')
            factory = lambda dem=dem: pymatching.Matching.from_detector_error_model(dem)
            conditional = Conditioned(saved['conditioned'], factory(), saved['mechanisms'])
        value = original, conditional, factory
        self.loaded[rep] = value
        while len(self.loaded) > 2:
            self.loaded.popitem(last=False)
        return value


def decode_original(model, syndrome):
    """The exact archived two-sector matching call, with the original tie rule."""
    m = model.m
    syndrome = np.asarray(syndrome, dtype=bool)
    if syndrome.shape[1] != m['nd'] or syndrome[:, m['post']].any():
        raise ValueError('Original decoder called before required postselection')
    padded = np.zeros((len(syndrome), m['compiled']), dtype=bool)
    padded[:, :m['nd']] = syndrome
    cls = _upstream_desaturation.CompiledDesaturationSampler if m['r'] < 0 else CompiledDesaturationSampler
    pred, gap = cls._decode_batch_overwrite_last_byte(
        model, np.packbits(padded, axis=1, bitorder='little'))
    for detector in m['gauge']:
        pred ^= syndrome[:, detector]
    return pred, gap
