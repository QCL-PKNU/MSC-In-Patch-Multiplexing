"""Lossless storage, safe resume and raw-only re-aggregation of lifetime records (plan R5, R6, R9).

Directory layout of one run (``<out>/``)::

    manifest.json          schema, code/circuit/source hashes, upstream reference, versions,
                           full parameters, seed policy, batch/file policy, layout metadata,
                           stage/cost/winner/final-selection policies, units, record schema,
                           size estimate, device_time_model = null + undecided time items,
                           sha256 of static_map.json and of every circuit file, generation identity
    circuits/*.stim        merged IC prefix, per-corner suffix (+ loser reset), N_c, C_c, N_0
    static_map.json        layer / detector / measurement / stage map, activated sets (R4)
    batches/part_XXXX.npz  whole generation batches; shots_per_file is a multiple of batch_size
    progress.json          completed parts with sha256 (written atomically after validation / every part)
    summary.json           ``analyze`` output (raw-only re-aggregation; representative threshold undecided)

Generation unit = batch ``i`` (seed ``default_rng([base_seed, i])``); the file
split never changes which shots a batch contains, so ``shots_per_file`` can
be changed between runs without changing the records.  The last batch may be
shorter (``shots % batch_size``); its shot range is fixed by ``RunConfig.batches``.

Generation identity
-------------------
``generation_identity`` = sha256 of (configuration hash, generation source
fingerprint of the lifetime sampler / store / cost / decoder / construction
sources, the sampler's circuit hashes, the sha256 of static_map.json and of
every circuit file, the record dtype).  It is stored in the manifest and in
every part header.  Records from another configuration, another circuit or
another generation code never carry the same identity.

Resume (two stages; nothing on disk is modified before both pass):
  1. the stored manifest must equal the manifest that would be written for the
     requested configuration (parameters, layout, circuit hashes, record schema,
     batch/seed policy, generation fingerprint); the stored static_map.json and
     circuit files must hash to the manifest values (``ResumeRejected`` otherwise).
  2. every part listed in ``progress.json`` must exist with the recorded sha256,
     the manifest's generation identity and its expected batch/shot ranges.
     Orphan part files (present but not listed) are adopted only if they carry
     the same generation identity, dtype and exact expected batch/shot ranges;
     any other file inside ``batches/`` (foreign, corrupt, unexpected name) is a
     rejection that preserves the file bytes — nothing is ever overwritten.
``run`` also refuses to write into a non-empty directory without a manifest and
refuses to resume an existing run when ``resume=False``.  Before anything is
built or written, ``check_sampler_config`` rejects a configuration whose
generation parameters (dcolor, dsurface, basis, r_growing, r_end, inject_style,
noise_strength, layout) differ from the sampler that would produce the records,
so ``config`` / ``config_hash`` and ``sampler_params`` of a manifest can never
describe different physics.
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import io
import json
import os
import uuid
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from cultiv._lifetime_cost import (
    COST_MODES, attempt_first_fail_ic, ic_only_cost, summarize_shots, survival_counts, upstream_reference,
)
from cultiv._decoding._lifetime_sampler import (
    DEFAULT_BATCH_SIZE, DEFAULT_GAP_THRESHOLDS, LAYOUTS, MODES, LifetimeCostSampler, record_dtype,
)

SCHEMA_VERSION = 1
MANIFEST = 'manifest.json'
STATIC_MAP = 'static_map.json'
PROGRESS = 'progress.json'
SUMMARY = 'summary.json'
BATCH_DIR = 'batches'
CIRCUIT_DIR = 'circuits'
SRC_ROOT = Path(__file__).resolve().parents[1]

# Sources whose content defines the generation identity of lifetime records.
GENERATION_FINGERPRINT_FILES = (
    'cultiv/_lifetime_store.py',
    'cultiv/_lifetime_cost.py',
    'cultiv/_decoding/_lifetime_sampler.py',
    'cultiv/make_lifetime_plot.py',
    'cultiv/_decoding/_shared_qubit_sampler.py',
    'cultiv/_decoding/_desaturation_sampler.py',
    'cultiv/_decoding/_hardware_cultivation_sampler.py',
    'cultiv/_ic_packing.py',
    'cultiv/_construction/_escape_stage.py',
    'cultiv/_construction/_integration.py',
    'cultiv/_construction/_cultivation_stage.py',
    'cultiv/_construction/_injection_stage.py',
    'cultiv/_construction/_color_code.py',
    'cultiv/_construction/_surface_code.py',
    'gen/_chunk/_chunk.py',
    'gen/_chunk/_chunk_compiler.py',
    'gen/_chunk/_flow.py',
    'gen/_chunk/_builder.py',
    'gen/_chunk/_noise.py',
    'gen/_chunk/_stabilizer_code.py',
    'gen/_chunk/_pauli_map.py',
    'gen/_chunk/_tile.py',
    'gen/_chunk/_patch.py',
)


class ResumeRejected(ValueError):
    pass


@dataclasses.dataclass(frozen=True)
class RunConfig:
    dcolor: int
    mode: str
    shots: int
    base_seed: int = 0
    layout: str = 'paper'
    batch_size: int = DEFAULT_BATCH_SIZE
    shots_per_file: int = DEFAULT_BATCH_SIZE * 8
    dsurface: int = 15
    basis: str = 'Y'
    r_growing: int | None = None
    r_end: int = 5
    inject_style: str = 'unitary'
    noise_strength: float = 1e-3
    gap_thresholds: tuple[int, ...] = DEFAULT_GAP_THRESHOLDS

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(self.mode)
        if self.layout not in LAYOUTS:
            raise ValueError(f'layout {self.layout!r} is not runnable in this phase (only {LAYOUTS})')
        if self.shots <= 0 or self.batch_size <= 0 or self.shots_per_file <= 0:
            raise ValueError('shots, batch_size and shots_per_file must be positive')
        if self.shots_per_file % self.batch_size:
            raise ValueError('shots_per_file must be a multiple of batch_size (whole batches per file)')

    def to_json(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d['gap_thresholds'] = list(self.gap_thresholds)
        d['r_growing'] = self.dcolor if self.r_growing is None else self.r_growing
        return d

    @staticmethod
    def from_json(d: dict[str, Any]) -> 'RunConfig':
        return RunConfig(**{k: (tuple(v) if k == 'gap_thresholds' else v) for k, v in d.items()})

    def batches(self) -> list[tuple[int, int, int]]:
        """[(batch_index, shot_start, shot_end)]; the last batch may be shorter."""
        out = []
        start = 0
        i = 0
        while start < self.shots:
            end = min(start + self.batch_size, self.shots)
            out.append((i, start, end))
            start = end
            i += 1
        return out

    def parts(self) -> list[list[tuple[int, int, int]]]:
        per = self.shots_per_file // self.batch_size
        bs = self.batches()
        return [bs[k:k + per] for k in range(0, len(bs), per)]

    def config_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.to_json(), sort_keys=True).encode()).hexdigest()


# ── io helpers ────────────────────────────────────────────────────────────

def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp-{uuid.uuid4().hex[:8]}')
    with open(tmp, 'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _default(obj):
    if isinstance(obj, complex):
        return [obj.real, obj.imag]
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    if hasattr(obj, 'tolist'):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    raise TypeError(type(obj).__name__)


def _json_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, indent=1, sort_keys=True, default=_default) + '\n').encode()


def _write_json(path: Path, payload: Any) -> None:
    _atomic_write_bytes(path, _json_bytes(payload))


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def part_name(index: int) -> str:
    return f'part_{index:04d}.npz'


def generation_fingerprint() -> dict[str, Any]:
    files = {}
    h = hashlib.sha256()
    for rel in GENERATION_FINGERPRINT_FILES:
        digest = _sha256(SRC_ROOT / rel)
        files[rel] = digest
        h.update(rel.encode())
        h.update(digest.encode())
    return {'files': files, 'combined': h.hexdigest()}


# ── manifest ──────────────────────────────────────────────────────────────

def _dtype_description(dt: np.dtype) -> list[dict[str, Any]]:
    out = []
    for name in dt.names:
        sub = dt[name]
        out.append({'name': name, 'dtype': str(sub.base), 'shape': list(sub.shape)})
    return out


def _n_corners(config: RunConfig, sampler: LifetimeCostSampler) -> int:
    return sampler.n_corners if config.mode == 'multiplex' else 1


def _circuit_texts(sampler: LifetimeCostSampler) -> dict[str, str]:
    return sampler.circuit_texts()


def build_manifest(sampler: LifetimeCostSampler, config: RunConfig, *, run_id: str | None = None,
                   static_map: dict[str, Any] | None = None,
                   circuit_texts: dict[str, str] | None = None) -> dict[str, Any]:
    from cultiv import _phase1_artifacts as art
    check_sampler_config(sampler, config)
    dt = record_dtype(_n_corners(config, sampler))
    static = sampler.static_map() if static_map is None else static_map
    circuits = _circuit_texts(sampler) if circuit_texts is None else circuit_texts
    static_sha = _sha256_bytes(_json_bytes(static))
    circuit_files = {name: _sha256_bytes(text.encode()) for name, text in sorted(circuits.items())}
    gen_fp = generation_fingerprint()
    identity = _sha256_bytes(json.dumps({
        'config_hash': config.config_hash(),
        'generation_fingerprint': gen_fp['combined'],
        'hashes': sampler.hashes,
        'static_map_sha256': static_sha,
        'circuit_files': circuit_files,
        'record_dtype': _dtype_description(dt),
    }, sort_keys=True).encode())
    return {
        'schema_version': SCHEMA_VERSION,
        'kind': 'lifetime_cost_run',
        'run_id': run_id or art.new_generation_id(),
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'versions': art.versions(),
        'source_fingerprint': art.source_fingerprint(),
        'generation_fingerprint': gen_fp,
        'generation_identity': identity,
        'upstream_reference': upstream_reference(),
        'config': config.to_json(),
        'config_hash': config.config_hash(),
        'sampler_params': sampler.params,
        'hashes': sampler.hashes,
        'static_map_sha256': static_sha,
        'circuit_files': circuit_files,
        'layout': static['layout'],
        'num_qubits': static['num_qubits'],
        'n_layers': sampler.n_layers if config.mode == 'multiplex' else sampler.n_single_layers,
        'n_ic_layers': sampler.n_ic_layers if config.mode == 'multiplex' else sampler.n_single_ic_layers,
        'batch_policy': {'batch_size': config.batch_size, 'shots_per_file': config.shots_per_file,
                         'batches': len(config.batches()), 'parts': len(config.parts()),
                         'batch_ranges': [[i, s, e] for i, s, e in config.batches()],
                         'tail_batch_shots': config.batches()[-1][2] - config.batches()[-1][1],
                         'seed_policy': 'rng = numpy.random.default_rng([base_seed, batch_index]); '
                                        'FlipSimulator seed = rng.integers(2**31-1); winner draw rng.random((4, batch)); '
                                        'then four Escape copy seeds rng.integers(2**31-1) in corner order '
                                        '(multiplex only)',
                         'reproducibility_scope': 'identical records for identical (generation fingerprint, stim/numpy/'
                                                  'pymatching versions, base_seed, batch index, batch shot count); '
                                                  'file split irrelevant'},
        'record_schema': {'dtype': _dtype_description(dt), 'bytes_per_shot': dt.itemsize,
                          'n_corners': _n_corners(config, sampler),
                          'sentinels': {'layer/det -1': 'never fired / not executed', 'winner -1': 'no corner passed',
                                        'prediction/actual -1': 'decoder did not run', 'gap NaN': 'decoder did not run'},
                          'precision': {'gap': 'float64 decibels, exact decoder output'}},
        'size_estimate': {'bytes_per_shot_uncompressed': dt.itemsize,
                          'total_uncompressed_bytes': dt.itemsize * config.shots,
                          'note': 'npz parts are compressed; see progress.json for actual file sizes'},
        'policies': static['policies'],
        'units': static['units'],
        'time_raw': static['time_raw'],
        'device_time_model': None,
        'undecided_time_items': static['time_raw']['undecided_time_items'],
        'representative_gap_threshold': None,
        'gap_thresholds': list(config.gap_thresholds),
    }


# Generation parameters that the sampler and the configuration must agree on (F37).  ``r_growing``
# is compared after the ``None -> dcolor`` normalisation of ``RunConfig.to_json``.
SAMPLER_CONFIG_KEYS = ('dcolor', 'dsurface', 'basis', 'r_growing', 'r_end', 'inject_style', 'noise_strength', 'layout')


class SamplerConfigMismatch(ValueError):
    pass


def check_sampler_config(sampler: LifetimeCostSampler, config: RunConfig) -> None:
    """Reject a configuration whose generation parameters differ from the sampler that would produce the records."""
    cfg = config.to_json()
    diffs = {k: (sampler.params.get(k), cfg.get(k)) for k in SAMPLER_CONFIG_KEYS if sampler.params.get(k) != cfg.get(k)}
    if diffs:
        raise SamplerConfigMismatch('sampler parameters differ from the configuration (sampler, config): '
                                    + ', '.join(f'{k}={v}' for k, v in sorted(diffs.items())))


def _comparable(manifest: dict[str, Any]) -> dict[str, Any]:
    skip = {'run_id', 'generated_at'}
    return {k: v for k, v in manifest.items() if k not in skip}


def _verify_static_assets(out_dir: Path, manifest: dict[str, Any]) -> None:
    """static_map.json and every circuit file must hash to the manifest values (F32)."""
    static_path = out_dir / STATIC_MAP
    if not static_path.exists():
        raise ResumeRejected('static_map.json missing')
    if _sha256(static_path) != manifest['static_map_sha256']:
        raise ResumeRejected('static_map.json differs from the manifest hash')
    for name, digest in manifest['circuit_files'].items():
        path = out_dir / CIRCUIT_DIR / name
        if not path.exists():
            raise ResumeRejected(f'circuit file missing: {name}')
        if _sha256(path) != digest:
            raise ResumeRejected(f'circuit file differs from the manifest hash: {name}')


# ── part files ────────────────────────────────────────────────────────────

def write_part(out_dir: Path, index: int, batches: list[tuple[int, int, int, np.ndarray]], header: dict[str, Any]) -> dict[str, Any]:
    records = np.concatenate([b[3] for b in batches])
    rec_hash = _sha256_bytes(records.tobytes())
    header = dict(header, part_index=index, batch_indices=[b[0] for b in batches],
                  shot_ranges=[[b[1], b[2]] for b in batches],
                  shot_start=batches[0][1], shot_end=batches[-1][2], records_sha256=rec_hash,
                  record_dtype=_dtype_description(records.dtype))
    buf = io.BytesIO()
    np.savez_compressed(buf, records=records, batch_indices=np.asarray([b[0] for b in batches], dtype=np.int64),
                        shot_starts=np.asarray([b[1] for b in batches], dtype=np.int64),
                        shot_ends=np.asarray([b[2] for b in batches], dtype=np.int64),
                        header=np.asarray(json.dumps(header, sort_keys=True)))
    path = out_dir / BATCH_DIR / part_name(index)
    if path.exists():
        raise ResumeRejected(f'refusing to overwrite existing part file {path.name}')
    _atomic_write_bytes(path, buf.getvalue())
    return {'name': path.name, 'part_index': index, 'batch_indices': header['batch_indices'],
            'shot_ranges': header['shot_ranges'], 'shot_start': header['shot_start'], 'shot_end': header['shot_end'],
            'sha256': _sha256(path), 'bytes': path.stat().st_size, 'records_sha256': rec_hash,
            'generation_identity': header['generation_identity']}


def read_part(path: Path) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        header = json.loads(str(z['header']))
        records = z['records']
        batch_indices = z['batch_indices']
    if _sha256_bytes(records.tobytes()) != header.get('records_sha256'):
        raise ValueError(f'{path.name}: embedded record hash does not verify')
    return header, records, batch_indices


def _part_matches_run(header: dict[str, Any], records: np.ndarray, bi: np.ndarray, manifest: dict[str, Any],
                      expected: dict[str, list[tuple[int, int, int]]], name: str) -> str | None:
    """None if the part belongs to this run at its expected place, else the reason."""
    if name not in expected:
        return 'unexpected part name'
    if header.get('generation_identity') != manifest['generation_identity']:
        return 'generation identity differs'
    if header.get('config_hash') != manifest['config_hash']:
        return 'configuration differs'
    exp = expected[name]
    if [int(x) for x in bi] != [b[0] for b in exp] or header.get('batch_indices') != [b[0] for b in exp]:
        return 'batch indices differ from the expected file split'
    if header.get('shot_ranges') != [[b[1], b[2]] for b in exp]:
        return 'shot ranges differ from the expected file split'
    if header.get('shot_start') != exp[0][1] or header.get('shot_end') != exp[-1][2]:
        return 'shot span differs'
    if len(records) != exp[-1][2] - exp[0][1]:
        return 'record count differs from the shot span'
    if _dtype_description(records.dtype) != manifest['record_schema']['dtype']:
        return 'record dtype differs'
    return None


# ── run / resume ──────────────────────────────────────────────────────────

def _write_skeleton(out_dir: Path, static: dict[str, Any], circuits: dict[str, str], manifest: dict[str, Any]) -> None:
    cdir = out_dir / CIRCUIT_DIR
    cdir.mkdir(parents=True, exist_ok=True)
    for name, text in circuits.items():
        _atomic_write_bytes(cdir / name, text.encode())
    _atomic_write_bytes(out_dir / STATIC_MAP, _json_bytes(static))
    _write_json(out_dir / MANIFEST, manifest)
    _write_json(out_dir / PROGRESS, {'schema_version': SCHEMA_VERSION, 'run_id': manifest['run_id'],
                                     'config_hash': manifest['config_hash'],
                                     'generation_identity': manifest['generation_identity'],
                                     'parts': [], 'recovery_log': []})


def _validate_progress(out_dir: Path, manifest: dict[str, Any], config: RunConfig) -> dict[str, Any]:
    """Stage 2 of resume.  Pure validation: raises ``ResumeRejected`` and never touches the disk."""
    progress = _read_json(out_dir / PROGRESS)
    if progress.get('config_hash') != manifest['config_hash'] or \
            progress.get('generation_identity', manifest['generation_identity']) != manifest['generation_identity']:
        raise ResumeRejected('progress.json belongs to another configuration or generation')
    expected = {part_name(i): bs for i, bs in enumerate(config.parts())}
    kept = []
    listed = set()
    for part in progress.get('parts', []):
        path = out_dir / BATCH_DIR / part['name']
        if not path.exists():
            raise ResumeRejected(f'listed part missing: {part["name"]}')
        if _sha256(path) != part['sha256']:
            raise ResumeRejected(f'listed part altered: {part["name"]}')
        try:
            header, records, bi = read_part(path)
        except Exception as ex:
            raise ResumeRejected(f'listed part unreadable: {part["name"]}: {type(ex).__name__}: {ex}')
        reason = _part_matches_run(header, records, bi, manifest, expected, part['name'])
        if reason is not None:
            raise ResumeRejected(f'listed part does not belong to this run: {part["name"]}: {reason}')
        kept.append(part)
        listed.add(part['name'])
    bdir = out_dir / BATCH_DIR
    adopted_log = []
    if bdir.exists():
        for path in sorted(bdir.iterdir()):
            if path.name in listed:
                continue
            if not path.is_file() or path.name not in expected:
                raise ResumeRejected(f'foreign file in {BATCH_DIR}/: {path.name} (kept untouched; move it away to resume)')
            try:
                header, records, bi = read_part(path)
            except Exception as ex:
                raise ResumeRejected(f'unreadable orphan part {path.name} (kept untouched): {type(ex).__name__}: {ex}')
            reason = _part_matches_run(header, records, bi, manifest, expected, path.name)
            if reason is not None:
                raise ResumeRejected(f'orphan part {path.name} does not belong to this run ({reason}); '
                                     f'kept untouched, move it away to resume')
            kept.append({'name': path.name, 'part_index': header['part_index'], 'batch_indices': header['batch_indices'],
                         'shot_ranges': header['shot_ranges'], 'shot_start': header['shot_start'],
                         'shot_end': header['shot_end'], 'sha256': _sha256(path), 'bytes': path.stat().st_size,
                         'records_sha256': header['records_sha256'], 'generation_identity': header['generation_identity'],
                         'adopted_from_run_id': header.get('run_id')})
            adopted_log.append({'name': path.name, 'action': 'adopted', 'from_run_id': header.get('run_id'),
                                'verified': 'generation identity, dtype, batch indices and shot ranges'})
    progress['parts'] = sorted(kept, key=lambda p: p['part_index'])
    progress['recovery_log'] = list(progress.get('recovery_log', [])) + adopted_log
    return progress


def run(sampler: LifetimeCostSampler, config: RunConfig, out_dir: Path | str, *, resume: bool = True,
        progress_callback=None) -> dict[str, Any]:
    """Generate (or resume) a run directory; returns the raw-only summary."""
    out_dir = Path(out_dir)
    check_sampler_config(sampler, config)        # before anything is built or written (F37)
    static = sampler.static_map()
    circuits = _circuit_texts(sampler)
    manifest = build_manifest(sampler, config, static_map=static, circuit_texts=circuits)
    if (out_dir / MANIFEST).exists():
        if not resume:
            raise ResumeRejected(f'{out_dir} already contains a run; refusing to overwrite')
        stored = _read_json(out_dir / MANIFEST)
        if _comparable(stored) != _comparable(manifest):
            diff = sorted(k for k in set(stored) | set(manifest)
                          if k not in ('run_id', 'generated_at') and stored.get(k) != manifest.get(k))
            raise ResumeRejected(f'stored manifest differs from the requested configuration: {diff}')
        manifest = stored
        _verify_static_assets(out_dir, manifest)
        progress = _validate_progress(out_dir, manifest, config)
        _write_json(out_dir / PROGRESS, progress)       # persist adopted orphans only after full validation
    else:
        if out_dir.exists() and any(out_dir.iterdir()):
            raise ResumeRejected(f'{out_dir} is not empty and holds no manifest; refusing to write')
        _write_skeleton(out_dir, static, circuits, manifest)
        progress = _read_json(out_dir / PROGRESS)
    done = {p['part_index'] for p in progress['parts']}
    header_base = {'schema_version': SCHEMA_VERSION, 'run_id': manifest['run_id'], 'config_hash': manifest['config_hash'],
                   'generation_identity': manifest['generation_identity'],
                   'generation_fingerprint': manifest['generation_fingerprint']['combined'],
                   'mode': config.mode, 'dcolor': config.dcolor, 'layout': config.layout, 'base_seed': config.base_seed,
                   'batch_size': config.batch_size, 'ic_merged_sha256': sampler.hashes['ic_merged_instructions']}
    for index, batches in enumerate(config.parts()):
        if index in done:
            continue
        results = []
        for (bi, start, end) in batches:
            rec = sampler.sample_batch(config.mode, bi, end - start, config.base_seed)
            results.append((bi, start, end, rec))
        entry = write_part(out_dir, index, results, header_base)
        progress['parts'].append(entry)
        progress['parts'].sort(key=lambda p: p['part_index'])
        _write_json(out_dir / PROGRESS, progress)
        if progress_callback is not None:
            progress_callback(index, len(config.parts()))
    summary = analyze(out_dir)
    _write_json(out_dir / SUMMARY, summary)
    return summary


# ── loading / raw-only analysis ───────────────────────────────────────────

def load_records(out_dir: Path | str) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, dict[str, Any]]:
    """Read manifest + static map + parts after verifying every hash; raises ValueError on any inconsistency."""
    out_dir = Path(out_dir)
    manifest = _read_json(out_dir / MANIFEST)
    try:
        _verify_static_assets(out_dir, manifest)
    except ResumeRejected as ex:
        raise ValueError(str(ex))
    static = _read_json(out_dir / STATIC_MAP)
    progress = _read_json(out_dir / PROGRESS)
    config = RunConfig.from_json(manifest['config'])
    expected = {part_name(i): bs for i, bs in enumerate(config.parts())}
    parts = sorted(progress['parts'], key=lambda p: p['part_index'])
    chunks = []
    next_shot = 0
    for p in parts:
        path = out_dir / BATCH_DIR / p['name']
        if _sha256(path) != p['sha256']:
            raise ValueError(f'{p["name"]}: file altered since progress.json was written')
        header, records, bi = read_part(path)
        reason = _part_matches_run(header, records, bi, manifest, expected, p['name'])
        if reason is not None:
            raise ValueError(f'{p["name"]}: does not belong to this run: {reason}')
        if header['shot_start'] != next_shot:
            raise ValueError(f'{p["name"]}: non-contiguous shot range (partial run?)')
        next_shot = header['shot_end']
        chunks.append(records)
    records = np.concatenate(chunks) if chunks else np.zeros(0, dtype=record_dtype(4 if config.mode == 'multiplex' else 1))
    return manifest, static, records, progress


def _attempt_outcomes(records: np.ndarray, mode: str, n_layers: int, n_ic_layers: int) -> dict[str, np.ndarray]:
    cff = records['corner_first_fail_layer'].astype(np.int64)
    cff = np.where(cff < 0, n_ic_layers + 1, cff).T                     # (n_corners, n)
    any_pass, ic_ff = attempt_first_fail_ic(cff, n_ic_layers)
    esc = records['escape_first_fail_layer'].astype(np.int64)
    first_fail = np.where(any_pass, np.where(esc >= 0, esc, n_layers + 1), ic_ff)
    branch = np.where(any_pass, records['winner'].astype(np.int64), -1)
    return {'any_pass': any_pass, 'ic_first_fail': ic_ff, 'first_fail': first_fail, 'branch': branch,
            'corner_first_fail': cff}


def analyze(out_dir: Path | str, thresholds: Sequence[int] | None = None) -> dict[str, Any]:
    """Raw-only re-aggregation: reads manifest + static_map + parts (hash-verified), nothing else."""
    out_dir = Path(out_dir)
    manifest, static, records, progress = load_records(out_dir)
    mode = manifest['config']['mode']
    thresholds = list(manifest['gap_thresholds'] if thresholds is None else thresholds)
    if mode == 'multiplex':
        n_layers = static['multiplex']['n_layers']
        n_ic_layers = static['multiplex']['n_ic_layers']
        q_curves = {c: static['multiplex']['qs_branch'][c] for c in range(len(static['multiplex']['qs_branch']))}
        q_curves[-1] = static['multiplex']['qs_ic']
        qs_ic = static['multiplex']['qs_ic']
    else:
        n_layers = static['single']['n_layers']
        n_ic_layers = static['single']['n_ic_layers']
        q_curves = {0: static['single']['qs'], -1: static['single']['qs'][:n_ic_layers]}
        qs_ic = static['single']['qs'][:n_ic_layers]
    out = _attempt_outcomes(records, mode, n_layers, n_ic_layers)
    n = len(records)
    decoder_ran = records['decoder_ran'].astype(bool)
    gap = records['gap'].astype(np.float64)
    err = (records['prediction'] != records['actual_obs']) & decoder_ran
    by_threshold = {}
    for thr in thresholds:
        kept = decoder_ran & (gap >= thr)
        row = {'threshold_db': thr, 'kept': int(kept.sum()), 'errors': int((err & kept).sum()),
               'error_rate_per_kept': (float((err & kept).sum()) / kept.sum()) if kept.sum() else None}
        for m in COST_MODES:
            s = summarize_shots(first_fail=out['first_fail'], branch=out['branch'], kept=kept, n_layers=n_layers,
                                q_curves=q_curves, mode=m)
            row[m] = {k: s[k] for k in ('cost_sum_qubit_rounds', 'qubit_rounds_per_kept', 'attempts_per_kept')}
            if thr == thresholds[0]:
                row[m]['survival_effective'] = s['survival_effective']
        by_threshold[str(thr)] = row
    winners = records['winner'].astype(np.int64)
    branch_counts = {str(c): int((winners == c).sum()) for c in range(records['corner_first_fail_layer'].shape[1])}
    branch_counts['-1'] = int((winners < 0).sum())
    summary = {
        'schema_version': SCHEMA_VERSION,
        'run_id': manifest['run_id'],
        'generation_identity': manifest['generation_identity'],
        'mode': mode,
        'layout': manifest['config']['layout'],
        'dcolor': manifest['config']['dcolor'],
        'shots': n,
        'n_layers': n_layers,
        'n_ic_layers': n_ic_layers,
        'ic_pass_attempts': int(out['any_pass'].sum()),
        'escape_executed': int(out['any_pass'].sum()),
        'decoder_ran': int(decoder_ran.sum()),
        'representative_gap_threshold': None,
        'by_threshold': by_threshold,
        'survival_raw_attempt': survival_counts(out['first_fail'], n_layers),
        'qs_curves': {str(k): v for k, v in q_curves.items()},
        'actual_qubits_used_per_branch': {str(k): (v[-1] if v else 0) for k, v in q_curves.items() if k != -1},
        'reserved_vs_activated': {
            'ic_reserved_rectangle_sites_per_corner': [c['n_reserved_sites'] for c in static['layout']['ic_placement']['corners']],
            'ic_padding_sites_per_corner': [c['n_padding_sites'] for c in static['layout']['ic_placement']['corners']],
            'ic_rectangles_contained_in_data_square': [c['contained_in_data_square'] for c in static['layout']['ic_placement']['corners']],
            'activated_after_ic': qs_ic[-1] if qs_ic else 0,
            'note': 'reserved/padding counts are geometry of the IC rectangles; they never enter the activated cost',
        },
        'branch_counts': branch_counts,
        'ic_only': {m: ic_only_cost(ic_first_fail=out['ic_first_fail'], any_pass=out['any_pass'], n_ic_layers=n_ic_layers,
                                    qs_ic=qs_ic, mode=m) for m in COST_MODES},
        'ic_all_fail_attempts_escape_charged': 0,
        'bytes_per_shot': int(records.dtype.itemsize),
        'parts': len(progress['parts']),
        'note': 'Single = corner-0 N_0 under the same schedule/noise/decoder; corner marginals below are not Single runs',
    }
    if mode == 'multiplex':
        cff = out['corner_first_fail']
        summary['corner_marginal_ic_only'] = {
            str(c): {'survival': survival_counts(cff[c], n_ic_layers), 'passed': int((cff[c] > n_ic_layers).sum())}
            for c in range(cff.shape[0])}
    return summary
