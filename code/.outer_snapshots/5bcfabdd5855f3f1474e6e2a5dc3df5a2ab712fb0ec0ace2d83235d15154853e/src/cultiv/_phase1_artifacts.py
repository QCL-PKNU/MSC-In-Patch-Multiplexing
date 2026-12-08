"""Phase-I artifact contract (plan R16).

Closed inventory of the investigation artifacts written under
``code/assets/gen/lifetime_cost/phase1/``:

* ``geometry_footprint.json.gz``   one section per dcolor (3, 5), each produced
  by ``_ic_packing_run_test.py::test_footprint[d*]``.
* ``tip_interface_search_<label>.json`` × 6 Phase-I instances
  (``_construction/_inset_tip_interface_run_test.py::test_instance[<label>]``).
* ``witness_<code>.json`` × 8 reference codes (``::test_witness[<code>]``).
* ``witness_candidate_<label>.json`` for every instance whose search found at
  least one stabilizer-level solution; otherwise the manifest records
  ``not_applicable(no_solution)`` for that label.
* ``phase1_manifest.json`` (``build_manifest``).

Every artifact is wrapped in an envelope carrying the schema version, the exact
inputs/limits, the generator node id, a generation id, the metrics directory
of the configured check (if any), package versions and the SHA-256
fingerprint of the generating/dependent sources.  ``verify`` rejects a
directory whose inventory is incomplete, whose fingerprints differ from the
current sources, whose inputs differ from the expected constants, whose files
were altered or whose artifacts carry ``status != 'completed'``.

Status lines (fixed; this phase never completes the original objective):
    original_inward_d15_objective: INCOMPLETE
    inset15_production: not_started
"""

from __future__ import annotations

import dataclasses
import datetime
import gzip
import hashlib
import json
import os
import platform
import uuid
from pathlib import Path
from typing import Any, Callable

SCHEMA_VERSION = 1
CODE_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = CODE_ROOT / 'src'
PHASE1_DIR = CODE_ROOT / 'assets' / 'gen' / 'lifetime_cost' / 'phase1'
MANIFEST_NAME = 'phase1_manifest.json'
GEOMETRY_ARTIFACT = 'geometry_footprint.json.gz'

STATUS_LINES = {
    'original_inward_d15_objective': 'INCOMPLETE',
    'inset15_production': 'not_started',
}

INSTANCE_LABELS = (
    'd3-P1-P15', 'd3-P1-P15p', 'd3-P2-P15',
    'd5-P1-P15', 'd5-P1-P15p', 'd5-P2-P15',
)
WITNESS_CODES = (
    'hybrid_right_d3_ds15', 'hybrid_right_d5_ds15',
    'matchable_d3_ds15', 'matchable_d5_ds15',
    'hybrid_right_d3_ds14', 'hybrid_right_d5_ds14',
    'matchable_d3_ds14', 'matchable_d5_ds14',
)
GEOMETRY_DCOLORS = (3, 5)

# Sources whose content is fingerprinted into every artifact (plan section 4).
FINGERPRINT_FILES = (
    'cultiv/_ic_packing.py',
    'cultiv/_ic_packing_run_test.py',
    'cultiv/_construction/_inset_tip_interface.py',
    'cultiv/_construction/_inset_tip_interface_run_test.py',
    'cultiv/_phase1_artifacts.py',
    'cultiv/_construction/_escape_stage.py',
    'cultiv/_construction/_surface_code.py',
    'cultiv/_construction/_color_code.py',
    'cultiv/_construction/_injection_stage.py',
    'cultiv/_construction/_cultivation_stage.py',
    'cultiv/_construction/_integration.py',
    'cultiv/_decoding/_shared_qubit_sampler.py',
    'gen/_chunk/_stabilizer_code.py',
    'gen/_chunk/_pauli_map.py',
    'gen/_chunk/_tile.py',
    'gen/_chunk/_patch.py',
    'gen/_chunk/_chunk.py',
    'gen/_chunk/_chunk_compiler.py',
    'gen/_chunk/_flow.py',
    'gen/_chunk/_builder.py',
)


# ── hashing / versions ────────────────────────────────────────────────────

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    return sha256_bytes(Path(path).read_bytes())


def source_fingerprint() -> dict[str, Any]:
    files = {}
    h = hashlib.sha256()
    for rel in FINGERPRINT_FILES:
        digest = sha256_file(SRC_ROOT / rel)
        files[rel] = digest
        h.update(rel.encode())
        h.update(digest.encode())
    return {'files': files, 'combined': h.hexdigest()}


def versions() -> dict[str, str]:
    out = {'python': platform.python_version()}
    for name in ('stim', 'numpy', 'pymatching', 'sinter', 'chromobius'):
        try:
            mod = __import__(name)
            out[name] = str(getattr(mod, '__version__', 'unknown'))
        except Exception:  # pragma: no cover - optional dependency missing
            out[name] = 'unavailable'
    return out


def new_generation_id() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:12]


def metrics_dir() -> str | None:
    path = os.environ.get('COLLAB_METRICS_FILE')
    return str(Path(path).parent) if path else None


# ── envelope / io ─────────────────────────────────────────────────────────

def envelope(*, artifact: str, inputs: dict[str, Any], data: Any, generator: str,
             status: str = 'completed', generation_id: str | None = None,
             fingerprint: dict | None = None) -> dict[str, Any]:
    return {
        'schema_version': SCHEMA_VERSION,
        'artifact': artifact,
        'status': status,
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'generation_id': generation_id or new_generation_id(),
        'generator': generator,
        'metrics_dir': metrics_dir(),
        'versions': versions(),
        'source_fingerprint': fingerprint or source_fingerprint(),
        'status_lines': dict(STATUS_LINES),
        'inputs': inputs,
        'data': data,
    }


def _json_default(obj):
    if isinstance(obj, complex):
        return [obj.real, obj.imag]
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=lambda e: (getattr(e, 'real', e), getattr(e, 'imag', 0)))
    if isinstance(obj, Path):
        return str(obj)
    if dataclasses.is_dataclass(obj):
        return dataclasses.asdict(obj)
    if hasattr(obj, 'tolist'):
        return obj.tolist()
    raise TypeError(f'not JSON serialisable: {type(obj).__name__}')


def dumps(payload: Any) -> str:
    return json.dumps(payload, indent=1, sort_keys=True, default=_json_default) + '\n'


def atomic_write_bytes(path: Path | str, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp-{uuid.uuid4().hex[:8]}')
    with open(tmp, 'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_artifact(path: Path | str, payload: dict[str, Any]) -> str:
    """Serialise ``payload`` (gzip if the name ends with ``.gz``); returns sha256 of the file bytes."""
    path = Path(path)
    raw = dumps(payload).encode()
    if path.name.endswith('.gz'):
        raw = gzip.compress(raw, mtime=0)
    atomic_write_bytes(path, raw)
    return sha256_bytes(raw)


def read_artifact(path: Path | str) -> dict[str, Any]:
    path = Path(path)
    raw = path.read_bytes()
    if path.name.endswith('.gz'):
        raw = gzip.decompress(raw)
    return json.loads(raw.decode())


# ── inventory / manifest ──────────────────────────────────────────────────

def search_artifact_name(label: str) -> str:
    return f'tip_interface_search_{label}.json'


def witness_artifact_name(code: str) -> str:
    return f'witness_{code}.json'


def candidate_witness_name(label: str) -> str:
    return f'witness_candidate_{label}.json'


def _solutions_found(search_payload: dict[str, Any]) -> int:
    return int(search_payload.get('data', {}).get('search', {}).get('solutions_found', 0))


def expected_inventory(directory: Path | str) -> tuple[list[str], dict[str, str]]:
    """Closed inventory: (required file names, {label: reason} for not-applicable candidates)."""
    directory = Path(directory)
    required = [GEOMETRY_ARTIFACT]
    not_applicable = {}
    for label in INSTANCE_LABELS:
        name = search_artifact_name(label)
        required.append(name)
        path = directory / name
        if path.exists():
            try:
                payload = read_artifact(path)
                n = _solutions_found(payload)
            except Exception:
                n = 0
            if n >= 1:
                required.append(candidate_witness_name(label))
            else:
                not_applicable[label] = 'not_applicable(no_solution)'
        else:
            not_applicable[label] = 'not_applicable(search_artifact_missing)'
    for code in WITNESS_CODES:
        required.append(witness_artifact_name(code))
    return required, not_applicable


def build_manifest(directory: Path | str = PHASE1_DIR, *, generator: str = 'build_manifest') -> dict[str, Any]:
    directory = Path(directory)
    required, not_applicable = expected_inventory(directory)
    entries = []
    for name in required:
        path = directory / name
        entry = {'name': name, 'present': path.exists()}
        if path.exists():
            entry['sha256'] = sha256_file(path)
            try:
                payload = read_artifact(path)
                entry['artifact'] = payload.get('artifact')
                entry['status'] = payload.get('status')
                entry['generation_id'] = payload.get('generation_id')
                entry['generator'] = payload.get('generator')
                entry['fingerprint'] = payload.get('source_fingerprint', {}).get('combined')
            except Exception as ex:  # unreadable artifact: recorded, rejected by verify
                entry['status'] = 'unreadable'
                entry['error'] = f'{type(ex).__name__}: {ex}'
        entries.append(entry)
    manifest = {
        'schema_version': SCHEMA_VERSION,
        'artifact': 'phase1_manifest',
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'generation_id': new_generation_id(),
        'generator': generator,
        'metrics_dir': metrics_dir(),
        'versions': versions(),
        'source_fingerprint': source_fingerprint(),
        'status_lines': dict(STATUS_LINES),
        'instance_labels': list(INSTANCE_LABELS),
        'witness_codes': list(WITNESS_CODES),
        'entries': entries,
        'not_applicable': not_applicable,
    }
    write_artifact(directory / MANIFEST_NAME, manifest)
    return manifest


# ── verification ──────────────────────────────────────────────────────────

@dataclasses.dataclass
class VerifyReport:
    ok: bool
    problems: list[str]
    details: dict[str, Any]

    def __bool__(self) -> bool:  # pragma: no cover - convenience
        return self.ok


def _check_envelope(name: str, payload: dict[str, Any], fingerprint: dict[str, Any],
                    expected_inputs: dict[str, Any] | None, problems: list[str]) -> None:
    for key in ('schema_version', 'artifact', 'status', 'generation_id', 'generator',
                'versions', 'source_fingerprint', 'inputs', 'data', 'status_lines'):
        if key not in payload:
            problems.append(f'{name}: envelope field missing: {key}')
    if payload.get('schema_version') != SCHEMA_VERSION:
        problems.append(f'{name}: schema_version {payload.get("schema_version")} != {SCHEMA_VERSION}')
    if payload.get('status') != 'completed':
        problems.append(f'{name}: status {payload.get("status")!r} != completed')
    if payload.get('status_lines') != STATUS_LINES:
        problems.append(f'{name}: status lines differ from {STATUS_LINES}')
    fp = payload.get('source_fingerprint', {})
    if fp.get('combined') != fingerprint['combined']:
        problems.append(f'{name}: source fingerprint differs from current sources')
    else:
        for rel, digest in fingerprint['files'].items():
            if fp.get('files', {}).get(rel) != digest:
                problems.append(f'{name}: fingerprint of {rel} differs')
    if expected_inputs is not None and payload.get('inputs') != expected_inputs:
        problems.append(f'{name}: inputs differ from expected constants: '
                        f'{payload.get("inputs")} != {expected_inputs}')


def verify(directory: Path | str = PHASE1_DIR, *, check_solutions: bool = True,
           check_witnesses: bool = True) -> VerifyReport:
    """Verify the closed Phase-I inventory.  Never raises for content problems."""
    directory = Path(directory)
    problems: list[str] = []
    details: dict[str, Any] = {'directory': str(directory)}
    manifest_path = directory / MANIFEST_NAME
    if not manifest_path.exists():
        return VerifyReport(False, [f'manifest missing: {manifest_path}'], details)
    try:
        manifest = read_artifact(manifest_path)
    except Exception as ex:
        return VerifyReport(False, [f'manifest unreadable: {type(ex).__name__}: {ex}'], details)

    fingerprint = source_fingerprint()
    if manifest.get('schema_version') != SCHEMA_VERSION:
        problems.append('manifest schema_version mismatch')
    if manifest.get('status_lines') != STATUS_LINES:
        problems.append('manifest status lines differ')
    if manifest.get('source_fingerprint', {}).get('combined') != fingerprint['combined']:
        problems.append('manifest source fingerprint differs from current sources')

    required, not_applicable = expected_inventory(directory)
    listed = [e['name'] for e in manifest.get('entries', [])]
    if listed != required:
        problems.append(f'manifest inventory differs: listed={listed} required={required}')
    if manifest.get('not_applicable') != not_applicable:
        problems.append(f'manifest not_applicable differs: {manifest.get("not_applicable")} != {not_applicable}')
    present = sorted(p.name for p in directory.iterdir() if p.is_file())
    extra = sorted(set(present) - set(required) - {MANIFEST_NAME})
    if extra:
        problems.append(f'unexpected files in closed inventory: {extra}')
    details['required'] = required
    details['not_applicable'] = not_applicable

    expected_inputs_by_name = _expected_inputs()
    entry_by_name = {e['name']: e for e in manifest.get('entries', [])}
    payloads: dict[str, dict[str, Any]] = {}
    for name in required:
        path = directory / name
        entry = entry_by_name.get(name)
        if not path.exists():
            problems.append(f'{name}: required artifact missing')
            continue
        if entry is None:
            continue
        digest = sha256_file(path)
        if entry.get('sha256') != digest:
            problems.append(f'{name}: file sha256 differs from manifest')
        try:
            payload = read_artifact(path)
        except Exception as ex:
            problems.append(f'{name}: unreadable: {type(ex).__name__}: {ex}')
            continue
        payloads[name] = payload
        _check_envelope(name, payload, fingerprint, expected_inputs_by_name.get(name), problems)

    # artifact-type specific content checks
    geometry = payloads.get(GEOMETRY_ARTIFACT)
    if geometry is not None:
        sections = geometry.get('data', {}).get('dcolor', {})
        for d in GEOMETRY_DCOLORS:
            sec = sections.get(str(d))
            if sec is None:
                problems.append(f'{GEOMETRY_ARTIFACT}: dcolor {d} section missing')
                continue
            if sec.get('status') != 'completed':
                problems.append(f'{GEOMETRY_ARTIFACT}: dcolor {d} status {sec.get("status")!r}')
            if sec.get('source_fingerprint') != fingerprint['combined']:
                problems.append(f'{GEOMETRY_ARTIFACT}: dcolor {d} fingerprint differs')
    witness_problems = 0
    for name, payload in payloads.items():
        if payload.get('artifact') == 'tip_interface_search':
            # format-level completion check (independent of the solution re-check below):
            # only a completed search (found / exhaustive_no_solution / candidate_limit /
            # node_limit / fixed_set_inconsistent) counts; not_run and error are rejected.
            status = payload.get('data', {}).get('search', {}).get('status')
            if status not in ('found', 'exhaustive_no_solution', 'candidate_limit', 'node_limit', 'fixed_set_inconsistent'):
                problems.append(f'{name}: search not completed: status {status!r}')
        if payload.get('artifact') in ('witness', 'witness_candidate'):
            data = payload.get('data', {})
            for basis in ('X', 'Z'):
                row = data.get('witness', {}).get(basis)
                if row is None:
                    problems.append(f'{name}: witness basis {basis} missing')
                    witness_problems += 1
                    continue
                if row.get('status') not in ('found_verified', 'unknown_within_limits'):
                    problems.append(f'{name}: witness {basis} status {row.get("status")!r}')
                    witness_problems += 1
    details['witness_problems'] = witness_problems

    if check_solutions or check_witnesses:
        from cultiv._construction import _inset_tip_interface as tip
        for name, payload in payloads.items():
            if payload.get('artifact') == 'tip_interface_search' and check_solutions:
                try:
                    problems.extend(f'{name}: {p}' for p in tip.verify_search_artifact(payload))
                except Exception as ex:
                    problems.append(f'{name}: solution re-check raised {type(ex).__name__}: {ex}')
            if payload.get('artifact') in ('witness', 'witness_candidate') and check_witnesses:
                try:
                    problems.extend(f'{name}: {p}' for p in tip.verify_witness_artifact(payload))
                except Exception as ex:
                    problems.append(f'{name}: witness re-check raised {type(ex).__name__}: {ex}')
    details['checked'] = sorted(payloads)
    return VerifyReport(not problems, problems, details)


def _expected_inputs() -> dict[str, dict[str, Any]]:
    from cultiv import _ic_packing as geo
    from cultiv._construction import _inset_tip_interface as tip
    out = {GEOMETRY_ARTIFACT: geo.FOOTPRINT_INPUTS}
    for label in INSTANCE_LABELS:
        out[search_artifact_name(label)] = tip.instance_inputs(label)
        out[candidate_witness_name(label)] = tip.candidate_witness_inputs(label)
    for code in WITNESS_CODES:
        out[witness_artifact_name(code)] = tip.witness_inputs(code)
    return out


def update_geometry_section(dcolor: int, section: dict[str, Any], *, directory: Path | str = PHASE1_DIR,
                            generator: str) -> str:
    """Read-modify-write of the per-dcolor section of ``geometry_footprint.json.gz``."""
    from cultiv import _ic_packing as geo
    directory = Path(directory)
    path = directory / GEOMETRY_ARTIFACT
    fingerprint = source_fingerprint()
    existing: dict[str, Any] | None = None
    if path.exists():
        try:
            existing = read_artifact(path)
        except Exception:
            existing = None
    sections = {}
    if existing is not None and existing.get('source_fingerprint', {}).get('combined') == fingerprint['combined']:
        sections = dict(existing.get('data', {}).get('dcolor', {}))
    sections[str(dcolor)] = dict(section, status='completed', source_fingerprint=fingerprint['combined'],
                                 generation_id=new_generation_id(), generator=generator)
    payload = envelope(artifact='geometry_footprint', inputs=geo.FOOTPRINT_INPUTS,
                       data={'dcolor': sections}, generator=generator, fingerprint=fingerprint)
    return write_artifact(path, payload)
