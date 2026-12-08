"""Stage-0 packing artifact contract (plan-10 R6, R8).

Closed inventory under ``code/assets/gen/lifetime_cost/packing/``:

* ``geometry_d3.json.gz`` / ``geometry_d5.json.gz``  (``_patch_packing_run_test.py::test_geometry[d*]``)
* ``packing_layout_d3.svg`` / ``packing_layout_d5.svg`` (same generator; listed by sha256 only)
* ``gate_<size>.json`` x 9      (``_construction/_common_interface_run_test.py::test_gate[<size>]``)
* ``candidates_<size>.json`` x 4 (``::test_candidates[<size>]``)
* ``protection_<size>.json`` x 2 (``::test_protection[<size>]``)
* ``negatives.json``             (``::test_negatives``)
* ``packing_manifest.json``      (``_patch_packing_run_test.py::test_manifest``)

Every JSON artifact carries schema version, artifact name, status, exact inputs,
generator node id, generation id, metrics directory, versions, the packing
source fingerprint (``FINGERPRINT_FILES``; the Phase-I helper is reused with this
explicit list) and the status lines below.  ``verify`` rejects altered/missing/
extra files, changed inputs or fingerprints, ``status != completed``, any
record whose ``execution_status`` is ``tool_error`` or ``not_run``, a missing
required analysis, a bounded unknown without an allowed reason and evidence,
declared/derived footprint mismatches, logical records inside G5 detectors,
and — with ``recheck`` — every analysis artifact whose content differs from a
regeneration from the current sources or whose certificates/witnesses/F_S
coefficients fail their independent checks.

Status lines (fixed; Stage 0 never completes the full objective):
    full_goal_complete: false
    next_stage_implementation_approved: false
"""

from __future__ import annotations

import datetime
import functools
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from cultiv import _phase1_artifacts as p1

SCHEMA_VERSION = 1
PACKING_DIR = p1.CODE_ROOT / 'assets' / 'gen' / 'lifetime_cost' / 'packing'
MANIFEST_NAME = 'packing_manifest.json'
STATUS_LINES = {
    'stage': 'stage0_tools_geometry_certificates_classification',
    'full_goal_complete': 'false',
    'next_stage_implementation_approved': 'false',
}
FINGERPRINT_FILES = (
    'cultiv/_patch_packing.py',
    'cultiv/_patch_packing_run_test.py',
    'cultiv/_construction/_common_interface.py',
    'cultiv/_construction/_common_interface_run_test.py',
    'cultiv/_packing_artifacts.py',
    'cultiv/_ic_packing.py',
    'cultiv/_decoding/_shared_qubit_sampler.py',
    'cultiv/_construction/_surface_code.py',
    'cultiv/_construction/_escape_stage.py',
    'cultiv/_construction/_color_code.py',
    'cultiv/_construction/_cultivation_stage.py',
    'cultiv/_construction/_injection_stage.py',
    'cultiv/_construction/_integration.py',
    'gen/_chunk/_stabilizer_code.py',
    'gen/_chunk/_pauli_map.py',
    'gen/_chunk/_tile.py',
    'gen/_chunk/_patch.py',
    'gen/_chunk/_chunk.py',
    'gen/_chunk/_chunk_compiler.py',
    'gen/_chunk/_flow.py',
    'gen/_chunk/_builder.py',
)
VOLATILE_KEYS = frozenset({'seconds'})


def geometry_name(d: int) -> str:
    return f'geometry_d{d}.json.gz'


def svg_name(d: int) -> str:
    return f'packing_layout_d{d}.svg'


def gate_name(size: str) -> str:
    return f'gate_{size}.json'


def candidates_name(size: str) -> str:
    return f'candidates_{size}.json'


def protection_name(size: str) -> str:
    return f'protection_{size}.json'


NEGATIVES_NAME = 'negatives.json'


def inventory() -> list[str]:
    from cultiv._construction import _common_interface as ci
    names = [geometry_name(d) for d in (3, 5)] + [svg_name(d) for d in (3, 5)]
    names += [gate_name(s) for s in ci.GATE_SIZES] + [candidates_name(s) for s in ci.CANDIDATE_SIZES]
    names += [protection_name(s) for s in ci.PROTECTION_SIZES] + [NEGATIVES_NAME]
    return names


def required_keys() -> list[str]:
    from cultiv._construction import _common_interface as ci
    return [f'geometry/d{d}' for d in (3, 5)] + ci.required_analyses()


def expected_inputs(name: str) -> dict[str, Any] | None:
    from cultiv._construction import _common_interface as ci
    from cultiv import _patch_packing as pp
    for d in (3, 5):
        if name == geometry_name(d):
            return {**pp.GEOMETRY_INPUTS, 'dcolor': d}
    for s in ci.GATE_SIZES:
        if name == gate_name(s):
            return ci.gate_inputs(s)
    for s in ci.CANDIDATE_SIZES:
        if name == candidates_name(s):
            return ci.candidate_inputs(s)
    for s in ci.PROTECTION_SIZES:
        if name == protection_name(s):
            return ci.protection_inputs(s)
    if name == NEGATIVES_NAME:
        return ci.negatives_inputs()
    return None


def source_fingerprint() -> dict[str, Any]:
    files = {}
    h = hashlib.sha256()
    for rel in FINGERPRINT_FILES:
        digest = p1.sha256_file(p1.SRC_ROOT / rel)
        files[rel] = digest
        h.update(rel.encode())
        h.update(digest.encode())
    return {'files': files, 'combined': h.hexdigest()}


def envelope(*, artifact: str, inputs: dict[str, Any], data: Any, generator: str,
             fingerprint: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        'schema_version': SCHEMA_VERSION, 'artifact': artifact, 'status': 'completed',
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'generation_id': p1.new_generation_id(), 'generator': generator, 'metrics_dir': p1.metrics_dir(),
        'versions': p1.versions(), 'source_fingerprint': fingerprint or source_fingerprint(),
        'status_lines': dict(STATUS_LINES), 'inputs': inputs, 'data': data,
    }


def write(name: str, data: Any, *, generator: str, directory: Path | str = PACKING_DIR) -> str:
    inputs = expected_inputs(name)
    if inputs is None:
        raise ValueError(f'not an inventory JSON artifact: {name}')
    payload = envelope(artifact=name.split('.')[0], inputs=inputs, data=canonical(data), generator=generator)
    return p1.write_artifact(Path(directory) / name, payload)


def write_svg(name: str, text: str, *, directory: Path | str = PACKING_DIR) -> str:
    raw = text.encode()
    p1.atomic_write_bytes(Path(directory) / name, raw)
    return p1.sha256_bytes(raw)


def canonical(x: Any) -> Any:
    """JSON-normalised value (tuples -> lists, sorted keys) used for storage and regeneration comparison."""
    return json.loads(p1.dumps(x))


def build_manifest(directory: Path | str = PACKING_DIR, *, generator: str = 'build_manifest') -> dict[str, Any]:
    directory = Path(directory)
    entries = []
    for name in inventory():
        path = directory / name
        entry: dict[str, Any] = {'name': name, 'present': path.exists()}
        if path.exists():
            entry['sha256'] = p1.sha256_file(path)
            if not name.endswith('.svg'):
                try:
                    payload = p1.read_artifact(path)
                    entry.update(artifact=payload.get('artifact'), status=payload.get('status'),
                                 generation_id=payload.get('generation_id'), generator=payload.get('generator'),
                                 fingerprint=payload.get('source_fingerprint', {}).get('combined'))
                except Exception as ex:  # recorded; rejected by verify
                    entry.update(status='unreadable', error=f'{type(ex).__name__}: {ex}')
        entries.append(entry)
    manifest = {
        'schema_version': SCHEMA_VERSION, 'artifact': 'packing_manifest',
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'generation_id': p1.new_generation_id(), 'generator': generator, 'metrics_dir': p1.metrics_dir(),
        'versions': p1.versions(), 'source_fingerprint': source_fingerprint(), 'status_lines': dict(STATUS_LINES),
        'required_analyses': required_keys(), 'entries': entries,
    }
    p1.write_artifact(directory / MANIFEST_NAME, manifest)
    return manifest


# ── verification ──────────────────────────────────────────────────────────

def _records(payloads: dict[str, dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    out = []
    for name, payload in payloads.items():
        for rec in payload.get('data', {}).get('records', []) or []:
            out.append((name, rec))
    return out


def _walk(x: Any, path: str = ''):
    if isinstance(x, dict):
        yield path, x
        for k, v in x.items():
            yield from _walk(v, f'{path}/{k}')
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _walk(v, f'{path}[{i}]')


def format_problems(payloads: dict[str, dict[str, Any]]) -> list[str]:
    """Content checks that need no regeneration (always run by ``verify``)."""
    from cultiv._construction import _common_interface as ci
    problems: list[str] = []
    seen: dict[str, int] = {}
    for name, rec in _records(payloads):
        key = rec.get('key')
        seen[key] = seen.get(key, 0) + 1
        st = rec.get('execution_status')
        if st == 'tool_error':
            problems.append(f'{name}: {key}: execution_status tool_error ({rec.get("error")}) is not a completed analysis')
        elif st == 'not_run':
            problems.append(f'{name}: {key}: execution_status not_run (required analysis never executed)')
        elif st != 'completed':
            problems.append(f'{name}: {key}: execution_status {st!r} not in {ci.EXECUTION_STATUSES}')
    for key in required_keys():
        if seen.get(key, 0) == 0:
            problems.append(f'required analysis missing: {key}')
        elif seen[key] > 1:
            problems.append(f'required analysis duplicated: {key}')
    extra = sorted(set(seen) - set(required_keys()))
    if extra:
        problems.append(f'unexpected analysis keys: {extra}')
    for name, rec in _records(payloads):
        key = rec.get('key')
        for path, node in _walk(rec):
            status = node.get('status')
            if status in ('unknown_within_limits', 'upper_bound_only'):
                reason = node.get('reason')
                if reason not in ci.ALLOWED_UNKNOWN_REASONS:
                    problems.append(f'{name}: {key}{path}: bounded unknown with disallowed reason {reason!r}')
                if not node.get('evidence'):
                    problems.append(f'{name}: {key}{path}: bounded unknown without analysis/limit evidence')
            ds = node.get('distance_status')
            if ds is not None and ds not in ci.DISTANCE_STATUSES:
                problems.append(f'{name}: {key}{path}: distance_status {ds!r}')
            if ds in ('unknown_within_limits', 'upper_bound_only'):
                if node.get('distance_reason') not in ci.ALLOWED_UNKNOWN_REASONS or not node.get('distance_evidence'):
                    problems.append(f'{name}: {key}{path}: distance unknown without allowed reason/evidence')
            for fld, allowed in (('channel_validity', ci.CHANNEL_VALIDITIES),
                                 ('protection_comparison', ci.PROTECTION_COMPARISONS),
                                 ('spatial_confinement', ci.SPATIAL_CONFINEMENT),
                                 ('transfer_certification', ci.TRANSFER_CERTIFICATION)):
                if fld in node and node[fld] not in allowed:
                    problems.append(f'{name}: {key}{path}: {fld} {node[fld]!r} not in {allowed}')
        if key and key.startswith('candidates/') and rec.get('execution_status') == 'completed':
            if not ci.declaration_consistent(rec.get('declared'), rec.get('derived', {})):
                problems.append(f'{name}: {key}: declared footprint sets differ from the sets derived from the operations')
        if key and key.startswith('protection/') and rec.get('execution_status') == 'completed':
            for basis, row in (rec.get('bases') or {}).items():
                chk = row.get('checks', {})
                logical = {chk.get('r_in'), chk.get('r_out')} - {None}
                if any(logical & set(d) for d in chk.get('detector_records', [])):
                    problems.append(f'{name}: {key}: basis {basis}: a detector contains a logical boundary record')
    return problems


def _first_diff(a: Any, b: Any, path: str = '') -> str | None:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in VOLATILE_KEYS:
                continue
            if k not in a or k not in b:
                return f'{path}/{k} (present only in {"regenerated" if k in b else "recorded"})'
            d = _first_diff(a[k], b[k], f'{path}/{k}')
            if d:
                return d
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f'{path} (length {len(a)} != {len(b)})'
        for i, (x, y) in enumerate(zip(a, b)):
            d = _first_diff(x, y, f'{path}[{i}]')
            if d:
                return d
        return None
    return None if a == b else f'{path} ({str(a)[:80]} != {str(b)[:80]})'


def regenerate(name: str) -> Any:
    """Regeneration from the current sources (memoised per process; every call returns a fresh copy)."""
    text = _regenerate_text(name)
    return None if text is None else json.loads(text)


@functools.lru_cache(maxsize=None)
def _regenerate_text(name: str) -> str | None:
    data = _regenerate(name)
    return None if data is None else json.dumps(data, sort_keys=True)


def _regenerate(name: str) -> Any:
    from cultiv._construction import _common_interface as ci
    for s in ci.GATE_SIZES:
        if name == gate_name(s):
            return canonical(ci.gate_payload(s))
    for s in ci.CANDIDATE_SIZES:
        if name == candidates_name(s):
            return canonical(ci.candidates_payload(s))
    for s in ci.PROTECTION_SIZES:
        if name == protection_name(s):
            return canonical(ci.protection_payload(s))
    if name == NEGATIVES_NAME:
        return canonical(ci.negatives_payload())
    return None


def independent_problems(name: str, payload: dict[str, Any]) -> list[str]:
    """Checks that do not trust the generator code path (stim has_flow, witness validity, F_S products)."""
    from cultiv._construction import _common_interface as ci
    problems = []
    for rec in payload.get('data', {}).get('records', []):
        key = rec.get('key', '?')
        if rec.get('execution_status') != 'completed':
            continue
        if key.startswith('gate/'):
            w, h = rec['W'], rec['H']
            for label, crow in rec['codes'].items():
                col, sides = label.split('/')
                code = ci.typed_code(w, h, col, sides)
                if not isinstance(crow.get('distances'), dict):
                    continue
                fresh = ci.code_distances(code, stim_cross=False)
                for lt in ('X', 'Z'):
                    row = crow['distances'][lt]
                    if row.get('status') != 'exact':
                        continue
                    ver = ci.verify_logical_witness(code, lt, [ci.qk(q) for q in row['witness']])
                    if not ver['ok'] or ver['weight'] != row['value']:
                        problems.append(f'{key}: {label} d{lt}: recorded witness is not a valid logical of the recorded weight')
                    if fresh[lt].get('value') != row['value'] or fresh[lt].get('lower_bound') != row['lower_bound']:
                        problems.append(f'{key}: {label} d{lt}: recorded {row["value"]} != independent BFS {fresh[lt].get("value")}')
        if key.startswith('candidates/'):
            size, cname = key.split('/')[1:]
            chan = ci.candidate_channel(size, cname)
            stages_rec = rec.get('stages')
            if stages_rec != canonical([ci.stage_json(s) for s in chan['stages']]):
                problems.append(f'{key}: recorded operation/measurement list differs from the current source')
            cert = ci.channel_certificate(chan['codes'][0], chan['stages'], chan['codes'][-1])
            tr = cert.pop('_tracker')
            for lname, c in (rec.get('certificate', {}).get('certificates') or {}).items():
                if lname == 'Y' or c.get('unrecorded_frame'):
                    continue
                inp = tr.sp.ps(ci.pk(c['input_pauli']))
                out = tr.sp.ps(ci.pk(c['output_pauli'])) * c['sign']
                if not ci._flow_ok(tr.circuit, inp, out, c['measurements']):
                    problems.append(f'{key}: certificate {lname}: recorded signed flow fails stim has_flow')
            fs = ci.verify_fs_evidence([t.pauli for t in chan['codes'][0].tiles], chan['stages'], rec.get('transfer', {}))
            problems.extend(f'{key}: {p}' for p in fs)
            if rec.get('transfer_certification') == 'certified' and any(
                    r.get('family') not in ('F_U', 'F_S') for r in rec.get('transfer', {}).get('per_stage', [])):
                problems.append(f'{key}: certified although a stage is outside F_U/F_S')
        if key == 'negatives/r7':
            fixtures = ci.r7_fixture_channels()
            for fname, row in (rec.get('r7', {}).get('fixtures') or {}).items():
                fx = fixtures.get(fname)
                if fx is None:
                    problems.append(f'{key}: unknown fixture {fname}')
                    continue
                tiles = [t.pauli for t in fx['codes'][0].tiles]
                fs = ci.verify_fs_evidence(tiles, fx['stages'], {'per_stage': row.get('per_stage', [])}, fx['region'])
                problems.extend(f'{key}: {fname}: {p}' for p in fs)
                if row.get('transfer_certification') == 'certified' and any(
                        r.get('family') not in ('F_U', 'F_S') for r in row.get('per_stage', [])):
                    problems.append(f'{key}: {fname}: certified although a stage is outside F_U/F_S')
    return problems


def verify(directory: Path | str = PACKING_DIR, *, recheck: bool | Iterable[str] = True) -> p1.VerifyReport:
    """Verify the closed packing inventory.  Never raises for content problems."""
    directory = Path(directory)
    details: dict[str, Any] = {'directory': str(directory)}
    mpath = directory / MANIFEST_NAME
    if not mpath.exists():
        return p1.VerifyReport(False, [f'manifest missing: {mpath}'], details)
    try:
        manifest = p1.read_artifact(mpath)
    except Exception as ex:
        return p1.VerifyReport(False, [f'manifest unreadable: {type(ex).__name__}: {ex}'], details)
    problems: list[str] = []
    fp = source_fingerprint()
    if manifest.get('schema_version') != SCHEMA_VERSION:
        problems.append('manifest schema_version mismatch')
    if manifest.get('status_lines') != STATUS_LINES:
        problems.append('manifest status lines differ')
    if manifest.get('source_fingerprint', {}).get('combined') != fp['combined']:
        problems.append('manifest source fingerprint differs from current sources')
    if manifest.get('required_analyses') != required_keys():
        problems.append('manifest required_analyses differ from the source constants')
    required = inventory()
    listed = [e['name'] for e in manifest.get('entries', [])]
    if listed != required:
        problems.append(f'manifest inventory differs: listed={listed} required={required}')
    present = sorted(p.name for p in directory.iterdir() if p.is_file())
    extra = sorted(set(present) - set(required) - {MANIFEST_NAME})
    if extra:
        problems.append(f'unexpected files in closed inventory: {extra}')
    by_name = {e['name']: e for e in manifest.get('entries', [])}
    payloads: dict[str, dict[str, Any]] = {}
    for name in required:
        path = directory / name
        if not path.exists():
            problems.append(f'{name}: required artifact missing')
            continue
        entry = by_name.get(name)
        if entry is not None and entry.get('sha256') != p1.sha256_file(path):
            problems.append(f'{name}: file sha256 differs from manifest')
        if name.endswith('.svg'):
            continue
        try:
            payload = p1.read_artifact(path)
        except Exception as ex:
            problems.append(f'{name}: unreadable: {type(ex).__name__}: {ex}')
            continue
        payloads[name] = payload
        for k in ('schema_version', 'artifact', 'status', 'generation_id', 'generator', 'versions',
                  'source_fingerprint', 'inputs', 'data', 'status_lines'):
            if k not in payload:
                problems.append(f'{name}: envelope field missing: {k}')
        if payload.get('status') != 'completed':
            problems.append(f'{name}: status {payload.get("status")!r} != completed')
        if payload.get('status_lines') != STATUS_LINES:
            problems.append(f'{name}: status lines differ')
        pfp = payload.get('source_fingerprint', {})
        if pfp.get('combined') != fp['combined']:
            problems.append(f'{name}: source fingerprint differs from current sources')
        else:
            for rel, digest in fp['files'].items():
                if pfp.get('files', {}).get(rel) != digest:
                    problems.append(f'{name}: fingerprint of {rel} differs')
        if payload.get('inputs') != canonical(expected_inputs(name)):
            problems.append(f'{name}: inputs differ from expected constants')
    problems.extend(format_problems(payloads))
    names = set(payloads) if recheck is True else (set(recheck) if recheck else set())
    for name in sorted(names & set(payloads)):
        try:
            regen = regenerate(name)
            if regen is not None:
                diff = _first_diff(payloads[name]['data'], regen)
                if diff:
                    problems.append(f'{name}: content differs from regeneration with current sources at {diff}')
            problems.extend(f'{name}: {p}' for p in independent_problems(name, payloads[name]))
        except Exception as ex:
            problems.append(f'{name}: recheck raised {type(ex).__name__}: {str(ex)[:300]}')
    details['checked'] = sorted(payloads)
    details['rechecked'] = sorted(names & set(payloads))
    return p1.VerifyReport(not problems, problems, details)
