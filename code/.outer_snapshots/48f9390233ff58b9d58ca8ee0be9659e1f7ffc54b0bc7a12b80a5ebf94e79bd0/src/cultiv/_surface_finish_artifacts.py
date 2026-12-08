"""Surface-finish artifact contract (plan-26 R6, section 9).

Closed inventory under ``code/assets/gen/lifetime_cost/surface_finish/``:

* ``surface_finish_contract.json.gz``              R1: winner inputs, signed extra generators (b, a, r),
                                                   production record maps, harness swap, type table, R15
* ``surface_finish_cell_d{d}_c{c}.json.gz`` x 8    R2: every conversion candidate's segment window / status
* ``surface_finish_bundle_d{d}.json.gz`` x 2       R2/R8/R9: bundle search log, common-size table (minimality),
                                                   witness transfer log, seam family, C_pre / C_full, coverage
* ``surface_finish_circuit_d{d}_c{c}.json.gz`` x 8 R5/R10: production circuit boundaries, TimeMaps, preparation
                                                   mask contract, decoder audit, injection and P3 tables, ledger
* ``surface_finish_fixtures.json``                 every tool fixture (R1, R3, R4, R5, R7, R8, R9, R10)
* ``surface_finish_layout_d{d}.svg`` x 2 and ``surface_finish_manifest.json``

Every JSON artifact carries the envelope (schema, status, generation id, versions, source fingerprint over
``FINGERPRINT_FILES``, fixed status lines, exact inputs).  ``verify`` rejects altered / missing / extra files,
changed inputs or fingerprints, forbidden labels, every judgement that differs from its re-derivation
(common-size table and minimality, policy_adopted, decoder_complete, complete_scoped), an unresolved cell or
dimension presented as complete / failed, a logical-only window value presented as a certification, and --
with ``recheck`` -- the fixtures regenerated from the current sources and the signed generators of every cell.
"""

from __future__ import annotations

import contextlib
import datetime
import fcntl
import functools
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

from cultiv import _phase1_artifacts as p1
from cultiv import _stage1_artifacts as sa

SCHEMA_VERSION = 1
SF_DIR = p1.CODE_ROOT / 'assets' / 'gen' / 'lifetime_cost' / 'surface_finish'
MANIFEST_NAME = 'surface_finish_manifest.json'
CONTRACT_NAME = 'surface_finish_contract.json.gz'
FIXTURES_NAME = 'surface_finish_fixtures.json'
STATUS_LINES = {
    'stage': 'surface_finish_conversion_interface_protection',
    'acceptance': 'P1 and P2 exact/certified logical X/Z distance >= 15 on C_pre and C_full (user answers 09, 14); P3 evidence only',
    'preparation_acceptance': 'existing IC->Escape rule only; no interface postselection (user answer 10)',
    'c_full_acceptance': 'approved_p2_async_mapping_unresolved (D-glob / D-code are diagnostics only; user decision 2026-11-06)',
    'full_goal_complete': 'false',
    'next_stage_implementation_approved': 'false',
}
NEW_SOURCES = (
    'cultiv/_construction/_exact_flow.py',
    'cultiv/_construction/_surface_finish_timeline.py',
    'cultiv/_construction/_pheno_window.py',
    'cultiv/_construction/_surface_finish.py',
    'cultiv/_construction/_surface_finish_bundle.py',
    'cultiv/_construction/_surface_finish_circuit.py',
    'cultiv/_construction/_surface_finish_decode.py',
    'cultiv/_construction/_surface_finish_interface.py',
    'cultiv/_construction/_surface_finish_normalise.py',
    'cultiv/_construction/_surface_finish_output.py',
    'cultiv/_construction/_surface_finish_run_test.py',
    'cultiv/_surface_finish_resources.py',
    'cultiv/_surface_finish_artifacts.py',
)
FINGERPRINT_FILES = tuple(sa.FINGERPRINT_FILES) + NEW_SOURCES
VOLATILE_KEYS = frozenset({'seconds', 'generated_at', 'timing', 'elapsed'})
FORBIDDEN_LABELS = ('instance', 'adopted_production', 'successful_packing', 'success', 'universal', 'certified_t_fidelity')
CELLS = tuple((d, c) for d in (3, 5) for c in range(4))
DCOLORS = (3, 5)


def cell_name(d: int, c: int) -> str:
    return f'surface_finish_cell_d{d}_c{c}.json.gz'


def bundle_name(d: int) -> str:
    return f'surface_finish_bundle_d{d}.json.gz'


def circuit_name(d: int, c: int) -> str:
    return f'surface_finish_circuit_d{d}_c{c}.json.gz'


def svg_name(d: int) -> str:
    return f'surface_finish_layout_d{d}.svg'


def inventory() -> list[str]:
    out = [CONTRACT_NAME] + [cell_name(*x) for x in CELLS] + [bundle_name(d) for d in DCOLORS]
    out += [circuit_name(*x) for x in CELLS] + [FIXTURES_NAME] + [svg_name(d) for d in DCOLORS]
    return out


def parse_name(name: str) -> tuple[str, tuple]:
    for x in CELLS:
        if name == cell_name(*x):
            return 'cell', x
        if name == circuit_name(*x):
            return 'circuit', x
    for d in DCOLORS:
        if name == bundle_name(d):
            return 'bundle', (d,)
    return name, ()


def expected_inputs(name: str) -> dict[str, Any] | None:
    from cultiv._construction import _pheno_window as pw
    from cultiv._construction import _surface_finish as sf
    from cultiv._construction import _surface_finish_interface as sfi
    base = {'dsurface': 15, 'required_distance': sf.REQUIRED, 'noise_p': pw.NOISE_P,
            'model_P2': 'X_ERROR+Z_ERROR per active data qubit per slice, every body measurement flipped with p',
            'endpoint': 'syndrome closure in the test harness only (user answer 14)',
            'dimensions': [list(x) for x in sf.DIMENSIONS], 'r_conv': list(sf.R_CONV), 'reg_variants': len(sf.REG_VARIANTS),
            'escape': {'basis': 'Y', 'r_growing': 'dcolor', 'r_end': 5}, 'neighbour': 'rect_code(0,14,v_N,v_N+14,A,standard), v_N=16+e_v*',
            'd_merge_initial_candidate': sfi.D_MERGE}
    if name in (CONTRACT_NAME, FIXTURES_NAME):
        return {**base, 'dcolors': [3, 5], 'corners': [0, 1, 2, 3]}
    kind, x = parse_name(name)
    if kind in ('cell', 'circuit'):
        return {**base, 'kind': kind, 'dcolor': x[0], 'corner': x[1], 'candidates_formula': '36 x 20 x 2'}
    if kind == 'bundle':
        from cultiv._construction import _surface_finish_normalise as sfn
        return {**base, 'kind': kind, 'dcolor': x[0], 'rot_domain': sfn.D0}
    return None


def rotation_domain_problems(name: str, data: Any) -> list[str]:
    """Bundle normalisation domains must be the approved 768 (identity: 1) and every rotation id string must
    parse in the 3-token BR grammar (the former 384-domain ``BR:sched,sense`` ids are rejected)."""
    from cultiv._construction import _surface_finish_normalise as sfn
    probs = []
    for key, dom in (data.get('normalisation_domains') or {}).items():
        if isinstance(dom, dict) and dom.get('D0') not in (1, sfn.D0):
            probs.append(f'{name}: normalisation domain {key} has D0={dom.get("D0")} (approved {sfn.D0})')
    bad = set()
    for _, s in _walk_strings(data):
        if '|BR:' in s:
            try:
                sfn.rot_id_parse(s)
            except ValueError:
                bad.add(s)
    for s in sorted(bad)[:8]:
        probs.append(f'{name}: rotation id outside the 768 grammar: {s!r}')
    return probs


def source_fingerprint() -> dict[str, Any]:
    files = {}
    h = hashlib.sha256()
    for rel in FINGERPRINT_FILES:
        digest = p1.sha256_file(p1.SRC_ROOT / rel)
        files[rel] = digest
        h.update(rel.encode())
        h.update(digest.encode())
    return {'files': files, 'combined': h.hexdigest()}


def canonical(x: Any) -> Any:
    return json.loads(p1.dumps(x))


def envelope(*, artifact: str, inputs: dict[str, Any], data: Any, generator: str) -> dict[str, Any]:
    return {'schema_version': SCHEMA_VERSION, 'artifact': artifact, 'status': 'completed',
            'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'generation_id': p1.new_generation_id(), 'generator': generator, 'metrics_dir': p1.metrics_dir(),
            'versions': p1.versions(), 'source_fingerprint': source_fingerprint(), 'status_lines': dict(STATUS_LINES),
            'inputs': canonical(inputs), 'data': data}


# ── single-writer lock (R0; operational only, never part of a judgement / inventory / fingerprint) ──

class ConcurrentWriter(RuntimeError):
    """Another process holds the writer lock of this artifact."""


_HELD_LOCKS: dict[str, list] = {}       # lock path -> [fd, depth] held by this process


def lock_dir(directory: Path | str = SF_DIR) -> Path:
    """Lock files live next to (never inside) the closed artifact directory."""
    return Path(directory).resolve().parent / '.surface_finish_locks'


@contextlib.contextmanager
def writer_lock(name: str, directory: Path | str = SF_DIR):
    """Exclusive non-blocking ``flock`` per artifact name; ``ConcurrentWriter`` when another process holds it.
    Re-entrant within one process (nested use does not open a second descriptor).  Released on exit, also
    when the holder is killed (the kernel drops the lock with the descriptor)."""
    path = lock_dir(directory) / f'{name}.lock'
    key = str(path)
    held = _HELD_LOCKS.get(key)
    if held is not None:
        held[1] += 1
        try:
            yield path
        finally:
            held[1] -= 1
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise ConcurrentWriter(f'{name}: another process holds the writer lock {path}') from None
    _HELD_LOCKS[key] = [fd, 1]
    try:
        os.ftruncate(fd, 0)
        os.write(fd, f'{os.getpid()}\n'.encode())
        yield path
    finally:
        del _HELD_LOCKS[key]
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def write(name: str, data: Any, *, generator: str, directory: Path | str = SF_DIR) -> str:
    with writer_lock(name, directory):
        inputs = expected_inputs(name)
        if inputs is None:
            raise ValueError(f'not an inventory JSON artifact: {name}')
        Path(directory).mkdir(parents=True, exist_ok=True)
        payload = envelope(artifact=name.split('.')[0], inputs=inputs, data=canonical(data), generator=generator)
        p1.write_artifact(Path(directory) / name, payload)
        return payload['generation_id']


def write_svg(name: str, text: str, *, directory: Path | str = SF_DIR) -> str:
    with writer_lock(name, directory):
        raw = text.encode()
        p1.atomic_write_bytes(Path(directory) / name, raw)
        return p1.sha256_bytes(raw)


def read_data(name: str, directory: Path | str = SF_DIR) -> Any:
    return p1.read_artifact(Path(directory) / name)['data']


# ── judgements (always re-derived, never read) ────────────────────────────

def policy_adopted(prep_contracts: dict[str, Any]) -> dict[str, Any]:
    """True iff every cell's preparation mask contract is (o) for every selected detector and B1-B3 pass."""
    cells = {}
    for key, pm in prep_contracts.items():
        cells[key] = bool(pm.get('all_operational') and pm.get('B1') and pm.get('B2') and pm.get('B3') and pm.get('B4')
                          and pm.get('no_interface_postselection', True))
    return {'cells': cells, 'policy_adopted': bool(cells) and all(cells.values()) and len(cells) == len(CELLS)}


def decode_derived(a: dict[str, Any], ledger: dict[str, Any] | None = None) -> bool:
    """decode_available re-derived: the P-keep certificates recomputed from the STORED G_load / ledger
    (``verify_ledger``), U == 0, G_read re-verification, load audit, full coverage, complete accounting, d2-d4."""
    from cultiv._construction import _surface_finish_decode as sfd
    if not ledger:
        return False
    rec = sfd.verify_ledger(ledger, expected_n=(a.get('provenance') or {}).get('n_full'))
    return bool(sfd.pkeep_available(a, rec) and a.get('d1_dropped_mechanisms') == 0)


def decoder_problems(name: str, a: dict[str, Any], ledger: dict[str, Any] | None) -> list[str]:
    """Stored decoder verdicts against the independent recomputation from the stored ledger (R6)."""
    from cultiv._construction import _surface_finish_decode as sfd
    probs = []
    pk = a.get('pkeep') or {}
    if a.get('decode_available') and not ledger:
        probs.append(f'{name}: decoder available without a stored P-keep ledger')
    if pk.get('production_decoder') not in (None, sfd.PRODUCTION_DECODER):
        probs.append(f'{name}: production decoder labelled {pk.get("production_decoder")!r}')
    for k in ('t0_diagnostic', 'gap_diagnostic'):
        if (a.get(k) or {}).get('role', 'diagnostic_only') != 'diagnostic_only':
            probs.append(f'{name}: {k} used beyond a diagnostic role')
    if not ledger:
        return probs
    rec = sfd.verify_ledger(ledger, expected_n=(a.get('provenance') or {}).get('n_full'))
    probs += [f'{name}: decoder ledger: {p}' for p in rec['problems']]
    if pk and (rec['U'] != pk.get('U') or rec['N0'] != pk.get('N0')):
        probs.append(f'{name}: stored U / N0 ({pk.get("U")}, {pk.get("N0")}) differ from the ledger recomputation ({rec["U"]}, {rec["N0"]})')
    if pk and a.get('d1_dropped_mechanisms') != rec['U'] + len(ledger.get('read_cert_failures', [])) + (0 if ledger.get('load_audit_ok') else 1):
        probs.append(f'{name}: d1 differs from U + G_read certificate failures + load-audit failure')
    if bool(ledger.get('load_audit_ok')) != bool((pk.get('load_audit') or {}).get('ok')):
        probs.append(f'{name}: load audit verdict differs between summary and ledger')
    if set(ledger.get('frozen_mask', [])) & set(ledger.get('new_region', [])):
        probs.append(f'{name}: the frozen preparation mask holds a new-region detector')
    if a.get('decode_available') != decode_derived(a, ledger):
        probs.append(f'{name}: decode_available differs from its re-derivation')
    return probs


def decoder_complete(audits: dict[str, Any], ledgers: dict[str, Any] | None = None) -> dict[str, Any]:
    cells = {k: decode_derived(a, (ledgers or {}).get(k)) for k, a in audits.items()}
    return {'cells': cells, 'decoder_complete': bool(cells) and all(cells.values()) and len(cells) == len(CELLS)}


def complete_scoped(bundles: dict[int, dict[str, Any]], policy: dict[str, Any], decoder: dict[str, Any]) -> dict[str, Any]:
    per_d = {}
    for d in DCOLORS:
        b = bundles.get(d, {})
        tab = b.get('common_size_table', {})
        per_d[d] = {'common_size_adopted': tab.get('common_size_adopted'), 'minimality': tab.get('minimality'),
                    'bundle_adopted': bool(b.get('adopted_bundle'))}
    for d in DCOLORS:
        ab = bundles.get(d, {}).get('adopted_bundle') or {}
        per_d[d]['certified_chains'] = sum(1 for ch in ab.get('chains', {}).values() if ch.get('certified'))
    ok = all(v['common_size_adopted'] is not None and v['bundle_adopted'] and v['certified_chains'] == 4 for v in per_d.values()) \
        and policy.get('policy_adopted', False) and decoder.get('decoder_complete', False)
    return {'per_dcolor': {str(k): v for k, v in per_d.items()}, 'policy_adopted': policy.get('policy_adopted', False),
            'decoder_complete': decoder.get('decoder_complete', False), 'complete_scoped': bool(ok),
            'formula': 'forall d: common_size_adopted(d) and bundle adopted (four certified chains, same N_T and instrument) '
                       'and decoder_complete and policy_adopted'}


# ── manifest ──────────────────────────────────────────────────────────────

def summary(directory: Path | str = SF_DIR) -> dict[str, Any]:
    from cultiv._construction import _surface_finish as sf
    directory = Path(directory)
    out: dict[str, Any] = {'cells': {}, 'bundles': {}}
    prep, audits, bundles, ledgers = {}, {}, {}, {}
    for d, c in CELLS:
        p = directory / cell_name(d, c)
        if p.exists():
            data = p1.read_artifact(p)['data']
            out['cells'][f'd{d}/c{c}'] = {'status_counts': data.get('status_counts'),
                                          'dimension_status': {k: v['status'] for k, v in data.get('dimension_table', {}).items()}}
        q = directory / circuit_name(d, c)
        if q.exists():
            data = p1.read_artifact(q)['data']
            prep[f'd{d}/c{c}'] = data.get('preparation_mask_contract', {})
            audits[f'd{d}/c{c}'] = data.get('decoder_audit', {})
            ledgers[f'd{d}/c{c}'] = data.get('decoder_ledger')
    for d in DCOLORS:
        p = directory / bundle_name(d)
        if p.exists():
            data = p1.read_artifact(p)['data']
            bundles[d] = data
            out['bundles'][f'd{d}'] = {'common_size_adopted': data.get('common_size_table', {}).get('common_size_adopted'),
                                       'minimality': data.get('common_size_table', {}).get('minimality'),
                                       'dimension_statuses': {r['dimension']: r['status'] for r in data.get('common_size_table', {}).get('rows', [])}}
    pol = policy_adopted(prep)
    dec = decoder_complete(audits, ledgers)
    out['policy_adopted'] = pol
    out['decoder_complete'] = dec
    out['complete_scoped'] = complete_scoped(bundles, pol, dec)
    return out


def build_manifest(directory: Path | str = SF_DIR, *, generator: str = 'build_manifest') -> dict[str, Any]:
    with writer_lock(MANIFEST_NAME, directory):
        return _build_manifest(Path(directory), generator)


def _build_manifest(directory: Path, generator: str) -> dict[str, Any]:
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
    manifest = {'schema_version': SCHEMA_VERSION, 'artifact': 'surface_finish_manifest',
                'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                'generation_id': p1.new_generation_id(), 'generator': generator, 'metrics_dir': p1.metrics_dir(),
                'versions': p1.versions(), 'source_fingerprint': source_fingerprint(), 'status_lines': dict(STATUS_LINES),
                'entries': entries, 'summary': summary(directory)}
    p1.write_artifact(directory / MANIFEST_NAME, manifest)
    return manifest


# ── verification ──────────────────────────────────────────────────────────

def _walk_strings(x: Any, path: str = ''):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _walk_strings(k, f'{path}/<key>')
            yield from _walk_strings(v, f'{path}/{k}')
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _walk_strings(v, f'{path}[{i}]')
    elif isinstance(x, str):
        yield path, x


def label_problems(name: str, data: Any) -> list[str]:
    out = []
    for path, s in _walk_strings(data):
        low = s.lower()
        if low in FORBIDDEN_LABELS:
            out.append(f'{name}: forbidden label {s!r} at {path}')
    return out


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


def judgement_problems(payloads: dict[str, dict[str, Any]]) -> list[str]:
    """Every stored verdict re-derived from its own evidence."""
    from cultiv._construction import _surface_finish as sf
    probs = []
    prep, audits, bundles, ledgers = {}, {}, {}, {}
    for name, pl in payloads.items():
        kind, x = parse_name(name)
        data = pl.get('data', {})
        if kind == 'cell':
            rows = data.get('candidates', [])
            fresh = sf.dimension_table(rows)
            if canonical(fresh) != canonical(data.get('dimension_table')):
                probs.append(f'{name}: dimension table differs from its derivation')
            fresh_counts = sf._count(r['status'] for r in rows)
            if canonical(fresh_counts) != canonical(data.get('status_counts')):
                probs.append(f'{name}: status counts differ from the candidate rows')
            for r in rows:
                if r.get('status') in ('pass', 'pass_protection') and not (r.get('window', {}).get('all_pass')):
                    probs.append(f'{name}: {r.get("cid")}: pass without an all-pass syndrome-closure window')
                if r.get('status') == 'failed' and r.get('elimination') not in ('verified_witness_same_window', 'transfer_verified', 'information_loss', 'non_identity'):
                    probs.append(f'{name}: {r.get("cid")}: failed without a verified basis')
                if r.get('elimination') == 'transfer_verified' and not r.get('transfer', {}).get('verified'):
                    probs.append(f'{name}: {r.get("cid")}: transfer_verified without a verified re-injection')
                lo = r.get('window', {}).get('logical_only') or {}
                for k, v in r.get('window', {}).get('observables', {}).items():
                    if v.get('status') in ('exact', 'certified_ge15') and v.get('passes') and lo.get(k, {}).get('status') == 'failed' \
                            and r.get('window', {}).get('endpoint') != 'syndrome':
                        probs.append(f'{name}: {r.get("cid")}: a logical-only value is presented as the certification')
        elif kind == 'bundle':
            bundles[x[0]] = data
            probs.extend(rotation_domain_problems(name, data))
            tab = data.get('common_size_table', {})
            for pr_ in sf.verify_common_size_table(tab):
                probs.append(f'{name}: {pr_}')
            per_dim_from_log = data.get('per_dimension_status', {})
            for row in tab.get('rows', []):
                if per_dim_from_log and canonical(per_dim_from_log.get(row['dimension'])) != canonical(row['per_winner']):
                    probs.append(f"{name}: {row['dimension']}: per-winner status differs from the search log")
            if data.get('adopted_bundle') and tab.get('common_size_adopted') is None:
                probs.append(f'{name}: adopted bundle without an adopted common size')
            if data.get('adopted_bundle'):
                ab = data['adopted_bundle']
                dims = {tuple(ch.get('dimension', ())) for ch in ab.get('chains', {}).values()}
                if len(dims) != 1 or not all(ch.get('certified') for ch in ab.get('chains', {}).values()):
                    probs.append(f'{name}: adopted bundle with mismatched dimensions or an uncertified chain')
            from cultiv._construction import _surface_finish_bundle as sfb
            for ch in data.get('witness_transfer_log', []):
                if not ch.get('eliminated'):
                    continue
                basis = ch.get('basis')
                if basis not in sfb.ELIMINATION_BASES:
                    probs.append(f'{name}: chain eliminated without an E0-E3 basis ({basis})')
                elif basis == 'E1_exact_information_loss_dpi' and ch.get('identity_certificate', {}).get('classification') != 'information_loss':
                    probs.append(f'{name}: E1 elimination without the exact information-loss certificate')
                elif basis == 'E2_direct_reinjection' and not (ch.get('reinjection', {}).get('transfer_verified')
                                                               and ch['reinjection'].get('prefix_identical')):
                    probs.append(f'{name}: E2 elimination without a verified re-injection into the actual chain')
            for key, det in data.get('per_dimension_detail', {}).items():
                for c, win in det.items():
                    if win.get('status') == 'failed' and win.get('first_unresolved') is not None:
                        probs.append(f'{name}: {key}/c{c}: failed although a chain is unresolved')
                    for chn in win.get('chains', []):
                        cf = chn.get('C_full', {})
                        if cf.get('status') not in (None, 'no_seam') and cf.get('acceptance_status') != 'approved_p2_async_mapping_unresolved':
                            probs.append(f'{name}: {key}/c{c}: C_full acceptance replaced by a diagnostic model')
                        if chn.get('status') == 'certified':
                            probs.append(f'{name}: {key}/c{c}: chain certified while the C_full mapping is unresolved')
            if data.get('adopted_bundle') and not data['adopted_bundle'].get('chains'):
                probs.append(f'{name}: adopted bundle without chains')
        elif kind == 'circuit':
            prep[f'd{x[0]}/c{x[1]}'] = data.get('preparation_mask_contract', {})
            audits[f'd{x[0]}/c{x[1]}'] = data.get('decoder_audit', {})
            ledgers[f'd{x[0]}/c{x[1]}'] = data.get('decoder_ledger')
            pm = data.get('preparation_mask_contract', {})
            if pm and pm.get('policy_adopted_cell') != bool(pm.get('all_operational') and pm.get('B1') and pm.get('B2') and pm.get('B3')
                                                            and pm.get('B4')):
                probs.append(f'{name}: policy_adopted_cell differs from its derivation')
            if pm and pm.get('replacement_candidates') and pm.get('policy_adopted_cell'):
                probs.append(f'{name}: (r) replacement candidates present but policy_adopted_cell true')
            aud = data.get('decoder_audit', {})
            if aud:
                probs.extend(decoder_problems(name, aud, data.get('decoder_ledger')))
            from cultiv._construction import _surface_finish_circuit as sfc
            probs.extend(f'{name}: {p}' for p in sfc.y_judgement_problems(data.get('y_sign_reconciliation'), data.get('y_sign_ok')))
            gc = data.get('gate_choi', {})
            if gc.get('ok') and not all(gc.get('certificate', {}).get('flows', {}).get(lt, {}).get('holds') for lt in ('X', 'Z', 'Y')):
                probs.append(f'{name}: gate-level Choi certificate ok without three exact flows')
            prod_ = data.get('production', {})
            if prod_.get('terminal_mpp_count', 0) != 0 or prod_.get('harness_records', 0) != 0:
                probs.append(f'{name}: production stream carries a terminal MPP / harness record')
            if data.get('chain_status') == 'adopted' and not data.get('interface_built'):
                probs.append(f'{name}: adopted chain without the interface built')
            if data.get('chain_status') == 'adopted' and (data.get('chain') or {}).get('source') != 'adopted_bundle':
                probs.append(f'{name}: an evaluation chain is labelled adopted')
            # normalisation fallback / comparison completeness (R5 / R6), re-derived from the chain and the rows
            from cultiv import _packed_contract as pc
            chain = data.get('chain') or {}
            if pc.corner_type(x[1])[1] != 'standard' and chain.get('rid') == 'identity':
                probs.append(f'{name}: exchanged winner with an identity normalisation')
            comp = sfc.chain_completeness(x[1], chain, data.get('c_full_diagnostics'))
            for k in ('chain_normalised', 'phases_evaluated', 'comparison_complete'):
                if data.get(k) != comp[k]:
                    probs.append(f'{name}: {k}={data.get(k)!r} differs from its derivation {comp[k]!r}')
            if not comp['comparison_complete'] and not data.get('incomplete_reasons'):
                probs.append(f'{name}: incomplete comparison without incomplete_reasons')
            if data.get('chain_status') == 'adopted' and not comp['chain_normalised']:
                probs.append(f'{name}: an unnormalised chain is labelled adopted')
            for ph, row in ((data.get('c_full_diagnostics') or {}).get('rows') or {}).items():
                if row.get('status') == 'evaluated' and not all(k in row for k in ('n_wait', 'timeline')):
                    probs.append(f'{name}: C_full phase {ph} labelled evaluated without its evaluation')
            cfd = data.get('c_full_diagnostics', {})
            if cfd and cfd.get('acceptance_status') != 'approved_p2_async_mapping_unresolved':
                probs.append(f'{name}: C_full acceptance replaced by a diagnostic model')
            if cfd and sorted(cfd.get('rows', {})) != [str(p) for p in range(6)]:
                probs.append(f'{name}: C_full diagnostics do not cover the six N_T phases')
            p3 = data.get('p3_table', {})
            for src in ('graphlike', 'heuristic'):
                r3 = p3.get(src, {})
                if r3.get('status') == 'upper_bound_reinjected' and not r3.get('reinjection', {}).get('verified'):
                    probs.append(f'{name}: P3 {src} upper bound without a verified re-injection')
            if p3.get('p2_counterexamples') and p3.get('p2_counterexample_check') != 'evaluated':
                probs.append(f'{name}: P3 -> P2 counterexample claimed without the P2 mapping check')
            led = data.get('ledger', {})
            if led and sum(r['qubit_layers'] for r in led.get('segments', [])) != led.get('block', {}).get('qubit_layers'):
                probs.append(f'{name}: ledger segments do not sum to the block total')
    man = payloads.get(MANIFEST_NAME)
    if man is not None:
        s = man.get('summary', {})
        pol = policy_adopted(prep)
        dec = decoder_complete(audits, ledgers)
        cs = complete_scoped(bundles, pol, dec)
        if canonical(s.get('policy_adopted')) != canonical(pol) or canonical(s.get('decoder_complete')) != canonical(dec):
            probs.append('manifest: policy_adopted / decoder_complete differ from their derivation')
        if canonical(s.get('complete_scoped')) != canonical(cs):
            probs.append('manifest: complete_scoped differs from its derivation')
    return probs


def verify(directory: Path | str = SF_DIR, *, recheck: bool | Iterable[str] = True) -> p1.VerifyReport:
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
        for k in ('schema_version', 'artifact', 'status', 'generation_id', 'generator', 'versions', 'source_fingerprint',
                  'inputs', 'data', 'status_lines'):
            if k not in payload:
                problems.append(f'{name}: envelope field missing: {k}')
        if payload.get('status') != 'completed':
            problems.append(f'{name}: status {payload.get("status")!r} != completed')
        if payload.get('status_lines') != STATUS_LINES:
            problems.append(f'{name}: status lines differ')
        pfp = payload.get('source_fingerprint', {})
        if pfp.get('combined') != fp['combined']:
            problems.append(f'{name}: source fingerprint differs from current sources')
        if payload.get('inputs') != canonical(expected_inputs(name)):
            problems.append(f'{name}: inputs differ from expected constants')
        problems.extend(label_problems(name, payload.get('data')))
    payloads[MANIFEST_NAME] = manifest
    problems.extend(judgement_problems(payloads))
    if manifest.get('summary') is not None:
        fresh = summary(directory)
        for k in ('policy_adopted', 'decoder_complete', 'complete_scoped'):
            if canonical(fresh.get(k)) != canonical(manifest['summary'].get(k)):
                problems.append(f'manifest summary {k} differs from the recomputation')
    names = set(payloads) if recheck is True else (set(recheck) if recheck else set())
    for name in sorted(names & set(payloads)):
        try:
            problems.extend(f'{name}: {p}' for p in recheck_problems(name, payloads[name]))
        except Exception as ex:
            problems.append(f'{name}: recheck raised {type(ex).__name__}: {str(ex)[:300]}')
    details['checked'] = sorted(payloads)
    details['rechecked'] = sorted(names & set(payloads))
    return p1.VerifyReport(not problems, problems, details)


def recheck_problems(name: str, payload: dict[str, Any]) -> list[str]:
    """Regeneration / independent recomputation per artifact kind."""
    from cultiv._construction import _surface_finish as sf
    from cultiv._construction import _surface_finish_run_test as gen_
    probs = []
    data = payload.get('data', {})
    if name == FIXTURES_NAME:
        fresh = canonical(gen_.fixtures_payload())
        diff = _first_diff(canonical(data), fresh)
        if diff:
            probs.append(f'fixtures differ from regeneration at {diff}')
    elif name == CONTRACT_NAME:
        for d, c in CELLS:
            sg = sf.signed_extra_generators(d, c)
            fresh = canonical(gen_.contract_cell_digest(sg))
            if fresh != canonical(data.get('cells', {}).get(f'd{d}/c{c}', {}).get('signed')):
                probs.append(f'd{d}/c{c}: signed extra generators differ from recomputation')
    elif parse_name(name)[0] == 'circuit':
        # R_ref recomputed from the reference circuit and the Y verdict re-derived (R6)
        from cultiv._construction import _surface_finish_circuit as sfc
        ys = data.get('y_sign_reconciliation') or {}
        if ys.get('dcolor') is None:
            probs.append('Y reconciliation without its cell identity')
        else:
            probs.extend(sfc.recheck_y_reconciliation(ys))
    return probs
