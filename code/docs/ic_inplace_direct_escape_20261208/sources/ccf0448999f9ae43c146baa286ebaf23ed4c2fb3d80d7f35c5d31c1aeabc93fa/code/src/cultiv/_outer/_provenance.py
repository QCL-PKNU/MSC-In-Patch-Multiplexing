"""R11 v2 store: records bound to the executed snapshot and to their inputs.

* Identity / file name: ``<kind>-sha(kind, key, kind_fp, input_digests, chain_ref)``.  ``kind_fp`` is the
  snapshot import-closure fingerprint of the kind's entry modules (``KIND_ENTRIES``); ``input_digests`` are the
  payload digests of the upstream records the payload was derived from; ``chain_ref`` names the chain scope
  (``evaluation`` or a selection digest).  A changed source or a changed input therefore yields a NEW record;
  the old one stays on disk and is reported ``superseded`` (never overwritten, never deleted: no delete API).
* Envelope: kind, key, kind_fp, input_digests, chain_ref, snapshot_id, libs, worker identities, payload,
  payload_sha256.
* ``put`` only inside a snapshot process (``_snapshot_bootstrap.active()``): every loaded project module must
  come from the snapshot and still match its manifest digest, this module must be the snapshot copy, and every
  worker identity attached to the payload must name the same snapshot.
* Legacy isolation: the v2 store reads only ``outer/v2/``; ``legacy_busy`` refuses to start a node while a legacy
  writer lock of the same family is held.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

from cultiv._outer import ARTIFACT_DIR, LOCK_DIR

V2_DIR = ARTIFACT_DIR / 'v2'
V2_LOCK_DIR = LOCK_DIR / 'v2'
LEGACY_LOCK_DIR = LOCK_DIR
MANIFEST = 'manifest.json'
ENVELOPE_KEYS = frozenset({'kind', 'key', 'kind_fp', 'input_digests', 'chain_ref', 'snapshot_id', 'libs', 'workers', 'payload',
                           'payload_sha256'})
# entry modules of every record kind (closure fingerprints are computed in the snapshot): the module that holds
# the generator body of the kind and the modules that judge it
_NODES = 'cultiv._outer._nodes'
_CELLS = ('cultiv._outer._evidence_cells', 'cultiv._outer._search', 'cultiv._outer._cells')
KIND_ENTRIES: dict[str, tuple[str, ...]] = {
    'freeze': ('cultiv._outer._freeze', _NODES), 'internal_config': ('cultiv._outer._freeze', _NODES),
    'audit': ('cultiv._outer._audit', 'cultiv._outer._diagnosis', _NODES),
    'retry': ('cultiv._outer._retry', 'cultiv._outer._phi', _NODES), 'phi': ('cultiv._outer._phi',),
    'connection': ('cultiv._outer._connection', 'cultiv._outer._contract', 'cultiv._outer._retry', 'cultiv._outer._freeze', _NODES),
    'policy': ('cultiv._outer._evidence_circuit',), 'decoder': ('cultiv._outer._evidence_circuit',),
    'injection': ('cultiv._outer._evidence_circuit', _NODES),
    'conversions': _CELLS, 'dimension': _CELLS, 'cell': _CELLS, 'selection': _CELLS, 'p2_comparison': _CELLS,
    'packing': ('cultiv._outer._evidence_packing',), 'resources': ('cultiv._outer._evidence_packing', 'cultiv._outer._cost'),
    'status': ('cultiv._outer._artifacts', _NODES), 'probe': ('cultiv._outer._provenance',),
}
# plan-16 four-sided kinds: explicit closures of their generator / judging modules (R11)
_F = 'cultiv._outer._four_'
FOUR_KIND_ENTRIES: dict[str, tuple[str, ...]] = {
    'four_freeze': (_F + 'production', 'cultiv._outer._freeze', 'cultiv._outer._noisy_projection'),
    'four_patch': (_F + 'geometry',),
    'four_interface': (_F + 'interface', _F + 'geometry', _F + 'seam'),
    # plan-33 (rev 6) common layout / TCMS store contract: (1) reservation, (2) layout candidate, (3) evaluation, (4) layout
    'four_reservation': (_F + 'seam', _F + 'interface', _F + 'geometry'),
    'four_layout_candidate': (_F + 'seam', _F + 'interface', _F + 'geometry'),
    'four_interface_eval': (_F + 'seam', _F + 'interface', _F + 'geometry'),
    'four_layout': (_F + 'seam', _F + 'interface', _F + 'geometry'),
    'four_frame': (_F + 'frame', _F + 'interface'),
    'four_production': (_F + 'production',),
    'four_timeline': (_F + 'timeline', _F + 'production'),
    'four_phi': ('cultiv._outer._phi', _F + 'timeline', _F + 'frame'),
    'four_policy': (_F + 'production', 'cultiv._outer._policy'),
    'four_decoder': (_F + 'production', 'cultiv._outer._decoder'),
    'four_injection': (_F + 'production', 'cultiv._outer._injection'),
    'four_comparison': (_F + 'comparison',),
    'four_packing': (_F + 'packing', 'cultiv._outer._cost'),
    'four_status': (_F + 'status',),
}
KIND_ENTRIES.update(FOUR_KIND_ENTRIES)
# kinds written before plan-16 (top-only scope): read only as historical records (``_store.get_historical``)
TOP_ONLY_KINDS = frozenset(KIND_ENTRIES) - frozenset(FOUR_KIND_ENTRIES) - {'probe'}
V2_PROGRESS_DIR = LOCK_DIR / 'v2'


class ProvenanceError(RuntimeError):
    """A write outside a verified snapshot process, or a record whose provenance does not verify."""


class RecordConflict(RuntimeError):
    pass


class LegacyBusy(RuntimeError):
    pass


class UnregisteredKind(ProvenanceError):
    """A record kind without an explicit closure (KIND_ENTRIES) is never written (plan-16 R11)."""


def sha(x: Any) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest()


def snapshot_guard(workers: Iterable[dict[str, Any]] = ()) -> dict[str, Any]:
    from cultiv._outer import _snapshot_bootstrap as sb
    act = sb.active()
    if act is None:
        raise ProvenanceError('records are written only by a snapshot process (in-process / worktree put refused)')
    if not Path(__file__).resolve().is_relative_to(Path(act['src'])):
        raise ProvenanceError('the store module is not the snapshot copy')
    viol = sb.loaded_violations()
    if viol:
        raise ProvenanceError(f'loaded modules do not match the snapshot: {viol[:3]}')
    from cultiv._outer import _snapshot
    tamper = _snapshot.verify(Path(act['dir']))           # any change of the snapshot, imported or not
    if tamper:
        raise ProvenanceError(f'the snapshot no longer verifies: {tamper[:3]}')
    if sb.actual_libs(act['libs']) != act['libs']:
        raise ProvenanceError('the running library versions differ from the snapshot environment')
    for w in workers:
        wp = sb.verify_worker(w)
        if wp:
            raise ProvenanceError(f'worker identity: {wp[:2]}')
    return act


class V2Store:
    """``snapshot``: the snapshot whose sources define the CURRENT kind fingerprints when reading outside a snapshot
    process (acceptance tests: the content-addressed snapshot of the current worktree).  ``snapshot_root``: where
    the snapshots named by records are verified."""

    def __init__(self, directory: Path | str = V2_DIR, *, fingerprints: dict[str, str] | None = None,
                 snapshot: Path | str | None = None, snapshot_root: Path | str | None = None):
        self.dir = Path(directory)
        self._fps = fingerprints
        self._snap = Path(snapshot) if snapshot is not None else None
        self._root = Path(snapshot_root) if snapshot_root is not None else None
        self._fp_cache: dict[tuple[str, str], str] = {}
        self._snap_ok: dict[str, list[str]] = {}

    def kind_fp(self, kind: str) -> str:
        if self._fps is not None:
            return self._fps.get(kind, self._fps.get('*', ''))
        from cultiv._outer import _snapshot_bootstrap as sb
        snap = self._snap
        if snap is None:
            act = sb.active()
            if act is None:
                raise ProvenanceError('kind fingerprints are computed from a snapshot (snapshot process or explicit snapshot)')
            snap = Path(act['dir'])
        return self._fp_of(snap, kind)

    def _fp_of(self, snap: Path, kind: str) -> str:
        from cultiv._outer import _snapshot
        k = (str(snap), kind)
        if k not in self._fp_cache:
            if kind not in KIND_ENTRIES:
                raise UnregisteredKind(f'record kind {kind!r} has no registered closure (KIND_ENTRIES)')
            self._fp_cache[k] = _snapshot.kind_fingerprint(snap, KIND_ENTRIES[kind])['fingerprint']
        return self._fp_cache[k]

    def snapshot_root(self) -> Path:
        from cultiv._outer import _snapshot
        if self._root is not None:
            return self._root
        if self._snap is not None:
            return self._snap.parent
        from cultiv._outer import _snapshot_bootstrap as sb
        act = sb.active()
        if act is not None:                    # inside a snapshot, code_root() is the snapshot itself
            return Path(act['dir']).parent
        return _snapshot.default_root()

    def provenance_problems(self, env: dict[str, Any]) -> list[str]:
        """The record's snapshot exists and verifies, its libs are the snapshot's environment, its kind fingerprint
        is the snapshot's closure fingerprint, and every worker ran the same snapshot without violations."""
        from cultiv._outer import _snapshot
        sid = env.get('snapshot_id')
        snap = self.snapshot_root() / str(sid)
        if sid not in self._snap_ok:
            self._snap_ok[sid] = _snapshot.verify(snap) if snap.is_dir() else [f'snapshot {str(sid)[:12]} not found']
        probs = [f'snapshot: {x}' for x in self._snap_ok[sid]]
        if probs:
            return probs
        man = _snapshot.read_manifest(snap)
        if env.get('libs') != man.get('libs'):
            probs.append('libs differ from the snapshot environment')
        if env.get('kind_fp') != self._fp_of(snap, env['kind']):
            probs.append('kind fingerprint differs from the snapshot closure fingerprint')
        src = str((snap / 'src').resolve())
        for w in env.get('workers', []):
            if w.get('sid') != sid or w.get('env_sid') != sid or w.get('violations') or not str(w.get('outer_file', '')).startswith(src):
                probs.append(f'worker {w.get("pid")}: identity differs from the record snapshot')
        return probs

    def identity(self, kind: str, key: dict[str, Any], input_digests: dict[str, str], chain_ref: str) -> dict[str, Any]:
        return {'kind': kind, 'key': key, 'kind_fp': self.kind_fp(kind), 'input_digests': dict(sorted(input_digests.items())),
                'chain_ref': chain_ref}

    def name(self, ident: dict[str, Any]) -> str:
        return f"{ident['kind']}-{sha(ident)[:24]}.json"

    def put(self, kind: str, key: dict[str, Any], payload: Any, *, input_digests: dict[str, str] | None = None,
            chain_ref: str = 'evaluation', workers: Iterable[dict[str, Any]] = ()) -> Path:
        if kind not in KIND_ENTRIES:
            raise UnregisteredKind(f'record kind {kind!r} has no registered closure (KIND_ENTRIES)')
        workers = list(workers)
        act = snapshot_guard(workers)
        payload = json.loads(json.dumps(payload, default=str))
        ident = self.identity(kind, key, input_digests or {}, chain_ref)
        env = {**ident, 'snapshot_id': act['sid'], 'libs': act.get('libs', {}), 'workers': workers, 'payload': payload,
               'payload_sha256': sha(payload)}
        path = self.dir / self.name(ident)
        if path.exists():
            old = self.checked(path, ident)                 # a reused record must verify like any read
            if old['payload_sha256'] == env['payload_sha256']:
                return path
            raise RecordConflict(f'{path.name}: the same identity with a different payload (never overwritten)')
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
        with open(tmp, 'w') as f:
            f.write(json.dumps(env, indent=1, sort_keys=True) + '\n')
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)            # fails if a concurrent writer created it first (no overwrite)
        os.unlink(tmp)
        return path

    def get(self, kind: str, key: dict[str, Any], *, input_digests: dict[str, str] | None = None,
            chain_ref: str = 'evaluation') -> dict[str, Any] | None:
        ident = self.identity(kind, key, input_digests or {}, chain_ref)
        path = self.dir / self.name(ident)
        if not path.exists():
            return None
        return self.checked(path, ident)

    def checked(self, path: Path, ident: dict[str, Any] | None = None) -> dict[str, Any]:
        """The ONE read path (get, records, reuse in put): envelope + payload digest, the file name is the stored
        identity's name, the stored identity equals the requested one (if given), and the provenance verifies."""
        env = self.read_path(path)
        got = {k: env[k] for k in ('kind', 'key', 'kind_fp', 'input_digests', 'chain_ref')}
        if Path(path).name != f"{env['kind']}-{sha(got)[:24]}.json":
            raise ProvenanceError(f'{Path(path).name}: file name does not match the stored identity')
        if ident is not None and json.dumps(got, sort_keys=True) != json.dumps(json.loads(json.dumps(ident)), sort_keys=True):
            raise ProvenanceError(f'{Path(path).name}: stored identity differs from the requested identity')
        probs = self.provenance_problems(env)
        if probs:
            raise ProvenanceError(f'{Path(path).name}: provenance does not verify: {probs[:3]}')
        return env

    @staticmethod
    def read_path(path: Path) -> dict[str, Any]:
        try:
            env = json.loads(Path(path).read_text())
        except (OSError, ValueError) as ex:
            raise ProvenanceError(f'{Path(path).name}: unreadable ({ex})') from ex
        if not isinstance(env, dict) or set(env) != ENVELOPE_KEYS:
            raise ProvenanceError(f'{Path(path).name}: malformed envelope')
        if sha(env['payload']) != env['payload_sha256']:
            raise ProvenanceError(f'{Path(path).name}: payload digest mismatch')
        return env

    @staticmethod
    def digest(env: dict[str, Any]) -> str:
        """Input digest a downstream record uses for this record."""
        return sha({'identity': {k: env[k] for k in ('kind', 'key', 'kind_fp', 'input_digests', 'chain_ref')},
                    'payload_sha256': env['payload_sha256'], 'snapshot_id': env['snapshot_id']})

    def records(self) -> list[dict[str, Any]]:
        if not self.dir.exists():
            return []
        return [self.checked(p) for p in sorted(self.dir.glob('*.json')) if p.name != MANIFEST]

    def classify(self, current: Iterable[tuple[str, dict[str, Any], dict[str, str], str]]) -> dict[str, list[str]]:
        """current: identities (kind, key, input_digests, chain_ref) the generators would request now.  Every
        stored record is ``current`` (requested now) or ``superseded`` (older source / inputs; kept)."""
        want = {self.name(self.identity(k, key, dig, ref)) for k, key, dig, ref in current}
        out: dict[str, list[str]] = {'current': [], 'superseded': []}
        for p in sorted(self.dir.glob('*.json')) if self.dir.exists() else []:
            if p.name == MANIFEST:
                continue
            out['current' if p.name in want else 'superseded'].append(p.name)
        return out

    def record_files(self) -> dict[str, str]:
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(self.dir.glob('*.json')) if p.name != MANIFEST} \
            if self.dir.exists() else {}

    def write_manifest(self) -> Path:
        """Closed inventory of the v2 directory (written by a snapshot process only)."""
        act = snapshot_guard()
        man = {'files': self.record_files(), 'snapshot_id': act['sid']}
        man['n'] = len(man['files'])
        path = self.dir / MANIFEST
        tmp = path.with_name(f'.{MANIFEST}.{os.getpid()}.tmp')
        tmp.write_text(json.dumps(man, indent=1, sort_keys=True) + '\n')
        os.replace(tmp, path)
        return path

    def verify(self, *, require_manifest: bool = False, provenance: bool = True) -> list[str]:
        probs = []
        if not self.dir.exists():
            return ['v2 directory missing'] if require_manifest else probs
        for p in sorted(self.dir.iterdir()):
            if p.name == MANIFEST:
                continue
            if p.suffix != '.json' or p.name.startswith('.'):
                probs.append(f'{p.name}: unexpected file (closed inventory)')
                continue
            try:
                env = self.read_path(p)
            except ProvenanceError as ex:
                probs.append(str(ex))
                continue
            ident = {k: env[k] for k in ('kind', 'key', 'kind_fp', 'input_digests', 'chain_ref')}
            if p.name != f"{env['kind']}-{sha(ident)[:24]}.json":
                probs.append(f'{p.name}: name does not match its identity')
            if provenance:
                probs += [f'{p.name}: {x}' for x in self.provenance_problems(env)]
        man = self.dir / MANIFEST
        if man.exists():
            try:
                m = json.loads(man.read_text())
            except (OSError, ValueError):
                m = {}
            if m.get('files') != self.record_files() or m.get('n') != len(m.get('files', {})):
                probs.append('manifest does not list exactly the stored records')
        elif require_manifest:
            probs.append('manifest missing')
        return probs


# ── current records / node view ───────────────────────────────────────────

def _group(env: dict[str, Any]) -> str:
    return json.dumps([env['kind'], env['key'], env['chain_ref']], sort_keys=True, default=str)


def resolved_records(envs: Iterable[dict[str, Any]], fp_of) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Records that are current: built by the current sources of their kind (``fp_of(kind)``), every input digest
    names a current record, and they are the ONLY such record of their (kind, key, chain_ref) group (two current
    records of one group are ambiguous: neither is used, never resolved by file order).  Returns digest -> envelope
    and the ambiguity problems."""
    by_digest = {V2Store.digest(e): e for e in envs}
    memo: dict[str, bool] = {}

    def candidate(dg: str) -> bool:
        if dg not in memo:
            memo[dg] = False                    # digests are content hashes: no cycles; guard anyway
            e = by_digest[dg]
            memo[dg] = e['kind_fp'] == fp_of(e['kind']) and all(v in by_digest and resolved(v) for v in e['input_digests'].values())
        return memo[dg]

    groups: dict[str, list[str]] = {}
    for dg, e in by_digest.items():
        groups.setdefault(_group(e), []).append(dg)

    def resolved(dg: str) -> bool:
        return candidate(dg) and sum(candidate(x) for x in groups[_group(by_digest[dg])]) == 1

    out = {dg: e for dg, e in by_digest.items() if resolved(dg)}
    amb = sorted({g for g, dgs in groups.items() if sum(candidate(x) for x in dgs) > 1})
    return out, [f'{len(groups[g])} records of {g} are current (ambiguous)' for g in amb]


def input_name(kind: str, key: dict[str, Any], chain_ref: str = 'evaluation') -> str:
    """Name of an upstream record in ``input_digests`` (``_contract.selection_input_digests`` uses the same form)."""
    return f"{kind}:{json.dumps(key, sort_keys=True)}" + ('' if chain_ref == 'evaluation' else f'@{chain_ref}')


class View:
    """Generator / acceptance access to the CURRENT records of a v2 store (``resolved_records``), with the read
    interface of the legacy store (``get``, ``payloads``) and a ``put`` that binds every record to its inputs.

    Every ``get`` / ``payloads`` of a kind outside ``writes`` is recorded in ``used`` (name -> digest); ``put`` without
    explicit ``input_digests`` stores all records read so far by this view as its inputs (an over-approximation:
    a record is never current while any record it was derived from is not).  ``writes``: the kinds the node itself
    produces (its resume look-ups are not inputs)."""

    def __init__(self, store: V2Store | None = None, *, writes: Iterable[str] = (), hide: Iterable[str] = ()):
        self.store = store if store is not None else V2Store()
        self.writes = frozenset(writes)
        self.hide = frozenset(hide)          # kinds never returned as current (plan-16: top-only kinds)
        self.used: dict[str, str] = {}
        self._index: dict[tuple[str, str, str], tuple[str, dict[str, Any]]] | None = None
        self.ambiguous: list[str] = []

    def _load(self) -> dict[tuple[str, str, str], tuple[str, dict[str, Any]]]:
        if self._index is None:
            current, self.ambiguous = resolved_records(self.store.records(), self.store.kind_fp)
            self._index = {(e['kind'], json.dumps(e['key'], sort_keys=True), e['chain_ref']): (dg, e) for dg, e in current.items()}
        return self._index

    def env(self, kind: str, key: dict[str, Any], chain_ref: str = 'evaluation') -> dict[str, Any] | None:
        if kind in self.hide:
            return None
        hit = self._load().get((kind, json.dumps(key, sort_keys=True), chain_ref))
        if hit is None:
            return None
        if kind not in self.writes:
            self.used[input_name(kind, key, chain_ref)] = hit[0]
        return hit[1]

    def get(self, kind: str, key: dict[str, Any], chain_ref: str = 'evaluation') -> Any | None:
        e = self.env(kind, key, chain_ref)
        return None if e is None else e['payload']

    def digest_of(self, kind: str, key: dict[str, Any], chain_ref: str = 'evaluation') -> str | None:
        hit = self._load().get((kind, json.dumps(key, sort_keys=True), chain_ref))
        return None if hit is None else hit[0]

    def envs(self, kind: str, chain_ref: str | None = 'evaluation') -> list[dict[str, Any]]:
        out = []
        if kind in self.hide:
            return out
        for (k, _, ref), (dg, e) in sorted(self._load().items()):
            if k == kind and (chain_ref is None or ref == chain_ref):
                if kind not in self.writes:
                    self.used[input_name(kind, e['key'], ref)] = dg
                out.append(e)
        return out

    def payloads(self, kind: str, chain_ref: str | None = 'evaluation') -> list[tuple[dict[str, Any], Any]]:
        return [(e['key'], e['payload']) for e in self.envs(kind, chain_ref)]

    def put(self, kind: str, key: dict[str, Any], payload: Any, *, chain_ref: str = 'evaluation',
            input_digests: dict[str, str] | None = None, workers: Iterable[dict[str, Any]] = ()) -> Path:
        dig = dict(self.used) if input_digests is None else dict(input_digests)
        path = self.store.put(kind, key, payload, input_digests=dig, chain_ref=chain_ref, workers=workers)
        env = self.store.read_path(path)
        if self._index is not None:
            self._index[(kind, json.dumps(env['key'], sort_keys=True), chain_ref)] = (V2Store.digest(env), env)
        return path


# ── locks / legacy isolation ───────────────────────────────────────────────

@contextlib.contextmanager
def v2_lock(name: str, directory: Path | str = V2_LOCK_DIR):
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    f = open(d / f'{name}.lock', 'a+')
    try:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as ex:
        f.close()
        raise RecordConflict(f'v2 writer lock {name!r} is held by another process') from ex
    try:
        yield
    finally:
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        f.close()


def legacy_busy(family: str, directory: Path | str = LEGACY_LOCK_DIR) -> list[str]:
    """Legacy writer locks of a node family (lock-file stem starting with ``family``) currently held."""
    held = []
    d = Path(directory)
    for p in sorted(d.glob(f'{family}*.lock')) if d.exists() else []:
        with open(p, 'a+') as f:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            except BlockingIOError:
                held.append(p.stem)
    return held


def guard_legacy(family: str, directory: Path | str = LEGACY_LOCK_DIR) -> None:
    held = legacy_busy(family, directory)
    if held:
        raise LegacyBusy(f'legacy writers of {family!r} still running: {held}; the v2 node does not start')


def probe_node(value: Any, store_dir: str, workers: int = 0) -> dict[str, Any]:
    """Fixture node (runs in a snapshot process): writes one 'probe' record; with ``workers`` > 0 the value is
    computed in spawn workers whose identities are attached."""
    import concurrent.futures
    import multiprocessing
    idents = []
    if workers:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as ex:
            idents = list(ex.map(_probe_worker, range(workers)))
    st = V2Store(store_dir)
    p = st.put('probe', {'value': value}, {'value': value, 'n_workers': len(idents)}, workers=idents)
    env = st.read_path(p)
    return {'path': str(p), 'snapshot_id': env['snapshot_id'], 'kind_fp': env['kind_fp']}


def _probe_worker(i: int) -> dict[str, Any]:
    from cultiv._outer import _snapshot_bootstrap as sb
    return sb.worker_identity()


def forged_worker_node(store_dir: str) -> dict[str, Any]:
    """Fixture node: a worker identity naming another snapshot must be refused by put."""
    from cultiv._outer import _snapshot_bootstrap as sb
    ident = dict(sb.worker_identity(), sid='0' * 64, env_sid='0' * 64)
    try:
        V2Store(store_dir).put('probe', {'value': 'forged-worker'}, {'v': 1}, workers=[ident])
        return {'refused': False}
    except ProvenanceError as ex:
        return {'refused': True, 'reason': str(ex)[:200]}


def tamper_after_import_node(store_dir: str, snapshot_file: str) -> dict[str, Any]:
    """Fixture node: a snapshot file changed after it was imported must make put refuse."""
    p = Path(snapshot_file)
    p.write_bytes(p.read_bytes() + b'\n# tampered\n')
    try:
        V2Store(store_dir).put('probe', {'value': 'tampered'}, {'v': 1})
        return {'refused': False}
    except ProvenanceError as ex:
        return {'refused': True, 'reason': str(ex)[:200]}


def worktree_import_node(module: str, worktree_src: str) -> dict[str, Any]:
    """Fixture node: a module that exists only in the worktree cannot be imported, even with the worktree path
    re-inserted on sys.path."""
    import importlib
    import sys
    sys.path.insert(0, worktree_src)
    try:
        importlib.import_module(module)
        return {'refused': False}
    except ImportError as ex:
        return {'refused': True, 'reason': str(ex)[:200]}


def reput_node(store_dir: str) -> dict[str, Any]:
    """Fixture node: put the identical payload of an existing record again (resume).  On an intact store this is a
    no-op; on a store whose record metadata was tampered it must be refused."""
    try:
        p = V2Store(store_dir).put('cell', {'d': 3, 'c': 0}, {'corners_present': [True, True, True, True]},
                                   input_digests={'units': 'b'})
        return {'refused': False, 'path': str(p)}
    except (ProvenanceError, RecordConflict) as ex:
        return {'refused': True, 'reason': str(ex)[:200]}


def supersede_node(store_dir: str) -> dict[str, Any]:
    """Fixture node: a cell derived from other inputs is a new record; the old one is kept and superseded."""
    st = V2Store(store_dir)
    key = {'d': 3, 'c': 0}
    p1 = st.put('cell', key, {'corners_present': [True, False, False, False]}, input_digests={'units': 'a'})
    p2 = st.put('cell', key, {'corners_present': [True, True, True, True]}, input_digests={'units': 'b'})
    cls = st.classify([('cell', key, {'units': 'b'}, 'evaluation')])
    st.write_manifest()
    return {'distinct': p1 != p2, 'paths': [str(p1), str(p2)], 'both_kept': p1.exists() and p2.exists(), 'classify': cls,
            'old_superseded': p1.name in cls['superseded'], 'new_current': p2.name in cls['current'],
            'get_new': (st.get('cell', key, input_digests={'units': 'b'}) or {}).get('payload')}
