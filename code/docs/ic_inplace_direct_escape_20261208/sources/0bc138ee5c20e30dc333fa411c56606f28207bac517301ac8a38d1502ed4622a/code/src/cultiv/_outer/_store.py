"""R11 durable store: content-keyed atomic records, writer locks, progress log, verification.

* Records ``<kind>-<key digest>.json``: envelope {kind, key, source_fingerprint, payload, payload_sha256}.
  Written by tmp file + fsync + ``os.replace`` (atomic).  Under the same source fingerprint an existing record
  with a different payload is never overwritten (``RecordConflict``) and an identical one is a no-op (resume);
  a record of an older fingerprint is regenerated in place and is never read as current (``get``).
* ``writer_lock(name)``: non-blocking ``flock`` under ``code/.outer_locks``; a second writer is rejected
  (``LockHeld``); the kernel releases the lock when the holder dies (SIGKILL included).
* ``progress(event)``: one JSON line per event in ``code/.outer_locks/progress.jsonl`` (not an artifact).
* ``verify``: every file is a known kind with a valid envelope, its digest matches, its fingerprint is the
  current one, the manifest (if present) lists exactly the stored records with their sha256.
"""

from __future__ import annotations

import contextlib
import fcntl
import functools
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Iterable

from cultiv._outer import ARTIFACT_DIR, CODE_ROOT, LOCK_DIR

KINDS = frozenset({'freeze', 'internal_config', 'audit', 'retry', 'connection', 'policy', 'decoder', 'injection',
                   'conversions', 'cell', 'dimension', 'selection', 'p2_comparison', 'packing', 'resources', 'status'})
MANIFEST = 'manifest.json'
FINGERPRINT_SOURCES = (
    'cultiv/_decoding/_shared_qubit_sampler.py', 'cultiv/_ic_internal_packing.py', 'cultiv/_ic_packing.py',
    'cultiv/_packed_contract.py', 'cultiv/_surface_finish_resources.py')
FINGERPRINT_GLOBS = ('cultiv/_construction/*.py',)       # every construction source the draft functions import
# per-kind provenance: the outer modules a record kind is generated / judged from (plus COMMON_SOURCES and the
# external sources above).  Editing a module invalidates exactly the kinds that list it.
COMMON_SOURCES = ('__init__.py', '_store.py', '_run_test.py')
_CONN = ('_connection.py', '_retry.py', '_production.py', '_freeze.py', '_nodes.py', 'docs/outer/phi_lemma.md')
_CELLS = ('_evidence_cells.py', '_cells.py', '_production.py')
_CIRC = ('_evidence_circuit.py', '_policy.py', '_decoder.py', '_injection.py', '_production.py')
_PACK = ('_evidence_packing.py', '_packing.py', '_resources.py') + _CONN + _CELLS
KIND_SOURCES = {
    'freeze': ('_freeze.py', '_production.py'), 'internal_config': ('_freeze.py', '_production.py'),
    'audit': ('_audit.py', '_freeze.py', '_production.py', '_forks.py', '_nodes.py'),
    'retry': _CONN, 'connection': _CONN,
    'conversions': _CELLS, 'dimension': _CELLS, 'cell': _CELLS, 'selection': _CELLS, 'p2_comparison': _CELLS,
    'policy': _CIRC + ('_nodes.py',), 'decoder': _CIRC, 'injection': _CIRC + ('_audit.py', '_nodes.py'),
    'packing': _PACK, 'resources': _PACK,
}


class RecordConflict(RuntimeError):
    """A record with the same key exists with a different payload."""


class LockHeld(RuntimeError):
    """Another writer holds the lock."""


class CorruptRecord(RuntimeError):
    """A stored record fails its envelope / digest checks."""


def canonical(x: Any) -> str:
    return json.dumps(x, sort_keys=True, separators=(',', ':'), default=str)


def sha(x: Any) -> str:
    return hashlib.sha256(canonical(x).encode()).hexdigest()


GENERATOR_FILES = ('_run_test.py',)          # the generator nodes produce scientific records: part of the provenance
PROVENANCE_DOCS = ('docs/outer/phi_lemma.md',)


@functools.lru_cache(maxsize=1)
def _external_files_cached() -> tuple[tuple[str, str], ...]:
    return tuple(sorted(_external_files_now().items()))


def _external_files() -> dict[str, str]:
    """External sources are byte-frozen during a run (R0); hashed once per process."""
    return dict(_external_files_cached())


def _external_files_now() -> dict[str, str]:
    src = CODE_ROOT / 'src'
    files = {rel: hashlib.sha256((src / rel).read_bytes()).hexdigest() for rel in FINGERPRINT_SOURCES}
    for g in FINGERPRINT_GLOBS:
        for p in sorted(src.glob(g)):
            if not p.name.endswith('_test.py'):
                files[str(p.relative_to(src))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return files


def _outer_file(name: str) -> tuple[str, str]:
    if name.startswith('docs/'):
        return name, hashlib.sha256((CODE_ROOT / name).read_bytes()).hexdigest()
    p = Path(__file__).parent / name
    return f'cultiv/_outer/{name}', (hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else 'absent')


def source_fingerprint(kind: str | None = None) -> dict[str, Any]:
    """``kind`` None: every outer module, the generator file, the provenance docs and the external sources (the
    combined value names the manifest).  ``kind`` given: COMMON_SOURCES + KIND_SOURCES[kind] + external sources
    (the status kind depends on everything)."""
    pkg = Path(__file__).parent
    if kind is None or kind not in KIND_SOURCES:
        names = [p.name for p in sorted(pkg.glob('*.py')) if not p.name.endswith('_test.py') or p.name in GENERATOR_FILES]
        names += list(PROVENANCE_DOCS)
    else:
        names = sorted(set(COMMON_SOURCES) | set(KIND_SOURCES[kind]))
    files = dict(_outer_file(n) for n in names)
    files.update(_external_files())
    return {'files': files, 'combined': sha(files)}


class Store:
    """``fingerprint`` None: per-kind source fingerprints (production); a string: one fingerprint for every kind
    (fixtures)."""

    def __init__(self, directory: Path | str = ARTIFACT_DIR, fingerprint: str | dict[str, str] | None = None):
        self.dir = Path(directory)
        if isinstance(fingerprint, dict):
            self._fps = dict(fingerprint)
            self.fp = self._fps.get('*') or sha(sorted(self._fps.items()))
        elif fingerprint is not None:
            self._fps = None
            self.fp = fingerprint
        else:
            self._fps = {k: source_fingerprint(k)['combined'] for k in KINDS}
            self.fp = source_fingerprint()['combined']

    def fp_of(self, kind: str) -> str:
        return self.fp if self._fps is None else self._fps.get(kind, self.fp)

    @property
    def fingerprints(self) -> dict[str, str]:
        return dict(self._fps or {k: self.fp for k in KINDS}, **{'*': self.fp})

    def name(self, kind: str, key: dict[str, Any]) -> str:
        if kind not in KINDS:
            raise ValueError(f'unknown record kind {kind!r}')
        return f'{kind}-{sha([kind, key])[:20]}.json'

    def put(self, kind: str, key: dict[str, Any], payload: Any) -> Path:
        """Same fingerprint: identical payload -> no-op, different payload -> RecordConflict.  A record of an
        older source fingerprint is regenerated in place (atomic replace); ``verify`` reports stale ones."""
        payload = json.loads(json.dumps(payload, default=str))      # stored form (str keys, lists): digest of what is read back
        fp = self.fp_of(kind)
        env = {'kind': kind, 'key': key, 'source_fingerprint': fp, 'payload': payload, 'payload_sha256': sha(payload)}
        path = self.dir / self.name(kind, key)
        if path.exists():
            old = self.read_path(path)
            if old['source_fingerprint'] == fp:
                if old['payload_sha256'] == env['payload_sha256']:
                    return path
                raise RecordConflict(f'{path.name}: stored payload differs (never overwritten)')
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
        with open(tmp, 'w') as f:
            f.write(json.dumps(env, indent=1, sort_keys=True, default=str) + '\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        return path

    def get(self, kind: str, key: dict[str, Any], *, current_only: bool = True) -> Any | None:
        path = self.dir / self.name(kind, key)
        if not path.exists():
            return None
        env = self.read_path(path)
        return env['payload'] if (env['source_fingerprint'] == self.fp_of(kind) or not current_only) else None

    def supersede(self, kind: str) -> list[str]:
        """Removes every record of ``kind`` (only for derived summaries such as 'status' that are rebuilt from
        the other records); scientific records are never superseded this way."""
        if kind != 'status':
            raise ValueError('only derived status records can be superseded')
        removed = []
        for p in sorted(self.dir.glob(f'{kind}-*.json')):
            env = self.read_path(p)
            if env['kind'] == kind:
                p.unlink()
                removed.append(p.name)
        return removed

    def retire_development(self) -> list[str]:
        """Removes records produced by the retired development node (key stage starting with 'development');
        those records are superseded by the retry-stream certificates of the generation order."""
        removed = []
        for p in sorted(self.dir.glob('connection-*.json')):
            env = self.read_path(p)
            if str(env['key'].get('stage', '')).startswith('development'):
                p.unlink()
                removed.append(p.name)
        return removed

    def prune_stale(self) -> list[str]:
        """Removes valid records whose source fingerprint is not the current one of their kind (results of other
        source bytes are never current; the generator nodes regenerate what is still required)."""
        removed = []
        for p in sorted(self.dir.glob('*.json')):
            if p.name == MANIFEST:
                continue
            try:
                env = self.read_path(p)
            except CorruptRecord:
                continue
            if env['kind'] in KINDS and env['source_fingerprint'] != self.fp_of(env['kind']):
                p.unlink()
                removed.append(p.name)
        return removed

    def prune_orphans(self) -> list[str]:
        """Removes valid records whose file name does not match their key (superseded naming / development
        records); current records and anything that is not a valid record are never touched."""
        removed = []
        for p in sorted(self.dir.glob('*.json')):
            if p.name == MANIFEST:
                continue
            try:
                env = self.read_path(p)
            except CorruptRecord:
                continue
            if env['kind'] in KINDS and p.name != self.name(env['kind'], env['key']):
                p.unlink()
                removed.append(p.name)
        return removed

    @staticmethod
    def read_path(path: Path) -> dict[str, Any]:
        try:
            env = json.loads(path.read_text())
        except (OSError, ValueError) as ex:
            raise CorruptRecord(f'{path.name}: unreadable ({ex})') from ex
        if not isinstance(env, dict) or set(env) != {'kind', 'key', 'source_fingerprint', 'payload', 'payload_sha256'}:
            raise CorruptRecord(f'{path.name}: malformed envelope')
        if sha(env['payload']) != env['payload_sha256']:
            raise CorruptRecord(f'{path.name}: payload digest mismatch')
        return env

    def records(self) -> list[dict[str, Any]]:
        return [self.read_path(p) for p in sorted(self.dir.glob('*.json')) if p.name != MANIFEST]

    def write_manifest(self) -> Path:
        files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(self.dir.glob('*.json')) if p.name != MANIFEST}
        man = {'source_fingerprint': self.fp, 'files': files, 'n': len(files)}
        path = self.dir / MANIFEST
        tmp = path.with_name(f'.{MANIFEST}.{os.getpid()}.tmp')
        tmp.write_text(json.dumps(man, indent=1, sort_keys=True) + '\n')
        os.replace(tmp, path)
        return path

    def verify(self, *, require_manifest: bool = False) -> list[str]:
        probs = []
        if not self.dir.exists():
            return [] if not require_manifest else ['artifact directory missing']
        for p in sorted(self.dir.iterdir()):
            if p.name == MANIFEST:
                continue
            if p.suffix != '.json' or p.name.startswith('.'):
                probs.append(f'{p.name}: unexpected file (closed inventory)')
                continue
            try:
                env = self.read_path(p)
            except CorruptRecord as ex:
                probs.append(str(ex))
                continue
            if env['kind'] not in KINDS:
                probs.append(f'{p.name}: unknown kind {env["kind"]!r}')
            elif env['source_fingerprint'] != self.fp_of(env['kind']):
                probs.append(f'{p.name}: stale source fingerprint')
            elif p.name != self.name(env['kind'], env['key']):
                probs.append(f'{p.name}: name does not match its key')
        man = self.dir / MANIFEST
        if man.exists():
            m = json.loads(man.read_text())
            now = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(self.dir.glob('*.json')) if p.name != MANIFEST}
            if m.get('files') != now:
                probs.append('manifest does not list exactly the stored records')
            if m.get('source_fingerprint') != self.fp:
                probs.append('manifest fingerprint is stale')
        elif require_manifest:
            probs.append('manifest missing')
        return probs


@contextlib.contextmanager
def writer_lock(name: str, directory: Path | str = LOCK_DIR):
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    f = open(d / f'{name}.lock', 'a+')
    try:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as ex:
        f.close()
        raise LockHeld(f'writer lock {name!r} is held by another process') from ex
    try:
        f.seek(0)
        f.truncate()
        f.write(json.dumps({'pid': os.getpid(), 'since': time.time()}))
        f.flush()
        yield
    finally:
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        f.close()


def progress(event: dict[str, Any], directory: Path | str = LOCK_DIR) -> None:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    with open(d / 'progress.jsonl', 'a') as f:
        f.write(json.dumps({'t': round(time.time(), 1), **event}, default=str) + '\n')


@functools.lru_cache(maxsize=1)
def _current_snapshot() -> Path:
    import tempfile
    from cultiv._outer import _snapshot
    _, snap = _snapshot.create(root=Path(tempfile.mkdtemp(prefix='outer_current_snapshot_')))
    return snap


def current(*, writes: Iterable[str] = (), top_only: bool = False):
    """The v2 store's CURRENT records (``_provenance.View``).  In a snapshot (generator) process the kind
    fingerprints are the running snapshot's; elsewhere (acceptance tests) they are those of a content-addressed
    snapshot of the current worktree sources built in a temporary directory, and the record snapshots are verified
    under the default snapshot root.  The legacy records (``outer/legacy``) are never read.

    plan-16 (R11 xv): the top-only kinds are not current evidence; this view hides them (``get`` returns None)
    unless ``top_only`` is set by the pre-plan-16 generators themselves.  Read them with ``get_historical``."""
    from cultiv._outer import _provenance as pv
    from cultiv._outer import _snapshot
    from cultiv._outer import _snapshot_bootstrap as sb
    hide = frozenset() if top_only else pv.TOP_ONLY_KINDS
    if sb.active() is not None:
        return pv.View(pv.V2Store(), writes=writes, hide=hide)
    return pv.View(pv.V2Store(snapshot=_current_snapshot(), snapshot_root=_snapshot.default_root()), writes=writes, hide=hide)


class _FixedInputs:
    """A view whose ``put`` binds the record to the given parent digests (plan-33 A4: the common footprint's inputs
    are exactly its four current corner records; ``_four_geometry.footprint_node`` reads them as a writer kind)."""

    def __init__(self, view, digests: dict[str, str]):
        self.view, self.digests = view, dict(digests)

    def get(self, *a, **k):
        return self.view.get(*a, **k)

    def put(self, kind, key, payload, **kw):
        kw.pop('input_digests', None)
        return self.view.put(kind, key, payload, input_digests=self.digests, **kw)


def corner_digests(view, d: int) -> dict[str, str] | None:
    """{input name: digest} of the four current corner records of dcolor d (None when one is missing)."""
    from cultiv._outer import CELLS
    from cultiv._outer import _provenance as pv
    out = {}
    for dd, c in CELLS:
        if dd != d:
            continue
        dg = view.digest_of('four_patch', {'d': d, 'c': c})
        if dg is None:
            return None
        out[pv.input_name('four_patch', {'d': d, 'c': c})] = dg
    return out


def footprint_parent_problems(view, d: int) -> list[str]:
    """The current common footprint of d must name exactly the four current corner records as its inputs."""
    env = view.env('four_patch', {'d': d, 'footprint': 'common'})
    if env is None:
        return [f'd{d}: no current common footprint']
    want = corner_digests(view, d)
    if want is None:
        return [f'd{d}: a corner record is not current']
    if env['input_digests'] != want:
        return [f'd{d}: footprint parents {sorted(env["input_digests"])[:2]} differ from the four current corner records']
    return []


def linked_footprint_entry(d: int) -> dict[str, Any]:
    """Generator (plan-33 A4, ``test_four_footprint``): the common footprint of d with its inputs bound to the four
    current corner digests (``_four_geometry`` unchanged)."""
    from cultiv._outer import _four_geometry as fg
    st = current(writes={'four_patch'})
    dig = corner_digests(st, d)
    if dig is None:
        raise RuntimeError(f'd{d}: four_patch corner records not current; run test_four_patch first')
    return fg.footprint_node(_FixedInputs(st, dig), d)


class HistoricalRecord(dict):
    """Payload of a top-only (pre-plan-16) record, marked ``historical``; never four-sided evidence."""
    historical = True


class HistoricalRefused(RuntimeError):
    pass


def get_historical(kind: str, key: dict[str, Any] | None = None, chain_ref: str | None = None) -> list[HistoricalRecord]:
    """Every stored record of a top-only kind (optionally one key / chain_ref), each verified like any read
    (envelope, payload digest, name = identity, its OWN snapshot, its own closure fingerprint, workers) -- but not
    required to be current.  Each payload is returned as a ``HistoricalRecord`` with ``historical=True`` and its
    identity (``_identity``)."""
    from cultiv._outer import _provenance as pv
    from cultiv._outer import _snapshot
    if kind not in pv.TOP_ONLY_KINDS:
        raise HistoricalRefused(f'{kind!r} is not a top-only kind (historical reader)')
    st = pv.V2Store(snapshot_root=_snapshot.default_root())
    out = []
    for p in sorted(st.dir.glob(f'{kind}-*.json')) if st.dir.exists() else []:
        env = st.checked(p)
        if env['kind'] != kind or (key is not None and env['key'] != key) or (chain_ref is not None and env['chain_ref'] != chain_ref):
            continue
        rec = HistoricalRecord(env['payload'] if isinstance(env['payload'], dict) else {'value': env['payload']})
        rec['historical'] = True
        rec['_identity'] = {k: env[k] for k in ('kind', 'key', 'kind_fp', 'input_digests', 'chain_ref', 'snapshot_id')}
        out.append(rec)
    return out


def require_four_evidence(x: Any, what: str = 'record') -> Any:
    """Four-sided judgement paths call this on every input: a historical record is refused (never a certificate,
    never an impossibility)."""
    if isinstance(x, HistoricalRecord) or (isinstance(x, dict) and x.get('historical') is True):
        raise HistoricalRefused(f'{what}: a historical (top-only) record is not four-sided evidence')
    return x


def payloads(store: Store, kind: str, *, current_only: bool = True) -> Iterable[tuple[dict[str, Any], Any]]:
    if hasattr(store, 'envs'):                    # v2 view: current records only
        yield from store.payloads(kind)
        return
    for env in store.records():
        if env['kind'] == kind and (env['source_fingerprint'] == store.fp_of(kind) or not current_only):
            yield env['key'], env['payload']
