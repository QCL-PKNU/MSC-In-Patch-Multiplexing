"""R11 snapshot bootstrap: every generator process (and every spawn worker) runs the snapshot's code only.

``install(snapshot_dir)``

* verifies the snapshot (manifest, digests, id) and this file's own digest;
* removes the worktree source paths (``OUTER_WORKTREE_SRC``, the script directory, any path outside the snapshot
  that provides ``cultiv`` / ``gen`` / ``latte``) from ``sys.path`` and purges such modules;
* installs ``VerifiedFinder`` first on ``sys.meta_path``: a ``cultiv`` / ``gen`` / ``latte`` module is loaded only
  from ``<snapshot>/src``, only if listed in the manifest, from bytes whose sha256 equals the manifest entry
  (a worktree module or a tampered file raises ImportError);
* exports ``OUTER_SNAPSHOT_DIR`` / ``OUTER_SNAPSHOT_ID`` and puts ``<snapshot>/boot`` (sitecustomize) on
  ``PYTHONPATH`` so that spawn workers bootstrap identically.

Run a node: ``python <snapshot>/src/cultiv/_outer/_snapshot_bootstrap.py <snapshot_dir> <module>:<function> <json args>``
(``launch`` builds this command from the worktree process; the worktree process itself never writes records).
The canonical instance lives in ``sys.modules['_outer_snapshot_boot']``; ``active()`` reads it from any copy.
"""

from __future__ import annotations

import hashlib
import importlib.abc
import importlib.machinery
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOTS = ('cultiv', 'gen', 'latte')
CANONICAL = '_outer_snapshot_boot'
ACTIVE: dict[str, Any] | None = None


class BootstrapError(RuntimeError):
    pass


def actual_libs(recorded: dict[str, Any]) -> dict[str, Any]:
    """The running interpreter and installed versions of the libraries the snapshot records (queried now)."""
    from importlib import metadata
    out: dict[str, Any] = {}
    for lib in recorded:
        if lib == 'python':
            out[lib] = sys.version.split()[0]
            continue
        try:
            out[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            out[lib] = None
    return out


def active() -> dict[str, Any] | None:
    m = sys.modules.get(CANONICAL)
    return getattr(m, 'ACTIVE', None) if m is not None else None


class VerifiedLoader(importlib.machinery.SourceFileLoader):
    def __init__(self, fullname: str, path: str, digest: str):
        super().__init__(fullname, path)
        self.digest = digest

    def get_data(self, path):
        data = Path(path).read_bytes()
        if os.path.abspath(path) == os.path.abspath(self.path) and hashlib.sha256(data).hexdigest() != self.digest:
            raise ImportError(f'{self.name}: snapshot file digest differs from the manifest (tampered)')
        return data

    def path_stats(self, path):            # never use cached bytecode: always compile the verified source
        raise OSError('bytecode cache disabled for snapshot modules')


class VerifiedFinder(importlib.abc.MetaPathFinder):
    def __init__(self, src: Path, files: dict[str, str]):
        self.src = src.resolve()
        self.files = files

    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] not in ROOTS:
            return None
        search = list(path) if path else [str(self.src)]
        if any(not Path(p).resolve().is_relative_to(self.src) for p in search):
            raise ImportError(f'{fullname}: search path outside the snapshot {search[:2]}')
        spec = importlib.machinery.PathFinder.find_spec(fullname, search)
        if spec is None or spec.origin is None:
            return None
        origin = Path(spec.origin).resolve()
        if not origin.is_relative_to(self.src):
            raise ImportError(f'{fullname}: {origin} is not a snapshot module')
        rel = origin.relative_to(self.src).as_posix()
        if rel not in self.files:
            raise ImportError(f'{fullname}: {rel} is not in the snapshot manifest')
        spec.loader = VerifiedLoader(fullname, str(origin), self.files[rel])
        return spec


def _purge(src: Path) -> list[str]:
    out = []
    for name in list(sys.modules):
        if name.split('.')[0] not in ROOTS:
            continue
        f = getattr(sys.modules[name], '__file__', None)
        if f is None or not Path(f).resolve().is_relative_to(src):
            del sys.modules[name]
            out.append(name)
    return out


def install(snapshot_dir: str | os.PathLike) -> dict[str, Any]:
    global ACTIVE
    snap = Path(snapshot_dir).resolve()
    man = json.loads((snap / 'MANIFEST.json').read_text())
    files = man['files']
    sid = man['id']
    canonical = json.dumps({'files': files, 'libs': man.get('libs', {})}, sort_keys=True, separators=(',', ':')).encode()
    if hashlib.sha256(canonical).hexdigest() != sid or snap.name != sid:
        raise BootstrapError('snapshot manifest digest / directory name mismatch')
    actual = actual_libs(man.get('libs', {}))
    if actual != man.get('libs', {}):
        raise BootstrapError(f'execution environment differs from the snapshot: snapshot {man.get("libs")} actual {actual}')
    me = Path(__file__).resolve()
    rel_me = me.relative_to(snap / 'src').as_posix() if me.is_relative_to(snap / 'src') else None
    if rel_me is None or hashlib.sha256(me.read_bytes()).hexdigest() != files.get(rel_me):
        raise BootstrapError('the bootstrap module is not the snapshot copy')
    src = snap / 'src'
    tampered = [rel for rel, h in files.items()
                if hashlib.sha256((snap / ('src/' + rel if not rel.startswith('boot/') else rel)).read_bytes()).hexdigest() != h]
    if tampered:
        raise BootstrapError(f'snapshot files differ from the manifest (tampered): {tampered[:3]}')
    worktree_src = os.environ.get('OUTER_WORKTREE_SRC')
    keep = []
    for p in sys.path:
        rp = Path(p or '.').resolve()
        if worktree_src and rp == Path(worktree_src).resolve():
            continue
        if rp.is_relative_to(snap):
            continue
        if any((rp / r).exists() for r in ROOTS):
            continue                          # any other tree providing the project packages
        keep.append(p)
    sys.path[:] = [str(src), str(snap / 'boot')] + keep
    purged = _purge(src)
    sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, VerifiedFinder) and type(f).__name__ != 'VerifiedFinder']
    sys.meta_path.insert(0, VerifiedFinder(src, files))
    sys.dont_write_bytecode = True
    os.environ['OUTER_SNAPSHOT_DIR'] = str(snap)
    os.environ['OUTER_SNAPSHOT_ID'] = sid
    pp = [str(snap / 'boot')] + [x for x in os.environ.get('PYTHONPATH', '').split(os.pathsep)
                                  if x and not (worktree_src and Path(x).resolve() == Path(worktree_src).resolve())]
    os.environ['PYTHONPATH'] = os.pathsep.join(pp)
    ACTIVE = {'sid': sid, 'dir': str(snap), 'src': str(src), 'pid': os.getpid(), 'purged': purged, 'libs': man.get('libs', {})}
    sys.modules.setdefault(CANONICAL, sys.modules[__name__])
    if sys.modules[CANONICAL] is not sys.modules[__name__]:
        sys.modules[CANONICAL].ACTIVE = ACTIVE
    return ACTIVE


def loaded_violations() -> list[str]:
    """Project modules loaded from outside the snapshot, or whose file no longer matches the manifest."""
    act = active()
    if act is None:
        return ['no active snapshot']
    src = Path(act['src'])
    files = json.loads((Path(act['dir']) / 'MANIFEST.json').read_text())['files']
    out = []
    for name, m in list(sys.modules.items()):
        if name.split('.')[0] not in ROOTS:
            continue
        f = getattr(m, '__file__', None)
        if f is None:
            continue
        p = Path(f).resolve()
        if not p.is_relative_to(src):
            out.append(f'{name}: loaded from outside the snapshot ({p})')
            continue
        rel = p.relative_to(src).as_posix()
        if hashlib.sha256(p.read_bytes()).hexdigest() != files.get(rel):
            out.append(f'{name}: snapshot file changed after import')
    return out


def worker_identity() -> dict[str, Any]:
    """Identity a spawn worker returns with its result; the parent compares it with its own."""
    act = active()
    import cultiv._outer as o
    return {'sid': None if act is None else act['sid'], 'env_sid': os.environ.get('OUTER_SNAPSHOT_ID'), 'pid': os.getpid(),
            'outer_file': str(Path(o.__file__).resolve()), 'violations': loaded_violations()}


def verify_worker(ident: dict[str, Any]) -> list[str]:
    act = active()
    probs = []
    if act is None:
        return ['parent is not a snapshot process']
    if ident.get('sid') != act['sid'] or ident.get('env_sid') != act['sid']:
        probs.append(f'worker snapshot {ident.get("sid")} != parent {act["sid"]}')
    if not Path(ident.get('outer_file', '/')).is_relative_to(Path(act['src'])):
        probs.append('worker loaded cultiv._outer outside the snapshot')
    probs += [f'worker: {v}' for v in ident.get('violations', [])]
    return probs


def launch_command(snapshot_dir: Path, entry: str, args: list[Any] | dict[str, Any]) -> tuple[list[str], dict[str, str]]:
    """Command and environment of a snapshot process (built by the worktree launcher)."""
    snap = Path(snapshot_dir).resolve()
    script = snap / 'src' / 'cultiv' / '_outer' / '_snapshot_bootstrap.py'
    env = dict(os.environ)
    wt = Path(__file__).resolve().parents[2]
    env['OUTER_WORKTREE_SRC'] = str(wt)
    env['PYTHONPATH'] = os.pathsep.join([str(snap / 'boot')] + [x for x in env.get('PYTHONPATH', '').split(os.pathsep)
                                                                 if x and Path(x).resolve() != wt])
    env.pop('OUTER_SNAPSHOT_DIR', None)
    env.pop('OUTER_SNAPSHOT_ID', None)
    return [sys.executable, str(script), str(snap), entry, json.dumps(args)], env


def main(argv: list[str]) -> int:
    snap, entry, args = argv[1], argv[2], json.loads(argv[3]) if len(argv) > 3 else []
    sys.modules[CANONICAL] = sys.modules[__name__]
    install(snap)
    import importlib
    mod_name, fn_name = entry.split(':')
    fn = getattr(importlib.import_module(mod_name), fn_name)
    res = fn(**args) if isinstance(args, dict) else fn(*args)
    sys.stdout.write('OUTER_RESULT ' + json.dumps(res, default=str) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
