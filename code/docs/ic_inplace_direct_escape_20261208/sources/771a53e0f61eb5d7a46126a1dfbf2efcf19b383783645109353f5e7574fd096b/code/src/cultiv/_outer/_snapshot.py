"""R11 execution snapshots: content-addressed read-only copies of the executed sources.

A snapshot ``code/.outer_snapshots/<id>/`` holds

* ``src/``           every file of ``code/src`` except tests and ``__pycache__`` (the generator file
                     ``cultiv/_outer/_run_test.py`` is included), read-only;
* ``boot/sitecustomize.py``  installs the hash-verifying import finder in every new interpreter of the
                     snapshot (spawn workers included) when ``OUTER_SNAPSHOT_DIR`` is set;
* ``MANIFEST.json``  {relative path: sha256} of ``src/`` and ``boot/``; the id is the sha256 of the canonical
                     manifest (snapshot bytes);
* symbolic links ``assets``, ``docs``, ``.outer_locks`` to the real code root, so that paths computed from
  ``__file__`` (``parents[...]``) inside the snapshot resolve to the real artifact / lock directories.

``kind_fingerprint`` is the digest of the transitive import closure (AST, ``cultiv`` / ``gen`` / ``latte``) of a
record kind's entry modules in the snapshot plus the versions of the external libraries that closure imports:
editing a source changes exactly the kinds whose closure contains it.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import stat
import sys
from pathlib import Path
from typing import Any, Iterable

ROOTS = ('cultiv', 'gen', 'latte')
GENERATOR_FILES = ('cultiv/_outer/_run_test.py',)
LINKED = ('assets', 'docs', '.outer_locks')
EXTERNAL_LIBS = ('stim', 'pymatching', 'numpy', 'scipy', 'sinter', 'networkx')


class SnapshotError(RuntimeError):
    """A snapshot is missing, altered or not the one the process runs from."""


def code_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_root() -> Path:
    return code_root() / '.outer_snapshots'


def is_test(rel: str) -> bool:
    name = rel.rsplit('/', 1)[-1]
    return (name.endswith('_test.py') or name.startswith('test_')) and rel not in GENERATOR_FILES


def collect(src_root: Path) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    for p in sorted(src_root.rglob('*')):
        if not p.is_file() or '__pycache__' in p.parts or p.suffix in ('.pyc', '.pyo'):
            continue
        rel = p.relative_to(src_root).as_posix()
        if rel.split('/')[0] not in ROOTS or is_test(rel):
            continue
        out[rel] = p.read_bytes()
    return out


SITECUSTOMIZE = '''"""Snapshot bootstrap hook (generated): installs the hash-verifying finder when OUTER_SNAPSHOT_DIR is set."""
import os as _os
_d = _os.environ.get('OUTER_SNAPSHOT_DIR')
if _d:
    import importlib.util as _u
    import sys as _sys
    _p = _os.path.join(_d, 'src', 'cultiv', '_outer', '_snapshot_bootstrap.py')
    _spec = _u.spec_from_file_location('_outer_snapshot_boot', _p)
    _m = _u.module_from_spec(_spec)
    _sys.modules['_outer_snapshot_boot'] = _m
    _spec.loader.exec_module(_m)
    _m.install(_d)
'''


def manifest_id(manifest: dict[str, str], libs: dict[str, Any]) -> str:
    """Snapshot id: the sources AND the execution environment (interpreter + external library versions); the same
    sources under other library versions are another snapshot."""
    return hashlib.sha256(json.dumps({'files': manifest, 'libs': libs}, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def lib_versions() -> dict[str, str | None]:
    from importlib import metadata
    out: dict[str, str | None] = {'python': sys.version.split()[0]}
    for lib in EXTERNAL_LIBS:
        try:
            out[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            out[lib] = None
    return out


def create(src_root: Path | None = None, root: Path | None = None, *, real_code_root: Path | None = None,
           libs_override: dict[str, Any] | None = None) -> tuple[str, Path]:
    """Content-addressed snapshot of ``src_root`` (default ``code/src``) for the CURRENT environment; returns (id,
    directory).  An existing snapshot with the same id is verified and reused.  ``libs_override`` exists only for
    the fixture that shows a snapshot of another environment cannot run here."""
    src_root = Path(src_root or code_root() / 'src')
    root = Path(root or default_root())
    real = Path(real_code_root or src_root.parent)
    files = collect(src_root)
    files['boot/sitecustomize.py'] = SITECUSTOMIZE.encode()
    manifest = {rel: hashlib.sha256(b).hexdigest() for rel, b in files.items()}
    libs = dict(libs_override) if libs_override is not None else lib_versions()
    sid = manifest_id(manifest, libs)
    target = root / sid
    if target.exists():
        problems = verify(target)
        if problems:
            raise SnapshotError(f'snapshot {sid[:12]} exists but does not verify: {problems[:3]}')
        return sid, target
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / f'.tmp-{os.getpid()}-{sid[:12]}'
    if tmp.exists():
        _make_writable(tmp)
        shutil.rmtree(tmp)
    for rel, b in files.items():
        dst = (tmp / 'src' / rel) if not rel.startswith('boot/') else (tmp / rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b)
    (tmp / 'MANIFEST.json').write_text(json.dumps({'id': sid, 'files': manifest, 'libs': libs}, indent=1, sort_keys=True) + '\n')
    for name in LINKED:
        if (real / name).exists():
            os.symlink(str((real / name).resolve()), str(tmp / name))
    _make_readonly(tmp)
    try:
        os.rename(tmp, target)
    except OSError:
        _make_writable(tmp)
        shutil.rmtree(tmp)
        if not target.exists():
            raise
    problems = verify(target)
    if problems:
        raise SnapshotError(f'snapshot {sid[:12]} does not verify after creation: {problems[:3]}')
    return sid, target


def _make_readonly(d: Path) -> None:
    for p in sorted(d.rglob('*'), key=lambda x: -len(x.parts)):
        if p.is_symlink():
            continue
        os.chmod(p, 0o444 if p.is_file() else 0o555)
    os.chmod(d, 0o555)


def _make_writable(d: Path) -> None:
    os.chmod(d, 0o755)
    for p in d.rglob('*'):
        if not p.is_symlink():
            os.chmod(p, 0o644 if p.is_file() else 0o755)


def read_manifest(snap: Path) -> dict[str, Any]:
    return json.loads((Path(snap) / 'MANIFEST.json').read_text())


def rel_of(snap: Path, path: Path) -> str | None:
    """Manifest key of a file inside the snapshot (None if outside)."""
    snap = Path(snap).resolve()
    path = Path(path).resolve()
    for base, prefix in ((snap / 'src', ''), (snap / 'boot', 'boot/')):
        try:
            return prefix + path.relative_to(base).as_posix()
        except ValueError:
            continue
    return None


def verify(snap: Path) -> list[str]:
    """Every manifest file present with its digest, no extra file, id == digest of the manifest."""
    snap = Path(snap)
    probs = []
    try:
        man = read_manifest(snap)
    except (OSError, ValueError) as ex:
        return [f'manifest unreadable: {ex}']
    files = man.get('files', {})
    if manifest_id(files, man.get('libs', {})) != man.get('id') or snap.name != man.get('id'):
        probs.append('snapshot id differs from the manifest digest')
    for rel, h in files.items():
        p = snap / ('src/' + rel if not rel.startswith('boot/') else rel)
        if not p.is_file():
            probs.append(f'{rel}: missing')
        elif hashlib.sha256(p.read_bytes()).hexdigest() != h:
            probs.append(f'{rel}: digest differs (tampered)')
    present = {('boot/' + p.relative_to(snap / 'boot').as_posix()) if p.is_relative_to(snap / 'boot') else p.relative_to(snap / 'src').as_posix()
               for base in (snap / 'src', snap / 'boot') if base.exists() for p in base.rglob('*')
               if p.is_file() and '__pycache__' not in p.parts}
    extra = sorted(present - set(files))
    if extra:
        probs.append(f'unexpected files in the snapshot: {extra[:5]}')
    return probs


# ── kind fingerprints (transitive import closure) ─────────────────────────

def module_file(files: dict[str, str], mod: str) -> str | None:
    base = mod.replace('.', '/')
    for cand in (base + '.py', base + '/__init__.py'):
        if cand in files:
            return cand
    return None


def imports_of(source: bytes, mod: str, is_pkg: bool) -> set[str]:
    """Every imported module name (absolute or resolved relative), function-level imports included."""
    out: set[str] = set()
    tree = ast.parse(source)
    pkg = mod if is_pkg else mod.rsplit('.', 1)[0]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ''
            if node.level:
                parts = pkg.split('.')
                parts = parts[:len(parts) - node.level + 1]
                base = '.'.join(parts + ([base] if base else []))
            out.add(base)
            out |= {f'{base}.{a.name}' for a in node.names}
    return out


def closure(snap: Path, entries: Iterable[str]) -> tuple[list[str], list[str]]:
    """(snapshot files in the closure, external top-level modules) of the entry modules."""
    snap = Path(snap)
    files = read_manifest(snap)['files']
    seen_files: set[str] = set()
    external: set[str] = set()
    stack = list(entries)
    seen_mods: set[str] = set()
    while stack:
        mod = stack.pop()
        if mod in seen_mods:
            continue
        seen_mods.add(mod)
        top = mod.split('.')[0]
        if top not in ROOTS:
            if top:
                external.add(top)
            continue
        # every package __init__ on the way is executed
        parts = mod.split('.')
        for i in range(1, len(parts)):
            init = '/'.join(parts[:i]) + '/__init__.py'
            if init in files and init not in seen_files:
                seen_files.add(init)
                stack += sorted(imports_of((snap / 'src' / init).read_bytes(), '.'.join(parts[:i]), True))
        f = module_file(files, mod)
        if f is None or f in seen_files:
            continue
        seen_files.add(f)
        stack += sorted(imports_of((snap / 'src' / f).read_bytes(), mod, f.endswith('__init__.py')))
    return sorted(seen_files), sorted(external)


def kind_fingerprint(snap: Path, entries: Iterable[str], extra_files: Iterable[str] = ()) -> dict[str, Any]:
    man = read_manifest(snap)
    files, ext = closure(snap, entries)
    files = sorted(set(files) | set(extra_files))
    libs = man.get('libs', {})
    doc = {'files': {f: man['files'][f] for f in files if f in man['files']}, 'external': ext,
           'libs': {k: v for k, v in libs.items() if k == 'python' or k in ext}}
    return {'fingerprint': hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest(), 'n_files': len(doc['files']),
            'external': ext}
