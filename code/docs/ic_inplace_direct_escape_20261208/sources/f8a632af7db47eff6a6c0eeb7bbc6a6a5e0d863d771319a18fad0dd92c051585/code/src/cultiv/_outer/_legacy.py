"""S7 legacy archive (R11): the records written by the pre-v2 generator (``_store.Store``, content-keyed files at
the top of ``outer/``) are moved, byte for byte, to ``outer/legacy/<archive id>/`` with an ``index.json``.

* Started only when no legacy writer lock is held (``_provenance.guard_legacy``: every lock file directly under
  ``code/.outer_locks``); a running legacy check is never stopped, duplicated or overtaken.
* Each file is moved with ``os.rename`` (same file system, atomic per file) into ``legacy/.pending/``; the index
  lists every file with its sha256 and size, the label ``provenance_unverified_legacy`` and the reason; the
  pending directory is then renamed to the archive id (sha256 of the file map).  An interrupted archive resumes
  from ``.pending``.  Nothing is deleted or rewritten.
* The v2 store reads only ``outer/v2`` (``_provenance.V2Store``): an archived record is never evidence.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from cultiv._outer import ARTIFACT_DIR, LOCK_DIR

LEGACY_DIR = ARTIFACT_DIR / 'legacy'
LABEL = 'provenance_unverified_legacy'
REASON = ('written by the pre-v2 generator (worktree process, per-kind source fingerprint taken when the Store was '
          'built); not bound to an execution snapshot; never read as v2 evidence')


def top_level_records(root: Path = ARTIFACT_DIR) -> list[Path]:
    return sorted(p for p in Path(root).iterdir() if p.is_file()) if Path(root).exists() else []


def archive(root: Path = ARTIFACT_DIR, lock_dir: Path = LOCK_DIR) -> dict[str, Any]:
    from cultiv._outer import _provenance as pv
    pv.guard_legacy('', lock_dir)
    root = Path(root)
    legacy = root / 'legacy'
    pending = legacy / '.pending'
    files = top_level_records(root)
    if not files and not pending.exists():
        done = sorted(p.name for p in legacy.iterdir() if p.is_dir()) if legacy.exists() else []
        return {'archived': 0, 'archives': done}
    pending.mkdir(parents=True, exist_ok=True)
    for p in files:
        os.rename(p, pending / p.name)
    index_files = {p.name: {'sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'bytes': p.stat().st_size}
                   for p in sorted(pending.iterdir()) if p.is_file() and p.name != 'index.json'}
    aid = hashlib.sha256(json.dumps({k: v['sha256'] for k, v in index_files.items()}, sort_keys=True).encode()).hexdigest()[:24]
    index = {'label': LABEL, 'reason': REASON, 'archive_id': aid, 'n_files': len(index_files), 'files': index_files}
    (pending / 'index.json').write_text(json.dumps(index, indent=1, sort_keys=True) + '\n')
    target = legacy / aid
    if target.exists():
        raise RuntimeError(f'legacy archive {aid} exists already; pending files kept in {pending}')
    os.rename(pending, target)
    return {'archived': len(index_files), 'archive_id': aid, 'path': str(target)}


def verify(legacy: Path = LEGACY_DIR) -> list[str]:
    """Every archive's files have their indexed digests and nothing else is present."""
    probs = []
    if not Path(legacy).exists():
        return probs
    for a in sorted(Path(legacy).iterdir()):
        if a.name == '.pending':
            probs.append('an interrupted archive (.pending) exists')
            continue
        try:
            idx = json.loads((a / 'index.json').read_text())
        except (OSError, ValueError):
            probs.append(f'{a.name}: index unreadable')
            continue
        if idx.get('label') != LABEL:
            probs.append(f'{a.name}: label is not {LABEL}')
        present = {p.name for p in a.iterdir() if p.name != 'index.json'}
        if present != set(idx.get('files', {})):
            probs.append(f'{a.name}: files differ from the index')
        for name, row in idx.get('files', {}).items():
            p = a / name
            if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() != row['sha256']:
                probs.append(f'{a.name}/{name}: digest differs from the index')
    return probs
