"""Freeze the pre-fix circuits and sources before changing detector bookkeeping."""
import hashlib
import json
from pathlib import Path

import pytest

from cultiv.direct_graft_escape import make_direct_graft_escape

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'code/docs/escape_postselection_fix_20261125/baseline'
SOURCES = (
    'code/src/cultiv/_construction/_anchored_graft.py',
    'code/src/cultiv/_construction/_anchored_matchable.py',
    'code/src/cultiv/_construction/_staged_three_boundary.py',
    'code/src/cultiv/direct_graft_escape.py',
)


def retain(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.read_bytes() == data
    else:
        with path.open('xb') as f:
            f.write(data)


def test_freeze_sources():
    manifest = {}
    for name in SOURCES:
        data = (ROOT / name).read_bytes()
        retain(DEST / (name + '.txt'), data)
        manifest[name] = hashlib.sha256(data).hexdigest()
    retain(DEST/'source_hashes.json', (json.dumps(manifest, indent=2)+'\n').encode())


@pytest.mark.parametrize('D', [15,19,23])
@pytest.mark.parametrize('kind', ['corner','edge','interior'])
def test_freeze_circuits(D, kind):
    old = json.loads((ROOT/'code/docs/current_escape_audit_20261125.json').read_text())
    records = []
    for turn in range(4):
        e = make_direct_graft_escape(kind=kind, dsurface=D, quarter_turns=turn)
        data = str(e.circuit).encode()
        sha = hashlib.sha256(data).hexdigest()
        prior = next(r for r in old['structures'] if (r['D'],r['kind'],r['turn']) == (D,kind,turn))
        assert sha == prior['circuit_sha256']
        if turn == 0:
            retain(DEST/f'{kind}_D{D}.stim', data)
        records.append(dict(D=D,kind=kind,turn=turn,circuit_sha256=sha))
    retain(DEST/f'{kind}_D{D}.json', (json.dumps(records,indent=2)+'\n').encode())
