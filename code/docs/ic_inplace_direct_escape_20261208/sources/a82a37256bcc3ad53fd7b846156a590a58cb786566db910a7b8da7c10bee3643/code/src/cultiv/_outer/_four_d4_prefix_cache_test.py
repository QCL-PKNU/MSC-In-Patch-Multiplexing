import copy
import json
import pytest
import stim

from cultiv._outer import REPO_ROOT
from cultiv._outer import _four_d4_prefix_cache as cache


def test_verified_prefix_cache_binds_circuit_relations_and_proof(tmp_path):
    origin = REPO_ROOT / '.collab/checks/20261118-124335-342246/pytest-outer-diagnostic'
    circuit = stim.Circuit((origin / 'actual_prefix.stim').read_text())
    relations = [dict(r, records=int(r['records'], 16)) for r in json.loads((origin / 'actual_prefix_relations.json').read_text())]
    assert cache.lookup(circuit, relations)['ok']
    changed = circuit.copy(); changed.append('X', [0])
    assert cache.lookup(changed, relations) is None
    for field in ('records', 'b'):
        changed = copy.deepcopy(relations)
        changed[0][field] ^= 1
        assert cache.lookup(circuit, changed) is None
    assert cache.lookup(circuit, relations[:-1]) is None
    changed = json.loads(cache.CERTIFICATE.read_text())
    changed['snapshot']['comparison']['rank_a'] += 1
    forged = tmp_path / 'rehashed_prefix.json'
    forged.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='verified pin'):
        cache.lookup(circuit, relations, certificate=forged)
