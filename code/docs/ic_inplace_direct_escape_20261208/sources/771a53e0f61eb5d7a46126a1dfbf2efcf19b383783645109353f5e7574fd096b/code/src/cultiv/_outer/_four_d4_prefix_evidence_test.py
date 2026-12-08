import copy
import hashlib
import json

import pytest
import stim

from cultiv._outer import REPO_ROOT
from cultiv._outer._four_d4_prefix_evidence import verified_prefix_evidence


@pytest.mark.parametrize('case,check,digest', [
    ('d3c1N', '20261118-182702-448379', 'e85d01d604b9f58c246e7ab03df6f879d99b8afc536710b5484b896931773d3f'),
    ('d3c2N', '20261118-150524-414121', '6c9b64441122873f737f64c5f68e940a0c825fa186049e92170b1820c92c0b72'),
    ('d3c3S', '20261118-145014-775137', '5292e31b763c72ab8b72d8688c21160261d3f2025bdccb8fa232ac3e753659ee'),
])
def test_actual_prefix_evidence_rejects_changed_inputs_and_incomplete_proof(tmp_path, case, check, digest):
    origin = REPO_ROOT/f'.collab/checks/{check}/pytest-outer-diagnostic'
    prefix = stim.Circuit((origin/'actual_prefix.stim').read_text())
    relations = [dict(r, records=int(r['records'], 16))
                 for r in json.loads((origin/'actual_prefix_relations.json').read_text())]
    path = REPO_ROOT/f'code/docs/outer/d4_{case}_actual_prefix_certificate_20261118.json'
    proof = verified_prefix_evidence(prefix, relations, certificate=path, sha256=digest)
    with pytest.raises(ValueError, match='pin differs'):
        verified_prefix_evidence(prefix, relations, certificate=path, sha256='0'*64)
    altered = prefix.copy()
    altered.append('X', [0])
    with pytest.raises(ValueError, match='inputs differ'):
        verified_prefix_evidence(altered, relations, certificate=path, sha256=digest)
    altered_relations = copy.deepcopy(relations)
    altered_relations[0]['b'] ^= 1
    with pytest.raises(ValueError, match='inputs differ'):
        verified_prefix_evidence(prefix, altered_relations, certificate=path, sha256=digest)
    for part, key, value in [('contract', 'snapshot_mismatch', [0]),
                             ('contract', 'failed', [0]),
                             ('snapshot', 'status', 'incomplete')]:
        bad = copy.deepcopy(proof)
        bad[part][key] = value
        candidate = tmp_path/'incomplete.json'
        candidate.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match='incomplete or inconsistent'):
            verified_prefix_evidence(prefix, relations, certificate=candidate,
                sha256=hashlib.sha256(candidate.read_bytes()).hexdigest())
