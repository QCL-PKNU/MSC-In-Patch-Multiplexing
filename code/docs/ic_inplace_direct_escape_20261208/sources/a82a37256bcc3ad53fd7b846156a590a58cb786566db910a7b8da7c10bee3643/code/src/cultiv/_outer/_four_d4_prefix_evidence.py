"""Bind a previously completed fresh-prefix check to its exact inputs."""

import hashlib
import json
from pathlib import Path


def verified_prefix_evidence(prefix, relations, *, certificate, sha256):
    raw = Path(certificate).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError('prefix evidence pin differs')
    proof = json.loads(raw)
    inputs = {'actual_prefix.stim': hashlib.sha256(str(prefix).encode()).hexdigest(),
        'actual_prefix_relations.json': hashlib.sha256((json.dumps(
            [dict(r, records=hex(r['records'])) for r in relations], indent=2)+'\n').encode()).hexdigest()}
    if inputs != proof['inputs']:
        raise ValueError('prefix evidence inputs differ')
    contract, snapshot = proof['contract'], proof['snapshot']
    if not (proof['status'] == 'actual_prefix_verified_not_production_adopted'
            and contract['status'] == 'certified' and contract['ok']
            and contract['n_relations'] == len(relations) and not contract['failed']
            and contract['n_failed'] == 0 and contract['snapshot'] == 'agree'
            and not contract['snapshot_mismatch']
            and snapshot['status'] == 'complete' and all(snapshot['paths'].values())
            and all(snapshot['completeness'].values()) and snapshot['comparison']['equal']
            and snapshot['comparison']['a_not_in_b'] == snapshot['comparison']['b_not_in_a'] == 0
            and snapshot['comparison']['sign_disagreements'] == 0
            and snapshot['n'] == prefix.num_qubits and snapshot['n_records'] == prefix.num_measurements
            and snapshot['circuit_sha256'] == inputs['actual_prefix.stim']):
        raise ValueError('prefix evidence is incomplete or inconsistent')
    return proof
