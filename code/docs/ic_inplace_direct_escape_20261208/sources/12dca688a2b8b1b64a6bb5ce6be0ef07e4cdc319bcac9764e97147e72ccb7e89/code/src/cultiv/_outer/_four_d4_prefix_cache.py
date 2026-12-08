"""Reuse only the exactly pinned, independently verified actual prefix.

Both the complete circuit and every declared relation must be byte-identical
to the two-path snapshot and frozen backward-oracle inputs. A cache miss is
not acceptance: the caller must run the full judge. This certifies no suffix.
"""

import hashlib
import json
from pathlib import Path

SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
CERTIFICATE = Path(__file__).resolve().parents[3] / 'docs/outer/d4_d3c0W_actual_prefix_certificate_20261118.json'
CERTIFICATE_SHA256 = '7278232504034a1c0ad2e43b7cf6eb7175a37a93ae62426465be04d3079ed7e1'


def lookup(prefix, relations, *, certificate=CERTIFICATE):
    raw = Path(certificate).read_bytes()
    if hashlib.sha256(raw).hexdigest() != CERTIFICATE_SHA256:
        raise ValueError('prefix certificate lacks independently verified pin')
    proof = json.loads(raw)
    inputs = {'actual_prefix.stim': hashlib.sha256(str(prefix).encode()).hexdigest(),
              'actual_prefix_relations.json': hashlib.sha256((json.dumps(
                  [dict(r, records=hex(r['records'])) for r in relations], indent=2)+'\n').encode()).hexdigest()}
    backward, snapshot = proof['backward'], proof['snapshot']
    if inputs != backward['inputs'] or inputs != snapshot['inputs']:
        return None
    if not (proof['status'] == 'prefix_verified_not_production_adopted'
            and backward['checked'] == backward['n_relations'] == len(relations)
            and not backward['failed'] and all(r['ok'] and not r['n_failed'] for r in backward['batches'])
            and sum(r['n_relations'] for r in backward['batches']) == len(relations)
            and snapshot['status'] == 'complete' and all(snapshot['completeness'].values())
            and snapshot['relation_membership'] == {'checked': len(relations), 'failed': []}
            and snapshot['n'] == prefix.num_qubits and snapshot['n_records'] == prefix.num_measurements):
        raise ValueError('pinned prefix certificate is inconsistent')
    return {'ok': True, 'status': 'certified', 'reason': None, 'n_relations': len(relations),
            'failed': [], 'n_failed': 0, 'snapshot': 'agree', 'snapshot_mismatch': []}
