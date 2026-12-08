"""Fresh P2 certificates using exact necessary syndrome projections.

Every original physical DEM mechanism contributes one projected column.
Projection and duplicate-column removal can only decrease the minimum fault
weight. Therefore a projected lower bound is valid for the unchanged model.
Upper bounds are separately explained and re-injected into the full circuit.
"""

import hashlib
import json

from cultiv._construction import _packed_certification as cert
from cultiv._construction import _pheno_window as pwin
from cultiv._outer import _four_d4_exact_bound as exact
from cultiv._outer._boundary_frame_algebra import bits


def window_distances(built, *, required=15, max_hyper=20):
    expected = set(range(built['circuit'].num_observables))
    actual = set(built['observables'])
    if not expected or actual != expected or any(type(k) is not int for k in actual):
        raise ValueError('window observable metadata coverage mismatch')
    dem = pwin._dem(built['circuit'], decompose=False)
    if dem.num_observables != built['circuit'].num_observables:
        raise ValueError('window DEM observable coverage mismatch')
    errors = pwin.dem_errors(dem)
    bases = [{b for j in bits(d['records']) for _, b in built['recmeta'][j]['pauli']} for d in built['detectors']]
    if len(bases) != dem.num_detectors:
        raise ValueError('window detector metadata coverage mismatch')
    report = {'required': required, 'n_mechanisms': len(errors), 'n_detectors': dem.num_detectors,
              'window_sha256': hashlib.sha256(str(built['circuit']).encode()).hexdigest(),
              'observables': {}, 'physical_acceptance': False,
              'scope': 'phenomenological P2 only; no production or gate-level acceptance',
              'endpoint': built['endpoint'], 'endpoint_assumption': built['endpoint_assumption']}
    for obs in sorted(built['observables']):
        row = {'status': 'unresolved', 'passes': False, 'projections': {}}
        report['observables'][obs] = row
        obs_bases = {b for j in bits(built['observables'][obs]) for _, b in built['recmeta'][j]['pauli']}
        order = sorted(('X', 'Z'), key=lambda b: b not in obs_bases)
        for basis in order:
            kept = [i for i, bs in enumerate(bases) if basis in bs]
            idx = {q: i for i, q in enumerate(kept)}
            projected = sorted({(tuple(idx[d] for d in ds if d in idx), int(obs in ls)) for ds, ls in errors})
            projected = [(ds, p) for ds, p in projected if ds or p]
            lower = exact.certify_threshold(projected, len(kept), required=required, max_hyper=max_hyper)
            lower.update(detector_projection=kept,
                         errors_sha256=hashlib.sha256(json.dumps(projected).encode()).hexdigest())
            row['projections'][basis] = lower
            if lower.get('passes'):
                row.update(L=required, status='certified_ge_required', passes=True)
                break
        graphlike = [e for e in errors if len(e[0]) <= 2]
        upper, indices = cert.bfs_distance(graphlike, dem.num_detectors, obs, all_starts=False)
        if upper is not None:
            mechanisms = pwin.explain(built, dem, [graphlike[j] for j in indices])
            verification = pwin.verify_witness(built, mechanisms, obs)
            if not verification['verified']:
                raise ValueError('P2 upper-bound witness failed full-circuit re-injection')
            row.update(U=len(mechanisms), witness=pwin.witness_json(mechanisms), witness_verified=True,
                       response=verification)
            if row.get('L', 0) > row['U']:
                raise ValueError('exact projected lower bound exceeds verified physical upper bound')
            if row['U'] < required:
                row.update(status='failed', passes=False)
            elif row.get('L') == row['U']:
                row.update(status='exact', value=row['U'])
    report['all_pass'] = bool(report['observables']) and all(r['passes'] for r in report['observables'].values())
    return report
