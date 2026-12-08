"""R7 decoder acceptance: ``outer_decoder_ledger_mismatch_count``.

Tool part: ledger 1:1 with the DEM mechanisms, independent brute-force / graph oracle agreement (toy, through the
actual-cell P-keep path), forgeries rejected (row deleted, probability changed, completeness from a count,
scientific errors relabelled as tool failures, a flipped decoder prediction).

Evidence part, per cell: the stored ledger is re-derived from the ORIGINAL flattened DEM of the rebuilt harnessed
production circuit (row digest and key hash), corresponds 1:1 (XOR-merged per key) with the P-keep mechanisms,
the stored P-keep ledger is re-verified independently (every certificate on the stored G_load), G_read was
audited, decoder_available equals its re-derivation, and the single-mechanism record has no oracle mismatch.
The logical_error count is a scientific record and is never asserted; a missing record is counted.
"""

from cultiv._outer import CELLS
from cultiv._outer import _decoder
from cultiv._outer import _evidence_circuit as ec
from cultiv._outer import _metrics
from cultiv._outer import _store


def _rebuilt_dem(d: int, c: int, chain):
    from cultiv._construction import _surface_finish_circuit as sfc
    h = sfc.build_production(d, c, chain, harness=True, noise=True)
    return h['circuit'].detector_error_model(allow_gauge_detectors=False)


def test_decoder():
    from cultiv._construction import _surface_finish_decode as sfd
    fx = _decoder.fixtures()
    probs = []
    if not fx['ledger_ok']:
        probs.append('toy ledger differs from its DEM')
    if fx['oracle_mismatch']:
        probs.append(f'{fx["oracle_mismatch"]} single-mechanism classifications differ from the independent oracle')
    if not fx['cell_path_oracle_exercised']:
        probs.append('graph oracle not exercised on the toy')
    probs += [f'decoder forgery {k} not rejected' for k in fx['misses']]
    st = _store.current()
    stored = {(k['d'], k['c']): row for k, row in _store.payloads(st, 'decoder')}
    rep = {}
    for (d, c), row in stored.items():
        for f in ('ledger', 'dem_keys_sha256', 'g_read_verified', 'decoder_available', 'oracle_mismatch', 'pkeep_ledger', 'audit'):
            if f not in row:
                probs.append(f'd{d} c{c}: decoder record lacks {f}')
        if 'pkeep_ledger' not in row:
            continue
        if row['pkeep_ledger'] is None:
            # the cell's DEM could not be built (reason recorded by the decoder audit): decoder unavailable is a
            # result of the cell, reported by the R7 status; without the reason it is missing evidence
            reason = str((row.get('audit') or {}).get('reason', ''))
            if row.get('decoder_available') or not reason.startswith('DEM'):
                probs.append(f'd{d} c{c}: P-keep ledger missing without a recorded DEM failure')
            rep[f'd{d}c{c}'] = {'decoder_available': False, 'reason': reason[:160]}
            continue
        orig = row['ledger'].get('original_dem', {})
        chain = st.get('policy', {'d': d, 'c': c})
        chain = None if chain is None else chain.get('chain')
        if chain is None:
            probs.append(f'd{d} c{c}: chain of the decoder record unknown (policy record missing)')
        else:
            led = _decoder.ledger(_rebuilt_dem(d, c, chain))
            if led['dem_keys_sha256'] != orig.get('dem_keys_sha256') or _store.sha(led['rows']) != orig.get('rows_sha256'):
                probs.append(f'd{d} c{c}: stored original-DEM ledger differs from the rebuilt DEM')
        if not orig.get('ok'):
            probs.append(f'd{d} c{c}: original DEM ledger does not correspond 1:1 to the P-keep mechanisms')
        n_full = (row['audit'].get('provenance') or {}).get('n_full')
        packed = row.get('pkeep_ledger')
        led_pk = ec.unpack_ledger(packed) if isinstance(packed, dict) and 'zlib_b64' in packed else None
        if led_pk is None:
            probs.append(f'd{d} c{c}: stored P-keep ledger missing or its digest does not match')
            continue
        rec = sfd.verify_ledger(led_pk, expected_n=n_full)
        if _store.sha(rec) != _store.sha(row.get('ledger_recomputed')):
            probs.append(f'd{d} c{c}: independent ledger re-verification differs from the stored one')
        if sfd.pkeep_available(row['audit'], rec) != row.get('decoder_available'):
            probs.append(f'd{d} c{c}: decoder_available differs from its re-derivation')
        if row.get('oracle_mismatch'):
            probs.append(f'd{d} c{c}: oracle mismatch {row["oracle_mismatch"]}')
        sm = row.get('single_mechanism') or {}
        if sm.get('decoded') and sum(sm['counts'].values()) != sm.get('n_mechanisms'):
            probs.append(f'd{d} c{c}: single-mechanism classes do not cover every mechanism')
        rep[f'd{d}c{c}'] = {'decoder_available': row.get('decoder_available'), 'single_mechanism_counts': sm.get('counts'),
                            'oracle': sm.get('oracle', {}).get('agree'), 'U': (row['audit'].get('pkeep') or {}).get('U')}
    probs += [f'd{d} c{c}: actual decoder ledger missing' for d, c in CELLS if (d, c) not in stored]
    _metrics.record('outer_decoder_ledger_mismatch_count', 'decoder', probs,
                    {'toy_counts': fx['counts'], 'negatives': fx['negatives'], 'n_stored': len(stored), 'cells': rep})
