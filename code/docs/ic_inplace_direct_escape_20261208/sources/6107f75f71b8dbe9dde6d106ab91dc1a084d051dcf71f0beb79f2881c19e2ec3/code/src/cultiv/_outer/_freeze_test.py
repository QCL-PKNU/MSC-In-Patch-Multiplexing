"""R0 / R1 acceptance (shots = 4, seed = 0).

* ``outer_baseline_preservation_mismatch_count``: the freeze record digests equal the current bytes, the three
  independent records agree, no forbidden draft call / file name, every fork's original digest is current,
  the tracked preservation set has no ``git diff`` against the baseline (recorded in the report).
* ``outer_internal_freeze_mismatch_count``: the stored internal configuration matches the hand table and the
  reviewed internal milestone artifacts; every stored outer-attempt prefix projection is lossless.
"""

import json

from cultiv._outer import CODE_ROOT
from cultiv._outer import _freeze
from cultiv._outer import _metrics
from cultiv._outer import _store


def test_preservation():
    probs, rep = [], {}
    cur = _freeze.preservation_hashes()
    if _freeze.FREEZE_RECORD.exists():
        rec = json.loads(_freeze.FREEZE_RECORD.read_text())
        probs += _freeze.freeze_problems(rec, cur)
        rep['counts'] = rec['counts']
    else:
        probs.append('freeze record missing (run _run_test.py::test_freeze)')
    ind = _freeze.independent_record_problems(cur)
    probs += ind['problems']
    rep['independent'] = {k: v for k, v in ind.items() if k != 'problems'}
    scan = _freeze.static_scan()
    probs += [f'forbidden file name {x}' for x in scan['forbidden_file_names']] + [f'forbidden call {x}' for x in scan['forbidden_calls']]
    probs += _freeze.fork_problems()
    gd = _freeze.git_diff_against_baseline()
    rep['git_diff'] = gd
    if gd.get('available') and not gd['empty']:
        probs.append(f'git diff against the baseline is not empty: {gd["changed"][:5]}')
    _metrics.record('outer_baseline_preservation_mismatch_count', 'preservation', probs, rep)


def _internal_artifact(d: int) -> dict:
    p = CODE_ROOT / 'assets' / 'gen' / 'lifetime_cost' / 'ic_internal' / f'ic_internal_layout_d{d}.json'
    return json.loads(p.read_text())


def internal_config_problems(cfg: dict) -> list[str]:
    d = cfg['dcolor']
    probs = _freeze.configuration_problems(cfg)
    art = _internal_artifact(d)
    for row in art['ics']:
        mine = cfg['ics'].get(str(row['ic_id'])) or cfg['ics'].get(row['ic_id'])
        if mine is None:
            probs.append(f'd{d} IC{row["ic_id"]}: missing from the outer configuration')
            continue
        for k in ('active_xy', 'padding_xy'):
            if sorted(map(tuple, mine[k])) != sorted(map(tuple, row[k])):
                probs.append(f'd{d} IC{row["ic_id"]}: {k} differs from the reviewed internal artifact')
        if list(mine['bounds_uv']) != list(row['bounds_uv']):
            probs.append(f'd{d} IC{row["ic_id"]}: bounds differ from the reviewed internal artifact')
    return probs


def test_internal_freeze():
    probs, rep = [], {}
    st = _store.current()                       # stage B: current v2 records only (legacy archive never read)
    cfgs = {k['d']: p for k, p in _store.payloads(st, 'internal_config')}
    for d in (3, 5):
        if d not in cfgs:
            rep[f'd{d}'] = 'not generated (blocking in the status, not a tool mismatch)'
            continue
        probs += internal_config_problems(cfgs[d])
    # fixture: a forged configuration must be rejected
    if cfgs:
        d0 = sorted(cfgs)[0]
        forged = json.loads(json.dumps(cfgs[d0]))
        first = sorted(forged['ics'])[0]
        forged['ics'][first]['padding_xy'] = forged['ics'][first]['padding_xy'][1:]
        forged['ics'][first]['n_padding'] -= 1
        rep['forged_rejected'] = bool(internal_config_problems(forged))
        if not rep['forged_rejected']:
            probs.append('forged internal configuration not rejected')
    from cultiv._outer import CELLS
    certs = {(k['d'], k['c'], k.get('attempts', 0)): p for k, p in _store.payloads(st, 'connection')}
    for (d, c, k), p in certs.items():
        tag = f'd{d} c{c} k{k}'
        if 'prefix_projection' not in p:
            probs.append(f'{tag}: prefix projection missing')
        else:
            probs += [f'{tag}: {x}' for x in p['prefix_projection'].get('problems', [])]
            if len(p['prefix_projection'].get('rows', {})) != k + 1:
                probs.append(f'{tag}: {len(p["prefix_projection"].get("rows", {}))} attempt projections, expected {k + 1}')
        if 'padding_ledger' not in p:
            probs.append(f'{tag}: padding ledger missing')
        else:
            probs += [f'{tag}: padding {x}' for x in p['padding_ledger'].get('violations', [])]
        if not all(r.get('equal') for r in p.get('prefix_projection', {}).get('rows', {}).values()):
            probs.append(f'{tag}: an attempt prefix does not project losslessly onto the frozen prefix')
        if k == 0:
            # noisy projection (noise channels, flip arguments and annotations kept) is a required gate as well
            npp = p.get('noisy_prefix_projection')
            if npp is None:
                probs.append(f'{tag}: noisy prefix projection missing')
            elif not npp.get('equal') or npp.get('problems') or npp.get('padding_ops_before_b_open'):
                probs.append(f'{tag}: noisy prefix projection differs ({(npp.get("problems") or [])[:2]})')
    probs += [f'd{d} c{c} k{k}: outer stream (projection / padding ledger) missing' for d, c in CELLS for k in range(7)
              if (d, c, k) not in certs]
    rep['n_projection_records'] = len(certs)
    _metrics.record('outer_internal_freeze_mismatch_count', 'internal_freeze', probs, rep)
