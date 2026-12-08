"""Stage-0 geometry generators (plan-10 R9 step 1).

``./collab.sh check pytest --target code/src/cultiv/_patch_packing_run_test.py::test_geometry[d3]`` (and
``[d5]``) writes ``geometry_d*.json.gz`` and ``packing_layout_d*.svg``; ``::test_manifest``
writes ``packing_manifest.json`` after all other generators.  Not acceptance tests:
they fail only on tool errors / unreadable output; the numeric acceptance lives in
``_patch_packing_test.py`` and ``_packing_artifacts_test.py``.
"""

import json
import os
import time
from pathlib import Path

import pytest

from cultiv import _packing_artifacts as pa
from cultiv import _patch_packing as pp


@pytest.mark.parametrize('dcolor', [3, 5], ids=['d3', 'd5'])
def test_geometry(dcolor):
    t0 = time.monotonic()
    payload = pp.geometry_payload(dcolor)
    payload['seconds'] = round(time.monotonic() - t0, 2)
    node = f'cultiv/_patch_packing_run_test.py::test_geometry[d{dcolor}]'
    sha = pa.write(pa.geometry_name(dcolor), payload, generator=node)
    rec = payload['records'][0]
    print(f'[{node}] sha256={sha} seconds={payload["seconds"]} status={rec["execution_status"]} {rec.get("error")}')
    assert rec['execution_status'] == 'completed', rec.get('error')
    svg_sha = pa.write_svg(pa.svg_name(dcolor), pp.render_svg(rec))
    path = os.environ.get('COLLAB_METRICS_FILE')
    if path:
        out = {k: rec[k] for k in ('baseline', 'stage_identities', 'winner_types', 'table', 'oracles')}
        out['baseline'] = {k: v for k, v in out['baseline'].items() if k != 'protrusion_uv'}
        out['envelopes'] = {f: {k: v for k, v in e.items() if k != 'one_smaller_examples'} for f, e in rec['envelopes'].items()}
        out['compatibility'] = {n: {'union_inside': c['union_inside'], 'corners': c['corners'],
                                    'P_star': {k: v for k, v in c['P_star'].items() if k not in ('distances',)},
                                    'dists': {t: {k: c['P_star']['distances'][t].get(k) for k in ('status', 'value', 'stim_graphlike')}
                                              for t in 'XZ'},
                                    'xz': c['xz_flip_identity']} for n, c in rec['compatibility'].items()}
        out['sampler'] = rec.get('sampler_comparison')
        out['ic_rect'] = {k: v for k, v in rec['ic_rectangles_paper'].items() if k != 'corners'}
        out['ic_bounds'] = [c['bounds_uv'] for c in rec['ic_rectangles_paper']['corners']]
        out['svg_sha256'] = svg_sha
        out['seconds'] = payload['seconds']
        Path(path).with_name(f'patch_packing_run_report_d{dcolor}.json').write_text(json.dumps(out, indent=1, default=str) + '\n')


def test_manifest():
    manifest = pa.build_manifest(generator='cultiv/_patch_packing_run_test.py::test_manifest')
    report = pa.verify(recheck=False)
    print(f'[manifest] entries={len(manifest["entries"])} ok={report.ok} problems={report.problems[:5]}')
    assert report.ok, report.problems
