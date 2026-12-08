"""Surface-finish artifact generators (plan-26 R6; one node per artifact; part of the source fingerprint).

Order (one check call may carry several ``--target`` nodes):
``::test_contract`` -> ``::test_cell[d*-c*]`` (8) -> ``::test_bundle[d*]`` (2, needs the cells) ->
``::test_circuit[d*-c*]`` (8) -> ``::test_fixtures`` -> ``::test_manifest``.  Node seconds are recorded
(``surface_finish_generation_seconds.json`` next to ``COLLAB_METRICS_FILE``); they are never a failure
condition.  Non-scientific progress lines (node start / done, bundle units completed, elapsed seconds, source
fingerprint) go to ``surface_finish_progress.jsonl`` next to ``COLLAB_METRICS_FILE``, never into SF_DIR.
"""

import json
import os
import time
from pathlib import Path

import pytest

from cultiv import _packed_contract as pc
from cultiv import _surface_finish_artifacts as sfa
from cultiv._construction import _surface_finish as sf


def contract_cell_digest(sg: dict) -> dict:
    return {'k_tile': sg['k_tile'], 'k_act': sg['k_act'], 'S_act_equals_S_tile': sg['S_act_equals_S_tile'], 'n_extra': sg['n_extra'],
            'generators': [{k: g.get(k) for k in ('pauli', 'input_tile_records', 'body_records', 'b', 'status')} for g in sg['generators']]}


def contract_payload() -> dict:
    from cultiv._construction import _surface_finish_circuit as sfc
    cells = {}
    for d in sf.DCOLORS:
        for c in sf.CORNERS:
            sg = sf.signed_extra_generators(d, c)
            pm = sf.production_generator_map(d, c)
            cells[f'd{d}/c{c}'] = {'input': sf.winner_input(d, c), 'signed': contract_cell_digest(sg),
                                   'signed_full': {k: v for k, v in sg.items()},
                                   'production_map': pm, 'harness_swap': sf.harness_swap_check(d, c),
                                   'H_conv': 'conversion-only Choi harness: S_act tiles + reference pair at B_prep (recorded separately from H_esc)'}
    r15 = {f'd{d}/c0': sfc.connected_r15_checks(d, 0) for d in sf.DCOLORS}
    return {'cells': cells, 'type_table': {str(c): list(pc.corner_type(c)) for c in sf.CORNERS}, 'adapter_toys': sf.signed_adapter_toys(),
            'r15_connected_path': r15, 'y_proxy': sf.Y_PROXY_LABEL}


def fixtures_payload() -> dict:
    from cultiv._construction import _surface_finish_circuit as sfc
    from cultiv._construction import _surface_finish_interface as sfi
    from cultiv._construction import _surface_finish_normalise as sfn
    from cultiv._construction import _surface_finish_output as sfo
    from cultiv._construction import _surface_finish_decode as sfd
    from cultiv import _surface_finish_resources as sfr
    from cultiv._construction import _common_interface as ci
    out = {'certificate': sf.certificate_fixtures(), 'adapter_toys': sf.signed_adapter_toys(), 'bundle_negatives': sf.bundle_negatives(),
           'schedule': sfc.toy_schedule_checks(), 'transfer': sfc.transfer_fixtures(),
           'chunk_verify': {f'{s}x{s}': sfc.chunk_verify_stage(ci.rect_code(0, s - 1, 0, s - 1, 'A', 'standard')) for s in (3, 5)},
           'timemap_fixtures': sfc.timemap_fixtures(), 'circuit_negatives': sfc.circuit_negative_fixtures(),
           'interface_negatives': sfi.toy_negatives(), 'interface_branches': sfi.toy_branches(),
           'timemap': sfi.toy_timemap_consistency(), 'crossing': sfi.toy_crossing_errors(),
           'normalisation': sfn.fixtures(), 'output': sfo.fixtures(), 'decode': sfd.fixtures(), 'resources': sfr.fixtures(),
           'y_reconciliation': sfc.y_reconciliation_fixtures()}
    return out


def _log_seconds(node: str, seconds: float) -> None:
    path = os.environ.get('COLLAB_METRICS_FILE')
    if not path:
        return
    p = Path(path).with_name('surface_finish_generation_seconds.json')
    try:
        rows = json.loads(p.read_text())
    except (OSError, ValueError):
        rows = {}
    rows[node] = round(seconds, 1)
    p.write_text(json.dumps(rows, indent=1) + '\n')


def _generate(name: str, node: str, payload) -> None:
    from cultiv._construction import _surface_finish_bundle as sfb
    # single writer per artifact: a concurrent generator of the same artifact fails here, before the payload
    with sfa.writer_lock(name):
        t0 = time.time()
        fp = sfa.source_fingerprint()['combined']
        done = sum(1 for n in sfa.inventory() if (sfa.SF_DIR / n).exists())
        # non-scientific progress (outside SF_DIR; never read by a judgement)
        sfb.progress('node_start', node=node, artifact=name, present_artifacts=done, total_artifacts=len(sfa.inventory()), fingerprint=fp)
        sfa.write(name, payload(), generator=node)
        _log_seconds(node, time.time() - t0)
        sfb.progress('node_done', node=node, artifact=name, seconds=round(time.time() - t0, 1), fingerprint=fp)


def test_contract():
    _generate(sfa.CONTRACT_NAME, '_surface_finish_run_test.py::test_contract', contract_payload)


@pytest.mark.parametrize('cell', [f'd{d}-c{c}' for d, c in sfa.CELLS])
def test_cell(cell):
    d, c = int(cell[1]), int(cell[-1])
    _generate(sfa.cell_name(d, c), f'_surface_finish_run_test.py::test_cell[{cell}]', lambda: sf.evaluate_cell_conversions(d, c))


@pytest.mark.parametrize('dcolor', ['d3', 'd5'])
def test_bundle(dcolor):
    from cultiv._construction import _surface_finish_bundle as sfb
    d = int(dcolor[1])
    _generate(sfa.bundle_name(d), f'_surface_finish_run_test.py::test_bundle[{dcolor}]', lambda: sfb.bundle_search(d))


@pytest.mark.parametrize('cell', [f'd{d}-c{c}' for d, c in sfa.CELLS])
def test_circuit(cell):
    from cultiv._construction import _surface_finish_circuit as sfc
    d, c = int(cell[1]), int(cell[-1])
    _generate(sfa.circuit_name(d, c), f'_surface_finish_run_test.py::test_circuit[{cell}]', lambda: sfc.cell_circuit_payload(d, c))


def test_fixtures():
    _generate(sfa.FIXTURES_NAME, '_surface_finish_run_test.py::test_fixtures', fixtures_payload)


def test_manifest():
    from cultiv._construction import _surface_finish_bundle as sfb
    for d in sf.DCOLORS:
        with sfa.writer_lock(sfa.svg_name(d)):
            sfa.write_svg(sfa.svg_name(d), sfb.render_svg(d))
    with sfa.writer_lock(sfa.MANIFEST_NAME):
        sfa.build_manifest(generator='_surface_finish_run_test.py::test_manifest')


def test_memo_equivalence_actual_geometry(monkeypatch):
    """R13 on the actual geometry (no SF_DIR write): the frozen pre-edit reference against the memoised module
    for ``normalisation_candidates(p1=False)`` (complete output) and ``legacy_comparison`` on the
    representative 15x15 targets of c1-c3 (N_T at e_v* = 0) and the largest-dimension c1 target (e = (2, 2),
    N_T at e_v* = 2), and ``default_chain`` of d3 / d5 x c1-c3 with only the normalisation module replaced
    (the intended ``unnormalised`` label change is tested separately).  Summary next to COLLAB_METRICS_FILE."""
    import sys
    import cultiv._construction as pkg
    from cultiv._construction import _surface_finish_bundle as sfb
    from cultiv._construction import _surface_finish_circuit as sfc
    from cultiv._construction import _surface_finish_interface as sfi
    from cultiv._construction import _surface_finish_normalise as sfn
    from cultiv._construction import _surface_finish_normalise_test as nt_
    ref = nt_.ref_module()
    modname = 'cultiv._construction._surface_finish_normalise'

    def with_ref(fn):
        with monkeypatch.context() as m:
            m.setattr(sfb, 'sfn', ref)
            m.setattr(pkg, '_surface_finish_normalise', ref)
            m.setitem(sys.modules, modname, ref)
            return fn()

    probs: list = []
    rows: dict = {}
    targets = [(c, (0, 0), 0) for c in (1, 2, 3)] + [(1, (2, 2), 2)]
    for c, e, ev in targets:
        label = f'c{c}/e{e[0]}{e[1]}'
        target = sf.target_rect(c, e, (0, 0))
        nt = sfi.neighbour_code(ev)
        strip = sfi.seam_region(target, nt)['sites']
        occ = sfb.occupied_sites(nt, strip)
        t0 = time.time()
        nc_ref = with_ref(lambda: sfb.normalisation_candidates(3, c, target, nt, strip, p1=False))
        lg_ref = with_ref(lambda: ref.legacy_comparison(target, occupied=occ))
        t_ref = time.time() - t0
        sfn.memo_clear()
        t0 = time.time()
        nc_memo = sfb.normalisation_candidates(3, c, target, nt, strip, p1=False)
        lg_memo = sfn.legacy_comparison(target, occupied=occ)
        t_memo = time.time() - t0
        nt_._compare(f'{label} normalisation_candidates', nc_ref, {'memo': nc_memo}, probs, hash_codes=True)
        nt_._compare(f'{label} legacy_comparison', lg_ref, {'memo': lg_memo}, probs, hash_codes=True)
        rows[label] = {'rect': list(target.rect), 'n_candidates': len(nc_ref['candidates']), 'D1_valid': nc_ref['domain']['D1_valid'],
                       'D2_distinct': nc_ref['domain']['D2_distinct'], 'seconds_ref': round(t_ref, 1), 'seconds_memo': round(t_memo, 1),
                       'memo_stats': sfn.memo_stats()}
    for d in (3, 5):
        for c in (1, 2, 3):
            dc_ref = with_ref(lambda: sfc.default_chain(d, c))
            dc_memo = sfc.default_chain(d, c)
            if dc_ref != dc_memo:
                probs.append(f'd{d}/c{c} default_chain: ref {dc_ref} != memo {dc_memo}')
            rows[f'default_chain d{d}/c{c}'] = {'ref': dc_ref, 'memo': dc_memo}
    if sys.modules[modname] is not sfn or sfb.sfn is not sfn:
        probs.append('normalisation module not restored after the reference runs')
    path = os.environ.get('COLLAB_METRICS_FILE')
    if path:
        p = Path(path)
        p.with_name('surface_finish_memo_equivalence.json').write_text(json.dumps({'problems': probs, 'rows': rows}, indent=1, default=str) + '\n')
        try:
            metrics = dict(json.loads(p.read_text()).get('metrics', {}))
        except (OSError, ValueError):
            metrics = {}
        metrics['surface_finish_normalisation_tool_mismatch_count'] = float(len(probs)) + metrics.get('surface_finish_normalisation_tool_mismatch_count', 0.0)
        p.write_text(json.dumps({'metrics': metrics, 'shots': 4, 'seed': 0}, indent=2) + '\n')
    assert not probs, probs[:10]
