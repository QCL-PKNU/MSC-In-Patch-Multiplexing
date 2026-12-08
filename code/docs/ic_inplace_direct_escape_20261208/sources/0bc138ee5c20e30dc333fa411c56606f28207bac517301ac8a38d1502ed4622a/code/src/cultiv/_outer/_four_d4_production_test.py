"""Actual D4 production prefix and schedule; tentative layout is diagnostic."""

import json
import hashlib
import os
from pathlib import Path
import pytest

from cultiv._outer import _metrics
from cultiv._outer import _four_d4_candidate as candidate
from cultiv._outer import _four_d4_realisation as realisation
from cultiv._outer import _four_interface as fi
from cultiv._outer import _four_seam as fs

SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def run_actual_program(tmp_path, *, local_symbols, adapter, extra=None, case=None):
    d, c, side, cand = case or (3, 0, 'W', 'g3o0kB')
    source = Path(__file__).resolve().parents[3] / f'docs/outer/d4_d{d}c{c}{side}_{cand}_distance_candidate_20261118.json'
    built = candidate.rebuild(source, d=d, c=c, side=side, cand=cand)
    realised = realisation.realise(built, full_instrument=False)
    assert realised.get('hardware', {}).get('ok'), realised
    dom = built['dom']
    context = fs.tentative_context(d, side, cand)['layout']
    report = fs.actual_instance(d, c, side, m_work=built['code'], rc=realised['rc'],
                                ba=dom['ba'], relabel=dom['relabel'], strip=built['strip'],
                                n_code=dom['n'], ctx_layout=context, k=0,
                                merge_rounds=fi.MERGE_ROUNDS, flow=True, window=False, local_symbols=local_symbols)
    report.update(scope='actual production program diagnostic in tentative spectator layout; window correspondence separate',
                  common_layout_accepted=False, production_acceptance=False, ctx_layout=context,
                  d4_round_digest=realised['digest'], local_symbols=local_symbols, memory_adapter=adapter)
    report['driver_source_sha256'] = SOURCE_SHA256
    if extra is not None:
        report.update(extra())
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    name = f'd4_d{d}c{c}{side}_actual_production_program_'+adapter
    (folder / (name+'.json')).write_text(json.dumps(report, indent=2, default=str)+'\n')
    problems = [] if report.get('program_flow', {}).get('ok') else [f'actual production program not certified: {report.get("status")}: {report.get("reason")}']
    _metrics.record('four_d4_actual_production_mismatch_count', f'd4_d{d}c{c}{side}_actual_production_program', problems, report)
    return report


@pytest.mark.parametrize('local_symbols', [False, True])
def test_actual_c0w_d4_production_program(tmp_path, local_symbols):
    run_actual_program(tmp_path, local_symbols=local_symbols, adapter='local' if local_symbols else 'original')


def test_actual_c0w_cached_production_program(tmp_path, monkeypatch):
    import faulthandler
    from cultiv._outer import _four_d4_memory as memory
    build = memory.factory(fs.neighbour_memory, cache_rounds=True)
    memories = []
    def tracked(*args, **kwargs):
        result = build(*args, **kwargs)
        memories.append(result[0])
        return result
    monkeypatch.setattr(fs, 'neighbour_memory', tracked)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    with (folder / 'd4_production_phase_stacks.log').open('w') as log:
        faulthandler.dump_traceback_later(120, repeat=True, file=log)
        try:
            run_actual_program(tmp_path, local_symbols=True, adapter='cached',
                extra=lambda: {'memory_reuse': [{'cache_hits': m.cache_hits, 'rebases': m.rebases,
                                                'rounds_done': m.rounds_done, 'record_origin': m.record_origin} for m in memories]})
        finally:
            faulthandler.cancel_dump_traceback_later()


def test_d4_neighbour_local_symbol_equivalence():
    from cultiv._outer._four_seam_test import _memory_run
    context = fs.tentative_context(3, 'W', 'g3o0kB')['layout']
    for side, cand in sorted(context.items()):
        neighbour = fs.layout_neighbour(3, side, cand)
        assert neighbour['status'] == 'valid'
        a = _memory_run(neighbour['n'], side, False)
        b = _memory_run(neighbour['n'], side, True)
        assert a == b, side


def test_actual_c0w_computational_adapters(tmp_path, monkeypatch):
    run_computational_adapters(tmp_path, monkeypatch)


def test_actual_c0w_factorized_production_program(tmp_path, monkeypatch):
    run_computational_adapters(tmp_path, monkeypatch, factorized=True, verified_prefix=True)


def run_computational_adapters(tmp_path, monkeypatch, *, factorized=False, verified_prefix=False, case=None):
    from cultiv._outer import _four_d4_memory as memory
    from cultiv._outer import _four_d4_prefix as prefix
    from cultiv._outer import _four_d4_flow as flows
    from cultiv._outer import _four_d4_factor as factor
    from cultiv._outer import _four_d4_prefix_cache as prefix_cache
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    monkeypatch.setattr(fs, 'neighbour_memory', memory.factory(fs.neighbour_memory, cache_rounds=True, unbounded_symbols=True))
    snapshots = []
    def snapshot(circuit):
        fs._progress('exact_snapshot:start', n=circuit.num_qubits, records=circuit.num_measurements)
        label = f'actual_snapshot_{len(snapshots)}'
        (folder / (label+'.stim')).write_text(str(circuit))
        result = (factor.flow_space if factorized else flows.flow_space)(circuit)
        summary = {k: v for k, v in result.items() if k not in ('flows', 'stim_flows')}
        summary['circuit_sha256'] = hashlib.sha256(str(circuit).encode()).hexdigest()
        (folder / (label+'.json')).write_text(json.dumps(summary, indent=2)+'\n')
        snapshots.append(summary)
        fs._progress('exact_snapshot:done', status=result['status'])
        return result
    def contract(d, c, circuit, gmap, key2idx, *, b_prep, **kwargs):
        pre = prefix.cut_layers(circuit, b_prep)
        (folder / 'actual_prefix.stim').write_text(str(pre))
        rels = fs.prefix_relations(d, c, fs.connected_to_master(d, c, gmap), key2idx)
        (folder / 'actual_prefix_relations.json').write_text(json.dumps(
            [dict(r, records=hex(r['records'])) for r in rels], indent=2)+'\n')
        fs._progress('prefix_saved', n=pre.num_qubits, records=pre.num_measurements, relations=len(rels))
        result = None
        if verified_prefix and kwargs.get('snapshot', True) and pre.num_qubits <= kwargs.get('max_snapshot_qubits', 4000):
            result = prefix_cache.lookup(pre, rels)
            fs._progress('verified_prefix_cache', hit=result is not None)
        if result is None:
            result = prefix.prefix_contract(d, c, circuit, gmap, key2idx, b_prep=b_prep, **kwargs)
        (folder / 'actual_prefix_contract.json').write_text(json.dumps(result, indent=2)+'\n')
        return result
    monkeypatch.setattr(fs, 'flow_space', snapshot)
    monkeypatch.setattr(fs, 'verify_prefix_relations', flows.verify_prefix_relations)
    monkeypatch.setattr(fs, 'prefix_contract', contract)
    # Phase messages remain enabled. A prior diagnostic process terminated
    # with SIGSEGV while a timed traceback was being dumped; preserve that
    # result and retry without the optional asynchronous stack sampler.
    return run_actual_program(tmp_path, local_symbols=True, case=case,
        adapter='factorized_cached_prefix' if factorized else 'exact_adapters',
        extra=lambda: {'computational_adapter_sources': {Path(m.__file__).name: m.SOURCE_SHA256
                                                         for m in (memory, prefix, flows, factor, prefix_cache)},
                       'source_binding': 'module_import', 'snapshots': snapshots})
