"""Generator nodes of the internal IC statistical follow-up (plan-04 S1, S5-S8); run only through
``./collab.sh check pytest-packing --target code/src/cultiv/_ic_internal_stats_run_test.py::<node>``.

* ``test_restore_snapshot``: byte restoration of the 47 = 8 internal + 39 outer files of 093014be.
* ``test_preregister``: preconditions, streams, fingerprints (certified baseline) and the pre-registration,
  before any generation.
* ``test_pilot``: namespace-1 pilot (p = 1e-3, 10240 shots per stream, not aggregated) with timings.
* ``test_generate[d<d>-p<p>-s<seed>]``: one analysis cell (5 streams x 10 batches x 10240 shots), resumable,
  immutable.
* ``test_zero_control[d<d>]``: p = 0 control on the strip streams.
* ``test_provenance``: attestation of the current module / sampling source / environment / configuration by a full
  byte replay of every approved batch (provenance.json, append-only).
* ``test_aggregate``: aggregate.json, summary.tsv, tables.md, SVGs and README from the verified approved raw data.
Each node writes a progress report (stage, shots by category, elapsed seconds) next to the metrics file.
"""

import json
import os
import time
from pathlib import Path

import pytest

from cultiv import _ic_internal_stats as st


def _report(name: str, payload: dict) -> None:
    path = os.environ.get('COLLAB_METRICS_FILE')
    if path:
        Path(path).with_name(f'ic_stats_{name}_report.json').write_text(json.dumps(payload, indent=1, default=str) + '\n')


def test_restore_snapshot():
    t0 = time.time()
    rep = st.restore_snapshot()
    probs = st.restoration_mismatches()
    _report('restore', {'stage': 'M1 restoration', **rep, 'problems': probs, 'seconds': round(time.time() - t0, 1)})
    assert not probs, probs[:10]


def test_preregister():
    t0 = time.time()
    rep = st.register()
    _report('preregister', {'stage': 'M5 pre-registration', **rep, 'seconds': round(time.time() - t0, 1)})
    assert not st.verify_preregistration_file()


def test_pilot():
    t0 = time.time()
    before = dict(st.SHOT_LEDGER)
    out = {}
    for d in st.DCOLORS:
        doc = st.generate(st.STORE, 'pilot', d)
        per_stream = {}
        for r in doc['batches']:
            per_stream[r['stream']] = r['seconds']
        out[d] = {'generation': doc['generation'], 'shots': doc['shots_total'], 'seconds_per_stream_batch': per_stream}
    est = 0.0
    for d in st.DCOLORS:
        est += sum(out[d]['seconds_per_stream_batch'].values()) * st.N_BATCHES * len(st.SEEDS) * len(st.NOISES)
    _report('pilot', {'stage': 'M6 pilot', 'pilot': out, 'stored_pilot_shots': sum(v['shots'] for v in out.values()),
                      'circuit_shots_this_run': st.ledger_delta(before),
                      'estimated_analysis_seconds_at_pilot_rate': round(est, 1), 'seconds': round(time.time() - t0, 1)})


CELLS = [(d, pi, s) for d in st.DCOLORS for pi in range(len(st.NOISES)) for s in st.SEEDS]


@pytest.mark.parametrize('d,pi,seed', CELLS, ids=[f'd{d}-p{st.NOISES[pi]}-s{s}' for d, pi, s in CELLS])
def test_generate(d, pi, seed):
    t0 = time.time()
    before = dict(st.SHOT_LEDGER)
    doc = st.generate(st.STORE, 'analysis', d, pi, seed)
    _report(f'generate_d{d}_p{pi}_s{seed}', {'stage': 'M7 generation', 'generation': doc['generation'],
                                             'stored_shots': doc['shots_total'], 'circuit_shots_this_run': st.ledger_delta(before),
                                             'batch_seconds_total': doc['seconds'], 'seconds': round(time.time() - t0, 1)})
    assert doc['shots_total'] == len(st.STREAMS) * st.N_BATCHES * st.BATCH_SHOTS


@pytest.mark.parametrize('d', st.DCOLORS, ids=[f'd{d}' for d in st.DCOLORS])
def test_zero_control(d):
    t0 = time.time()
    before = dict(st.SHOT_LEDGER)
    payload = st.run_zero_control(st.STORE, d)
    probs = st.zero_control_problems(st.STORE, d, payload)
    _report(f'zero_control_d{d}', {'stage': 'M7 p=0 control', 'stored_shots': payload['shots_total'],
                                   'circuit_shots_this_run': st.ledger_delta(before), 'problems': probs,
                                   'seconds': round(time.time() - t0, 1)})
    assert not probs, probs


def test_provenance():
    t0 = time.time()
    before = dict(st.SHOT_LEDGER)
    epoch = st.record_provenance(st.STORE, 'code review: execution identity, integrity and provenance attestation')
    _report('provenance', {'stage': 'provenance attestation', 'epoch': epoch, 'circuit_shots': st.ledger_delta(before),
                           'seconds': round(time.time() - t0, 1)})
    assert not st.provenance_problems(st.STORE)


def test_aggregate():
    t0 = time.time()
    before = dict(st.SHOT_LEDGER)
    agg = st.write_outputs()
    _report('aggregate', {'stage': 'M8 aggregation', 'holm_flags': agg['holm_flags'], 'shots': agg['shots'],
                          'circuit_shots': st.ledger_delta(before), 'seconds': round(time.time() - t0, 1)})
