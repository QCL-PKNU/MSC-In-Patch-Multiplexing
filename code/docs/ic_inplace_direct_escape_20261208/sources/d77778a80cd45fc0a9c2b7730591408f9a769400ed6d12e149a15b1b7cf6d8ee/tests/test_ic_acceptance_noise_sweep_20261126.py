"""Single-IC acceptance versus noise; run via ./collab.sh check only.

Preserves the existing connected-prefix circuits and their full IC detector
sets. This measures postselection yield, not conditional logical fidelity.
"""
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import stim
import gen

from cultiv import ic_distance_comparison as cmp
from cultiv.ic_capacity import dem_entries, qubit_operation_traces


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'code/docs/ic_acceptance_noise_sweep_20261126'
PS = (0., 1e-6, 1e-5, 1e-4, 5e-4, 1e-3, 3e-3, 1e-2)
SHOTS = 1_000_000


def save(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, allow_nan=False) + '\n'
    (OUT / (name + '.json')).write_text(payload)
    (Path(os.environ['COLLAB_METRICS_FILE']).parent / (name + '.json')).write_text(payload)


def detector_only(circuit):
    # These unfinished observable annotations are not IC acceptance tests.
    result = stim.Circuit()
    for inst in circuit.flattened():
        if inst.name != 'OBSERVABLE_INCLUDE':
            result.append(inst)
    assert result.num_detectors == circuit.num_detectors
    assert result.num_measurements == circuit.num_measurements
    return result


def first_ticks(circuit, count):
    result = stim.Circuit()
    ticks = 0
    for inst in circuit.flattened():
        result.append(inst)
        ticks += inst.name == 'TICK'
        if ticks == count:
            return result
    raise AssertionError('requested prefix exceeds circuit')


def detector_records(circuit):
    """Absolute measurement parities; annotations/coordinates do not matter."""
    measured = 0
    signatures = []
    for inst in circuit.flattened():
        if inst.name == 'DETECTOR':
            targets = inst.targets_copy()
            assert all(t.is_measurement_record_target for t in targets)
            parity = Counter(measured + t.value for t in targets)
            signatures.append(tuple(sorted(k for k, v in parity.items() if v % 2)))
        one = stim.Circuit()
        one.append(inst)
        measured += one.num_measurements
    return signatures


def audit_prefix(c3, c5):
    early = first_ticks(c5, c3.num_ticks)
    coords3 = c3.get_final_qubit_coordinates()
    reverse5 = {tuple(v[:2]): q for q, v in c5.get_final_qubit_coordinates().items()}
    mapping = {q: reverse5[tuple(v[:2])] for q, v in coords3.items()}
    t3, t5 = qubit_operation_traces(c3), qubit_operation_traces(early)
    for q, atoms in t3.items():
        expected = [(t, name, args, tuple(mapping[x] for x in qs)) for t, name, args, qs in atoms]
        assert expected == t5[mapping[q]], (q, expected, t5[mapping[q]])
    assert early.num_measurements == c3.num_measurements
    signatures3, signatures5 = detector_records(c3), detector_records(c5)
    assert len(set(signatures3)) == len(signatures3)
    lookup5 = {sig: i for i, sig in enumerate(signatures5)}
    assert set(signatures3) <= set(signatures5)
    ids = [lookup5[sig] for sig in signatures3]
    assert all(i < early.num_detectors for i in ids)
    dem3 = dem_entries(detector_only(c3).detector_error_model(),
                       {i: i for i in range(c3.num_detectors)})
    dem5 = dem_entries(detector_only(c5).detector_error_model(),
                       {di: j for j, di in enumerate(ids)})
    assert dem3.keys() == dem5.keys()
    delta = max((abs(dem3[k] - dem5[k]) for k in dem3), default=0.)
    assert delta < 1e-12, delta
    return dict(d3_detector_ids_within_d5=ids, shared_physical_and_noise_traces_equal=True,
                absolute_measurement_parities_preserved=True,
                d5_marginal_DEM_equals_d3=True, max_DEM_probability_delta=delta)


def sample_counts(circuit, *, shots, seed, subset=None):
    sampler = circuit.compile_detector_sampler(seed=seed)
    kept = early_kept = violations = 0
    for start in range(0, shots, 8192):
        dets = sampler.sample(min(8192, shots - start))
        accepted = ~dets.any(axis=1)
        kept += int(accepted.sum())
        if subset is not None:
            early = ~dets[:, subset].any(axis=1)
            early_kept += int(early.sum())
            violations += int((accepted & ~early).sum())
    assert violations == 0
    return dict(accepted=kept, acceptance=kept/shots, wilson95=cmp.wilson(kept, shots),
                d3_prefix_accepted=early_kept if subset is not None else None,
                subset_violations=violations if subset is not None else None)


def test_noise_sweep_and_nested_acceptance():
    OUT.mkdir(parents=True, exist_ok=True)
    originals = {d: cmp.prefix(d) for d in (3, 5)}
    source_paths = [
        ROOT/'code/src/cultiv/_construction/_cultivation_stage.py',
        ROOT/'code/src/cultiv/ic_distance_comparison.py',
        ROOT/'code/src/gen/_chunk/_noise.py',
        Path(__file__),
    ]
    sources = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in source_paths}
    save('protocol', dict(p_values=PS, noisy_shots_per_distance_per_p=SHOTS,
        noise='existing uniform_depolarizing(p), including measurement/reset/idle noise',
        acceptance='all existing IC detectors zero; no Escape or gap criterion',
        circuits='unchanged unitary IC connected prefixes, Clifford/Y proxy',
        p_definition='circuit-level noise strength, not an aggregate per-qubit lifetime probability',
        threshold='not assumed or estimated; logical-error threshold is not an acceptance threshold',
        scope='single IC; no packing, winner selection, or Escape', source_sha256=sources))
    for d, c in originals.items():
        (OUT/f'd{d}_ideal.stim').write_text(str(c))
    ideal_audit = audit_prefix(originals[3], originals[5])
    rows = []
    for index, p in enumerate(PS):
        circuits = {d: (gen.NoiseModel.uniform_depolarizing(p)
                       .noisy_circuit_skipping_mpp_boundaries(c) if p else c)
                    for d, c in originals.items()}
        audit = audit_prefix(circuits[3], circuits[5])
        shots = SHOTS if p else 1024
        counts = {}
        seeds = {d: 202611268000 + index*10 + d for d in (3, 5)}
        for d in (3, 5):
            (OUT/f'p{p:g}_d{d}_noisy.stim').write_text(str(circuits[d]))
            counts[d] = sample_counts(circuits[d], shots=shots, seed=seeds[d],
                subset=audit['d3_detector_ids_within_d5'] if d == 5 else None)
        if p == 0:
            assert counts[3]['accepted'] == counts[5]['accepted'] == shots
        paired3 = counts[5]['d3_prefix_accepted']
        row = dict(p=p, shots_per_distance=shots, seeds=seeds,
            d3=counts[3], d5=counts[5], d3_prefix_in_d5_acceptance=paired3/shots,
            extra_tests_pass_given_d3_pass=counts[5]['accepted']/paired3 if paired3 else None,
            prefix_audit=audit, circuit_sha256={d: cmp.digest(c) for d, c in circuits.items()})
        rows.append(row)
        save(f'p{p:g}', row)
        print(f"p={p:g}: d3={counts[3]['acceptance']:.8f}, d5={counts[5]['acceptance']:.8f}", flush=True)
    # Independent streams should agree on the d3 marginal; use a conservative
    # diagnostic, not pointwise CI-overlap assertions or a required effect size.
    for row in rows:
        n = row['shots_per_distance']
        a, b = row['d3']['acceptance'], row['d3_prefix_in_d5_acceptance']
        pooled = (a+b)/2
        sigma = (2*pooled*(1-pooled)/n)**.5
        assert abs(a-b) <= 7*sigma + 7/n
    report = dict(protocol=json.loads((OUT/'protocol.json').read_text()),
        ideal_prefix_audit=ideal_audit, rows=rows,
        conclusion='For these nested IC circuits with matched independent local noise, A5(p) <= A3(p).',
        reason='A d5 acceptance requires all d3-prefix tests and additional tests; the d3 marginal is unchanged.',
        identity='A5(p) = A3(p) * P(additional tests pass | d3 tests pass)',
        limits=['Does not estimate a decoder threshold or logical error rate.',
                'Clifford/Y proxy; not a direct non-Clifford T-state fidelity calculation.',
                'The set-inclusion statement uses this nested construction and matching prefix noise; it is not universal across arbitrary designs.'])
    save('report', report)
    with (OUT/'comparison.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['p','shots_per_distance','d3_accepted','d3_acceptance','d3_wilson_low','d3_wilson_high',
                         'd5_accepted','d5_acceptance','d5_wilson_low','d5_wilson_high',
                         'd3_prefix_in_d5_accepted','additional_tests_conditional_acceptance'])
        for r in rows:
            writer.writerow([r['p'],r['shots_per_distance'],r['d3']['accepted'],r['d3']['acceptance'],*r['d3']['wilson95'],
                r['d5']['accepted'],r['d5']['acceptance'],*r['d5']['wilson95'],
                r['d5']['d3_prefix_accepted'],r['extra_tests_pass_given_d3_pass']])
    lines = ['Single-IC acceptance vs physical circuit noise, 2026-11-26', '',
        'Unchanged unitary IC; full IC postselection; existing uniform depolarizing noise.',
        'Clifford/Y proxy. No Escape, final gap, packing, or logical-error estimate.',
        '1,000,000 independent trials per distance at each nonzero p; noiseless 1,024 per distance.',
        'All 14 d3 detector parities occur in d5. Shared physical/noise traces and marginal DEMs agree.',
        'Therefore A5(p) = A3(p) * P(extra tests pass | d3 pass) <= A3(p).',
        'The usual QEC threshold concerns decoded logical error, not zero-detector acceptance.', '',
        'p | d3 pass (%) | d5 pass (%) | d5 extra-test pass given d3 pass (%)']
    for r in rows:
        lines.append(f"{r['p']:g} | {100*r['d3']['acceptance']:.6f} | {100*r['d5']['acceptance']:.6f} | {100*r['extra_tests_pass_given_d3_pass']:.6f}")
    lines += ['', 'Source definitions: _cultivation_stage.py lines 428-457.',
        'References: https://arxiv.org/html/2409.17595v1#S2.SS5',
        'https://www.nature.com/articles/s41586-024-08449-y',
        'See report.json for seeds, counts, confidence intervals, source/circuit hashes and audits.']
    (OUT/'report.txt').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5,4.5), layout='constrained')
    selected = [r for r in rows if r['p']]
    for d, color in [(3,'#1764ab'),(5,'#c64d23')]:
        y = np.array([r[f'd{d}']['acceptance'] for r in selected])*100
        ci = np.array([r[f'd{d}']['wilson95'] for r in selected])*100
        ax.errorbar([r['p'] for r in selected], y, yerr=np.maximum(0, np.array([y-ci[:,0],ci[:,1]-y])),
                    fmt='o-', capsize=3, color=color, label=f'd = {d}')
    ax.set_xscale('log')
    ax.set_xlabel('Physical circuit noise strength p')
    ax.set_ylabel('Single-IC acceptance (%)')
    ax.set_ylim(-2,102)
    ax.set_title('IC postselection yield: d3 vs d5')
    ax.grid(alpha=.25)
    ax.legend()
    fig.suptitle('1,000,000 shots per point; 95% Wilson intervals; Clifford/Y proxy', fontsize=9)
    fig.savefig(OUT/'acceptance_vs_noise.png', dpi=180)
    fig.savefig(OUT/'acceptance_vs_noise.pdf')
    plt.close(fig)
