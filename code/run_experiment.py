#!/usr/bin/env python3
"""
1-Corner vs 4-Corner Magic State Cultivation 비교
Desaturation Decoder + Gap Threshold Sweep

논문의 end2end 데이터(assets/stats.csv)에서 1-corner 곡선을 읽고,
IC 시뮬레이션으로 cultivation discard rate를 구해 4-corner 곡선을 수학적으로 도출.

4-corner 이점:
  - cultivation discard rate: cult_dr_1c → cult_dr_1c^4
  - escape 이후 gap distribution은 동일 (각 코너 i.i.d.)
  - 결과: Expected Attempts 감소 (곡선이 좌측으로 이동)

Usage:
    cd code
    PYTHONPATH=src .venv/bin/python3 run_experiment.py
"""

import os
import time
import collections
import multiprocessing

import numpy as np
import sinter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import stim

import cultiv
import gen
from cultiv._stats_util import split_by_gap_threshold
from cultiv._decoding._vec_intercept_sampler import sample_circuit_with_vec_sim

# ── 병렬화를 위한 워커 함수들 (top-level, picklable) ─────────
# multiprocessing.Pool은 top-level 함수만 pickle 가능

def _worker_measure_ic(args):
    """Part 1 워커: 단일 (d1, p) 조합의 IC discard rate 측정."""
    d1, p, inject_style, basis, ic_shots = args
    t0 = time.time()

    circuit = cultiv.make_inject_and_cultivate_circuit(
        dcolor=d1, inject_style=inject_style, basis=basis)
    noisy = gen.NoiseModel.uniform_depolarizing(p) \
        .noisy_circuit_skipping_mpp_boundaries(circuit)

    coords = noisy.get_detector_coordinates()
    cult_idx = sorted(d for d, c in coords.items()
                      if len(c) >= 5 and c[4] == -9)

    sampler = noisy.compile_detector_sampler()
    dets, obs = sampler.sample(ic_shots, separate_observables=True)

    if cult_idx:
        discarded = np.any(dets[:, cult_idx], axis=1)
        cult_dr = float(discarded.sum()) / ic_shots
    else:
        cult_dr = 0.0

    all_det_fire = np.any(dets, axis=1)
    total_discards = int(all_det_fire.sum())
    kept_mask = ~all_det_fire
    kept = int(kept_mask.sum())
    errors = int((obs[:, 0] & kept_mask).sum()) if obs.shape[1] > 0 else 0

    elapsed = time.time() - t0
    return {
        'd1': d1, 'p': p, 'shots': ic_shots,
        'discards': total_discards, 'kept': kept, 'errors': errors,
        'cult_dr': cult_dr, 'elapsed': elapsed,
    }


def _worker_measure_4c_ic(args):
    """Part 1.5 워커: 단일 (d1, p) 조합의 4-corner IC 시뮬레이션."""
    from cultiv._decoding._shared_qubit_sampler import SharedQubitCultivationSampler

    d1, p, basis, r_end, inject_style, ic_shots = args
    t0 = time.time()

    sampler = SharedQubitCultivationSampler(
        dcolor=d1, dsurface=15, basis=basis,
        r_growing=d1, r_end=r_end,
        inject_style=inject_style, noise_strength=p,
    )
    result = sampler.sample_ic_only(ic_shots)

    kept = result.shots - result.discards
    dr_sim = result.discards / result.shots

    elapsed = time.time() - t0
    return {
        'd1': d1, 'p': p,
        'dr': dr_sim, 'kept': kept, 'errors': 0,
        'shots': result.shots, 'num_qubits': sampler.num_qubits,
        'elapsed': elapsed,
    }


def _worker_e2e_direct(args):
    """Part 2b 워커: 단일 (d1, p) 조합의 E2E 시뮬레이션."""
    from cultiv._decoding._shared_qubit_sampler import SharedQubitCultivationSampler

    d1, p, basis, r_end, inject_style, e2e_shots = args
    t0 = time.time()

    sampler = SharedQubitCultivationSampler(
        dcolor=d1, dsurface=15, basis=basis,
        r_growing=d1, r_end=r_end,
        inject_style=inject_style, noise_strength=p,
    )
    anon = sampler.sample(e2e_shots)
    elapsed = time.time() - t0

    return {
        'd1': d1, 'p': p, 'elapsed': elapsed,
        'shots': anon.shots, 'errors': anon.errors,
        'discards': anon.discards, 'seconds': anon.seconds,
        'custom_counts': dict(anon.custom_counts),
        'num_qubits': sampler.num_qubits,
    }


def _worker_intercept(args):
    """Part 4 워커: 단일 (gate, noise) 조합의 Intercept 시뮬레이션."""
    from cultiv._decoding._shared_qubit_sampler import SharedQubitCultivationSampler
    from cultiv._decoding._vec_intercept_sampler import sample_circuit_with_vec_sim as _vec_sim

    gate_name, turns, p, intercept_d1, r_end, intercept_shots = args
    t0 = time.time()

    circuit_1c = cultiv.make_inject_and_cultivate_circuit(
        dcolor=intercept_d1, inject_style='unitary', basis='Y')
    noisy = gen.NoiseModel.uniform_depolarizing(p) \
        .noisy_circuit_skipping_mpp_boundaries(circuit_1c)
    total_1c_shots = intercept_shots * 4

    # Vec (State Vector) — 1-corner only
    vec_disc, vec_err = [], []
    for _ in range(total_1c_shots):
        r = _vec_sim(noisy, turns, True)
        vec_disc.append(r.discards > 0)
        vec_err.append(r.errors > 0)

    # Twirl (Stabilizer) — 1-corner
    twirl_disc, twirl_err = [], []
    instructions = list(noisy.flattened())
    num_q = noisy.num_qubits
    done = 0
    while done < total_1c_shots:
        batch = min(256, total_1c_shots - done)
        d, e = _twirl_sample_batch(instructions, num_q, batch, turns)
        twirl_disc.extend(d.tolist())
        twirl_err.extend(e.tolist())
        done += batch

    # 1c/4c(grouped) 집계
    results = []
    for sim_name, dl, el in [('Vector', vec_disc, vec_err),
                             ('Stabilizer', twirl_disc, twirl_err)]:
        agg = _aggregate_1c_4c(dl, el)
        agg.update({'gate': gate_name, 'p': p, 'sim': sim_name})
        results.append(agg)

    # 4c Shared Patch Twirl
    sampler = SharedQubitCultivationSampler(
        dcolor=intercept_d1, dsurface=15, basis='Y',
        r_growing=intercept_d1, r_end=r_end,
        inject_style='unitary', noise_strength=p,
    )
    r4c = sampler.sample_ic_intercept_twirl(intercept_shots, turns)
    ea_4c_sp = r4c.shots / (r4c.shots - r4c.discards) \
        if r4c.discards < r4c.shots else float('inf')
    results.append({
        'gate': gate_name, 'p': p, 'sim': 'SharedPatch',
        'ea_4c': ea_4c_sp, 'er_4c': 0,
        'shots_4c': r4c.shots, 'kept_4c': r4c.shots - r4c.discards,
        'discards_4c': r4c.discards, 'errors_4c': 0,
        'ea_1c': 0, 'er_1c': 0,
        'shots_1c': 0, 'kept_1c': 0, 'errors_1c': 0, 'discards_1c': 0,
    })

    elapsed = time.time() - t0
    return results, gate_name, p, elapsed

# ── 실험 파라미터 (논문과 동일) ───────────────────────────────
INJECT_STYLE = 'unitary'
BASIS = 'Y'
GATESET = 'css'
IC_SHOTS = 200_000       # IC simulation shots (cultivation discard rate 측정용)
D1_LIST = [3, 5]
NOISE_LIST = [5e-4, 1e-3, 2e-3]
R_END = 5
GAP_ROUNDING = 5         # gap을 5dB 단위로 binning (논문과 동일)

PLOT_DIR = 'assets/gen'
STATS_CSV = 'assets/stats.csv'
ENUM_CSV = 'assets/emulated-enumeration-stats.csv'

# Qubit counts for d=15 surface-code patch
_D15_QUBITS_1C = {3: 454, 5: 463}  # 1-corner (per-corner e2e circuit)
_D15_QUBITS_4C = {3: 462, 5: 484}  # 4-corner shared patch (SharedQubitCultivationSampler)

# Enumeration 파라미터 (논문과 동일)
ENUM_NOISE_LIST = [1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 2e-3]
ENUM_STYLES = ['degenerate', 'bell', 'unitary']  # d1=3 only for degenerate/bell
ENUM_D_LIST = [3, 5]

# Part 4: Intercept Simulation 파라미터 (논문 Figure 28과 동일)
INTERCEPT_D1 = 3
INTERCEPT_NOISE = [1e-3, 2e-3, 3e-3, 5e-3, 7e-3, 1e-2]
INTERCEPT_GATES = {'S': 0.5, 'Z': 1.0}
INTERCEPT_SHOTS = 500    # 4-corner 그룹 수 (개별 1c 샷 = 4배 = 2000)

# ── 시각화 설정 ───────────────────────────────────────────────
D1_COLORS = {3: 'tab:blue', 5: 'tab:orange'}
P_MARKERS = {5e-4: 'o', 1e-3: 'v', 2e-3: '*'}

# Enumeration plot: style+d별 색상/마커 (논문 스타일)
ENUM_STYLE_SETTINGS = {
    (3, 'bell'):       {'color': 'tab:blue',   'marker': 'o', 'label': 'd1=3 c=inject[bell]+cultivate'},
    (3, 'degenerate'): {'color': 'tab:orange', 'marker': 'v', 'label': 'd1=3 c=inject[teleport]+cultivate'},
    (3, 'unitary'):    {'color': 'tab:green',  'marker': '*', 'label': 'd1=3 c=inject[unitary]+cultivate'},
    (5, 'unitary'):    {'color': 'tab:red',    'marker': 's', 'label': 'd1=5 c=inject[unitary]+cultivate'},
}


# ── Part 1: IC simulation for cultivation discard rate ────────

def measure_cultivation_discard_rates() -> dict[tuple[int, float], float]:
    """IC 시뮬레이션으로 cultivation discard rate 측정.

    Returns:
        {(d1, p): cult_dr} 딕셔너리
    """
    print()
    print("=" * 100)
    print("  Part 1: Measuring Cultivation Discard Rates (IC simulation)")
    print(f"  shots={IC_SHOTS:,}, d1={D1_LIST}, p={NOISE_LIST}")
    print("=" * 100)

    cult_dr_map: dict[tuple[int, float], float] = {}
    ic_results: list[dict] = []

    worker_args = [
        (d1, p, INJECT_STYLE, BASIS, IC_SHOTS)
        for d1 in D1_LIST for p in NOISE_LIST
    ]

    with multiprocessing.Pool(processes=len(worker_args)) as pool:
        results = pool.map(_worker_measure_ic, worker_args)

    for r in results:
        cult_dr_map[(r['d1'], r['p'])] = r['cult_dr']
        ic_results.append(r)
        print(f"  d1={r['d1']}, p={r['p']:.1e}: cult_dr={r['cult_dr']*100:.4f}% "
              f"(cult_dr^4={r['cult_dr']**4*100:.6f}%) [{r['elapsed']:.1f}s]")

    # ── IC 시뮬레이션 결과 요약 테이블 ──
    print()
    print("  " + "=" * 105)
    print("  Injection + Cultivation 시뮬레이션 결과: 1-Corner vs 4-Corner")
    print("  " + "=" * 105)

    for d1 in D1_LIST:
        print(f"\n  d1={d1} (inject={INJECT_STYLE}):")
        print(f"  {'p':>8s} | {'DR 1c':>9s} {'DR 4c':>9s} | "
              f"{'EA 1c':>8s} {'EA 4c':>8s} {'개선':>7s} | "
              f"{'ER 1c':>10s} {'Kept 1c':>10s}")
        print("  " + "-" * 85)

        for r in ic_results:
            if r['d1'] != d1:
                continue
            dr_1c = r['discards'] / r['shots']
            dr_4c = dr_1c ** 4
            ea_1c = 1 / (1 - dr_1c) if dr_1c < 1 else float('inf')
            ea_4c = 1 / (1 - dr_4c) if dr_4c < 1 else float('inf')
            er_1c = r['errors'] / r['kept'] if r['kept'] > 0 else 0
            improve = ea_1c / ea_4c if ea_4c > 0 else float('inf')
            print(f"  {r['p']:>8.1e} | {dr_1c*100:>8.4f}% {dr_4c*100:>8.4f}% | "
                  f"{ea_1c:>8.4f} {ea_4c:>8.4f} {improve:>6.2f}x | "
                  f"{er_1c:>10.2e} {r['kept']:>10d}")

    return cult_dr_map


# ── Part 1.5: 4-corner IC on shared d=15 patch ──

def measure_4corner_ic_discard_rates(
        cult_dr_map: dict[tuple[int, float], float],
) -> dict[tuple[int, float], dict]:
    """4-corner IC를 단일 d=15 패치에서 직접 시뮬레이션.

    SharedQubitCultivationSampler의 IC phase를 사용:
    462q 패치 위에 4 코너를 동시 배치하여 cultivation 실행.

    Returns:
        {(d1, p): {'dr': float, 'kept': int, 'errors': int, 'shots': int}}
    """
    from cultiv._decoding._shared_qubit_sampler import SharedQubitCultivationSampler

    print()
    print("=" * 100)
    print("  Part 1.5: 4-Corner IC on Shared d=15 Patch")
    print(f"  shots={IC_SHOTS:,}, d1={D1_LIST}, p={NOISE_LIST}")
    print("=" * 100)

    results_4c: dict[tuple[int, float], dict] = {}

    worker_args = [
        (d1, p, BASIS, R_END, INJECT_STYLE, IC_SHOTS)
        for d1 in D1_LIST for p in NOISE_LIST
    ]

    with multiprocessing.Pool(processes=len(worker_args)) as pool:
        results = pool.map(_worker_measure_4c_ic, worker_args)

    for r in results:
        d1, p = r['d1'], r['p']
        dr_sim = r['dr']
        dr_theory = cult_dr_map.get((d1, p), 0) ** 4

        results_4c[(d1, p)] = {
            'dr': dr_sim,
            'kept': r['kept'],
            'errors': 0,
            'shots': r['shots'],
        }

        print(f"  d1={d1}, p={p:.1e}: "
              f"4c_dr(sim, {r['num_qubits']}q patch)={dr_sim*100:.4f}%, "
              f"4c_dr(theory)={dr_theory*100:.4f}%, "
              f"match={'✓' if abs(dr_sim - dr_theory) / max(dr_theory, 1e-10) < 0.20 else '✗'} "
              f"[{r['elapsed']:.1f}s]")

    # ── 1-corner vs 4-corner(시뮬) vs 4-corner(이론) 요약 테이블 ──
    print()
    print("  " + "=" * 115)
    print("  IC Discard Rate 비교: 1-Corner(시뮬) vs 4-Corner(시뮬) vs 4-Corner(이론 dr^4)")
    print("  " + "=" * 115)

    for d1 in D1_LIST:
        print(f"\n  d1={d1} (inject={INJECT_STYLE}):")
        print(f"  {'p':>8s} | {'DR_1c':>8s} {'DR_4c(sim)':>11s} {'DR_4c(th)':>11s} {'일치':>4s} | "
              f"{'EA_1c':>8s} {'EA_4c(sim)':>11s} {'EA_4c(th)':>11s} {'개선':>6s} | "
              f"{'ER_4c':>10s}")
        print("  " + "-" * 110)

        for p in NOISE_LIST:
            dr_1c = cult_dr_map.get((d1, p), 0)
            r4 = results_4c.get((d1, p))
            if r4 is None:
                continue

            dr_4c_sim = r4['dr']
            dr_4c_th = dr_1c ** 4

            ea_1c = 1 / (1 - dr_1c) if dr_1c < 1 else float('inf')
            ea_4c_sim = 1 / (1 - dr_4c_sim) if dr_4c_sim < 1 else float('inf')
            ea_4c_th = 1 / (1 - dr_4c_th) if dr_4c_th < 1 else float('inf')

            improve = ea_1c / ea_4c_sim if ea_4c_sim > 0 else float('inf')
            er_4c = r4['errors'] / r4['kept'] if r4['kept'] > 0 else 0
            match = abs(dr_4c_sim - dr_4c_th) / max(dr_4c_th, 1e-10) < 0.15

            print(f"  {p:>8.1e} | {dr_1c*100:>7.2f}% {dr_4c_sim*100:>10.4f}% "
                  f"{dr_4c_th*100:>10.4f}% {'✓' if match else '✗':>4s} | "
                  f"{ea_1c:>8.4f} {ea_4c_sim:>11.6f} {ea_4c_th:>11.6f} "
                  f"{improve:>5.1f}x | {er_4c:>10.2e}")

    return results_4c


def plot_4corner_ic_verification(
        cult_dr_map: dict[tuple[int, float], float],
        results_4c: dict[tuple[int, float], dict],
        filename: str,
):
    """4-Corner IC HW 시뮬레이션 검증 플롯.

    왼쪽: Discard Rate 비교 (1c vs 4c-sim vs 4c-theory)
    오른쪽: Expected Attempts 비교
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # 데이터 준비
    conditions = [(d1, p) for d1 in D1_LIST for p in NOISE_LIST]
    x_labels = [f'd={d1}\np={p:.0e}' for d1, p in conditions]
    x = np.arange(len(conditions))
    width = 0.25

    dr_1c_vals, dr_4c_sim_vals, dr_4c_th_vals = [], [], []
    ea_1c_vals, ea_4c_sim_vals, ea_4c_th_vals = [], [], []

    for d1, p in conditions:
        dr_1c = cult_dr_map.get((d1, p), 0)
        r4 = results_4c.get((d1, p))
        dr_4c_sim = r4['dr'] if r4 else 0
        dr_4c_th = dr_1c ** 4

        dr_1c_vals.append(dr_1c * 100)
        dr_4c_sim_vals.append(dr_4c_sim * 100)
        dr_4c_th_vals.append(dr_4c_th * 100)

        ea_1c = 1 / (1 - dr_1c) if dr_1c < 1 else 100
        ea_4c_sim = 1 / (1 - dr_4c_sim) if dr_4c_sim < 1 else 100
        ea_4c_th = 1 / (1 - dr_4c_th) if dr_4c_th < 1 else 100
        ea_1c_vals.append(ea_1c)
        ea_4c_sim_vals.append(ea_4c_sim)
        ea_4c_th_vals.append(ea_4c_th)

    # ── 왼쪽: Discard Rate ──
    ax = axes[0]
    ax.bar(x - width, dr_1c_vals, width, label='single (sim)', color='#1f77b4')
    ax.bar(x, dr_4c_sim_vals, width, label='multiplexed (sim)', color='#e74c3c')
    ax.bar(x + width, dr_4c_th_vals, width, label=r'multiplexed (theory $dr^4$)',
           color='#2ecc71', edgecolor='black', linewidth=0.8, linestyle='--')

    ax.set_ylabel('Discard Rate (%)', fontsize=13)
    ax.set_title('Injection + Cultivation Discard Rate: Single vs Multiplexed', fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=11)
    ax.tick_params(axis='y', labelsize=11)
    ax.legend(fontsize=11, loc='upper left')
    ax.set_yscale('log')
    ax.set_ylim(bottom=0.01)
    ax.grid(True, which='both', alpha=0.3, axis='y')

    # ── 오른쪽: Expected Attempts ──
    ax = axes[1]
    ax.bar(x - width, ea_1c_vals, width, label='single (sim)', color='#1f77b4')
    ax.bar(x, ea_4c_sim_vals, width, label='multiplexed (sim)', color='#e74c3c')
    ax.bar(x + width, ea_4c_th_vals, width, label=r'multiplexed (theory $dr^4$)',
           color='#2ecc71', edgecolor='black', linewidth=0.8, linestyle='--')

    ax.set_ylabel('Expected Attempts', fontsize=13)
    ax.set_title('Injection + Cultivation Expected Attempts: Single vs Multiplexed', fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=11)
    ax.tick_params(axis='y', labelsize=11)
    ax.legend(fontsize=11, loc='upper left')
    ax.set_yscale('log')
    ax.grid(True, which='both', alpha=0.3, axis='y')

    fig.suptitle('Discard rate and expected attempts comparison for '
                 'Injection + Cultivation without Escape stage',
                 fontsize=16, y=0.97)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.tight_layout()
    filepath = os.path.join(PLOT_DIR, filename)
    plt.savefig(filepath, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Plot saved: {filepath}")


# ── Part 2: Load paper's end2end data & derive 4-corner ──────

def load_and_derive(cult_dr_map: dict) -> tuple[list, list, list, list]:
    """논문의 end2end 데이터를 로드하고 4-corner 결과를 도출.

    Returns:
        (sweep_1c, sweep_4c, raw_1c, raw_4c)
    """
    print()
    print("=" * 100)
    print("  Part 2: Loading paper's end2end data & deriving 4-corner curves")
    print("=" * 100)

    all_stats = sinter.read_stats_from_csv_files(STATS_CSV)
    e2e_stats = [s for s in all_stats
                 if s.json_metadata.get('c') == 'end2end-inplace-distillation']

    print(f"  Found {len(e2e_stats)} end2end entries in {STATS_CSV}")

    raw_1c: list[sinter.TaskStats] = []
    raw_4c: list[sinter.TaskStats] = []

    for stat in e2e_stats:
        d1 = stat.json_metadata.get('d1')
        p = stat.json_metadata.get('p')
        if d1 not in D1_LIST or p not in NOISE_LIST:
            continue

        cult_dr_1c = cult_dr_map.get((d1, p), 0)
        cult_dr_4c = cult_dr_1c ** 4

        n_total = stat.shots
        n_pass_total_1c = n_total - stat.discards

        # cultivation을 통과한 shots 수 (IC 기반 추정)
        n_pass_cult_1c = n_total * (1 - cult_dr_1c)

        # cultivation 이후 다른 원인(escape 등)에 의한 추가 pass rate
        if n_pass_cult_1c > 0:
            other_pass_rate = n_pass_total_1c / n_pass_cult_1c
        else:
            other_pass_rate = 0

        # 4-corner: cultivation pass rate 개선
        n_pass_cult_4c = n_total * (1 - cult_dr_4c)
        n_pass_total_4c = round(n_pass_cult_4c * other_pass_rate)

        scale = n_pass_total_4c / n_pass_total_1c if n_pass_total_1c > 0 else 0

        # 1-corner: 그대로 사용
        stat_1c = stat.with_edits(
            json_metadata={**stat.json_metadata, 'corners': 1},
        )
        raw_1c.append(stat_1c)

        # 4-corner: custom_counts 비례 스케일링
        scaled_counts = collections.Counter()
        for key, count in stat.custom_counts.items():
            scaled = round(count * scale)
            if scaled > 0:
                scaled_counts[key] = scaled

        errors_4c = sum(v for k, v in scaled_counts.items() if k.startswith('E'))

        stat_4c = stat.with_edits(
            strong_id=stat.strong_id + ':4corner',
            json_metadata={**stat.json_metadata, 'corners': 4},
            shots=stat.shots,
            errors=errors_4c,
            discards=stat.shots - n_pass_total_4c,
            custom_counts=scaled_counts,
        )
        raw_4c.append(stat_4c)

        dr_1c = stat.discards / stat.shots * 100
        dr_4c = (stat.shots - n_pass_total_4c) / stat.shots * 100
        print(f"  d1={d1}, p={p}: total_dr {dr_1c:.2f}% → {dr_4c:.2f}% (4c), "
              f"cult_dr {cult_dr_1c*100:.2f}% → {cult_dr_4c*100:.4f}%, "
              f"scale={scale:.4f}, gaps={len(stat.custom_counts)}")

    # ── Gap threshold sweep ──
    sweep_1c = split_by_gap_threshold(raw_1c, gap_rounding=GAP_ROUNDING)
    sweep_4c = split_by_gap_threshold(raw_4c, gap_rounding=GAP_ROUNDING)
    print(f"\n  Gap sweep: {len(sweep_1c)} operating points (1c), {len(sweep_4c)} (4c)")

    return sweep_1c, sweep_4c, raw_1c, raw_4c


# ── Part 2b: 4-corner E2E direct simulation ──────────────────

def run_4corner_e2e_direct(cult_dr_map: dict, raw_1c: list) -> list:
    """4-corner E2E: full simulation on shared patch with PyMatching decoding.

    FlipSimulator runs IC → winner selection → escape on 462q shared patch,
    then PyMatching gap decoder decodes escape detectors.
    custom_counts included → gap threshold sweep possible.
    """
    from cultiv._decoding._shared_qubit_sampler import SharedQubitCultivationSampler

    E2E_SHOTS = 2_000_000_000  # 2B shots

    print()
    print("=" * 100)
    print("  Part 2b: 4-Corner E2E (full sim: IC + escape + PyMatching decode)")
    print(f"  shots={E2E_SHOTS:,}, d1={D1_LIST}, p={NOISE_LIST}")
    print("=" * 100)

    raw_4c_direct: list[sinter.TaskStats] = []

    worker_args = [
        (d1, p, BASIS, R_END, INJECT_STYLE, E2E_SHOTS)
        for d1 in D1_LIST for p in NOISE_LIST
    ]

    with multiprocessing.Pool(processes=len(worker_args)) as pool:
        results = pool.map(_worker_e2e_direct, worker_args)

    for r in results:
        d1, p = r['d1'], r['p']

        stat_4c = sinter.TaskStats(
            shots=r['shots'],
            errors=r['errors'],
            discards=r['discards'],
            seconds=r['seconds'],
            custom_counts=collections.Counter(r['custom_counts']),
            strong_id=f'4corner-e2e-full-d1={d1}-p={p}',
            decoder='shared-qubit-cultivation',
            json_metadata={
                'd1': d1, 'p': p, 'b': BASIS, 'd2': 15,
                'r2': R_END, 'corners': 4, 'q': r['num_qubits'],
                'method': 'full-e2e-simulation',
            },
        )

        kept = stat_4c.shots - stat_4c.discards
        dr = stat_4c.discards / stat_4c.shots
        er = stat_4c.errors / kept if kept > 0 else 0
        ea = stat_4c.shots / kept if kept > 0 else float('inf')

        stat_1c = next(
            (s for s in raw_1c
             if s.json_metadata.get('d1') == d1
             and s.json_metadata.get('p') == p), None)
        if stat_1c is not None:
            k1 = stat_1c.shots - stat_1c.discards
            ea_1c = stat_1c.shots / k1
            er_1c = stat_1c.errors / k1
            print(f"  d1={d1}, p={p:.1e}: "
                  f"4c dr={dr*100:.2f}% ea={ea:.4f} er={er:.2e} | "
                  f"1c ea={ea_1c:.4f} er={er_1c:.2e} | "
                  f"EA improve={ea_1c/ea:.2f}x [{r['elapsed']:.1f}s]")
        else:
            print(f"  d1={d1}, p={p:.1e}: "
                  f"4c dr={dr*100:.2f}% ea={ea:.4f} er={er:.2e} "
                  f"[{r['elapsed']:.1f}s]")

        raw_4c_direct.append(stat_4c)

    # Save 4-corner E2E results to CSV (filename includes shot count).
    if E2E_SHOTS >= 1_000_000_000:
        shot_label = f'{E2E_SHOTS // 1_000_000_000}B'
    elif E2E_SHOTS >= 1_000_000:
        shot_label = f'{E2E_SHOTS // 1_000_000}M'
    elif E2E_SHOTS >= 1_000:
        shot_label = f'{E2E_SHOTS // 1_000}K'
    else:
        shot_label = str(E2E_SHOTS)
    csv_path = os.path.join('assets', 'gen', f'4corner_e2e_direct_{shot_label}.csv')
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, 'w') as f:
        print(sinter.CSV_HEADER, file=f)
        for stat in raw_4c_direct:
            print(stat.to_csv_line(), file=f)
    print(f"  4-corner E2E results saved: {csv_path}")

    return raw_4c_direct


def _print_derived_vs_direct_comparison(raw_4c_derived: list, raw_4c_direct: list):
    """Print comparison between derived (mathematical) and direct (simulated) 4-corner E2E."""
    print()
    print("=" * 110)
    print("  Part 2b: Derived vs Direct 4-Corner E2E Comparison")
    print("=" * 110)

    print(f"\n  {'d1':>4s} {'p':>8s} | {'--- Derived (math) ---':>38s} | "
          f"{'--- Direct (shared patch sim) ---':>38s}")
    print(f"  {'':>4s} {'':>8s} | {'DR':>8s} {'EA':>8s} {'ER':>10s} | "
          f"{'DR':>8s} {'EA':>8s} {'ER':>10s} {'Q':>5s}")
    print("  " + "-" * 100)

    for d1 in D1_LIST:
        for p in NOISE_LIST:
            sd = next((s for s in raw_4c_derived
                       if s.json_metadata.get('d1') == d1
                       and s.json_metadata.get('p') == p), None)
            ss = next((s for s in raw_4c_direct
                       if s.json_metadata.get('d1') == d1
                       and s.json_metadata.get('p') == p), None)
            if sd is None or ss is None:
                continue

            def _metrics(s):
                kept = s.shots - s.discards
                dr = s.discards / s.shots
                ea = s.shots / kept if kept > 0 else float('inf')
                er = s.errors / kept if kept > 0 else 0
                return dr, ea, er

            dr_d, ea_d, er_d = _metrics(sd)
            dr_s, ea_s, er_s = _metrics(ss)
            q_s = ss.json_metadata.get('q', 0)

            print(f"  {d1:>4d} {p:>8.1e} | "
                  f"{dr_d*100:>7.2f}% {ea_d:>8.4f} {er_d:>10.2e} | "
                  f"{dr_s*100:>7.2f}% {ea_s:>8.4f} {er_s:>10.2e} {q_s:>5d}")


# ── 곡선 추출 ────────────────────────────────────────────────

def extract_curve(stats: list[sinter.TaskStats], d1: int, p: float):
    """주어진 (d1, p)에 대한 (expected_attempts, logical_error_rate) 곡선."""
    pts = []
    for s in stats:
        m = s.json_metadata
        if m.get('d1') == d1 and m.get('p') == p:
            kept = s.shots - s.discards
            if kept > 0 and s.errors > 0:
                ea = (s.shots + 1) / (kept + 1)
                le = s.errors / kept
                gap = m.get('gap', 0)
                pts.append((gap, ea, le))
    pts.sort(key=lambda t: t[0])
    return [t[1] for t in pts], [t[2] for t in pts]


# ── 플롯 함수들 ──────────────────────────────────────────────

def plot_e2e_cost(sweep_1c, sweep_4c, filename):
    """End-to-End Cost 비교 (논문 Figure 스타일).

    X축: Expected Attempts per Kept Shot (log)
    Y축: Logical Error Rate per Kept Shot (log)
    각 (d1, p) 조합에 gap sweep으로 곡선 생성.
    """
    fig, ax = plt.subplots(figsize=(15, 7.5))

    for d1 in D1_LIST:
        color = D1_COLORS[d1]
        for p in NOISE_LIST:
            marker = P_MARKERS[p]

            x1, y1 = extract_curve(sweep_1c, d1, p)
            x4, y4 = extract_curve(sweep_4c, d1, p)

            if x1:
                ax.plot(x1, y1, marker=marker, color=color, markersize=4,
                        linewidth=1.0, zorder=5,
                        label=f'd1={d1}, r1={d1}, p={p} (1-corner)')
            if x4:
                ax.plot(x4, y4, marker=marker, color=color, markersize=4,
                        linewidth=1.0, linestyle='--', zorder=5,
                        markerfacecolor='white', markeredgewidth=1.2,
                        markeredgecolor=color,
                        label=f'd1={d1}, r1={d1}, p={p} (4-corner)')

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Expected Attempts per Kept Shot', fontsize=12)
    ax.set_ylabel('Logical Error Rate (per Kept Shot)', fontsize=12)

    title = 'End-to-End Cost of Magic State Cultivation'
    subtitle = (f'b={BASIS}, c=end2end-inplace-distillation, d2=15, '
                f'decoder=desaturation, g={GATESET}, noise=uniform, r2={R_END}')
    ax.set_title(f'{title}\n{subtitle}', fontsize=10)

    ax.set_xlim(left=0.8)
    ax.grid(True, which='major', alpha=0.4, linewidth=0.8)
    ax.grid(True, which='minor', alpha=0.15, linewidth=0.5)
    ax.legend(fontsize=7, loc='upper right', ncol=2, framealpha=0.9,
              title='solid = 1-corner (paper),  dashed = 4-corner (ours)',
              title_fontsize=7)

    plt.tight_layout()
    filepath = os.path.join(PLOT_DIR, filename)
    plt.savefig(filepath, dpi=200)
    plt.close()
    print(f"  Plot saved: {filepath}")


def plot_e2e_cost_separate(sweep_1c, sweep_4c, filename):
    """d1별 서브플롯으로 분리한 End-to-End Cost 비교."""
    fig, axes = plt.subplots(1, len(D1_LIST), figsize=(8 * len(D1_LIST), 7))
    if len(D1_LIST) == 1:
        axes = [axes]

    for ax, d1 in zip(axes, D1_LIST):
        color = D1_COLORS[d1]
        for p in NOISE_LIST:
            marker = P_MARKERS[p]

            x1, y1 = extract_curve(sweep_1c, d1, p)
            x4, y4 = extract_curve(sweep_4c, d1, p)

            if x1:
                ax.plot(x1, y1, marker=marker, color=color, markersize=5,
                        linewidth=1.2, zorder=5, alpha=0.9,
                        label=f'p={p} (1-corner)')
            if x4:
                ax.plot(x4, y4, marker=marker, color=color, markersize=5,
                        linewidth=1.2, linestyle='--', zorder=5,
                        markerfacecolor='white', markeredgewidth=1.5,
                        markeredgecolor=color, alpha=0.9,
                        label=f'p={p} (4-corner)')

        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Expected Attempts per Kept Shot', fontsize=11)
        ax.set_ylabel('Logical Error Rate (per Kept Shot)', fontsize=11)
        ax.set_title(f'd1={d1}, r1={d1}', fontsize=13, fontweight='bold')
        ax.set_xlim(left=0.8)
        ax.grid(True, which='major', alpha=0.4, linewidth=0.8)
        ax.grid(True, which='minor', alpha=0.15, linewidth=0.5)
        ax.legend(fontsize=8, loc='upper right', framealpha=0.9,
                  title='solid=1-cor, dashed=4-cor', title_fontsize=7)

    subtitle = (f'b={BASIS}, c=end2end-inplace-distillation, d2=15, '
                f'decoder=desaturation, g={GATESET}, noise=uniform, r2={R_END}')
    fig.suptitle(f'End-to-End Cost: 1-Corner vs 4-Corner\n{subtitle}',
                 fontsize=11, fontweight='bold')
    plt.tight_layout()
    filepath = os.path.join(PLOT_DIR, filename)
    plt.savefig(filepath, dpi=200)
    plt.close()
    print(f"  Plot saved: {filepath}")


def plot_discard_bar(raw_1c, raw_4c, cult_dr_map, filename):
    """Discard Rate 바 차트: total (end2end) 및 cultivation-only."""
    fig, axes = plt.subplots(1, len(D1_LIST), figsize=(6.5 * len(D1_LIST), 5.5), sharey=False)
    if len(D1_LIST) == 1:
        axes = [axes]

    for ax, d1 in zip(axes, D1_LIST):
        p_labels = [f'{p:.0e}' for p in NOISE_LIST]
        dr_1c, dr_4c = [], []
        cult_1c, cult_4c = [], []
        for p in NOISE_LIST:
            s1 = next((s for s in raw_1c
                       if s.json_metadata['d1'] == d1 and s.json_metadata['p'] == p), None)
            s4 = next((s for s in raw_4c
                       if s.json_metadata['d1'] == d1 and s.json_metadata['p'] == p), None)
            dr_1c.append(s1.discards / s1.shots * 100 if s1 else 0)
            dr_4c.append(s4.discards / s4.shots * 100 if s4 else 0)
            c1 = cult_dr_map.get((d1, p), 0)
            cult_1c.append(c1 * 100)
            cult_4c.append(c1 ** 4 * 100)

        x = np.arange(len(NOISE_LIST))
        w = 0.2
        color = D1_COLORS[d1]

        ax.bar(x - w * 1.5, dr_1c, w, label='Total DR (1c)', color=color, alpha=0.8)
        ax.bar(x - w * 0.5, dr_4c, w, label='Total DR (4c)', color=color, alpha=0.35,
               edgecolor=color, linewidth=1.5)
        ax.bar(x + w * 0.5, cult_1c, w, label='Cult DR (1c)', color='gray', alpha=0.6)
        ax.bar(x + w * 1.5, cult_4c, w, label='Cult DR (4c)', color='gray', alpha=0.25,
               edgecolor='gray', linewidth=1.5)

        ax.set_xlabel('Physical Error Rate (p)', fontsize=11)
        ax.set_ylabel('Discard Rate (%)', fontsize=11)
        ax.set_title(f'd1={d1}, r1={d1}', fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(p_labels)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(axis='y', alpha=0.3)

    fig.suptitle('End-to-End Discard Rate: 1-Corner vs 4-Corner',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    filepath = os.path.join(PLOT_DIR, filename)
    plt.savefig(filepath, dpi=200)
    plt.close()
    print(f"  Plot saved: {filepath}")


# ── Part 2.5: Expected Volume 플롯 ──────────────────────────

def get_baseline_volume_from_metadata(raw_stats: list[sinter.TaskStats]) -> dict[tuple[int, float], float]:
    """stats.csv 메타데이터(q, r, r2)에서 baseline volume 계산.

    baseline_volume = q * (r + r2): discard=0일 때의 1회 시도 volume.
    논문의 step3_plot x_func와 동일한 공식.
    """
    baselines = {}
    for s in raw_stats:
        m = s.json_metadata
        d1 = m.get('d1')
        p = m.get('p')
        q = m.get('q', 0)
        r = m.get('r', 0)
        r2 = m.get('r2', 0)
        if q > 0 and (r + r2) > 0:
            baselines[(d1, p)] = q * (r + r2)
    return baselines


def extract_volume_curve(stats: list[sinter.TaskStats], d1: int, p: float,
                         baseline: float):
    """주어진 (d1, p)에 대한 (expected_volume, error_rate) 곡선."""
    pts = []
    for s in stats:
        m = s.json_metadata
        if m.get('d1') == d1 and m.get('p') == p:
            kept = s.shots - s.discards
            if kept > 0 and s.errors > 0:
                ea = s.shots / kept
                vol = baseline * ea
                er = s.errors / kept
                gap = m.get('gap', 0)
                pts.append((gap, vol, er))
    pts.sort(key=lambda t: t[0])
    return [t[1] for t in pts], [t[2] for t in pts]


def plot_volume_cost(sweep_1c, sweep_4c, baselines, filename):
    """Expected Volume 비교 (논문 Figure 스타일).

    X축: Expected Volume (qubit·rounds)
    Y축: Error Rate per Kept State (log)
    """
    fig, ax = plt.subplots(figsize=(16, 8))

    for d1 in D1_LIST:
        color = D1_COLORS[d1]
        for p in NOISE_LIST:
            marker = P_MARKERS[p]
            baseline = baselines.get((d1, p))
            if baseline is None:
                continue

            x1, y1 = extract_volume_curve(sweep_1c, d1, p, baseline)
            x4, y4 = extract_volume_curve(sweep_4c, d1, p, baseline)

            if x1:
                ax.plot(x1, y1, marker=marker, color=color, markersize=6,
                        linewidth=1.2, zorder=5,
                        label=f'p={p}, d1={d1}, d2=15 (1-corner)')
            if x4:
                ax.plot(x4, y4, marker=marker, color=color, markersize=6,
                        linewidth=1.2, linestyle='--', zorder=5,
                        markerfacecolor='white', markeredgewidth=1.3,
                        markeredgecolor=color,
                        label=f'p={p}, d1={d1}, d2=15 (4-corner)')

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Expected Volume (qubit·rounds)', fontsize=12)
    ax.set_ylabel('Error Rate per Kept State', fontsize=12)

    ax.set_title(
        'Estimated Cost of Cultivation for Various Noise Strengths\n'
        'd2=15, decoder=desaturation, g=css, noise=uniform, state=T\n'
        'solid = 1-corner,  dashed = 4-corner',
        fontsize=11)

    ax.set_xlim(left=1, right=1e9)
    ax.set_ylim(bottom=1e-15, top=1)
    ax.grid(True, which='major', alpha=0.4, linewidth=0.8)
    ax.grid(True, which='minor', alpha=0.15, linewidth=0.5)
    ax.legend(fontsize=7, loc='upper left', ncol=2, framealpha=0.9)

    plt.tight_layout()
    filepath = os.path.join(PLOT_DIR, filename)
    plt.savefig(filepath, dpi=200)
    plt.close()
    print(f"  Plot saved: {filepath}")


# ── 테이블 출력 ──────────────────────────────────────────────

def safe_div(a, b, default=0.0):
    return a / b if b != 0 else default


def print_summary(raw_1c, raw_4c, cult_dr_map):
    """비교 요약 테이블."""
    W = 120
    print()
    print("=" * W)
    print("  End-to-End 비교 요약: 1-Corner (paper) vs 4-Corner (derived)")
    print("=" * W)

    for d1 in D1_LIST:
        print(f"\n  d1={d1}, r1={d1}:")
        print(f"  {'p':>10s} | {'Cult DR 1c':>12s} {'Cult DR 4c':>12s} | "
              f"{'Total DR 1c':>12s} {'Total DR 4c':>12s} | "
              f"{'EA 1c':>8s} {'EA 4c':>8s} {'개선':>8s}")
        print("  " + "-" * 100)

        for p in NOISE_LIST:
            s1 = next((s for s in raw_1c
                       if s.json_metadata['d1'] == d1 and s.json_metadata['p'] == p), None)
            s4 = next((s for s in raw_4c
                       if s.json_metadata['d1'] == d1 and s.json_metadata['p'] == p), None)
            if s1 is None or s4 is None:
                continue

            cult_1c = cult_dr_map.get((d1, p), 0) * 100
            cult_4c = cult_dr_map.get((d1, p), 0) ** 4 * 100
            tdr_1c = s1.discards / s1.shots * 100
            tdr_4c = s4.discards / s4.shots * 100
            ea_1c = safe_div(s1.shots, s1.shots - s1.discards, float('inf'))
            ea_4c = safe_div(s4.shots, s4.shots - s4.discards, float('inf'))
            improve = safe_div(ea_1c, ea_4c)

            print(f"  {p:>10.1e} | {cult_1c:>11.4f}% {cult_4c:>11.6f}% | "
                  f"{tdr_1c:>11.4f}% {tdr_4c:>11.4f}% | "
                  f"{ea_1c:>8.2f} {ea_4c:>8.2f} {improve:>7.2f}x")

    # 최저/최고 operating point 비교 (gap sweep 후)
    print()
    print("  * 위 수치는 gap=0 (no desaturation threshold) 기준.")
    print("  * Gap threshold를 높이면 error rate은 낮아지지만 attempts는 증가.")
    print("  * 4-corner의 이점: 동일 error rate에서 더 적은 attempts 필요.")


# ── Part 3: Enumeration-based IC cost comparison ─────────────

def load_enumeration_data() -> list[dict]:
    """논문의 enumeration 데이터를 로드.

    Returns:
        [{d, style, p, dr, ea, er}, ...] 리스트
    """
    print()
    print("=" * 100)
    print("  Part 3: Loading Enumeration data (IC without escape)")
    print("=" * 100)

    stats = sinter.read_stats_from_csv_files(ENUM_CSV)
    data = []
    for s in stats:
        m = s.json_metadata
        d = m['d']
        style = m['style']
        p = m['p']
        kept = s.shots - s.discards
        dr = s.discards / s.shots
        ea = (s.shots + 1) / (kept + 1) if kept > 0 else float('inf')
        er = s.errors / kept if kept > 0 else 0
        data.append({
            'd': d, 'style': style, 'p': p,
            'dr': dr, 'ea': ea, 'er': er,
            'shots': s.shots, 'kept': kept, 'errors': s.errors,
        })

    print(f"  Loaded {len(data)} enumeration entries")
    for r in data:
        print(f"    d={r['d']}, style={r['style']:>11s}, p={r['p']:.0e}: "
              f"dr={r['dr']*100:.4f}%, ea={r['ea']:.4f}, er={r['er']:.2e}")

    return data


def derive_4corner_enumeration(data: list[dict]) -> list[dict]:
    """Enumeration 데이터에서 4-corner 결과를 도출.

    4-corner: discard_rate_4c = discard_rate_1c^4
    heralded error rate은 동일 (i.i.d., passing corner의 조건부 error rate 동일).
    """
    data_4c = []
    for r in data:
        dr_1c = r['dr']
        dr_4c = dr_1c ** 4
        keep_4c = 1 - dr_4c
        ea_4c = 1 / keep_4c if keep_4c > 0 else float('inf')
        # heralded error rate = er (동일)
        er_4c = r['er']
        data_4c.append({
            **r,
            'dr': dr_4c,
            'ea': ea_4c,
            'er': er_4c,
            'kept': round(r['shots'] * keep_4c),
        })
    return data_4c


def plot_enumeration_ic(data_1c, data_4c, filename):
    """Enumeration IC 비교 플롯 (논문 Figure 스타일).

    각 (d, style) 조합에 대해 noise를 sweep하여 곡선 생성.
    1-corner: 실선 + filled marker
    4-corner: 점선 + open marker
    """
    fig, ax = plt.subplots(figsize=(14, 8))

    for key, settings in ENUM_STYLE_SETTINGS.items():
        d, style = key
        color = settings['color']
        marker = settings['marker']
        label = settings['label']

        # 1-corner 데이터
        pts_1c = sorted(
            [r for r in data_1c if r['d'] == d and r['style'] == style],
            key=lambda r: r['p'])
        # 4-corner 데이터
        pts_4c = sorted(
            [r for r in data_4c if r['d'] == d and r['style'] == style],
            key=lambda r: r['p'])

        if pts_1c:
            xs = [r['ea'] for r in pts_1c]
            ys = [r['er'] for r in pts_1c]
            ax.plot(xs, ys, marker=marker, color=color, markersize=8,
                    linewidth=1.5, zorder=5, label=f'{label} (1-corner)')

            # p 레이블
            for r in pts_1c:
                ax.annotate(f'p={r["p"]:.0e}', (r['ea'], r['er']),
                            textcoords='offset points', xytext=(8, 4),
                            fontsize=6, color=color, alpha=0.7)

        if pts_4c:
            xs = [r['ea'] for r in pts_4c]
            ys = [r['er'] for r in pts_4c]
            ax.plot(xs, ys, marker=marker, color=color, markersize=8,
                    linewidth=1.5, linestyle='--', zorder=5,
                    markerfacecolor='white', markeredgewidth=1.5,
                    markeredgecolor=color,
                    label=f'{label} (4-corner)')

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Expected Attempts per Kept Shot', fontsize=12)
    ax.set_ylabel('Error Rate (per Kept Shot)', fontsize=12)

    title = 'Cost of Injection+Cultivation without the Escape Stage by Brute Force Enumeration'
    subtitle = '(b=Y, g=css, noise=uniform, max_enumeration_distance=5)'
    ax.set_title(f'{title}\n{subtitle}\nsolid = 1-corner,  dashed = 4-corner', fontsize=10)

    ax.set_xlim(left=0.8, right=200)
    ax.grid(True, which='major', alpha=0.4, linewidth=0.8)
    ax.grid(True, which='minor', alpha=0.15, linewidth=0.5)
    ax.legend(fontsize=7, loc='upper right', ncol=2, framealpha=0.9)

    plt.tight_layout()
    filepath = os.path.join(PLOT_DIR, filename)
    plt.savefig(filepath, dpi=200)
    plt.close()
    print(f"  Plot saved: {filepath}")


def compute_ic_baseline_volumes() -> dict[tuple[int, str], tuple[int, int, int]]:
    """IC 회로의 (q, r, baseline_volume)을 계산.

    IC 동안에도 d=15 논리 패치 전체를 점유하므로, 논문의 end-to-end와
    동일하게 e2e 회로의 전체 qubit 수를 사용한다 (stats.csv의 q 값과 일치).
    """
    # Use 4-corner shared patch qubit counts for volume computation.
    result = {}
    for d in ENUM_D_LIST:
        styles = [s for s in ENUM_STYLES if d == 3 or s == 'unitary']
        for style in styles:
            c = cultiv.make_inject_and_cultivate_circuit(
                dcolor=d, inject_style=style, basis=BASIS)
            q = _D15_QUBITS_4C[d]
            r = gen.count_measurement_layers(c)
            result[(d, style)] = (q, r, q * r)
    return result


def plot_enumeration_ic_volume(data_1c, data_4c, ic_baselines, filename):
    """Enumeration IC Volume 비교 플롯.

    X축: Expected Volume (qubit·rounds)
    Y축: Error Rate (per Kept Shot)
    """
    fig, ax = plt.subplots(figsize=(14, 8))

    for key, settings in ENUM_STYLE_SETTINGS.items():
        d, style = key
        color = settings['color']
        marker = settings['marker']
        label = settings['label']

        baseline_info = ic_baselines.get((d, style))
        if baseline_info is None:
            continue
        _, _, baseline_vol = baseline_info

        # 1-corner
        pts_1c = sorted(
            [r for r in data_1c if r['d'] == d and r['style'] == style],
            key=lambda r: r['p'])
        # 4-corner
        pts_4c = sorted(
            [r for r in data_4c if r['d'] == d and r['style'] == style],
            key=lambda r: r['p'])

        if pts_1c:
            xs = [baseline_vol * r['ea'] for r in pts_1c]
            ys = [r['er'] for r in pts_1c]
            ax.plot(xs, ys, marker=marker, color=color, markersize=8,
                    linewidth=1.5, zorder=5, label=f'{label} (1-corner)')
            for r, x, y in zip(pts_1c, xs, ys):
                ax.annotate(f'p={r["p"]:.0e}', (x, y),
                            textcoords='offset points', xytext=(8, 4),
                            fontsize=6, color=color, alpha=0.7)

        if pts_4c:
            xs = [baseline_vol * r['ea'] for r in pts_4c]
            ys = [r['er'] for r in pts_4c]
            ax.plot(xs, ys, marker=marker, color=color, markersize=8,
                    linewidth=1.5, linestyle='--', zorder=5,
                    markerfacecolor='white', markeredgewidth=1.5,
                    markeredgecolor=color,
                    label=f'{label} (4-corner)')

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Expected Volume (qubit·rounds)', fontsize=12)
    ax.set_ylabel('Error Rate (per Kept Shot)', fontsize=12)

    title = 'Cost of Injection+Cultivation without the Escape Stage by Brute Force Enumeration'
    subtitle = '(b=Y, g=css, noise=uniform, max_enumeration_distance=5)'
    ax.set_title(f'{title}\n{subtitle}\nsolid = 1-corner,  dashed = 4-corner', fontsize=10)

    ax.set_ylim(bottom=1e-15, top=1)
    ax.grid(True, which='major', alpha=0.4, linewidth=0.8)
    ax.grid(True, which='minor', alpha=0.15, linewidth=0.5)
    ax.legend(fontsize=7, loc='upper right', ncol=2, framealpha=0.9)

    plt.tight_layout()
    filepath = os.path.join(PLOT_DIR, filename)
    plt.savefig(filepath, dpi=200)
    plt.close()
    print(f"  Plot saved: {filepath}")


def print_enumeration_summary(data_1c, data_4c):
    """Enumeration 비교 요약 테이블."""
    print()
    print("=" * 110)
    print("  Enumeration IC 비교: 1-Corner vs 4-Corner")
    print("=" * 110)

    for d in ENUM_D_LIST:
        styles = [s for s in ENUM_STYLES if d == 3 or s == 'unitary']
        for style in styles:
            pts_1c = sorted([r for r in data_1c if r['d'] == d and r['style'] == style],
                            key=lambda r: r['p'])
            pts_4c = sorted([r for r in data_4c if r['d'] == d and r['style'] == style],
                            key=lambda r: r['p'])
            if not pts_1c:
                continue

            print(f"\n  d={d}, style={style}:")
            print(f"  {'p':>8s} | {'DR 1c':>10s} {'DR 4c':>12s} | "
                  f"{'EA 1c':>8s} {'EA 4c':>8s} {'개선':>8s} | "
                  f"{'ER (동일)':>12s}")
            print("  " + "-" * 85)

            for r1, r4 in zip(pts_1c, pts_4c):
                improve = r1['ea'] / r4['ea'] if r4['ea'] > 0 else float('inf')
                print(f"  {r1['p']:>8.0e} | {r1['dr']*100:>9.4f}% {r4['dr']*100:>11.6f}% | "
                      f"{r1['ea']:>8.4f} {r4['ea']:>8.4f} {improve:>7.2f}x | "
                      f"{r1['er']:>12.2e}")


# ── Part 4: Intercept Simulation (Stabilizer vs State Vector) ─

def _twirl_sample_batch(instructions: list, num_qubits: int,
                        batch: int, turns: float) -> tuple[np.ndarray, np.ndarray]:
    """Twirl intercept 방식으로 batch 시뮬레이션, per-shot (disc, err) 반환.

    TwirlInterceptSampler 핵심 로직을 재현하여 per-shot 결과를 추출.
    """
    is_t_like = turns % 0.5 == 0.25
    is_s_like = turns % 1 == 0.5

    sim = stim.FlipSimulator(
        batch_size=batch,
        num_qubits=num_qubits,
        disable_stabilizer_randomization=is_t_like,
    )

    for inst in instructions:
        if inst.name in ('S', 'S_DAG'):
            if is_t_like:
                # T twirl: randomize X↔Y error distinction
                qubits = [t.qubit_value for t in inst.targets_copy()]
                xy_twirl = np.zeros((num_qubits, batch), dtype=np.bool_)
                for q in qubits:
                    xy_twirl[q, :] = np.random.randint(0, 2, batch, dtype=np.bool_)
                for k, flip in enumerate(sim.peek_pauli_flips()):
                    xs, _ = flip.to_numpy(bit_packed=False)
                    xy_twirl[:, k] &= xs
                sim.broadcast_pauli_errors(pauli='Z', mask=xy_twirl)
            elif is_s_like:
                sim.do(inst)
            # z_like: skip (Z doesn't change Pauli errors)
        elif inst.name == 'MPP':
            args = inst.gate_args_copy()
            for terms in inst.target_groups():
                is_tsz = all(t.is_y_target for t in terms)
                sub_targets = []
                for t in terms:
                    sub_targets.append(
                        stim.target_x(t.qubit_value) if is_tsz else t)
                    sub_targets.append(stim.target_combiner())
                sub_targets.pop()

                if is_tsz:
                    if is_t_like:
                        qubits = [t.qubit_value for t in terms]
                        xy_twirl = np.zeros((num_qubits, batch), dtype=np.bool_)
                        for q in qubits:
                            xy_twirl[q, :] = np.random.randint(
                                0, 2, batch, dtype=np.bool_)
                        for k, flip in enumerate(sim.peek_pauli_flips()):
                            xs, _ = flip.to_numpy(bit_packed=False)
                            xy_twirl[:, k] &= xs
                        sim.broadcast_pauli_errors(pauli='Z', mask=xy_twirl)
                    elif is_s_like:
                        sim.do(stim.CircuitInstruction(
                            "S", [t.qubit_value for t in terms]))

                sim.do(stim.CircuitInstruction('MPP', sub_targets, args))

                if is_tsz:
                    if is_t_like:
                        qubits = [t.qubit_value for t in terms]
                        xy_twirl = np.zeros((num_qubits, batch), dtype=np.bool_)
                        for q in qubits:
                            xy_twirl[q, :] = np.random.randint(
                                0, 2, batch, dtype=np.bool_)
                        for k, flip in enumerate(sim.peek_pauli_flips()):
                            xs, _ = flip.to_numpy(bit_packed=False)
                            xy_twirl[:, k] &= xs
                        sim.broadcast_pauli_errors(pauli='Z', mask=xy_twirl)
                    elif is_s_like:
                        sim.do(stim.CircuitInstruction(
                            "S_DAG", [t.qubit_value for t in terms]))
        else:
            sim.do(inst)

    det_flips = sim.get_detector_flips(bit_packed=False)
    obs_flips = sim.get_observable_flips(bit_packed=False)
    disc = np.any(det_flips, axis=0)
    err = obs_flips[0] if obs_flips.shape[0] > 0 else np.zeros(batch, dtype=bool)
    return disc, err


def _aggregate_1c_4c(disc_list: list[bool], err_list: list[bool]) -> dict:
    """Per-shot 결과를 1-corner와 4-corner 메트릭으로 집계.

    4-corner: 연속 4개 shot을 그룹화, best-of-4 선택.
    (각 코너가 i.i.d.이므로 4개 독립 1c 샷 = 4-corner 1회 시도)
    """
    n = len(disc_list)

    # 1-corner
    d1c = sum(disc_list)
    e1c = sum(1 for d, e in zip(disc_list, err_list) if not d and e)
    k1c = n - d1c

    # 4-corner: group in 4s
    n_groups = n // 4
    d4c, e4c, k4c = 0, 0, 0
    for g in range(n_groups):
        base = g * 4
        passing = [i for i in range(4) if not disc_list[base + i]]
        if not passing:
            d4c += 1
        else:
            winner = passing[0]
            if err_list[base + winner]:
                e4c += 1
            k4c += 1

    return {
        'shots_1c': n, 'kept_1c': k1c, 'errors_1c': e1c, 'discards_1c': d1c,
        'ea_1c': n / k1c if k1c > 0 else float('inf'),
        'er_1c': e1c / k1c if k1c > 0 else 0,
        'shots_4c': n_groups, 'kept_4c': k4c, 'errors_4c': e4c, 'discards_4c': d4c,
        'ea_4c': n_groups / k4c if k4c > 0 else float('inf'),
        'er_4c': e4c / k4c if k4c > 0 else 0,
    }


def run_intercept_comparison() -> list[dict]:
    """Part 4: Stabilizer(Twirl) vs State Vector(Vec) 시뮬레이터 비교.

    1-corner: 15q IC에서 Vec + Twirl 실행.
    4-corner (grouped): 1c shot 4개 그룹화 (기존 방식, 참조용).
    4-corner (shared patch): 462q 공유 패치에서 Twirl intercept 직접 실행.
    (Vec은 462q 상태 벡터 불가 → 1c에서만 실행)
    """
    from cultiv._decoding._shared_qubit_sampler import SharedQubitCultivationSampler

    print()
    print("=" * 100)
    print("  Part 4: Intercept Simulation — 1c (Vec+Twirl) + 4c (Shared Patch Twirl)")
    print(f"  d1={INTERCEPT_D1}, gates={list(INTERCEPT_GATES.keys())}, "
          f"shots_per_group={INTERCEPT_SHOTS}")
    print("=" * 100)

    all_results = []

    worker_args = [
        (gate_name, turns, p, INTERCEPT_D1, R_END, INTERCEPT_SHOTS)
        for gate_name, turns in INTERCEPT_GATES.items()
        for p in INTERCEPT_NOISE
    ]

    with multiprocessing.Pool(processes=len(worker_args)) as pool:
        worker_outputs = pool.map(_worker_intercept, worker_args)

    for results, gate_name, p, elapsed in worker_outputs:
        all_results.extend(results)
        v = next(r for r in results if r['sim'] == 'Vector')
        s = next(r for r in results if r['sim'] == 'Stabilizer')
        sp = next(r for r in results if r['sim'] == 'SharedPatch')
        print(f"  gate={gate_name}, p={p:.0e}: "
              f"Vec 1c_ea={v['ea_1c']:.3f} "
              f"Stab 1c_ea={s['ea_1c']:.3f} "
              f"4c_grouped_ea={s['ea_4c']:.3f} "
              f"4c_shared_ea={sp['ea_4c']:.3f} "
              f"[{elapsed:.1f}s]")

    return all_results


def plot_intercept_comparison(results: list[dict], filename: str):
    """Stabilizer vs State Vector, 1c vs 4c Expected Attempts 비교.

    논문 Figure 28과 달리 Error Rate가 0인 경우가 많으므로 (shot 수 제한),
    Expected Attempts를 중심으로 두 시뮬레이터의 일치를 검증.

    좌: EA vs noise (두 시뮬레이터 일치 확인)
    우: Vec EA vs Stab EA 직접 비교 (대각선 = 완전 일치)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    SIM_STYLES = {
        'Stabilizer': {'color': 'tab:blue', 'ls': '-'},
        'Vector':     {'color': 'tab:orange', 'ls': '--'},
    }
    GATE_MARKERS = {'S': 'o', 'Z': 's'}
    CORNER_ALPHA = {'1c': 1.0, '4c': 0.5}

    # ── 좌: EA vs Noise Rate ──
    for gate in INTERCEPT_GATES:
        marker = GATE_MARKERS[gate]
        for sim_name, style in SIM_STYLES.items():
            color = style['color']
            ls = style['ls']
            pts = sorted(
                [r for r in results
                 if r['gate'] == gate and r['sim'] == sim_name],
                key=lambda r: r['p'])

            ps = [r['p'] for r in pts]

            # 1-corner
            ea1 = [r['ea_1c'] for r in pts]
            ax1.plot(ps, ea1, marker=marker, color=color, markersize=8,
                     linewidth=1.5, linestyle=ls, zorder=5,
                     label=f'gate={gate}, {sim_name} (1c)')

            # 4-corner (open marker)
            ea4 = [r['ea_4c'] for r in pts]
            ax1.plot(ps, ea4, marker=marker, color=color, markersize=8,
                     linewidth=1.5, linestyle=ls, zorder=5, alpha=0.6,
                     markerfacecolor='white', markeredgewidth=1.5,
                     markeredgecolor=color,
                     label=f'gate={gate}, {sim_name} (4c)')

    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_xlabel('Physical Error Rate (p)', fontsize=11)
    ax1.set_ylabel('Expected Attempts per Kept Shot', fontsize=11)
    ax1.set_title('EA vs Noise: Stabilizer ≈ Vector\n(filled=1c, open=4c)',
                  fontsize=10)
    ax1.grid(True, which='major', alpha=0.4)
    ax1.grid(True, which='minor', alpha=0.15)
    ax1.legend(fontsize=6, loc='upper left', ncol=2, framealpha=0.9)

    # ── 우: Vec vs Stab 직접 비교 (parity plot) ──
    stab_ea, vec_ea, labels = [], [], []
    for gate in INTERCEPT_GATES:
        for p in INTERCEPT_NOISE:
            rs = next((r for r in results
                       if r['gate'] == gate and r['p'] == p
                       and r['sim'] == 'Stabilizer'), None)
            rv = next((r for r in results
                       if r['gate'] == gate and r['p'] == p
                       and r['sim'] == 'Vector'), None)
            if rs and rv:
                # 1-corner
                stab_ea.append(rs['ea_1c'])
                vec_ea.append(rv['ea_1c'])
                labels.append(f'{gate},p={p},1c')
                # 4-corner
                stab_ea.append(rs['ea_4c'])
                vec_ea.append(rv['ea_4c'])
                labels.append(f'{gate},p={p},4c')

    ax2.scatter(stab_ea, vec_ea, c='tab:green', s=40, zorder=5, alpha=0.7)

    # 대각선 (완전 일치)
    lo = min(min(stab_ea), min(vec_ea)) * 0.9
    hi = max(max(stab_ea), max(vec_ea)) * 1.1
    ax2.plot([lo, hi], [lo, hi], 'k--', alpha=0.3, label='perfect agreement')

    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlabel('Stabilizer EA', fontsize=11)
    ax2.set_ylabel('Vector EA', fontsize=11)
    ax2.set_title('Parity: Vector EA vs Stabilizer EA\n(both 1c and 4c points)',
                  fontsize=10)
    ax2.set_xlim(lo, hi)
    ax2.set_ylim(lo, hi)
    ax2.set_aspect('equal')
    ax2.grid(True, which='major', alpha=0.4)
    ax2.grid(True, which='minor', alpha=0.15)
    ax2.legend(fontsize=8)

    # ── 제목 ──
    circuit_1c = cultiv.make_inject_and_cultivate_circuit(
        dcolor=INTERCEPT_D1, inject_style='unitary', basis='Y')
    q_val = circuit_1c.num_qubits
    r_val = gen.count_measurement_layers(circuit_1c)

    fig.suptitle(
        'Comparing State Vector to Stabilizer Simulation of Cultivation\n'
        f'c=inject[unitary]+cultivate, d1={INTERCEPT_D1}, g=css, '
        f'noise=uniform, q={q_val}, r={r_val}',
        fontsize=10, fontweight='bold')
    plt.tight_layout()
    filepath = os.path.join(PLOT_DIR, filename)
    plt.savefig(filepath, dpi=200)
    plt.close()
    print(f"  Plot saved: {filepath}")


def print_intercept_summary(results: list[dict]):
    """Intercept 비교 요약 테이블."""
    print()
    print("=" * 120)
    print("  Part 4 Summary: Stabilizer vs Vector, 1-corner vs 4-corner")
    print("=" * 120)

    for gate in INTERCEPT_GATES:
        print(f"\n  gate={gate}:")
        print(f"  {'p':>8s} | {'--- Stabilizer ---':>38s} | {'--- Vector ---':>38s}")
        print(f"  {'':>8s} | {'EA 1c':>8s} {'ER 1c':>10s} {'EA 4c':>8s} {'ER 4c':>10s} | "
              f"{'EA 1c':>8s} {'ER 1c':>10s} {'EA 4c':>8s} {'ER 4c':>10s}")
        print("  " + "-" * 105)

        for p in INTERCEPT_NOISE:
            rs = next((r for r in results
                       if r['gate'] == gate and r['p'] == p
                       and r['sim'] == 'Stabilizer'), None)
            rv = next((r for r in results
                       if r['gate'] == gate and r['p'] == p
                       and r['sim'] == 'Vector'), None)
            if rs and rv:
                print(f"  {p:>8.0e} | "
                      f"{rs['ea_1c']:>8.3f} {rs['er_1c']:>10.2e} "
                      f"{rs['ea_4c']:>8.3f} {rs['er_4c']:>10.2e} | "
                      f"{rv['ea_1c']:>8.3f} {rv['er_1c']:>10.2e} "
                      f"{rv['ea_4c']:>8.3f} {rv['er_4c']:>10.2e}")


# ── Part 5: Historical Comparison ─────────────────────────────

HISTORICAL_CSV = 'assets/emulated-historical-stats-partial.csv'

# DOUBLING_S_GIVES_T 가정: S gate error rate을 2배 해서 T state error rate 추정 (논문과 동일)
DOUBLING_S_GIVES_T = 2

# Cultivation discard rates (average across runs, for baseline volume estimation)
_CULT_DR_APPROX = {
    (3, 5e-4): 0.155, (3, 1e-3): 0.287, (3, 2e-3): 0.489,
    (5, 5e-4): 0.592, (5, 1e-3): 0.834, (5, 2e-3): 0.972,
}


def compute_e2e_baseline_volumes(cult_dr_map: dict) -> dict[tuple[int, float], float]:
    """End-to-end baseline volume 추정.

    논문은 compute_expected_injection_growth_volume(e2e_circuit, discard_rate=0)을
    사용하지만, escape stage 버그로 end2end 회로를 생성할 수 없으므로,
    IC + escape + end 각 단계의 volume을 개별 추정하여 합산.

    IC 동안에도 d=15 패치 전체를 점유하므로 q_e2e를 사용한다 (논문과 동일).
    Volume = q_e2e × r_ic  (IC, 전체 패치 점유)
             + survived_after_cult × q_e2e × r_escape
             + survived_after_cult × q_e2e × r_end
    """
    result = {}
    for d1 in D1_LIST:
        c = cultiv.make_inject_and_cultivate_circuit(
            dcolor=d1, inject_style=INJECT_STYLE, basis=BASIS)
        r_ic = gen.count_measurement_layers(c)
        q_e2e = _D15_QUBITS_4C[d1]
        r_total = 13 if d1 == 3 else 20
        r_end_paper = 1
        r_escape = r_total - r_ic - r_end_paper

        for p in NOISE_LIST:
            # IC 단계: d=15 패치 전체 점유
            ic_vol = q_e2e * r_ic

            dr = cult_dr_map.get((d1, p), _CULT_DR_APPROX.get((d1, p), 0.5))
            survived = 1 - dr

            escape_vol = survived * q_e2e * r_escape
            end_vol = survived * q_e2e * r_end_paper

            result[(d1, p)] = ic_vol + escape_vol + end_vol

    return result


def plot_historical_comparison(sweep_1c, sweep_4c, vol_baselines, filename,
                               raw_4c_direct=None):
    """Historical Estimates of the Cost of |T⟩ States — 논문 Figure 재현 + 4-corner 추가."""
    import os
    from matplotlib.patches import FancyBboxPatch
    if not os.path.exists(HISTORICAL_CSV):
        print(f"  [SKIP] {HISTORICAL_CSV} not found.")
        return

    print()
    print("=" * 100)
    print("  Part 5: Historical Comparison — Cost of |T⟩ States")
    print("=" * 100)

    hist_stats = sinter.read_stats_from_csv_files(HISTORICAL_CSV)

    # ── 데이터 분류 ──
    groups: dict[str, list[tuple[float, float]]] = {}
    ref_splus: list[tuple[float, float]] = []

    for s in hist_stats:
        m = s.json_metadata
        if m.get('p') != 1e-3:
            continue
        state = m.get('state', '')
        if s.errors == 0 or s.shots <= s.discards:
            continue
        c_name = m.get('c', '')

        kept = s.shots - s.discards
        er = s.errors / kept
        v = m.get('v')
        if v is None:
            q = m.get('q', 0)
            r = m.get('r', 0) + m.get('r2', 0)
            v = q * r * (s.shots / kept) if kept > 0 else 0
        if v <= 0:
            continue

        if 'This Work' in c_name:
            continue

        if 'Preparing S' in c_name:
            ref_splus.append((v, er))
        elif state in ('T', 'T[d=3]', 'T[d=5]'):
            groups.setdefault(c_name, []).append((v, er))

    # ── CNOT 참조 곡선 (논문 공식으로 분석적 생성) ──
    ref_cnot: list[tuple[float, float]] = []
    for d in range(3, 50, 2):
        projected_error = 1.68 / 10 ** (d * 0.559)
        q = 2 * d * d * 3 + 4 * d - 1
        r = 2 * d + 4
        v = q * r
        ref_cnot.append((v, projected_error))

    # ── 플롯 설정 (논문 스타일) ──
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.set_facecolor('white')

    # 축을 먼저 설정 (그리드 그리기 전에)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(10, 1e10)
    ax.set_ylim(1e-15, 1)

    # 논문 스타일 그리드: major = 두꺼운 검정, minor = 얇은 회색
    ax.grid(True, which='major', color='black', linewidth=0.8, alpha=0.7)
    ax.grid(True, which='minor', color='#999999', linewidth=0.25, alpha=0.5)
    ax.tick_params(axis='both', which='major', length=6, width=0.8)
    ax.tick_params(axis='both', which='minor', length=3, width=0.5)

    # ── 참조 곡선 사이 회색 음영 (논문 스타일) ──
    ref_splus.sort(key=lambda t: t[0])
    ref_cnot.sort(key=lambda t: t[0])
    if ref_splus and ref_cnot:
        # 두 곡선의 공통 error rate 범위에서 fill
        splus_xs, splus_ys = zip(*ref_splus)
        cnot_xs, cnot_ys = zip(*ref_cnot)
        # log 보간을 위해 공통 y범위 사용
        common_ys = np.logspace(-15, 0, 500)
        # S|+⟩ 곡선: y → x 보간 (log scale)
        splus_log_x = np.log10(splus_xs)
        splus_log_y = np.log10(splus_ys)
        # y가 감소 순이므로 뒤집어서 보간
        splus_log_x_sorted = splus_log_x[np.argsort(splus_log_y)]
        splus_log_y_sorted = np.sort(splus_log_y)
        splus_interp_x = np.interp(np.log10(common_ys), splus_log_y_sorted,
                                    splus_log_x_sorted, left=np.nan, right=np.nan)
        # CNOT 곡선: y → x 보간
        cnot_log_x = np.log10(cnot_xs)
        cnot_log_y = np.log10(cnot_ys)
        cnot_log_x_sorted = cnot_log_x[np.argsort(cnot_log_y)]
        cnot_log_y_sorted = np.sort(cnot_log_y)
        cnot_interp_x = np.interp(np.log10(common_ys), cnot_log_y_sorted,
                                   cnot_log_x_sorted, left=np.nan, right=np.nan)
        # 둘 다 유효한 영역에서 fill
        mask = np.isfinite(splus_interp_x) & np.isfinite(cnot_interp_x)
        if mask.any():
            ax.fill_betweenx(common_ys[mask],
                             10**splus_interp_x[mask],
                             10**cnot_interp_x[mask],
                             color='#d0d0d0', alpha=0.35, zorder=1)

    # 참조 곡선 그리기
    if ref_splus:
        xs, ys = zip(*ref_splus)
        ax.plot(xs, ys, linestyle='--', color='#ff7f0e', linewidth=2.5,
                alpha=0.85, zorder=3, label='Preparing S|+⟩, for comparison')
    if ref_cnot:
        xs, ys = zip(*ref_cnot)
        ax.plot(xs, ys, linestyle=':', color='#4a90d9', linewidth=2.5,
                alpha=0.85, zorder=3, label='Lattice Surgery CNOT, for comparison')

    # ── 다른 논문 데이터 (논문과 동일한 색상/마커) ──
    HIST_STYLES = {
        '2012 Fowler et al':     {'color': '#1f77b4', 'marker': 'o',  'ms': 10, 'zorder': 5},
        '2014 Li':               {'color': '#ff7f0e', 'marker': 'v',  'ms': 9,  'zorder': 5},
        '2018 Fowler et al':     {'color': '#2ca02c', 'marker': '*',  'ms': 13, 'zorder': 5},
        '2018 Gidney et al':     {'color': '#d62728', 'marker': 's',  'ms': 9,  'zorder': 5},
        '2020 Litinski':         {'color': '#9467bd', 'marker': 'p',  'ms': 10, 'zorder': 5},
        '2022 Singh et al':      {'color': '#8c564b', 'marker': '^',  'ms': 9,  'zorder': 5},
        '2023 Gidney':           {'color': '#e377c2', 'marker': '<',  'ms': 9,  'zorder': 5},
        '2024 Hirano et al':     {'color': '#7f7f7f', 'marker': '>',  'ms': 9,  'zorder': 5},
        '2024 Itogawa et al':    {'color': '#bcbd22', 'marker': 'o',  'ms': 10, 'zorder': 5},
        '2024 Lee et al':        {'color': '#17becf', 'marker': 'P',  'ms': 12, 'zorder': 5},
    }

    for c_name, pts in sorted(groups.items()):
        style = HIST_STYLES.get(c_name, {'color': 'gray', 'marker': '.', 'ms': 7, 'zorder': 4})
        pts.sort(key=lambda t: t[0])
        xs, ys = zip(*pts)
        ax.scatter(xs, ys, marker=style['marker'], color=style['color'],
                   s=style['ms']**2, zorder=style['zorder'], label=c_name,
                   edgecolors='white', linewidths=0.4)

    # ── "This Work" 1-corner (검은 육각형, 논문과 동일) ──
    THIS_WORK_1C_STYLES = {
        3: {'marker': 'H', 'ms': 8, 'label': '2024 This Work (d1=3)'},
        5: {'marker': 'H', 'ms': 10, 'label': '2024 This Work (d1=5)'},
    }
    for d1 in D1_LIST:
        baseline = vol_baselines.get((d1, 1e-3))
        if baseline is None:
            continue
        sty = THIS_WORK_1C_STYLES[d1]
        pts = []
        for s in sweep_1c:
            m = s.json_metadata
            if m.get('d1') == d1 and m.get('p') == 1e-3:
                kept = s.shots - s.discards
                if kept > 0 and s.errors > 0:
                    vol = baseline * (s.shots / kept)
                    er = s.errors / kept * DOUBLING_S_GIVES_T
                    pts.append((vol, er))
        if pts:
            pts.sort(key=lambda t: t[0])
            xs, ys = zip(*pts)
            ax.plot(xs, ys, marker=sty['marker'], color='black',
                    markersize=sty['ms'], linewidth=1.2, linestyle='-',
                    zorder=8, label=sty['label'])

    # "ungrown" 레이블 (논문과 동일)
    for s in hist_stats:
        m = s.json_metadata
        if 'This Work' in m.get('c', '') and m.get('p') == 1e-3:
            state_str = m.get('state', '')
            kept = s.shots - s.discards
            if kept > 0 and s.errors > 0:
                q = m.get('q', 0)
                r = m.get('r', 0)
                v = q * r * (s.shots / kept)
                er = s.errors / kept
                if 'd=3' in state_str:
                    ax.annotate('ungrown\nd=3', (v, er), fontsize=9,
                                textcoords='offset points', xytext=(-50, -10),
                                fontweight='bold', color='black', zorder=10)
                elif 'd=5' in state_str:
                    ax.annotate('ungrown\nd=5', (v, er), fontsize=9,
                                textcoords='offset points', xytext=(-50, -10),
                                fontweight='bold', color='black', zorder=10)

    # ── "This Work" 4-corner (빨강 다이아몬드) ──
    THIS_WORK_4C_STYLES = {
        3: {'color': '#e74c3c', 'marker': 'D', 'ms': 7,
            'label': '2024 This Work (d1=3) 4-corner'},
        5: {'color': '#8e44ad', 'marker': 'D', 'ms': 8,
            'label': '2024 This Work (d1=5) 4-corner'},
    }

    for d1 in D1_LIST:
        baseline = vol_baselines.get((d1, 1e-3))
        if baseline is None:
            continue
        sty = THIS_WORK_4C_STYLES[d1]
        pts = []
        for s in sweep_4c:
            m = s.json_metadata
            if m.get('d1') == d1 and m.get('p') == 1e-3:
                kept = s.shots - s.discards
                if kept > 0 and s.errors > 0:
                    vol = baseline * (s.shots / kept)
                    er = s.errors / kept * DOUBLING_S_GIVES_T
                    pts.append((vol, er))
        if pts:
            pts.sort(key=lambda t: t[0])
            xs, ys = zip(*pts)
            ax.plot(xs, ys, marker=sty['marker'], color=sty['color'],
                    markersize=sty['ms'], linewidth=1.5, linestyle='--', zorder=9,
                    markerfacecolor='white', markeredgewidth=1.8,
                    markeredgecolor=sty['color'],
                    label=sty['label'])

    # ── "This Work" 4-corner Direct Simulation (녹색 별) ──
    if raw_4c_direct:
        for d1 in D1_LIST:
            baseline = vol_baselines.get((d1, 1e-3))
            if baseline is None:
                continue
            for s in raw_4c_direct:
                m = s.json_metadata
                if m.get('d1') == d1 and m.get('p') == 1e-3:
                    kept = s.shots - s.discards
                    if kept > 0 and s.errors > 0:
                        vol = baseline * (s.shots / kept)
                        er = s.errors / kept * DOUBLING_S_GIVES_T
                        ax.scatter([vol], [er], marker='*', color='#2ecc71',
                                   s=200, zorder=10, edgecolors='black',
                                   linewidths=0.5,
                                   label=f'4c Direct (d1={d1})')

    # ── 축/레이블 설정 ──
    ax.set_xlabel('Expected Volume (qubit·rounds, including retries)', fontsize=13,
                  fontweight='bold')
    ax.set_ylabel('Error Rate per Kept State', fontsize=13, fontweight='bold')
    ax.set_title(
        'Historical Estimates of the Cost of |T⟩ States\n'
        '(noise=uniform, p=1e-3, g=css)',
        fontsize=15, fontweight='bold')

    # 범례: 논문 스타일 (2열, 상단 우측)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, fontsize=7.5, loc='upper right', ncol=1,
              framealpha=0.95, edgecolor='#aaaaaa', fancybox=True,
              borderpad=0.8, handletextpad=0.5)

    ax.tick_params(axis='both', which='major', labelsize=11)
    ax.tick_params(axis='both', which='minor', labelsize=8)

    # 테두리 두껍게
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)

    plt.tight_layout()
    filepath = os.path.join(PLOT_DIR, filename)
    plt.savefig(filepath, dpi=200, facecolor='white', bbox_inches='tight')
    plt.close()
    print(f"  Plot saved: {filepath}")


# ── Part 6: Life of a Cultivation (1c vs 4c) ──────────────────

LIFE_SHOTS = 1024 * 100  # 논문과 동일


def _circuit_to_layers(circuit: stim.Circuit) -> list[stim.Circuit]:
    """회로를 논리적 레이어로 분해 (논문 make_lifetime_plot.py와 동일)."""
    cur_layer = stim.Circuit()
    prev_layers = []
    saw_two_qubit_gate = False
    saw_measurement = False
    for inst in circuit.flattened():
        data = stim.GateData(inst.name)
        if inst.name == 'QUBIT_COORDS':
            continue
        elif data.is_two_qubit_gate:
            if saw_measurement:
                saw_measurement = False
                prev_layers.append(cur_layer)
                cur_layer = stim.Circuit()
            saw_two_qubit_gate = True
            cur_layer.append(inst)
        elif data.produces_measurements:
            cur_layer.append(inst)
            saw_measurement = True
        elif data.is_reset or data.produces_measurements:
            if saw_two_qubit_gate:
                saw_two_qubit_gate = False
                saw_measurement = False
                prev_layers.append(cur_layer)
                cur_layer = stim.Circuit()
            cur_layer.append(inst)
        else:
            cur_layer.append(inst)
    if len(cur_layer):
        prev_layers.append(cur_layer)
    return prev_layers


def _sample_layer_survival(circuit: stim.Circuit, shots: int
                           ) -> tuple[collections.Counter, list[int]]:
    """레이어별 생존 shot 수와 활성 큐빗 수 반환 (논문 sample_times와 동일)."""
    sim = stim.FlipSimulator(batch_size=1024, num_qubits=circuit.num_qubits)
    layers = _circuit_to_layers(circuit)

    qubit_counts = []
    used_qubits = set()
    for layer in layers:
        for inst in layer:
            if inst.name in ['R', 'RX']:
                for t in inst.targets_copy():
                    used_qubits.add(t.qubit_value)
        qubit_counts.append(len(used_qubits))

    postselected_detectors = set()
    for det, coord in circuit.get_detector_coordinates().items():
        if len(coord) == 3 or coord[-1] == -9 or coord[4] == 0 or coord[4] == 4:
            postselected_detectors.add(det)
    counts = collections.Counter()

    shots_left = shots
    while shots_left > 0:
        sim.clear()
        cur_det = 0
        tick = 0
        survivors = np.ones(1024, dtype=np.bool_)
        for layer in layers:
            tick += 1
            sim.do(layer)
            if cur_det < sim.num_detectors:
                while cur_det < sim.num_detectors:
                    if cur_det in postselected_detectors:
                        fired = sim.get_detector_flips(detector_index=cur_det)
                        survivors &= ~fired
                    cur_det += 1
            counts[tick] += np.count_nonzero(survivors)

        counts[0] += 1024
        shots_left -= 1024

    return counts, qubit_counts


def _desc_cost(n: float) -> str:
    """숫자를 '1.5·10^4' 형태로 표현."""
    import math
    power = math.floor(math.log10(max(n, 1)))
    while 10 ** (power + 1) <= n:
        power += 1
    base = round(n / 10 ** power * 10) / 10
    base_s = str(base).ljust(3, '0')
    return fr'${base_s} \cdot 10^{{{power}}}$'


def _sample_layer_survival_4corner(sampler, shots: int):
    """공유 패치 merged IC에서 레이어별 4-corner 생존 시뮬레이션.

    각 레이어 후 코너별 cultivation detector 체크 →
    "4개 중 최소 1개 통과" 기준으로 생존 판정.
    """
    merged_circuit = stim.Circuit()
    for inst in sampler.merged_cult_instructions:
        merged_circuit.append(inst)

    layers = _circuit_to_layers(merged_circuit)
    n_layers = len(layers)

    # 어떤 detector가 어떤 코너의 cultivation detector인지 매핑
    postsel_per_corner = [set(idx.tolist()) for idx in sampler.cult_det_per_corner]

    counts_1c = collections.Counter()  # per-corner average survival
    counts_4c = collections.Counter()  # 4-corner (any pass) survival
    qubit_counts = []
    used_qubits = set()
    for layer in layers:
        for inst in layer:
            if inst.name in ['R', 'RX']:
                for t in inst.targets_copy():
                    used_qubits.add(t.qubit_value)
        qubit_counts.append(len(used_qubits))

    shots_left = shots
    while shots_left > 0:
        batch_size = min(1024, shots_left)
        sim = stim.FlipSimulator(
            batch_size=batch_size, num_qubits=sampler.num_qubits)

        cur_det = 0
        # per-corner survivors and 4-corner survivors
        corner_survivors = np.ones((4, batch_size), dtype=np.bool_)
        tick = 0

        for layer in layers:
            tick += 1
            sim.do(layer)

            if cur_det < sim.num_detectors:
                while cur_det < sim.num_detectors:
                    for c in range(4):
                        if cur_det in postsel_per_corner[c]:
                            fired = sim.get_detector_flips(
                                detector_index=cur_det)
                            corner_survivors[c] &= ~fired
                    cur_det += 1

            # 4-corner: any corner survives
            any_surv = np.any(corner_survivors, axis=0)
            counts_4c[tick] += int(np.count_nonzero(any_surv))

            # 1-corner: average of 4 corners
            avg_surv = np.mean(
                [np.count_nonzero(corner_survivors[c])
                 for c in range(4)])
            counts_1c[tick] += avg_surv

        counts_4c[0] += batch_size
        counts_1c[0] += batch_size
        shots_left -= batch_size

    return counts_1c, counts_4c, qubit_counts


def plot_life_of_cultivation(filename):
    """Life of a Cultivation: 1-corner vs 4-corner 비교 플롯.

    공유 d=15 패치에서 merged IC를 레이어별 실행하여 직접 시뮬레이션.
    """
    from cultiv._decoding._shared_qubit_sampler import SharedQubitCultivationSampler

    print()
    print("=" * 100)
    print("  Part 6: Life of a Cultivation — 1c vs 4c (shared patch direct sim)")
    print("=" * 100)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    p = 1e-3

    for idx, d1 in enumerate(D1_LIST):
        ax = axes[idx]

        # 공유 패치 샘플러 생성
        sampler = SharedQubitCultivationSampler(
            dcolor=d1, dsurface=15, basis=BASIS,
            r_growing=d1, r_end=R_END,
            inject_style=INJECT_STYLE, noise_strength=p,
        )

        print(f"  d1={d1}: simulating layer-by-layer on {sampler.num_qubits}q "
              f"shared patch ({LIFE_SHOTS} shots)...")
        ts_1c, ts_4c, qs = _sample_layer_survival_4corner(sampler, LIFE_SHOTS)
        num_shots = ts_4c[0]
        n_layers = max(k for k in ts_4c.keys() if k > 0)

        # 1-corner 생존 비율 (4코너 평균)
        surv_1c = np.array([ts_1c[k] / num_shots for k in range(n_layers + 1)])

        # 4-corner 생존 비율 (any-pass, 직접 시뮬)
        surv_4c = np.array([ts_4c[k] / num_shots for k in range(n_layers + 1)])

        q_d15 = _D15_QUBITS_4C[d1]
        max_q = q_d15

        # ── Expected cost 계산 ──
        # IC 동안 d=15 전체 패치를 점유하므로 layer별 qubit = q_d15
        # 1-corner: sum(survived[k] * q_d15) / final_survival
        final_surv_1c = surv_1c[n_layers]
        cost_1c = sum(surv_1c[k] * q_d15
                       for k in range(n_layers + 1))
        if final_surv_1c > 0:
            cost_1c /= final_surv_1c

        # 4-corner: 4 × sum(survived^4[k] * q_d15) / final_survival^4
        final_surv_4c = surv_4c[n_layers]
        cost_4c = 4 * sum(surv_4c[k] * q_d15
                          for k in range(n_layers + 1))
        if final_surv_4c > 0:
            cost_4c /= final_surv_4c

        print(f"    final survival: 1c={final_surv_1c:.4f}, "
              f"4c={final_surv_4c:.6f}")
        print(f"    expected cost:  1c={cost_1c:.0f}, 4c={cost_4c:.0f} qubit·rounds")

        # ── 플롯: step 함수 형태 ──
        # 1-corner surviving shots (step plot)
        xs_s1, ys_s1 = [], []
        for k in range(n_layers + 1):
            if k > 0:
                xs_s1.append(k)
                ys_s1.append(ys_s1[-1])
            xs_s1.append(k)
            ys_s1.append(surv_1c[k])

        # 4-corner surviving shots
        xs_s4, ys_s4 = [], []
        for k in range(n_layers + 1):
            if k > 0:
                xs_s4.append(k)
                ys_s4.append(ys_s4[-1])
            xs_s4.append(k)
            ys_s4.append(surv_4c[k])

        # Qubits activated (1-corner: normalized to max)
        xs_q1, ys_q1 = [], []
        for k, q in enumerate(qs):
            xs_q1.append(k)
            xs_q1.append(k + 1)
            ys_q1.append(q / max_q)
            ys_q1.append(q / max_q)

        # Qubits activated 4-corner (4× qubits, normalized to 4×max)
        xs_q4, ys_q4 = [], []
        for k, q in enumerate(qs):
            xs_q4.append(k)
            xs_q4.append(k + 1)
            ys_q4.append(4 * q / (4 * max_q))  # 비율은 동일
            ys_q4.append(4 * q / (4 * max_q))

        xs_s1 = np.array(xs_s1)
        ys_s1 = np.array(ys_s1)
        xs_s4 = np.array(xs_s4)
        ys_s4 = np.array(ys_s4)
        xs_q1 = np.array(xs_q1)
        ys_q1 = np.array(ys_q1)

        # 1-corner (실선)
        ax.plot(xs_s1, ys_s1, color='#1f77b4', linewidth=1.8,
                label='Surviving Shots (1-corner)')
        ax.fill_between(xs_s1, 0, ys_s1, alpha=0.15, color='#1f77b4')
        ax.plot(xs_q1, ys_q1, color='#ff7f0e', linewidth=1.8,
                label='Qubits Activated (1-corner)')
        ax.fill_between(xs_q1, 0, ys_q1, alpha=0.15, color='#ff7f0e')

        # 4-corner (점선, 굵게)
        ax.plot(xs_s4, ys_s4, color='#d62728', linewidth=2.2, linestyle='--',
                label='Surviving Shots (4-corner)')
        ax.fill_between(xs_s4, 0, ys_s4, alpha=0.10, color='#d62728')

        # ── 축 설정 ──
        ax.set_ylim(0, 1.05)
        ax.set_xlim(0, max(xs_s1))
        ax.set_yticks([x * 0.1 for x in range(11)])
        ax.set_ylabel('Proportion', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc='upper right')

        # X축 레이블: IC 회로 stage 이름
        if d1 == 3:
            labels = [
                'Encode T', 'Stabilize', 'Check T', 'Check T',
                *(['Stabilize'] * d1),
            ]
        else:
            labels = [
                'Encode T', 'Stabilize', 'Check T', 'Check T',
                'Stabilize', 'Stabilize', 'Stabilize',
                'Check T', 'Check T',
                *(['Stabilize'] * d1),
            ]
        # 레이어 수에 맞게 조정
        while len(labels) < n_layers:
            labels.append(f'Layer {len(labels) + 1}')
        labels = labels[:n_layers]

        ax.set_xticks(range(n_layers + 1), [''] * (n_layers + 1))
        ax.set_xticks([e + 0.5 for e in range(n_layers)], labels,
                      rotation=90, minor=True, fontsize=8)
        ax.xaxis.set_tick_params(length=0, which='minor')

        ax.set_title(
            f"Life of a Fault-Distance-{d1} Cultivation\n"
            f"(p={p}, noise=uniform, IC only)\n"
            f"(1c: {_desc_cost(cost_1c)} qr, "
            f"4c: {_desc_cost(cost_4c)} qr)",
            fontsize=11)

    plt.tight_layout()
    filepath = os.path.join(PLOT_DIR, filename)
    plt.savefig(filepath, dpi=200, facecolor='white', bbox_inches='tight')
    plt.close()
    print(f"  Plot saved: {filepath}")


# ── 메인 ──────────────────────────────────────────────────────

def main():
    os.makedirs(PLOT_DIR, exist_ok=True)
    t0 = time.time()

    # Part 1: IC 시뮬레이션으로 cultivation discard rate 측정 (1-corner)
    cult_dr_map = measure_cultivation_discard_rates()

    # Part 1.5: 4-corner IC 직접 시뮬레이션 (HardwareCultivationSampler)
    results_4c_ic = measure_4corner_ic_discard_rates(cult_dr_map)

    # Part 2: 논문 데이터 로드 + 4-corner 도출
    sweep_1c, sweep_4c, raw_1c, raw_4c = load_and_derive(cult_dr_map)

    # Part 2b: 4-corner E2E (IC direct on shared patch + escape + PyMatching)
    raw_4c_direct = run_4corner_e2e_direct(cult_dr_map, raw_1c)
    _print_derived_vs_direct_comparison(raw_4c, raw_4c_direct)

    # Gap sweep on direct simulation results → use for plots.
    sweep_4c_direct = split_by_gap_threshold(
        raw_4c_direct, gap_rounding=GAP_ROUNDING)
    print(f"  Part 2b gap sweep: {len(sweep_4c_direct)} operating points")

    # ── 테이블 출력 ──
    print_summary(raw_1c, raw_4c, cult_dr_map)

    # ── 플롯 생성 ──
    print()
    print("=" * 100)
    print("  Generating Plots ...")
    print("=" * 100)

    plot_4corner_ic_verification(cult_dr_map, results_4c_ic,
                                '4corner_ic_hw_verification.png')
    plot_e2e_cost(sweep_1c, sweep_4c_direct, 'e2e_cost_1c_vs_4c.png')
    plot_e2e_cost_separate(sweep_1c, sweep_4c_direct,
                           'e2e_cost_1c_vs_4c_separate.png')
    plot_discard_bar(raw_1c, raw_4c_direct, cult_dr_map,
                     'discard_rate_1c_vs_4c.png')

    # Volume 플롯: metadata에서 baseline volume 추출 후 plot
    baselines = get_baseline_volume_from_metadata(raw_1c)
    print("  Baseline volumes (q × (r+r2)):")
    for (d1, p), vol in sorted(baselines.items()):
        print(f"    d1={d1}, p={p:.0e}: baseline_volume={vol:,} qubit·rounds")
    plot_volume_cost(sweep_1c, sweep_4c_direct, baselines,
                     'volume_cost_1c_vs_4c.png')

    # Part 3: Enumeration IC 비교
    enum_1c = load_enumeration_data()
    enum_4c = derive_4corner_enumeration(enum_1c)
    print_enumeration_summary(enum_1c, enum_4c)
    plot_enumeration_ic(enum_1c, enum_4c, 'ic_enumeration_1c_vs_4c.png')

    # IC Volume 플롯
    ic_baselines = compute_ic_baseline_volumes()
    print("  IC baseline volumes (q × r):")
    for (d, style), (q, r, vol) in sorted(ic_baselines.items()):
        print(f"    d={d}, style={style}: q={q}, r={r}, vol={vol}")
    plot_enumeration_ic_volume(enum_1c, enum_4c, ic_baselines,
                               'ic_enumeration_volume_1c_vs_4c.png')

    # Part 4: Intercept (Stabilizer vs State Vector) 비교
    intercept_results = run_intercept_comparison()
    print_intercept_summary(intercept_results)
    plot_intercept_comparison(intercept_results, 'intercept_sim_comparison.png')

    # Part 5: Historical Comparison (다른 논문 vs This Work 1c/4c)
    vol_baselines = compute_e2e_baseline_volumes(cult_dr_map)
    print("  E2E volume baselines (estimated):")
    for (d1, p), vol in sorted(vol_baselines.items()):
        print(f"    d1={d1}, p={p:.0e}: baseline={vol:.0f} qubit·rounds")
    plot_historical_comparison(sweep_1c, sweep_4c, vol_baselines,
                               'historical_comparison_1c_vs_4c.png',
                               raw_4c_direct=raw_4c_direct)

    # Part 6: Life of a Cultivation (1-corner vs 4-corner)
    plot_life_of_cultivation('life_of_cultivation_1c_vs_4c.png')

    elapsed = time.time() - t0
    print(f"\n전체 실행 완료 ({elapsed:.1f}s)")
    print(f"플롯 저장 위치: {PLOT_DIR}/")


if __name__ == '__main__':
    main()
