#!/usr/bin/env python3
"""
4-Corner End2End Benchmark: Shared-Qubit (454q) vs Interleaved (1816q)

두 방식의 정확성과 성능을 비교:
  1. SharedQubitCultivationSampler: 454q × 4 독립 FlipSimulator
  2. HardwareCultivationSampler:    1816q 단일 FlipSimulator (기존)

Usage:
    cd code
    PYTHONPATH=src .venv/bin/python3 run_4corner_benchmark.py
"""

import time
import numpy as np
import sinter

import cultiv
import gen
from cultiv._decoding._shared_qubit_sampler import SharedQubitCultivationSampler
from cultiv._decoding._hardware_cultivation_sampler import HardwareCultivationSampler

# ── 파라미터 ──────────────────────────────────────────────────
DCOLOR = 3
DSURFACE = 15
BASIS = 'Y'
R_GROWING = 3
R_END = 5
INJECT_STYLE = 'unitary'

NOISE_LIST = [5e-4, 1e-3, 2e-3]
BENCHMARK_SHOTS = 10_000
VERIFY_SHOTS = 50_000     # 정확성 검증용 (더 많은 shots)


def run_shared_qubit(p: float, shots: int):
    """SharedQubitCultivationSampler (454q × 4) 실행."""
    t0 = time.time()
    sampler = SharedQubitCultivationSampler(
        dcolor=DCOLOR, dsurface=DSURFACE, basis=BASIS,
        r_growing=R_GROWING, r_end=R_END,
        inject_style=INJECT_STYLE, noise_strength=p,
    )
    t_init = time.time() - t0

    t0 = time.time()
    result = sampler.sample(shots)
    t_sample = time.time() - t0

    return result, t_init, t_sample, sampler.num_qubits  # 현재 샘플러는 int 를 반환 (예전: list)


def run_interleaved(p: float, shots: int):
    """HardwareCultivationSampler (1816q interleaved) 실행."""
    t0 = time.time()
    circuit = cultiv.make_4corner_end2end_circuit(
        dcolor=DCOLOR, dsurface=DSURFACE, basis=BASIS,
        r_growing=R_GROWING, r_end=R_END, inject_style=INJECT_STYLE,
    )
    noisy = gen.NoiseModel.uniform_depolarizing(p) \
        .noisy_circuit_skipping_mpp_boundaries(circuit)
    hw_sampler = HardwareCultivationSampler()
    compiled = hw_sampler.compiled_sampler_for_task(sinter.Task(circuit=noisy))
    t_init = time.time() - t0

    t0 = time.time()
    result = compiled.sample(shots)
    t_sample = time.time() - t0

    return result, t_init, t_sample, noisy.num_qubits


def main():
    print()
    print("=" * 90)
    print("  4-Corner End2End Benchmark")
    print(f"  d1={DCOLOR}, d2={DSURFACE}, basis={BASIS}, "
          f"r1={R_GROWING}, r2={R_END}, inject={INJECT_STYLE}")
    print("=" * 90)

    # ── 1. 성능 벤치마크 ──
    print(f"\n  [1] Performance Benchmark ({BENCHMARK_SHOTS:,} shots)")
    print(f"  {'p':>8s} | {'--- Shared-Qubit (454q) ---':>40s} | "
          f"{'--- Interleaved (1816q) ---':>40s} | {'Speedup':>8s}")
    print(f"  {'':>8s} | {'qubits':>6s} {'init':>6s} {'sample':>8s} {'per-shot':>10s} | "
          f"{'qubits':>6s} {'init':>6s} {'sample':>8s} {'per-shot':>10s} | {'':>8s}")
    print("  " + "-" * 100)

    for p in NOISE_LIST:
        r_sq, t_init_sq, t_samp_sq, nq_sq = run_shared_qubit(p, BENCHMARK_SHOTS)
        r_il, t_init_il, t_samp_il, nq_il = run_interleaved(p, BENCHMARK_SHOTS)

        ps_sq = t_samp_sq / BENCHMARK_SHOTS * 1000  # ms per shot
        ps_il = t_samp_il / BENCHMARK_SHOTS * 1000
        speedup = t_samp_il / t_samp_sq if t_samp_sq > 0 else float('inf')

        print(f"  {p:>8.0e} | {nq_sq:>6d} {t_init_sq:>5.1f}s {t_samp_sq:>7.1f}s "
              f"{ps_sq:>8.3f}ms | "
              f"{nq_il:>6d} {t_init_il:>5.1f}s {t_samp_il:>7.1f}s "
              f"{ps_il:>8.3f}ms | {speedup:>7.2f}x")

    # ── 2. 정확성 검증 ──
    print(f"\n  [2] Accuracy Verification ({VERIFY_SHOTS:,} shots, p=1e-3)")
    print("  두 샘플러의 discard rate와 error rate가 통계적으로 일치하는지 확인")

    p = 1e-3
    r_sq, _, _, _ = run_shared_qubit(p, VERIFY_SHOTS)
    r_il, _, _, _ = run_interleaved(p, VERIFY_SHOTS)

    dr_sq = r_sq.discards / r_sq.shots
    dr_il = r_il.discards / r_il.shots
    kept_sq = r_sq.shots - r_sq.discards
    kept_il = r_il.shots - r_il.discards
    er_sq = r_sq.errors / kept_sq if kept_sq > 0 else 0
    er_il = r_il.errors / kept_il if kept_il > 0 else 0

    print(f"\n  {'':>20s} | {'Shared-Qubit':>15s} | {'Interleaved':>15s} | {'일치':>6s}")
    print("  " + "-" * 68)
    print(f"  {'Discard Rate':>20s} | {dr_sq*100:>14.4f}% | {dr_il*100:>14.4f}% | "
          f"{'✓' if abs(dr_sq - dr_il) / max(dr_il, 1e-10) < 0.15 else '✗':>6s}")
    print(f"  {'Error Rate':>20s} | {er_sq:>15.2e} | {er_il:>15.2e} | "
          f"{'✓' if abs(er_sq - er_il) / max(er_il, 1e-10) < 0.3 else '—':>6s}")
    print(f"  {'Discards':>20s} | {r_sq.discards:>15,d} | {r_il.discards:>15,d} |")
    print(f"  {'Errors':>20s} | {r_sq.errors:>15,d} | {r_il.errors:>15,d} |")
    print(f"  {'Kept':>20s} | {kept_sq:>15,d} | {kept_il:>15,d} |")

    # ── 3. 1B shots 시간 추정 ──
    print(f"\n  [3] 1B Shots 예상 시간")
    for p in NOISE_LIST:
        _, _, t_sq, _ = run_shared_qubit(p, 1000)
        _, _, t_il, _ = run_interleaved(p, 1000)
        h_sq = t_sq * 1e6 / 3600
        h_il = t_il * 1e6 / 3600
        print(f"  p={p:.0e}: Shared-Qubit={h_sq:>8.1f}h ({h_sq/24:.1f}d), "
              f"Interleaved={h_il:>8.1f}h ({h_il/24:.1f}d), "
              f"Speedup={h_il/h_sq:.2f}x")

    print()


if __name__ == '__main__':
    main()
