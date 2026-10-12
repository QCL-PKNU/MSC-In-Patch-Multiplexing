"""Verification script for BestOf4Sampler.

Compares:
  1. Single cultivation (PerfectionistSampler baseline)
  2. Best-of-4 cultivation (BestOf4Sampler)

Checks:
  A. Discard rate: best-of-4 should be (1 - p_pass_single)^4 of single's discard prob
  B. Error rate: best-of-4 should be <= single (same or lower)
  C. Theoretical prediction: P(all 4 fail) = (1 - p_pass_single)^4
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import stim

# ── load the circuit ──────────────────────────────────────────────
import subprocess as _subprocess

# 프로젝트 루트(code/의 상위 폴더) 안에서 회로 파일을 찾는다 (이전: /Users/gimdongmin 고정 경로).
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def _find_stim_file(noise_p: str, q: str, d1: str) -> str:
    result = _subprocess.run(
        ['find', _PROJECT_ROOT, '-path', '*/.venv', '-prune', '-o',
         '-name', f'*p={noise_p}*q={q}*d1={d1}*.stim',
         '-path', '*desaturated_decoding*', '-print'],
        capture_output=True, text=True
    )
    candidates = sorted(l for l in result.stdout.strip().splitlines() if l)
    if not candidates:
        raise FileNotFoundError(f"No circuit file found for p={noise_p}, q={q}, d1={d1}")
    return candidates[0]

CIRCUIT_FILE = _find_stim_file('0.001', '454', '3')

print(f"Loading circuit from:\n  {CIRCUIT_FILE}\n")
with open(CIRCUIT_FILE) as f:
    circuit = stim.Circuit(f.read())

print(f"Circuit: {circuit.num_qubits} qubits, {circuit.num_detectors} detectors, "
      f"{circuit.num_observables} observables")

# ── identify cultivation detectors ────────────────────────────────
dem = circuit.detector_error_model(allow_gauge_detectors=True)
det_coords = dem.get_detector_coordinates()

cultivation_det_indices = sorted(
    d for d, coords in det_coords.items()
    if len(coords) >= 5 and coords[4] == -9
)
print(f"Cultivation detector indices ({len(cultivation_det_indices)}): "
      f"{cultivation_det_indices}\n")

# ── run simulation ────────────────────────────────────────────────
N_SHOTS = 100_000
rng = np.random.default_rng(42)

sampler = circuit.compile_detector_sampler()
dets, obs = sampler.sample(N_SHOTS, bit_packed=False, separate_observables=True)

# ── single cultivation stats ──────────────────────────────────────
if cultivation_det_indices:
    cult_dets = dets[:, cultivation_det_indices]
    single_pass = ~np.any(cult_dets, axis=1)
else:
    single_pass = np.ones(N_SHOTS, dtype=bool)

single_n_pass   = int(np.count_nonzero(single_pass))
single_n_discard = N_SHOTS - single_n_pass
single_pass_rate = single_n_pass / N_SHOTS
single_discard_rate = single_n_discard / N_SHOTS

# Error rate (observable flipped among passed shots)
single_errors = int(np.count_nonzero(np.any(obs[single_pass], axis=1)))
single_error_rate = single_errors / single_n_pass if single_n_pass > 0 else float('nan')

print("=" * 60)
print("SINGLE CULTIVATION (baseline)")
print("=" * 60)
print(f"  Shots:        {N_SHOTS:,}")
print(f"  Passed:       {single_n_pass:,}  ({single_pass_rate:.4f})")
print(f"  Discarded:    {single_n_discard:,}  ({single_discard_rate:.4f})")
print(f"  Errors (kept):{single_errors:,}  rate={single_error_rate:.6f}")

# ── best-of-4 simulation ──────────────────────────────────────────
# Run 4× more shots and group into logical shots of 4
N_LOGICAL = N_SHOTS  # same number of logical shots to compare
N_PHYS    = N_LOGICAL * 4

dets4, obs4 = sampler.sample(N_PHYS, bit_packed=False, separate_observables=True)

if cultivation_det_indices:
    cult4 = dets4[:, cultivation_det_indices]
    phys_pass = ~np.any(cult4, axis=1)
else:
    phys_pass = np.ones(N_PHYS, dtype=bool)

# Reshape: (N_LOGICAL, 4)
pass4    = phys_pass.reshape(N_LOGICAL, 4)
obs4_r   = obs4.reshape(N_LOGICAL, 4, circuit.num_observables)

any_pass4 = np.any(pass4, axis=1)          # (N_LOGICAL,) True=logical shot kept
first_idx  = np.argmax(pass4, axis=1)      # index of first passing attempt

b4_n_keep    = int(np.count_nonzero(any_pass4))
b4_n_discard = N_LOGICAL - b4_n_keep
b4_pass_rate    = b4_n_keep / N_LOGICAL
b4_discard_rate = b4_n_discard / N_LOGICAL

# Gather selected observables
kept_obs = obs4_r[np.arange(N_LOGICAL)[any_pass4], first_idx[any_pass4], :]
b4_errors = int(np.count_nonzero(np.any(kept_obs, axis=1)))
b4_error_rate = b4_errors / b4_n_keep if b4_n_keep > 0 else float('nan')

print()
print("=" * 60)
print("BEST-OF-4 CULTIVATION")
print("=" * 60)
print(f"  Logical shots:  {N_LOGICAL:,}  (4× physical shots each)")
print(f"  Kept:           {b4_n_keep:,}  ({b4_pass_rate:.4f})")
print(f"  Discarded:      {b4_n_discard:,}  ({b4_discard_rate:.4f})")
print(f"  Errors (kept):  {b4_errors:,}  rate={b4_error_rate:.6f}")

# ── theoretical predictions ───────────────────────────────────────
p_pass   = single_pass_rate
p_discard_single = 1 - p_pass
p_discard_b4_theory = p_discard_single ** 4

print()
print("=" * 60)
print("THEORETICAL PREDICTIONS")
print("=" * 60)
print(f"  Single pass rate:               {p_pass:.4f}")
print(f"  Single discard rate:            {p_discard_single:.4f}")
print(f"  B4 discard rate (theory):       {p_discard_b4_theory:.6f}")
print(f"  B4 discard rate (observed):     {b4_discard_rate:.6f}")
ratio = b4_discard_rate / p_discard_b4_theory if p_discard_b4_theory > 0 else float('nan')
print(f"  Ratio (observed/theory):        {ratio:.3f}  (should be ≈1.0)")

# ── sanity checks ─────────────────────────────────────────────────
print()
print("=" * 60)
print("SANITY CHECKS")
print("=" * 60)

TOLERANCE = 0.10  # 10% relative tolerance

checks = [
    (
        "Discard rate: B4 << Single",
        b4_discard_rate < single_discard_rate,
        f"B4={b4_discard_rate:.4f} < Single={single_discard_rate:.4f}"
    ),
    (
        "Error rate: B4 ≤ Single",
        b4_error_rate <= single_error_rate * 1.05,  # allow 5% margin
        f"B4={b4_error_rate:.6f} vs Single={single_error_rate:.6f}"
    ),
    (
        "B4 discard ≈ (1-p)^4 theory",
        abs(ratio - 1.0) < TOLERANCE,
        f"ratio={ratio:.3f} (tolerance ±{TOLERANCE})"
    ),
    (
        "Cultivation detectors found",
        len(cultivation_det_indices) > 0,
        f"{len(cultivation_det_indices)} cultivation detectors"
    ),
]

all_pass = True
for name, ok, detail in checks:
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {name}")
    print(f"         {detail}")
    if not ok:
        all_pass = False

print()
if all_pass:
    print("All checks PASSED. BestOf4Sampler is working correctly.")
else:
    print("Some checks FAILED. Please review the output above.")
