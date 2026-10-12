"""Overlay parallel-translated 1-corner extrapolation + CI shading on the
d=5, p=5e-4 4-corner curve of e2e_cost.

Strategy:
- No shading on measured 4-corner data.
- For d=5, p=5e-4 only: take the 1-corner curve (paper data), shift it in
  log-log space so its gap-matched anchor lines up with the last measured
  4-corner point, then plot the portion beyond that anchor as extrapolation.
  The shift is a pure multiplicative (parallel) translation.
- CI shading is drawn ONLY around the extrapolated region, not the measured
  4-corner points.

Does NOT modify run_experiment.py, CSVs, or the original PNG. Produces
assets/gen/e2e_cost_1c_vs_4c_ci.png.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

import matplotlib.pyplot as plt
import sinter
from scipy.stats import beta

from cultiv._stats_util import split_by_gap_threshold


D1_LIST = [3, 5]
NOISE_LIST = [5e-4, 1e-3, 2e-3]
D1_COLORS = {3: 'tab:blue', 5: 'tab:orange'}
P_MARKERS = {5e-4: 'o', 1e-3: 'v', 2e-3: '*'}
GAP_ROUNDING = 5
BASIS = 'Y'
GATESET = 'css'
R_END = 5
PLOT_DIR = 'assets/gen'
STATS_CSV = 'assets/stats.csv'
CSV_2B = 'assets/gen/4corner_e2e_direct_2B.csv'

CI_ALPHA = 0.05  # 95% CI


def clopper_pearson(k: int, n: int, alpha: float = CI_ALPHA) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k >= n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def curve_points(stats, d1, p):
    """Returns gap-sorted list of (gap, ea, le, ea_lo, ea_hi, le_lo, le_hi)."""
    pts = []
    for s in stats:
        m = s.json_metadata
        if m.get('d1') != d1 or m.get('p') != p:
            continue
        shots = s.shots
        kept = shots - s.discards
        errors = s.errors
        if kept <= 0 or errors <= 0:
            continue
        ea = (shots + 1) / (kept + 1)
        le = errors / kept
        le_lo, le_hi = clopper_pearson(errors, kept)
        k_lo, k_hi = clopper_pearson(kept, shots)
        ea_lo = 1.0 / k_hi if k_hi > 0 else 1.0
        ea_hi = 1.0 / k_lo if k_lo > 0 else float('inf')
        gap = m.get('gap', 0)
        pts.append((gap, ea, le, ea_lo, ea_hi, le_lo, le_hi))
    pts.sort(key=lambda t: t[0])
    return pts


def extrapolate_from_1c(pts_1c, pts_4c):
    """Parallel-translate 1c curve to align with 4c's last measured point.
    Returns the tail of 1c (points with gap beyond the anchor) shifted
    multiplicatively in EA and LER so the anchor coincides with 4c's last point.
    """
    if not pts_4c or not pts_1c:
        return []
    gap_4c_last, ea_4c_last, ler_4c_last, *_ = pts_4c[-1]
    anchor_1c = min(pts_1c, key=lambda t: abs(t[0] - gap_4c_last))
    anchor_gap, ea_a, ler_a, *_ = anchor_1c
    ea_factor = ea_4c_last / ea_a
    ler_factor = ler_4c_last / ler_a
    extrap = []
    for t in pts_1c:
        g, ea, ler, ea_lo, ea_hi, ler_lo, ler_hi = t
        if g <= anchor_gap:
            continue
        extrap.append((
            g,
            ea * ea_factor,
            ler * ler_factor,
            ea_lo * ea_factor,
            ea_hi * ea_factor,
            ler_lo * ler_factor,
            ler_hi * ler_factor,
        ))
    return extrap


def load_paper_1c():
    all_stats = sinter.read_stats_from_csv_files(STATS_CSV)
    return [
        s.with_edits(json_metadata={**s.json_metadata, 'corners': 1})
        for s in all_stats
        if s.json_metadata.get('c') == 'end2end-inplace-distillation'
        and s.json_metadata.get('d1') in D1_LIST
        and s.json_metadata.get('p') in NOISE_LIST
    ]


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    raw_1c = load_paper_1c()
    sweep_1c = split_by_gap_threshold(raw_1c, gap_rounding=GAP_ROUNDING)

    raw_4c = list(sinter.read_stats_from_csv_files(CSV_2B))
    sweep_4c = split_by_gap_threshold(raw_4c, gap_rounding=GAP_ROUNDING)

    fig, ax = plt.subplots(figsize=(15, 7.5))

    for d1 in D1_LIST:
        color = D1_COLORS[d1]
        for p in NOISE_LIST:
            marker = P_MARKERS[p]

            pts_1c = curve_points(sweep_1c, d1, p)
            pts_4c = curve_points(sweep_4c, d1, p)

            if pts_1c:
                x1 = [t[1] for t in pts_1c]
                y1 = [t[2] for t in pts_1c]
                ax.plot(x1, y1, marker=marker, color=color, markersize=4,
                        linewidth=1.0, zorder=5,
                        label=f'd1={d1}, r1={d1}, p={p} (single)')

            if pts_4c:
                x4 = [t[1] for t in pts_4c]
                y4 = [t[2] for t in pts_4c]
                ax.plot(x4, y4, marker=marker, color=color, markersize=4,
                        linewidth=1.0, linestyle='--', zorder=5,
                        markerfacecolor='white', markeredgewidth=1.2,
                        markeredgecolor=color,
                        label=f'd1={d1}, r1={d1}, p={p} (multiplexed)')

                # Extrapolation + CI shading: all d=5 curves.
                if d1 == 5:
                    extrap = extrapolate_from_1c(pts_1c, pts_4c)
                    if extrap:
                        anchor_ea = pts_4c[-1][1]
                        anchor_ler = pts_4c[-1][2]
                        ex_ea = [anchor_ea] + [t[1] for t in extrap]
                        ex_ler = [anchor_ler] + [t[2] for t in extrap]
                        ax.plot(ex_ea, ex_ler,
                                marker=marker, color=color, markersize=4,
                                linewidth=1.0, linestyle=':', zorder=4,
                                markerfacecolor='white', markeredgewidth=1.0,
                                markeredgecolor=color, alpha=0.7,
                                label=f'd1={d1}, p={p} (multiplexed extrap.)')

                        ex_ea_lo = [anchor_ea] + [t[3] for t in extrap]
                        ex_ea_hi = [anchor_ea] + [t[4] for t in extrap]
                        ex_ler_lo = [anchor_ler] + [t[5] for t in extrap]
                        ex_ler_hi = [anchor_ler] + [t[6] for t in extrap]
                        poly_x = ex_ea_lo + list(reversed(ex_ea_hi))
                        poly_y = ex_ler_hi + list(reversed(ex_ler_lo))
                        ax.fill(poly_x, poly_y, color=color, alpha=0.18,
                                zorder=2, linewidth=0)

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Expected Attempts per Kept Shot', fontsize=13)
    ax.set_ylabel('Logical Error Rate (per Kept Shot)', fontsize=13)
    ax.tick_params(axis='both', labelsize=11)

    title = 'End-to-End Cost of Magic State Cultivation'
    subtitle = (f'b={BASIS}, c=end2end-inplace-distillation, d2=15, '
                f'decoder=desaturation, g={GATESET}, noise=uniform, r2={R_END}')
    ax.set_title(f'{title}\n{subtitle}', fontsize=13)

    ax.set_xlim(left=0.8)
    ax.grid(True, which='major', alpha=0.4, linewidth=0.8)
    ax.grid(True, which='minor', alpha=0.15, linewidth=0.5)
    ax.legend(fontsize=9, loc='lower right', ncol=2, framealpha=0.9,
              title='solid = single (paper),  dashed = multiplexed (ours),  dotted = extrapolation',
              title_fontsize=9)

    plt.tight_layout()
    out_path = os.path.join(PLOT_DIR, 'e2e_cost_1c_vs_4c_ci.png')
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"  Saved: {out_path}")


if __name__ == '__main__':
    main()
