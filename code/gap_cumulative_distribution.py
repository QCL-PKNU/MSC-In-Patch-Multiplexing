"""Appendix plot: cumulative kept fraction vs gap threshold G.

Shows, separately for correct and error shots, what fraction of the total
physical shots survives a given gap threshold G. Comparing single-corner
(paper) with 4-corner multiplexed clarifies *why* the LER curves cross at
high gap: error shots are filtered out faster than correct shots, and the
multiplexed scheme retains enough kept shots after filtering.

x-axis: gap threshold G
y-axis: cumulative fraction of total shots with gap >= G (log scale)
  - solid  = correct (kept AND no logical error)
  - dashed = error   (kept AND logical error)
  - blue   = single-corner (stats.csv, Gidney et al.)
  - orange = 4-corner multiplexed (our 4corner_e2e_direct_2B.csv)

For d1=5 panels, the multiplexed ERROR tail beyond the last gap with
non-zero error count is shown as an extrapolation (dotted line) with
95% Clopper-Pearson CI shading. The extrapolation takes the single-corner
error curve beyond the anchor and multiplicatively translates it so the
anchor point matches the last measured multiplexed error fraction.
(The correct curve is measured directly at all gaps and does not need
extrapolation.)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import sinter
from scipy.stats import beta

from cultiv._stats_util import split_by_gap_threshold


D1_LIST = [3, 5]
NOISE_LIST = [5e-4, 1e-3, 2e-3]
GAP_ROUNDING = 5
STATS_CSV = 'assets/stats.csv'
CSV_4C = 'assets/gen/4corner_e2e_direct_2B.csv'
OUT_PATH = 'assets/gen/gap_cumulative_distribution.png'

CI_ALPHA = 0.05  # 95% CI


def clopper_pearson(k: int, n: int, alpha: float = CI_ALPHA) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k >= n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def curve_cumulative(stats, d1, p):
    """Returns gap-sorted list per (d1, p).

    Each tuple: (gap, correct_frac, error_frac,
                 correct_lo, correct_hi, error_lo, error_hi,
                 shots, correct_count, error_count)
    """
    pts = []
    for s in stats:
        m = s.json_metadata
        if m.get('d1') != d1 or m.get('p') != p:
            continue
        kept = s.shots - s.discards
        if kept <= 0:
            continue
        correct_count = max(kept - s.errors, 0)
        error_count = s.errors
        shots = s.shots
        cf = correct_count / shots
        ef = error_count / shots
        c_lo, c_hi = clopper_pearson(correct_count, shots)
        e_lo, e_hi = clopper_pearson(error_count, shots)
        gap = m.get('gap', 0)
        pts.append((
            gap, cf, ef, c_lo, c_hi, e_lo, e_hi,
            shots, correct_count, error_count,
        ))
    pts.sort(key=lambda t: t[0])
    return pts


def find_error_crossover(pts_1c, pts_4c):
    """Find the gap threshold G* where the single and multiplexed error
    fractions cross. Returns (G_star, y_star) or None if no crossing.

    Uses log-linear interpolation on consecutive gap pairs where the sign
    of (single_err - multiplexed_err) flips.
    """
    import math

    g1 = {t[0]: t[2] for t in pts_1c if t[2] > 0}
    g4 = {t[0]: t[2] for t in pts_4c if t[2] > 0}
    common = sorted(set(g1) & set(g4))
    if len(common) < 2:
        return None

    def sgn(v):
        return (v > 0) - (v < 0)

    for i in range(len(common) - 1):
        a, b = common[i], common[i + 1]
        da = g1[a] - g4[a]
        db = g1[b] - g4[b]
        if sgn(da) != sgn(db) and sgn(da) != 0:
            # Log-linear interpolation on fractions.
            la1, la4 = math.log(g1[a]), math.log(g4[a])
            lb1, lb4 = math.log(g1[b]), math.log(g4[b])
            # Solve: la1 + (t)(lb1-la1) == la4 + (t)(lb4-la4), t in [0,1].
            denom = (lb1 - la1) - (lb4 - la4)
            if denom == 0:
                continue
            t = (la4 - la1) / denom
            if 0 <= t <= 1:
                g_star = a + t * (b - a)
                y_star = math.exp(la1 + t * (lb1 - la1))
                return g_star, y_star
    return None


def extrapolate_error_tail(pts_1c, pts_4c):
    """Extrapolate the 4c error curve beyond its last non-zero point.

    Finds the last gap in pts_4c with error_count > 0 as the anchor. If 1c
    has points with gap > anchor_gap, multiplicatively translate 1c's
    error curve so the 1c value at the anchor matches 4c's anchor value.
    Returns list of (gap, error_val, error_lo, error_hi) for gaps > anchor_gap.
    """
    if not pts_4c or not pts_1c:
        return [], None

    nonzero_4c = [t for t in pts_4c if t[9] > 0]
    if not nonzero_4c:
        return [], None
    anchor_gap = nonzero_4c[-1][0]
    anchor_err_val = nonzero_4c[-1][2]

    anchor_1c = min(pts_1c, key=lambda t: abs(t[0] - anchor_gap))
    anchor_1c_err = anchor_1c[2]
    if anchor_1c_err <= 0:
        return [], None
    factor = anchor_err_val / anchor_1c_err

    extrap = []
    for t in pts_1c:
        g = t[0]
        if g <= anchor_gap:
            continue
        ef = t[2]
        e_lo = t[5]
        e_hi = t[6]
        extrap.append((g, ef * factor, e_lo * factor, e_hi * factor))
    anchor_point = (anchor_gap, anchor_err_val)
    return extrap, anchor_point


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

    sweep_1c = split_by_gap_threshold(load_paper_1c(), gap_rounding=GAP_ROUNDING)
    raw_4c = list(sinter.read_stats_from_csv_files(CSV_4C))
    sweep_4c = split_by_gap_threshold(raw_4c, gap_rounding=GAP_ROUNDING)

    fig, axes = plt.subplots(
        len(D1_LIST), len(NOISE_LIST),
        figsize=(15, 8), sharex=False, sharey=True,
    )

    for i, d1 in enumerate(D1_LIST):
        for j, p in enumerate(NOISE_LIST):
            ax = axes[i, j]

            pts_1c = curve_cumulative(sweep_1c, d1, p)
            pts_4c = curve_cumulative(sweep_4c, d1, p)

            # Single-corner (blue).
            if pts_1c:
                g = [t[0] for t in pts_1c]
                c = [t[1] for t in pts_1c]
                e_vals = [(t[0], t[2]) for t in pts_1c if t[2] > 0]
                ax.plot(g, c, color='tab:blue', linestyle='-',
                        marker='o', markersize=3, linewidth=1.2, zorder=5,
                        label='single — correct')
                if e_vals:
                    eg = [x[0] for x in e_vals]
                    ev = [x[1] for x in e_vals]
                    ax.plot(eg, ev, color='tab:blue', linestyle='--',
                            marker='o', markersize=3, linewidth=1.0, zorder=5,
                            markerfacecolor='white', markeredgewidth=0.8,
                            label='single — error')

            # Multiplexed measured (orange): only points with error_count > 0
            # for error curve; correct curve plotted at all gaps.
            if pts_4c:
                g = [t[0] for t in pts_4c]
                c = [t[1] for t in pts_4c]
                e_nonzero = [(t[0], t[2]) for t in pts_4c if t[9] > 0]
                ax.plot(g, c, color='tab:orange', linestyle='-',
                        marker='s', markersize=3, linewidth=1.2, zorder=5,
                        label='multiplexed — correct')
                if e_nonzero:
                    eg = [x[0] for x in e_nonzero]
                    ev = [x[1] for x in e_nonzero]
                    ax.plot(eg, ev, color='tab:orange', linestyle='--',
                            marker='s', markersize=3, linewidth=1.0, zorder=5,
                            markerfacecolor='white', markeredgewidth=0.8,
                            label='multiplexed — error')

                # Error-curve crossover marker for d1=3 only.
                if d1 == 3:
                    cross = find_error_crossover(pts_1c, pts_4c)
                    if cross is not None:
                        g_star, y_star = cross
                        ax.plot([g_star, g_star], [1e-11, y_star],
                                color='dimgray', linestyle=':',
                                linewidth=1.2, zorder=3)
                        ax.scatter([g_star], [y_star],
                                   s=40, facecolor='none',
                                   edgecolor='dimgray', linewidth=1.3,
                                   zorder=6)
                        ax.annotate(f'$G^* \\approx {g_star:.1f}$',
                                    xy=(g_star, 1e-11),
                                    xytext=(3, 4), textcoords='offset points',
                                    fontsize=10, color='dimgray',
                                    ha='left', va='bottom')

                # Error-tail extrapolation + CI shading for d1=5 only.
                if d1 == 5:
                    e_ex, anchor = extrapolate_error_tail(pts_1c, pts_4c)
                    if e_ex and anchor is not None:
                        ex_g = [anchor[0]] + [t[0] for t in e_ex]
                        ex_e = [anchor[1]] + [t[1] for t in e_ex]
                        ex_lo = [anchor[1]] + [t[2] for t in e_ex]
                        ex_hi = [anchor[1]] + [t[3] for t in e_ex]

                        ax.fill_between(ex_g, ex_lo, ex_hi,
                                        color='tab:orange', alpha=0.22,
                                        linewidth=0, zorder=2,
                                        label='multiplexed — error (extrap.)')
                        ax.plot(ex_g, ex_e, color='tab:orange', linestyle=':',
                                marker='s', markersize=3, linewidth=1.0, zorder=4,
                                markerfacecolor='white', markeredgewidth=0.8,
                                alpha=0.85)

            ax.set_yscale('log')
            ax.set_title(f'd1={d1}, p={p}', fontsize=12)
            ax.tick_params(axis='both', labelsize=11)
            ax.grid(True, which='major', alpha=0.4)
            ax.grid(True, which='minor', alpha=0.15)
            ax.set_ylim(bottom=1e-11)

            if i == len(D1_LIST) - 1:
                ax.set_xlabel('Gap threshold G', fontsize=13)
            if j == 0:
                ax.set_ylabel('Cumulative fraction (gap $\\geq G$)', fontsize=13)

            if i == 0 and j == 0:
                handles = [
                    mlines.Line2D([], [], color='tab:blue', linestyle='-',
                                  marker='o', markersize=4,
                                  label='single — correct'),
                    mlines.Line2D([], [], color='tab:blue', linestyle='--',
                                  marker='o', markersize=4,
                                  markerfacecolor='white',
                                  label='single — error'),
                    mlines.Line2D([], [], color='tab:orange', linestyle='-',
                                  marker='s', markersize=4,
                                  label='multiplexed — correct'),
                    mlines.Line2D([], [], color='tab:orange', linestyle='--',
                                  marker='s', markersize=4,
                                  markerfacecolor='white',
                                  label='multiplexed — error'),
                    mlines.Line2D([], [], color='tab:orange', linestyle=':',
                                  marker='s', markersize=4,
                                  markerfacecolor='white',
                                  label='multiplexed — error (extrap.)'),
                ]
                ax.legend(handles=handles, fontsize=9, loc='lower left',
                          framealpha=0.9)

    fig.suptitle(
        'Cumulative Kept Fraction vs Gap Threshold — Correct / Error Separation\n'
        '(b=Y, c=end2end-inplace-distillation, d2=15, decoder=desaturation, '
        'g=css, noise=uniform, r2=5)',
        fontsize=14,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(OUT_PATH, dpi=200)
    plt.close()
    print(f'  Saved: {OUT_PATH}')


if __name__ == '__main__':
    main()
