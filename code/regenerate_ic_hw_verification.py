"""Regenerate 4corner_ic_hw_verification.png with updated terminology
(single / multiplexed) using the measured Part 1.5 values from run_2B.log.

This avoids re-running Part 1 / Part 1.5 simulations (~10+ minutes) just
for a label-only change. Values hardcoded below are copied directly from
the "IC Discard Rate 비교" table in run_2B.log.
"""
import os

import matplotlib.pyplot as plt
import numpy as np


D1_LIST = [3, 5]
NOISE_LIST = [5e-4, 1e-3, 2e-3]
PLOT_PATH = 'assets/gen/4corner_ic_hw_verification.png'


# From run_2B.log "IC Discard Rate 비교" table.
# keyed by (d1, p): (dr_1c, dr_4c_sim, dr_4c_theory, ea_1c, ea_4c_sim, ea_4c_theory)
DATA = {
    (3, 5e-4):  (15.56,   0.0785,  0.0586,  1.1842,  1.000786, 1.000586),
    (3, 1e-3):  (28.68,   0.7765,  0.6765,  1.4021,  1.007826, 1.006811),
    (3, 2e-3):  (48.99,   6.5550,  5.7610,  1.9605,  1.070148, 1.061132),
    (5, 5e-4):  (59.33,  12.7130, 12.3895,  2.4587,  1.145646, 1.141416),
    (5, 1e-3):  (83.37,  48.9445, 48.2998,  6.0116,  1.958653, 1.934229),
    (5, 2e-3):  (97.21,  89.5490, 89.2837, 35.7910,  9.568462, 9.331599),
}


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    conditions = [(d1, p) for d1 in D1_LIST for p in NOISE_LIST]
    x_labels = [f'd={d1}\np={p:.0e}' for d1, p in conditions]
    x = np.arange(len(conditions))
    width = 0.25

    dr_1c_vals = [DATA[(d1, p)][0] for d1, p in conditions]
    dr_4c_sim_vals = [DATA[(d1, p)][1] for d1, p in conditions]
    dr_4c_th_vals = [DATA[(d1, p)][2] for d1, p in conditions]
    ea_1c_vals = [DATA[(d1, p)][3] for d1, p in conditions]
    ea_4c_sim_vals = [DATA[(d1, p)][4] for d1, p in conditions]
    ea_4c_th_vals = [DATA[(d1, p)][5] for d1, p in conditions]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # ── Left: Discard Rate ──
    ax = axes[0]
    ax.bar(x - width, dr_1c_vals, width,
           label='single (sim)', color='#1f77b4')
    ax.bar(x, dr_4c_sim_vals, width,
           label='multiplexed (sim)', color='#e74c3c')
    ax.bar(x + width, dr_4c_th_vals, width,
           label=r'multiplexed (theory $dr^4$)',
           color='#2ecc71', edgecolor='black',
           linewidth=0.8, linestyle='--')

    ax.set_ylabel('Discard Rate (%)', fontsize=13)
    ax.set_title('Injection + Cultivation Discard Rate: Single vs Multiplexed', fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=11)
    ax.tick_params(axis='y', labelsize=11)
    ax.legend(fontsize=11, loc='upper left')
    ax.set_yscale('log')
    ax.set_ylim(bottom=0.01)
    ax.grid(True, which='both', alpha=0.3, axis='y')

    # ── Right: Expected Attempts ──
    ax = axes[1]
    ax.bar(x - width, ea_1c_vals, width,
           label='single (sim)', color='#1f77b4')
    ax.bar(x, ea_4c_sim_vals, width,
           label='multiplexed (sim)', color='#e74c3c')
    ax.bar(x + width, ea_4c_th_vals, width,
           label=r'multiplexed (theory $dr^4$)',
           color='#2ecc71', edgecolor='black',
           linewidth=0.8, linestyle='--')

    ax.set_ylabel('Expected Attempts', fontsize=13)
    ax.set_title('Injection + Cultivation Expected Attempts: Single vs Multiplexed', fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=11)
    ax.tick_params(axis='y', labelsize=11)
    ax.legend(fontsize=11, loc='upper left')
    ax.set_yscale('log')
    ax.grid(True, which='both', alpha=0.3, axis='y')

    fig.suptitle(
        'Discard rate and expected attempts comparison for '
        'Injection + Cultivation without Escape stage',
        fontsize=16, y=0.97,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(PLOT_PATH, dpi=200, bbox_inches='tight')
    pdf_path = os.path.splitext(PLOT_PATH)[0] + '.pdf'
    plt.savefig(pdf_path, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {PLOT_PATH}')
    print(f'  Saved: {pdf_path}')


if __name__ == '__main__':
    main()
