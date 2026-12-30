"""Figure 11. The paper's scaled single-site continuation, starting at the last
multiplexed count of at least ten. All measurements stay in their own table.
Run via pytest-outer-diagnostic in the research worktree or from the release
folder with python3 fig11_reference_sparse_20261224.py (NumPy, SciPy, Matplotlib).
"""
from pathlib import Path
import csv, hashlib, json, shutil
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import beta
FILE = Path(__file__).resolve()
OUT = FILE.parent / 'reproduced'
PS = (0.0005, 0.001, 0.002)
CUTOFF = 10
BLUE, ORANGE = ('tab:blue', 'tab:orange')

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def load(f):
    return json.loads(f.read_bytes())

def read(f):
    with f.open(newline='') as s:
        return list(csv.DictReader(s))

def save(f, rows):
    with (OUT / f).open('w', newline='') as s:
        w = csv.DictWriter(s, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def getdata():
    src = FILE.parent
    info = load(src / 'source.json')
    assert sha(src / 'measured.csv') == info['measured_sha256']
    shutil.copyfile(src / 'measured.csv', OUT / 'measured.csv')
    (OUT / 'source.json').write_text(json.dumps(info, indent=2, ensure_ascii=False) + '\n')
    all_data = {}
    for r in read(src / 'measured.csv'):
        key = (int(r['d']), float(r['p']), r['method'])
        g, n, k, e = [int(r[f]) for f in ('G_label', 'attempts', 'kept', 'errors')]
        assert 0 <= e <= k <= n and int(r['correct']) == k - e
        assert float(r['error_fraction']) == e / n and float(r['correct_fraction']) == (k - e) / n
        if key[2] == 'connected':
            assert n == 2000000000
        all_data.setdefault(key, {})[g] = dict(n=n, k=k, e=e, correct=(k - e) / n, err=e / n)
    assert len(all_data) == 12
    return (all_data, info)

def bounds(r):
    n, e = (r['n'], r['e'])
    return (float(beta.ppf(0.025, e, n - e + 1)) if e else 0.0, float(beta.isf(0.025, e + 1, n - e)))

def project(all_data, p):
    ref, mux = (all_data[5, p, 'Gidney'], all_data[5, p, 'connected'])
    assert set(ref) == set(mux)
    a = max((g for g in mux if mux[g]['e'] >= CUTOFF))
    assert ref[a]['e'] > 0
    s = mux[a]['err'] / ref[a]['err']
    tail = []
    for g in sorted(mux):
        if g <= a:
            continue
        assert mux[g]['e'] < CUTOFF
        lo, hi = bounds(ref[g])
        y = ref[g]['err'] * s
        tail.append(dict(p=p, anchor=a, anchor_errors=mux[a]['e'], G=g, measured_mux_errors=mux[g]['e'], measured_mux_fraction=mux[g]['err'], reference_errors=ref[g]['e'], scale=s, extrapolated_fraction=y if y > 0 else '', shaded_lower=lo * s, shaded_upper=hi * s, display='extrapolation' if y > 0 else 'upper_shading_only'))
    return (a, tail)

def panel(ax, data, d, p, tails, small=False):
    size = 2.7 if small else 3
    for method, color, sym in [('Gidney', BLUE, 'o'), ('connected', ORANGE, 's')]:
        ds = data[d, p, method]
        g = sorted(ds)
        ax.plot(g, [ds[v]['correct'] for v in g], color=color, linestyle='-', marker=sym, markersize=size, linewidth=1.2, zorder=5)
        anchored = d == 5 and method == 'connected'
        last = tails[p][0] if anchored else max(g)
        shown = [v for v in g if v <= last and ds[v]['e'] > 0]
        line, = ax.plot(shown, [ds[v]['err'] for v in shown], color=color, linestyle='--', marker=sym, markersize=size, linewidth=1.0, zorder=5, markerfacecolor='white', markeredgewidth=0.8)
        assert list(line.get_xdata()) == [v for v in g if ds[v]['e'] >= (CUTOFF if anchored else 1)]
        if anchored:
            a, forecast = tails[p]
            lower = [ds[a]['err']] + [r['shaded_lower'] for r in forecast]
            upper = [ds[a]['err']] + [r['shaded_upper'] for r in forecast]
            x = [a] + [r['G'] for r in forecast]
            ax.fill_between(x, np.maximum(lower, 1e-13), upper, color=ORANGE, alpha=0.22, linewidth=0, zorder=2)
            valid = [r for r in forecast if r['reference_errors'] > 0]
            line, = ax.plot([a] + [r['G'] for r in valid], [ds[a]['err']] + [r['extrapolated_fraction'] for r in valid], color=ORANGE, ls=':', lw=1.2, marker='s', markersize=size, markerfacecolor='white', markeredgewidth=0.8, zorder=4, alpha=0.85)
            assert not any((g in line.get_xdata() for g in x if data[5, p, 'Gidney'][g]['e'] == 0))
    ax.set_yscale('log')
    ax.set_title(f'd1={d}, p={p}', fontsize=11 if small else 12)
    ax.tick_params(axis='both', labelsize=10 if small else 11)
    ax.grid(True, which='major', alpha=0.4)
    ax.grid(True, which='minor', alpha=0.15)
    if d == 5:
        ax.set_xlabel('Gap threshold G', fontsize=12 if small else 13)
    if p == PS[0]:
        ax.set_ylabel('Cumulative fraction (gap $\\geq G$)', fontsize=12 if small else 13)

def render_panel(data, info, tails, small):
    ds = [5] if small else [3, 5]
    stem = 'Figure11_d5' if small else 'Figure11'
    fig, axes = plt.subplots(len(ds), 3, squeeze=False, figsize=(11.6, 2.85) if small else (15, 8), sharey=True)
    for i, d in enumerate(ds):
        for j, p in enumerate(PS):
            panel(axes[i, j], data, d, p, tails, small)
    top = axes[0, 0].get_ylim()[1]
    axes[0, 0].set_ylim(1e-11, top)
    if not small:
        handles = []
        for label, (color, ls, sym) in zip(info['legend'], [(BLUE, '-', 'o'), (BLUE, '--', 'o'), (ORANGE, '-', 's'), (ORANGE, '--', 's'), (ORANGE, ':', 's')]):
            handles.append(Line2D([], [], color=color, linestyle=ls, marker=sym, markersize=4, markerfacecolor=color if ls == '-' else 'white', label=label))
        axes[0, 0].legend(handles=handles, fontsize=9, loc='lower left', framealpha=0.9)
        fig.suptitle(info['title'], fontsize=14)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
    else:
        fig.subplots_adjust(left=0.073, right=0.987, top=0.881, bottom=0.2, wspace=0.067)
    fig.savefig(OUT / (stem + '.pdf'), metadata={'Title': 'Cumulative kept fractions with scaled single-site tails'})
    fig.savefig(OUT / (stem + '.svg'))
    fig.savefig(OUT / (stem + '.png'), dpi=240)
    fig.savefig(OUT / (stem + '_preview.png'), dpi=130 if small else 107)
    plt.close(fig)

def render(output_dir):
    global OUT
    OUT = Path(output_dir).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    data, info = getdata()
    tails = {p: project(data, p) for p in PS}
    assert [tails[p][0] for p in PS] == [80, 85, 70]
    assert [sum((t['reference_errors'] > 0 for t in tails[p][1])) for p in PS] == [11, 7, 3]
    save('extrapolated.csv', [v for p in PS for v in tails[p][1]])
    with mpl.rc_context({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'svg.fonttype': 'none'}):
        for small in (False, True):
            render_panel(data, info, tails, small)
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('reproduced'))
    render(parser.parse_args().output)
