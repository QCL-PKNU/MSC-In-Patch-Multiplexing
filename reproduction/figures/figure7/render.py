"""Regenerate manuscript Fig. 7 from certified counts (no new circuit runs)."""
from pathlib import Path
import csv
import hashlib
import json
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
SCRIPT = Path(__file__).resolve()
OUT = SCRIPT.parent / 'reproduced'
TITLE = 'End-to-End Cost of Magic State Cultivation'
SUBTITLE = 'b=Y, c=end2end-inplace-distillation, d2=15, decoder=desaturation, g=css, noise=uniform, r2=5'
LEGEND = 'solid = single (paper),  dashed = multiplexed (ours),  dotted = extrapolation'
P = {0.0005: 'o', 0.001: 'v', 0.002: '*'}
CUTOFF = 10
FIELDS = ['figure_x', 'logical_error', 'attempts_lo', 'attempts_hi', 'logical_lo', 'logical_hi']

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def save(name, rows):
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def sources():
    root = SCRIPT.parent
    info = json.loads((root / 'source.json').read_text())
    assert sha(root / 'measured.csv') == info['measured_sha256']
    return (read(root / 'measured.csv'), info)

def group(rows):
    data = {}
    for r in rows:
        d, p, m = (int(r['d']), float(r['p']), r['method'])
        g, n, k, e = [int(r[f]) for f in ('G_dB', 'shots', 'kept', 'errors')]
        assert int(r['D']) == 15 and 0 <= e <= k <= n and (k > 0)
        if m == 'connected':
            assert n == 2000000000
        assert float(r['figure_x']) == (n + 1) / (k + 1)
        assert float(r['logical_error']) == e / k
        tab = data.setdefault((d, p, m), {})
        assert g not in tab
        tab[g] = (g, *(float(r[f]) for f in FIELDS), e)
    assert len(data) == 12 and len(rows) == 240
    for tab in data.values():
        assert list(tab) == sorted(tab)
        assert np.all(np.diff([z[-1] for z in tab.values()]) <= 0)
    return data

def curve(data, d, p, m, cutoff=1):
    return [z[:-1] for g, z in data[d, p, m].items() if g > 0 and z[-1] >= cutoff]

def project(data, p):
    first = curve(data, 5, p, 'Gidney')
    fourth = curve(data, 5, p, 'connected', CUTOFF)
    a, x, y, *_ = fourth[-1]
    one = data[5, p, 'Gidney']
    four = data[5, p, 'connected']
    assert one[a][-1] > 0 and set(one) == set(four)
    sx, sy = (x / one[a][1], y / one[a][2])
    tail = []
    for g, x1, y1, lx, hx, ly, hy in first:
        if g <= a:
            continue
        assert four[g][-1] < CUTOFF
        tail.append(dict(d=5, p=p, anchor_G=a, anchor_errors=four[a][-1], G_dB=g, reference_errors=one[g][-1], observed_four_site_errors=four[g][-1], scale_x=sx, scale_y=sy, projected_x=x1 * sx, projected_y=y1 * sy, scaled_x_low=lx * sx, scaled_x_high=hx * sx, scaled_y_low=ly * sy, scaled_y_high=hy * sy))
    assert a == {0.0005: 80, 0.001: 85, 0.002: 70}[p]
    assert [r['G_dB'] for r in tail] == {0.0005: [*range(85, 131, 5), 131], 0.001: [90, 95, 100, 105, 110, 115, 116], 0.002: [75, 80, 85]}[p]
    return tail

def plot(data, tails, audit=False):
    fig, ax = plt.subplots(figsize=(15, 7.5))
    for d, color in ((3, 'tab:blue'), (5, 'tab:orange')):
        for p, mark in P.items():
            for method in ['Gidney', 'connected']:
                single = method == 'Gidney'
                last = CUTOFF if d == 5 and (not single) else 1
                pts = curve(data, d, p, method, last)
                label = 'single' if single else 'multiplexed'
                ax.plot([r[1] for r in pts], [r[2] for r in pts], marker=mark, ms=4, ls='-' if single else '--', lw=1, color=color, mfc=color if single else 'white', mew=1 if single else 1.2, label=f'd1={d}, r1={d}, p={p} ({label})', zorder=5)
            if d != 5:
                continue
            a, x, y, *_ = pts[-1]
            tail = tails[p]
            assert a == tail[0]['anchor_G']

            def seq(col, start):
                return [start] + [r[col] for r in tail]
            ax.plot(seq('projected_x', x), seq('projected_y', y), color=color, ls=':', lw=1.15, marker=mark, ms=4, mfc='white', mew=1.0, alpha=0.82, zorder=4, label=f'd1=5, p={p} (multiplexed extrap.)')
            xs = seq('scaled_x_low', x) + seq('scaled_x_high', x)[::-1]
            ys = seq('scaled_y_high', y) + seq('scaled_y_low', y)[::-1]
            ax.fill(xs, ys, color=color, alpha=0.18, lw=0, zorder=2)
            if audit:
                few = [v for g, v in data[5, p, 'connected'].items() if g > a and v[-1] > 0]
                ax.scatter([v[1] for v in few], [v[2] for v in few], s=21, marker='x', linewidths=1.0, color='#384651', zorder=6, label='1–9 observed errors' if p == 0.0005 else '_nolegend_')
    assert len(ax.lines) == 15
    assert sum((line.get_linestyle() == ':' for line in ax.lines)) == 3
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(left=0.8)
    ax.set_xlabel('Expected Attempts per Kept Shot', fontsize=13)
    ax.set_ylabel('Logical Error Rate (per Kept Shot)', fontsize=13)
    ax.tick_params(axis='both', labelsize=11)
    ax.set_title(TITLE + '\n' + SUBTITLE, fontsize=13)
    ax.grid(True, which='major', alpha=0.4, linewidth=0.8)
    ax.grid(True, which='minor', alpha=0.15, linewidth=0.5)
    ax.legend(fontsize=9, loc='lower right', ncol=2, framealpha=0.9, title=LEGEND, title_fontsize=9)
    fig.tight_layout()
    if audit:
        fig.savefig(OUT / 'Figure7_observations.png', dpi=160)
    else:
        for ext in ['pdf', 'png', 'svg']:
            fig.savefig(OUT / ('Figure7.' + ext), dpi=220)
        fig.savefig(OUT / 'Figure7_preview.png', dpi=115)
    plt.close(fig)

def render(output_dir):
    global OUT
    OUT = Path(output_dir).resolve()
    OUT.mkdir(exist_ok=True, parents=True)
    raw, info = sources()
    data = group(raw)
    tails = {p: project(data, p) for p in P}
    estimates = [r for p in P for r in tails[p]]
    assert len(estimates) == 21
    save('extrapolated.csv', estimates)
    for r in raw:
        g, e = (int(r['G_dB']), int(r['errors']))
        sparse = int(r['d']) == 5 and r['method'] == 'connected' and (e < CUTOFF)
        r['display'] = 'G0_table_only' if not g else 'zero_errors' if not e else 'sparse_overlay_only' if sparse else 'measured'
    save('measured.csv', raw)
    info.update(measured_sha256=sha(OUT / 'measured.csv'), min_errors=CUTOFF, title=TITLE, subtitle=SUBTITLE, estimates=len(estimates))
    (OUT / 'source.json').write_text(json.dumps(info, indent=2) + '\n')
    with mpl.rc_context({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'svg.fonttype': 'none'}):
        plot(data, tails)
        plot(data, tails, True)
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('reproduced'))
    render(parser.parse_args().output)
