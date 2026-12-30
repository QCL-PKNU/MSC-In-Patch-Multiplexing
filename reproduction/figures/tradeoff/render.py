"""Render Figure 13 from the released estimates and pointwise intervals."""
from pathlib import Path
import csv
import json
import math
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.ticker import FuncFormatter, NullLocator
from matplotlib.transforms import Bbox
from pypdf import PdfReader, PdfWriter
from pypdf.generic import RectangleObject

INPUT = Path(__file__).resolve().parent
STEM = 'Figure13'
DS = (15,19,23,27,31)
RATES = (.001,.002,.003,.004)
MARKERS = {15:'o',19:'^',23:'s',27:'D',31:'P'}
XLIM, YLIM = (.5,7), (.5,9)


def read_rows(name):
    with (INPUT/name).open(newline='') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key, value in list(row.items()):
            if key in ('d','D','N'):
                row[key] = int(value)
            elif key not in ('marker','color','source_release','interval_method'):
                row[key] = float(value)
    return rows


def render(output_dir):
    OUT = Path(output_dir).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    plotted = read_rows('scatter_points.csv')
    ratios = {(r['d'],r['D'],r['p']):r for r in read_rows('ratios.csv')}
    assert len(plotted) == len(ratios) == 40
    for point in plotted:
        r = ratios[point['d'],point['D'],point['p']]
        assert point['cost'] == r['cost_ratio']
        assert point['cost_low95'] == r['cost_low95'] and point['cost_high95'] == r['cost_high95']
        assert point['speedup'] == 1/r['rounds_ratio']
        assert point['speed_low95'] == 1/r['rounds_high95'] and point['speed_high95'] == 1/r['rounds_low95']
        assert math.isclose(point['cost'],r['mux_qr']/r['gidney_qr'],rel_tol=1e-13)
        assert math.isclose(point['speedup'],r['gidney_rounds']/r['mux_rounds'],rel_tol=1e-13)
        assert XLIM[0] < point['cost_low95'] <= point['cost'] <= point['cost_high95'] < XLIM[1]
        assert YLIM[0] < point['speed_low95'] <= point['speedup'] <= point['speed_high95'] < YLIM[1]
    COLORS = {d:[next(r['color'] for r in plotted if r['d']==d and r['p']==p)
                 for p in RATES] for d in (3,5)}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,
        'font.weight':'normal','axes.titleweight':'normal','axes.labelweight':'normal',
        'axes.labelsize':8,'xtick.labelsize':6.75,'ytick.labelsize':6.75,
        'axes.linewidth':.65,'xtick.major.width':.5,'ytick.major.width':.5,
        'xtick.major.size':2.5,'ytick.major.size':2.5,
        'text.color':'black','axes.labelcolor':'black',
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
    fig = plt.figure(figsize=(183/25.4, 100/25.4))
    ax = fig.add_axes([.115,.19,.855,.71])
    ax.set_xscale('linear')
    ax.set_yscale('linear')
    ax.set_xlim(XLIM)
    ax.set_ylim(YLIM)
    ax.set_xticks([.5,*range(1,8)])
    ax.set_yticks([.5,*range(1,10)])
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda value,_:f'{value:g}×'))
        axis.set_minor_locator(NullLocator())
    ax.spines[['top','right']].set_visible(False)
    ax.set_xlabel('Mean qubit×rounds ratio, C\n(Multiplexing / Single)',labelpad=7)
    ax.set_ylabel('Completion speedup, S\n(Single / Multiplexing)',labelpad=8)
    ax.set_axisbelow(True)
    ax.grid(color='#ededed',linewidth=.45)
    ax.axhspan(YLIM[0],1,color='#f5f6f7',zorder=0)
    ax.axhline(1,color='#8a8a8a',linewidth=.8,zorder=1)
    ax.axvline(1,color='#b0b0b0',linewidth=.65,linestyle=(0,(2,3)),zorder=1)
    diag = np.linspace(1,XLIM[1],150)
    ax.plot(diag,diag,color='#555555',linewidth=.85,linestyle=(0,(4,3)),zorder=1)
    assert np.array_equal(ax.lines[-1].get_xdata(),ax.lines[-1].get_ydata())
    no_speedup_label=ax.text(6.8,.93,'No speedup',ha='right',va='top',fontsize=6.5,color='#707070')
    # Render all uncertainty bars before symbols, without moving any data point.
    for r in plotted:
        ax.errorbar(r['cost'],r['speedup'],
            xerr=[[r['cost']-r['cost_low95']],[r['cost_high95']-r['cost']]],
            yerr=[[r['speedup']-r['speed_low95']],[r['speed_high95']-r['speedup']]],
            fmt='none',ecolor=r['color'],alpha=.25,elinewidth=.40,
            capsize=1.2,capthick=.40,zorder=2)
    symbols = []
    for r in plotted:
        line = ax.plot(r['cost'],r['speedup'],linestyle='none',marker=r['marker'],
            markersize=4.7,markerfacecolor=r['color'],markeredgecolor='white',
            markeredgewidth=.45,zorder=4)[0]
        assert float(line.get_xdata()[0]) == r['cost']
        assert float(line.get_ydata()[0]) == r['speedup']
        symbols.append(line)
    ax.plot(1,1,marker='X',markersize=6,color='#353535',markeredgecolor='white',
            markeredgewidth=.5,linestyle='none',zorder=6)
    baseline_label = ax.annotate('Gidney (1×, 1×)',xy=(1,1),xytext=(.55,.68),
        ha='left',va='center',fontsize=6.5,color='#454545',zorder=6)
    example = next(r for r in plotted if r['d']==5 and r['D']==31 and r['p']==.003)
    example_text = ax.annotate(
        f"d = 5, D = 31, p = 0.3%\n{example['cost']:.2f}× qubit×rounds · {example['speedup']:.2f}× speedup",
        xy=(example['cost'],example['speedup']),xytext=(1.10,8.65),
        ha='left',va='top',fontsize=6.5,color=COLORS[5][2],
        arrowprops=dict(arrowstyle='->',color=COLORS[5][2],linewidth=.7,
                        mutation_scale=7,shrinkA=4,shrinkB=2.5,
                        connectionstyle='angle3,angleA=0,angleB=90'),
        bbox=dict(facecolor='white',edgecolor='none',pad=1.8),zorder=7)
    fig.text(.5425,.944,'Qubit-rounds cost and completion speedup',fontsize=8,
             fontweight='normal',ha='center',va='top')
    # One horizontal legend immediately above the y=1 reference line.
    legend_bottom = (1.15-YLIM[0])/(YLIM[1]-YLIM[0])
    legend_y_scale = (132*.75)/(100*.71)
    def legend_y(y):
        return legend_bottom+(y-.018)*legend_y_scale
    legend_text = []
    def legend_label(x,y,text,**kw):
        label=ax.text(x,legend_y(y),text,transform=ax.transAxes,zorder=10,**kw)
        legend_text.append(label)
        return label
    frame=FancyBboxPatch((.650,legend_bottom),.333,.207*legend_y_scale,transform=ax.transAxes,
        boxstyle='round,pad=0.004,rounding_size=0.006',
        facecolor='white',edgecolor='#cccccc',linewidth=.6,zorder=8)
    ax.add_patch(frame)
    legend_label(.8165,.211,'Physical error rate, p',fontsize=6.3,ha='center',va='top')
    rate_columns = [.753,.820,.887,.954]
    for j,p in enumerate(RATES):
        x=rate_columns[j]
        legend_label(x,.167,f'{100*p:g}%',fontsize=6.3,ha='center',va='center')
        for d,y in ((3,.132),(5,.097)):
            swatch=Rectangle((x-.010,legend_y(y-.006)),.020,.012*legend_y_scale,transform=ax.transAxes,
                facecolor=COLORS[d][j],edgecolor='none',zorder=10)
            ax.add_patch(swatch)
    for d,y in ((3,.132),(5,.097)):
        legend_label(.664,y,f'd = {d}',fontsize=6.3,ha='left',va='center',color=COLORS[d][2])
    ax.add_line(Line2D([.660,.973],[legend_y(.073),legend_y(.073)],transform=ax.transAxes,
        color='#dddddd',linewidth=.4,zorder=10))
    legend_label(.661,.046,'Final distance D',fontsize=6.3,ha='left',va='center')
    for j,D in enumerate(DS):
        x=.788+.041*j
        ax.add_line(Line2D([x],[legend_y(.046)],transform=ax.transAxes,linestyle='none',
            marker=MARKERS[D],markersize=3.8,markerfacecolor='#707070',
            markeredgecolor='white',markeredgewidth=.4,zorder=10))
        legend_label(x+.010,.046,str(D),fontsize=6.3,ha='left',va='center')
    fig.canvas.draw()
    a,b=ax.transData.transform([(2,2),(4,4)])
    angle=np.degrees(np.arctan2(b[1]-a[1],b[0]-a[0]))
    diag_label=ax.text(4.85,4.48,'S = C',rotation=angle,rotation_mode='anchor',
        color='#555555',fontsize=6.5,ha='center',va='center',
        bbox=dict(facecolor='white',edgecolor='none',pad=.7),zorder=5)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for label in [*legend_text,baseline_label,example_text,no_speedup_label,ax.xaxis.label,ax.yaxis.label]:
        box=label.get_window_extent(renderer)
        assert box.x0>=0 and box.y0>=0 and box.x1<=fig.bbox.width and box.y1<=fig.bbox.height
    for labels in (ax.get_xticklabels(),ax.get_yticklabels()):
        assert all(t.get_window_extent(renderer).x0>=0 for t in labels)
    step_x=ax.transData.transform([(i,1) for i in range(1,8)])[:,0]
    step_y=ax.transData.transform([(1,i) for i in range(1,10)])[:,1]
    assert np.allclose(np.diff(step_x),np.diff(step_x)[0])
    assert np.allclose(np.diff(step_y),np.diff(step_y)[0])
    axis_origin=ax.transData.transform((.5,.5))
    one=ax.transData.transform((1,1))
    assert np.isclose(one[0]-axis_origin[0],np.diff(step_x)[0]/2)
    assert np.isclose(one[1]-axis_origin[1],np.diff(step_y)[0]/2)
    baseline_box=baseline_label.get_window_extent(renderer)
    assert ax.bbox.contains(baseline_box.x0,baseline_box.y0)
    assert ax.bbox.contains(baseline_box.x1,baseline_box.y1)
    legend_bounds=frame.get_window_extent(renderer)
    reference_y=ax.transData.transform((1,1))[1]
    assert legend_bounds.y0>reference_y
    assert no_speedup_label.get_window_extent(renderer).y1<reference_y
    for label in legend_text:
        box=label.get_window_extent(renderer)
        assert legend_bounds.contains(box.x0,box.y0) and legend_bounds.contains(box.x1,box.y1)
    for r in plotted:
        data_bounds=ax.transData.transform_bbox(Bbox.from_extents(
            r['cost_low95'],r['speed_low95'],r['cost_high95'],r['speed_high95']))
        assert not legend_bounds.overlaps(data_bounds.padded(2))
    assert len(fig.axes)==1 and len(symbols)==40
    for ext in ('png','pdf','svg'):
        fig.savefig(OUT/f'{STEM}.{ext}',dpi=450,facecolor='white')
    plt.close(fig)
    # Match the user-approved PDF crop exactly; plotting scale and streams stay intact.
    crop = json.loads((INPUT/'crop.json').read_text())
    raw_pdf = OUT/f'{STEM}.pdf'
    reader = PdfReader(raw_pdf)
    page = reader.pages[0]
    original_stream = page.get_contents().get_data()
    original_text = page.extract_text()
    page.mediabox = RectangleObject(crop['output_page_box_pt'])
    page.cropbox = RectangleObject(crop['output_page_box_pt'])
    writer = PdfWriter()
    writer.add_page(page)
    tight_pdf = OUT/f'{STEM}_tight.pdf'
    with tight_pdf.open('wb') as f:
        writer.write(f)
    check = PdfReader(tight_pdf).pages[0]
    assert check.get_contents().get_data() == original_stream
    assert check.extract_text() == original_text
    for name in ('ratios.csv','scatter_points.csv'):
        shutil.copyfile(INPUT/name, OUT/name)
    (OUT/'tradeoff_validation.json').write_text(json.dumps(dict(
        points=40,new_samples=0,full_interval_endpoints_preserved=True,
        same_d_D_p_controls=True,pointwise_intervals_not_joint_region=True,
        tight_page_box_pt=crop['output_page_box_pt']),indent=2)+'\n')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('reproduced/tradeoff'))
    render(parser.parse_args().output)
