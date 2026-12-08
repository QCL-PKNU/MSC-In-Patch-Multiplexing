"""Corner -> centered regular edges -> interior lattice, geometry proposals only.

Frozen circuit inventories are read, never edited. No new Escape or noisy runs.
Run via collab.sh check pytest-outer-diagnostic --target this file.
"""
from collections import defaultdict
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

_path = Path(__file__).with_name('test_ic_regular_layout_analysis_20261207.py')
_spec = importlib.util.spec_from_file_location('regular_geometry_helpers', _path)
g = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g)
OUT = g.ROOT / 'code/docs/ic_edge_first_layout_20261207'


def uv(q):
    return ((q.real-q.imag)/2, (q.real+q.imag)/2)


def seed_support(s, seed):
    o = complex(*s['origin_xy'])
    return frozenset(o+1j**s['turn']*(q.conjugate() if s['reflected'] else q) for q in seed)


def disjoint(sites):
    seen = set()
    for s in sites:
        qs = g.support(s)
        if seen & qs:
            return False
        seen.update(qs)
    return True


def regular_edges(sites, D, seed, *, include_candidates=False):
    """Enumerate identical-orientation arithmetic rows on v=0, then rotate.

    Center the full row's projected envelope between the two corner envelopes.
    Optimize count, then minimum end-gap imbalance, then shortest pitch.
    Signed projected gaps can be negative while physical supports are disjoint.
    Orientation ties use (reflection, turn, normal offset, first origin),
    independently of interior packing and prior Escape availability.
    """
    L = D-1
    corners = sorted((s for s in sites if g.original(s,D)), key=lambda s:s['turn'])
    reserved = frozenset(q for s in corners for q in g.support(s))
    by_support = {g.support(s):s for s in sites}
    left = max(uv(q)[0] for q in g.support(corners[0]))
    right = min(uv(q)[0] for q in g.support(corners[1]))
    families = defaultdict(list)
    for s in sites:
        if g.seed_kind(s,D,seed) != 'edge' or reserved & g.support(s):
            continue
        if not any(uv(q)[1] == 0 and 0 <= uv(q)[0] <= L for q in seed_support(s,seed)):
            continue
        normal = sum(s['origin_xy'])/2
        families[(s['reflected'],s['turn'],normal)].append(s)
    rows = []
    all_rows = []
    unconstrained_n = 0
    for family, group in sorted(families.items()):
        by_t = {uv(complex(*s['origin_xy']))[0]:s for s in group}
        positions = sorted(by_t)
        for start in positions:
            pitches = [None]+[x-start for x in positions if x>start]
            for pitch in pitches:
                row = []
                t = start
                while t in by_t:
                    row.append(by_t[t])
                    if not disjoint(row):
                        break
                    rotated = []
                    for s in row:
                        qs = g.support(s)
                        for _ in range(4):
                            if qs not in by_support:
                                break
                            rotated.append(by_support[qs])
                            qs = frozenset(g.rotate(q,D) for q in qs)
                    if len(rotated) == 4*len(row) and disjoint(corners+rotated):
                        unconstrained_n = max(unconstrained_n,len(row))
                        low = min(uv(q)[0] for s in row for q in g.support(s))
                        high = max(uv(q)[0] for s in row for q in g.support(s))
                        candidate = dict(n=len(row),pitch=None if len(row)==1 else pitch,
                                         family=family,first=start,end_gaps=[low-left,right-high],
                                         imbalance=abs(low+high-left-right),
                                         envelope=[low,high],row=list(row),selected=rotated)
                        all_rows.append(candidate)
                        if candidate['imbalance'] == 0:
                            rows.append(candidate)
                    if pitch is None:
                        break
                    t += pitch
    if rows:
        best = min(rows,key=lambda r:(-r['n'],r['pitch'] or 0,r['family'],r['first']))
    else:
        best = dict(n=0,pitch=None,family=None,first=None,end_gaps=None,imbalance=0,
                    envelope=None,row=[],selected=[])
    strict = best
    if all_rows:
        best = min(all_rows,key=lambda r:(-r['n'],r['imbalance'],r['pitch'] or 0,r['family'],r['first']))
    result=dict(**best,strict_centered=strict,corner_clear_interval=[left,right],
                        max_per_side_without_centering=unconstrained_n,
                        centered_rows_checked=len(rows),
                        rule='Max count, minimum projected end-gap imbalance, shortest pitch, fixed orientation tie-break; C4 repetition.')
    if include_candidates:result['candidates']=all_rows
    return corners,result


def interior_lattice(sites, reserved_sites, D, seed):
    """Find the largest remaining interior subset of a uniform lattice.

    A finite search over all eight frame orientations, horizontal pitch from
    footprint width to width+4, vertical pitch 1..height+3, and all row shifts
    and phases. No off-lattice additions, no change to the fixed edges.
    """
    reserved = frozenset(q for s in reserved_sites for q in g.support(s))
    groups = defaultdict(list)
    for s in sites:
        if g.seed_kind(s,D,seed) == 'interior' and not g.support(s)&reserved:
            groups[(s['reflected'],s['turn'])].append(s)
    best = None
    configs = 0
    for frame, eligible in sorted(groups.items()):
        shape = g.support(eligible[0])
        width = int(max(q.real for q in shape)-min(q.real for q in shape))+1
        height = int(max(q.imag for q in shape)-min(q.imag for q in shape))+1
        origins = [(s,complex(*s['origin_xy'])) for s in eligible]
        for a in range(width,width+5):
            for b in range(1,height+4):
                if a*b < len(shape):
                    continue
                for shear in range(a):
                    def residue(q):
                        x,y = int(q.real),int(q.imag)
                        return ((x-(y//b)*shear)%a,y%b)
                    if len({residue(q) for q in shape}) != len(shape):
                        continue
                    buckets = defaultdict(list)
                    for s,o in origins:
                        buckets[residue(o)].append(s)
                    for phase, group in sorted(buckets.items()):
                        configs += 1
                        # Count first; among ties, center the occupied area.
                        center = sum(sum(g.support(s))/len(g.support(s)) for s in group)/len(group)
                        key = (-len(group),round(abs(center-(D-1))**2,8),a*b,abs(a-b),shear,frame,phase)
                        if best is None or key < best[0]:
                            best = (key,group,dict(a=a,b=b,shear=shear,phase=list(phase),
                                                 reflected=frame[0],turn=frame[1]))
    return dict(selected=[] if best is None else best[1],
                lattice=None if best is None else best[2],tested_configurations=configs,
                scope='Maximum within the explicitly enumerated uniform-lattice family; not unrestricted packing.')


@pytest.mark.parametrize('d,D',g.CASES)
def test_analyze_edges(d,D):
    folder = g.SOURCE/f'd{d}_D{D}'
    inputs = [folder/'inventory.json',folder/'packing.json',
              g.SOURCE/f'd3_D{D}'/'inventory.json']
    hashes = {str(p.relative_to(g.ROOT)):g.sha(p) for p in inputs}
    inv,pack,seed_inv = [g.read(p) for p in inputs]
    seed = g.support(next(s for s in seed_inv['sites'] if g.original(s,D) and s['turn']==0))
    corners,edges = regular_edges(inv['sites'],D,seed)
    available = frozenset(complex(*q) for q in inv['allocation_xy'])
    selected = corners+edges['selected']
    g.check_layout(selected,available,D,seed,c4=True)
    assert g.describe(selected,D,seed,set(pack['passed_jobs']))['edge'] == 4*edges['n']
    assert hashes == {str(p.relative_to(g.ROOT)):g.sha(p) for p in inputs}
    record = dict(d=d,D=D,allocation_xy=inv['allocation_xy'],corners=corners,edges=edges,
                  source_sha256=hashes,analysis_source_sha256=g.sha(Path(__file__)),
                  helper_sha256=g.sha(_path),new_escape_circuits=0,new_monte_carlo_shots=0)
    g.write(OUT/f'd{d}_D{D}_edges.json',record)
    print(d,D,'edges per side',edges['n'],'pitch',edges['pitch'],'family',edges['family'],
          'gaps',edges['end_gaps'],'without centering',edges['max_per_side_without_centering'])


@pytest.mark.parametrize('d,D',g.CASES)
def test_fill_interior(d,D):
    r = g.read(OUT/f'd{d}_D{D}_edges.json')
    inv = g.read(g.SOURCE/f'd{d}_D{D}'/'inventory.json')
    pack = g.read(g.SOURCE/f'd{d}_D{D}'/'packing.json')
    si = g.read(g.SOURCE/f'd3_D{D}'/'inventory.json')
    seed = g.support(next(s for s in si['sites'] if g.original(s,D) and s['turn']==0))
    reserved = r['corners']+r['edges']['selected']
    interior = interior_lattice(inv['sites'],reserved,D,seed)
    chosen = reserved+interior['selected']
    available = frozenset(complex(*q) for q in inv['allocation_xy'])
    g.check_layout(chosen,available,D,seed,c4=False)
    assert r['edges']['n'] == r['edges']['max_per_side_without_centering']
    if len(r['edges']['row']) > 1:
        positions = [uv(complex(*s['origin_xy']))[0] for s in r['edges']['row']]
        assert set(np.diff(positions)) == {r['edges']['pitch']}
    if interior['lattice']:
        lat = interior['lattice']
        def residue(q):
            x,y = int(q.real),int(q.imag)
            return ((x-(y//lat['b'])*lat['shear'])%lat['a'],y%lat['b'])
        for s in interior['selected']:
            assert list(residue(complex(*s['origin_xy']))) == lat['phase']
            assert (s['turn'],s['reflected']) == (lat['turn'],lat['reflected'])
            assert g.seed_kind(s,D,seed) == 'interior'
        shape = g.support(interior['selected'][0])
        assert len({residue(q) for q in shape}) == len(shape)
    passed = set(pack['passed_jobs'])
    r.update(interior=interior,layout=g.describe(chosen,D,seed,passed),
             analysis_source_sha256=g.sha(Path(__file__)))
    if r['edges']['imbalance']:
        fixed = r['corners']+r['edges']['strict_centered']['selected']
        alt = interior_lattice(inv['sites'],fixed,D,seed)
        g.check_layout(fixed+alt['selected'],available,D,seed,c4=False)
        r['strict_alternative'] = g.describe(fixed+alt['selected'],D,seed,passed)
        r['strict_alternative']['interior_lattice'] = alt['lattice']
    assert r['source_sha256'] == {p:g.sha(g.ROOT/p) for p in r['source_sha256']}
    g.write(OUT/f'd{d}_D{D}.json',r)


def test_report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from scipy.spatial import ConvexHull
    from matplotlib.patches import Polygon
    records = [g.read(OUT/f'd{d}_D{D}.json') for d,D in g.CASES]
    colors = dict(corner='#2166ac',edge='#dc8b28',interior='#25844f')
    rows = []
    for r in records:
        assert r['analysis_source_sha256'] == g.sha(Path(__file__))
        x = r['layout']; e = r['edges']
        rows.append(dict(d=r['d'],D=r['D'],**{k:x[k] for k in
                        ('N','corner','edge','interior','audited_sites','sites_requiring_escape')},
                         edge_per_side=e['n'],edge_pitch=e['pitch'],edge_end_gaps=e['end_gaps'],
                         edge_exact_centering=e['imbalance']==0,
                         edge_frame=e['family'],interior_lattice=r['interior']['lattice']))
    with (OUT/'summary.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    g.write(OUT/'summary.json',dict(rows=rows,new_escape_circuits=0,new_monte_carlo_shots=0,
                                  rule='Four corners fixed; maximize regular edge row first; fill remaining interior with a uniform lattice.',
                                  exception='d5 D15: show nearest lattice-centered row at maximum edge count, plus a strict-centered alternative.'))

    def draw(ax,r,variant='layout'):
        D = r['D'];L = D-1;x = r[variant]
        pack = g.read(g.SOURCE/f"d{r['d']}_D{D}"/'packing.json');passed = set(pack['passed_jobs'])
        si = g.read(g.SOURCE/f'd3_D{D}'/'inventory.json')
        seed = g.support(next(s for s in si['sites'] if g.original(s,D) and s['turn']==0))
        a = np.array(r['allocation_xy'])-np.array([L,0])
        ax.scatter(a[:,0],a[:,1],s=4,color='#dee3e8',zorder=0)
        ax.plot([-L,0,L,0,-L],[0,-L,0,L,0],'--',color='#87929c',lw=.8,zorder=1)
        for s in x['selected']:
            a = np.array(s['support_xy'])-np.array([L,0])
            color = colors[g.seed_kind(s,D,seed)]
            hull = ConvexHull(a)
            ax.add_patch(Polygon(a[hull.vertices],closed=True,facecolor=color,alpha=.09,edgecolor='none',zorder=2))
            ax.plot(np.r_[a[hull.vertices,0],a[hull.vertices[0],0]],
                    np.r_[a[hull.vertices,1],a[hull.vertices[0],1]],color=color,lw=.45,alpha=.6,zorder=3)
            ax.scatter(a[:,0],a[:,1],s=11,facecolors=color if s['job'] in passed else 'white',
                       edgecolors=color,linewidths=.65,zorder=4)
        exception = variant=='layout' and r['edges']['imbalance']>0
        suffix = '*' if exception else ''
        ax.set_title(f"d = {r['d']}     D = {D}     |     {x['N']} ICs{suffix}\n"
                     f"Corner {x['corner']}  +  Edge {x['edge']}  +  Interior {x['interior']}",fontsize=12,pad=10)
        ax.text(.5,-.025,f"Escape audits still needed: {x['sites_requiring_escape']}",
                transform=ax.transAxes,ha='center',fontsize=9,color='#4c5560')
        ax.set_aspect('equal');ax.axis('off');ax.set_xlim(-25,25);ax.set_ylim(-25,25)

    fig,axes = plt.subplots(2,3,figsize=(15,11.5))
    for ax,r in zip(axes.flat,records):draw(ax,r)
    fig.suptitle('Four corners  →  maximum regular edge rows  →  interior lattice',fontsize=17,y=.97)
    handles = [Line2D([],[],color=c,marker='o',linestyle='None',label=k.title()) for k,c in colors.items()]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.94),ncol=3,frameon=False)
    fig.text(.5,.045,'Each dot is a physical qubit. Filled: existing per-site Escape audit; hollow: not yet audited.\n'
             '* d5, D15: nearest allowed centering with unequal end margins. Exact centering allows no edge IC.\n'
             'Geometry proposals only. No new Escape circuits, full parallel-circuit audit, or million-shot runs.',
             ha='center',fontsize=10,linespacing=1.5)
    fig.subplots_adjust(left=.03,right=.97,top=.86,bottom=.12,hspace=.23,wspace=.12)
    for ext in ('png','pdf'):fig.savefig(OUT/f'layouts.{ext}',dpi=190)
    plt.close(fig)
    r = next(r for r in records if (r['d'],r['D'])==(5,15))
    fig,axes = plt.subplots(1,2,figsize=(10,5.5))
    for ax,variant in zip(axes,('strict_alternative','layout')):draw(ax,r,variant)
    axes[0].text(.5,1.16,'Exact equal end gaps',transform=axes[0].transAxes,ha='center',fontsize=13)
    axes[1].text(.5,1.16,'Maximum edges; nearest allowed centering',transform=axes[1].transAxes,ha='center',fontsize=13)
    fig.text(.5,.04,'Same fixed four corners and full IC supports. Geometry only; hollow sites require Escape validation.',ha='center',fontsize=9)
    fig.subplots_adjust(top=.78,bottom=.12)
    for ext in ('png','pdf'):fig.savefig(OUT/f'd5_D15_centering.{ext}',dpi=190)
    plt.close(fig)
    text = ['Corner-first, edge-first regular IC geometry (2026-12-07)',
            'The hardware allocation, IC full supports, and original corners are unchanged.',
            'Edges: one orientation and arithmetic translation row, repeated by C4 rotation.',
            'Row count is maximized over all inventory edge orientations and normal offsets.',
            'Then minimize difference between the two full-support projected end gaps, then minimize pitch.',
            'Projected end gaps are signed: overlapping projections do not imply shared physical qubits.',
            'Remaining ties use a documented frame-coordinate order, never the interior or Escape audit count.',
            'Interior: largest count within the finite uniform-lattice search described in the helper.',
            'Full physical qubit support containment and pairwise disjointness verified.',
            'No new Escape, complete parallel circuit, noisy acceptance or fault-distance claim.',
            '',json.dumps(rows,indent=2),
            '', 'For d5 D15, exact end-gap equality gives C/E/I='+str([r['strict_alternative'][k] for k in ('corner','edge','interior')])]
    (OUT/'report.txt').write_text('\n'.join(text)+'\n')
