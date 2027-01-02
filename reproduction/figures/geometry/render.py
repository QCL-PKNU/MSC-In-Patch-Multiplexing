"""Render Figure 12 from frozen verified coordinates; no circuit construction."""
from pathlib import Path
import json
from dataclasses import dataclass
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from matplotlib.patches import Polygon, Patch, FancyArrowPatch

INPUT = Path(__file__).resolve().parent
W, H = 183., 112.
STEM = 'Figure12'
DS = (15, 19, 23, 27, 31)
COLORS = {'corner': '#E06055', 'edge': '#569D54', 'interior': '#0268C6'}
INK, GRAY, LIGHT = '#222222', '#595959', '#d3d3d3'


def site_support(case, index):
    return np.asarray(case['sites'][index]['support_xy']) - [case['D'] - 1, 0]


def point_set(points):
    return set(map(tuple, np.asarray(points)))


def rotate(points):
    return np.column_stack([-points[:, 1], points[:, 0]])


@dataclass(eq=False)
class Check:
    basis: str
    measure_qubit: complex
    data_set: frozenset
    flags: frozenset

    @classmethod
    def load(cls, row, color=None):
        return cls(row['basis'], complex(*row['measure_xy']),
                   frozenset(complex(*p) for p in row['data_xy']),
                   frozenset([f'color={color}']) if color else frozenset())


def hull(points):
    points = sorted(set(map(tuple, points)))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = ([], [])
    for p in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def render(output_dir):
    OUT = Path(output_dir).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    geometry = json.loads((INPUT / 'layout_geometry.json').read_text())
    inventory = json.loads((INPUT / 'color_faces.json').read_text())
    index = {(c['d'], c['D']): c for c in geometry}
    assert [index[3,D]['N'] for D in DS] == [12,20,24,48,72]
    assert [index[5,D]['N'] for D in DS] == [5,8,16,20,28]
    assert sum(c['N'] for c in geometry) == 253
    c3 = index[3,15]
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':6.5,
        'font.weight':'normal', 'mathtext.fontset':'dejavusans', 'text.color':INK,
        'pdf.fonttype':42, 'ps.fonttype':42, 'svg.fonttype':'none'})
    fig = plt.figure(figsize=(W/25.4,H/25.4), facecolor='white')
    labels, exact_points, layout_axes = [], [], []

    def text(x,y,s,size=6.5,ha='left',**kw):
        obj = fig.text(x/W,y/H,s,fontsize=size,ha=ha,va='center',**kw)
        labels.append(obj)
        return obj

    def at(ax,x,y,s,size=6.4,**kw):
        obj = ax.text(x,y,s,fontsize=size,ha=kw.pop('ha','center'),
                      va=kw.pop('va','center'),**kw)
        labels.append(obj)
        return obj

    def axes(x,y,w,h,xlim,ylim):
        ax = fig.add_axes([x/W,y/H,w/W,h/H],xlim=xlim,ylim=ylim,aspect='equal')
        ax.axis('off')
        return ax

    def footprint(ax,pts,color,size=1.,lw=.4,alpha=.42):
        pts = np.asarray(pts)
        outline = hull([(x+dx,y+dy) for x,y in pts
                            for dx in (-.23,.23) for dy in (-.23,.23)])
        ax.add_patch(Polygon(outline,facecolor=to_rgba(color,alpha),
                             edgecolor=INK,lw=lw,zorder=3))
        dots = ax.scatter(*pts.T,s=size,c=INK,linewidths=0,zorder=4)
        exact_points.append((dots,pts))

    def boundary(ax,D,lw=.45):
        L = D-1
        ax.add_patch(Polygon([[-L,0],[0,-L],[L,0],[0,L]],
            facecolor='#f2f2f2',edgecolor='#555555',lw=lw,zorder=0))

    # (a) Every pair among THREE actual IC supports. Unit grid edges explicitly
    # define the metric; the third shortest path has horizontal and vertical legs.
    text(3,108,r'(a)  Manhattan distance $\geq2$',8.0,color='#000000')
    ax=axes(8,76.5,40,28.5,(7,18),(-1,10))
    for v in range(7,19):ax.plot([v,v],[-1,10],color='#e0e0e0',lw=.35,zorder=0)
    for v in range(-1,11):ax.plot([7,18],[v,v],color='#e0e0e0',lw=.35,zorder=0)
    trio=(4,8,11)
    trio_colors=('#569D54','#0268C6','#7030A0')
    for i,color in zip(trio,trio_colors):
        footprint(ax,c3['sites'][i]['support_xy'],color,size=2.3,lw=.6,alpha=.32)
    routes=[(4,8,[(9,6),(9,5),(9,4),(9,3)],(8.45,4.5)),
            (4,11,[(12,6),(13,6),(14,6)],(13,6.65)),
            (8,11,[(12,1),(13,1),(14,1),(14,2)],(13,.35))]
    route_evidence=[]
    for i,j,path,label_xy in routes:
        p=np.array(path,dtype=float)
        si=np.array(c3['sites'][i]['support_xy']);sj=np.array(c3['sites'][j]['support_xy'])
        distance=int(np.abs(si[:,None]-sj[None,:]).sum(axis=2).min())
        assert len(path)-1==distance>=2
        assert tuple(p[0]) in point_set(si) and tuple(p[-1]) in point_set(sj)
        assert np.all(np.abs(np.diff(p,axis=0)).sum(axis=1)==1)
        for internal in p[1:-1]:
            assert all(tuple(internal) not in point_set(np.array(c3['sites'][k]['support_xy'])) for k in trio)
        line,=ax.plot(*p.T,color=INK,lw=1.15,zorder=7)
        line.set_path_effects([pe.Stroke(linewidth=2.3,foreground='white'),pe.Normal()])
        ax.scatter(*p.T,s=5,c=INK,lw=0,zorder=8)
        ax.scatter(*p[[0,-1]].T,s=11,facecolors='white',edgecolors=INK,lw=.6,zorder=9)
        at(ax,*label_xy,str(distance),6.5,bbox=dict(facecolor='white',edgecolor='none',pad=.35),zorder=10)
        route_evidence.append(dict(sites=[i,j],shortest_distance=distance,route=path))
    assert {(i,j) for i,j,_,_ in routes}=={(4,8),(4,11),(8,11)}
    ax.plot([13.75,13.75,14],[1,1.25,1.25],color=INK,lw=.5,zorder=10)


    # Exact same-stage checks from the archived successful construction.
    # This is a local display subset, not the whole Escape measurement schedule.
    text(3,72.5,'(b)  Compatible interface',8.0,color='#000000')
    joined = json.loads((INPUT / 'interface.json').read_text())
    origin = complex(*joined['source_origin'])
    core = [Check.load(row, color) for row, color in zip(joined['color_checks'], 'rrggbb', strict=True)]
    contact_tiles = [Check.load(row) for row in joined['surface_checks']]
    blue_x, blue_z = core[4], core[5]
    surface_z = contact_tiles[0]
    shared = blue_x.data_set & surface_z.data_set
    assert shared == frozenset(complex(*p) for p in joined['shared_data_xy'])
    assert len(shared) == 2 and len(blue_x.data_set) == 6 and len(surface_z.data_set) == 4
    shown = core + contact_tiles
    assert all(a.basis == b.basis or len(a.data_set & b.data_set) % 2 == 0
               for i, a in enumerate(shown) for b in shown[i+1:])
    assert not set().union(*(t.data_set for t in shown)) & {t.measure_qubit for t in shown}
    def coord(q, origin):
        return np.array([q.real-origin.real, q.imag-origin.imag])
    face_colors_b={'r':'#FDCDC4','g':'#9CD8B2','b':'#A0C2F9'}
    ax=axes(2.5,40.,53,30.2,(-.45,8.45),(-1.45,3.45))
    # Peripheral checks remain visible as context. Use the full exact
    # supports; only visual contrast and the displayed crop change.
    for tile in contact_tiles:
        pts=np.array([coord(q,origin) for q in tile.data_set])
        active=tile is surface_z
        ax.add_patch(Polygon(hull(pts),
            facecolor='#d9d9d9' if active else ('#eeeeee' if tile.basis=='X' else '#fafafa'),
            edgecolor=INK if active else '#8a8a8a',
            lw=.95 if active else .5,zorder=1))
        at(ax,*coord(tile.measure_qubit,origin),'$'+tile.basis+'$',8.1 if active else 6.3,
           color=INK if active else GRAY,zorder=12)
    grouped={}
    for tile in core:
        color=next(flag[-1] for flag in tile.flags if flag.startswith('color='))
        grouped.setdefault((color,frozenset(tile.data_set)),[]).append(tile)
    centers={('r','Z'):(1.95,-.53),('r','X'):(1.5,.40),
             ('g','XZ'):(2.,1.82),('b','X'):(4.17,1.06),('b','Z'):(2.96,.92)}
    # Paint the full blue X once. Its nested Z contour is not a
    # separately saturated area, so the six-point X reads as one face.
    for (color,points),members in sorted(grouped.items(),key=lambda item:-len(item[0][1])):
        basis=''.join(sorted(t.basis for t in members))
        pts=np.array([coord(q,origin) for q in points])
        active=members==[blue_x]
        alpha=.90 if active else (0 if (color,basis)==('b','Z') else .80)
        ax.add_patch(Polygon(hull(pts),facecolor=to_rgba(face_colors_b[color],alpha),
            edgecolor='none',zorder=2))
    # Draw complete X boundaries first and then complete Z boundaries.
    # This preserves both supports where their fills overlap.
    for (color,points),members in grouped.items():
        basis=''.join(sorted(t.basis for t in members))
        if basis=='Z':continue
        pts=np.array([coord(q,origin) for q in points])
        active=members==[blue_x]
        ax.add_patch(Polygon(hull(pts),facecolor='none',
            edgecolor='#154c8c' if active else '#4c4c4c',
            lw=.95 if active else .55,zorder=4))
    for (color,points),members in grouped.items():
        basis=''.join(sorted(t.basis for t in members))
        if basis!='Z':continue
        pts=np.array([coord(q,origin) for q in points])
        ax.add_patch(Polygon(hull(pts),facecolor='none',
            edgecolor={'r':'#8f3028','b':'#154c8c'}[color],lw=.65,
            linestyle=(0,(2.2,1.4)),zorder=5))
    for (color,points),members in grouped.items():
        basis=''.join(sorted(t.basis for t in members))
        active=members==[blue_x]
        at(ax,*centers[color,basis],r'$X,Z$' if basis=='XZ' else '$'+basis+'$',
           8.1 if active else 6.3,color=INK,zorder=12)
    used=set().union(*(t.data_set for t in shown))
    pts=np.array([coord(q,origin) for q in used])
    ax.scatter(*pts.T,s=7.0,c='#f4e6a2',edgecolors=INK,lw=.35,zorder=6)
    # All data of both highlighted operators are visible, not only the
    # two intersections; the support sizes remain countable as 6 and 4.
    focus_pts=np.array([coord(q,origin) for q in blue_x.data_set | surface_z.data_set])
    ax.scatter(*focus_pts.T,s=9.0,c='#f4e6a2',edgecolors=INK,lw=.4,zorder=7)
    shared_pts=np.array([coord(q,origin) for q in shared])
    ax.scatter(*shared_pts.T,s=45,facecolors='white',edgecolors='white',lw=1.0,zorder=9)
    ax.scatter(*shared_pts.T,s=31,facecolors='white',edgecolors='#d92626',lw=1.0,zorder=10)
    ax.scatter(*shared_pts.T,s=6,c=INK,lw=0,zorder=11)

    # (c) Actual d3 support AND actual three-color check faces rotate together.
    # Positions, orientations, all 15 occupied points and all seven color-code
    # data sites undergo the same rotation about the fixed patch center.
    text(3,36.5,'(c)  Rotate the whole IC',8.0,color='#000000')
    ax=axes(8,2,40,32,(-7.2,7.2),(-7.2,7.2))
    # Zoom of the four actual interior sites; the fixed patch coordinate frame
    # stays still while both location and local orientation rotate.
    for endpoint in ((6.8,0),(0,6.8)):
        ax.add_patch(FancyArrowPatch((-endpoint[0],-endpoint[1]),endpoint,
            arrowstyle='-|>',mutation_scale=3.7,color='#bdbdbd',lw=.4,zorder=0))
    faces = {r['color']: np.asarray(r['data_xy']) for r in inventory['codes'][0]['faces']}
    expected={'r':{(0,0),(3,0),(2,1),(1,1)},
              'g':{(1,1),(2,1),(3,2),(2,3)},
              'b':{(2,1),(3,0),(4,0),(3,2)}}
    assert set(faces)==set(expected)
    for color in faces:assert point_set(faces[color])==expected[color]
    face_colors={'r':'#FDCDC4','g':'#9CD8B2','b':'#A0C2F9'}
    base_origin=np.array(c3['sites'][8]['origin_xy'])-[14,0]
    seed=site_support(c3,8)
    centroid=seed.mean(axis=0)
    def rotate_k(points,k):
        out=np.asarray(points)
        for _ in range(k):out=rotate(out)
        return out
    face_data=np.array(sorted(set().union(*expected.values())))
    centers=[]
    for k in range(4):
        support=rotate_k(seed,k)
        assert point_set(support)==point_set(site_support(c3,8+k))
        cc=rotate_k(centroid[None,:],k)[0];centers.append(cc)
        ax.plot([0,cc[0]],[0,cc[1]],color='#999999',lw=.45,linestyle=(0,(2,2)),zorder=0)
        footprint(ax,support,'#666666',size=1.3,lw=.5,alpha=.025)
        for color,face in faces.items():
            pts=rotate_k(face+base_origin,k)
            ax.add_patch(Polygon(hull(pts),facecolor=to_rgba(face_colors[color],.95),
                                 edgecolor='#555555',lw=.45,zorder=4))
        data=rotate_k(face_data+base_origin,k)
        ax.scatter(*data.T,s=5.0,c='#f4e6a2',edgecolors=INK,lw=.35,zorder=5)
        # Same orientation arrow is rigidly transformed with the code.
        orient=rotate_k(np.array([[1.15,.48],[2.85,.48]])+base_origin,k)
        arrow=FancyArrowPatch(orient[0],orient[1],arrowstyle='-|>',mutation_scale=4.2,
                             color=INK,lw=.65,zorder=8,shrinkA=0,shrinkB=0)
        arrow.set_path_effects([pe.Stroke(linewidth=1.8,foreground='white'),pe.Normal()])
        ax.add_patch(arrow)
        tip=rotate_k((base_origin+np.array([0,0]))[None,:],k)[0]
        ax.scatter(*tip,s=13,marker='D',c=INK,lw=0,zorder=7)
    ax.plot(0,0,marker='+',markersize=4,markeredgewidth=.65,color=GRAY,zorder=6)
    for p,q in zip(centers,centers[1:]+centers[:1]):
        a=p/np.linalg.norm(p)*1.65;b=q/np.linalg.norm(q)*1.65
        ax.add_patch(FancyArrowPatch(a,b,connectionstyle='arc3,rad=.4142',
            arrowstyle='-|>',mutation_scale=4.0,color=GRAY,lw=.6,shrinkA=.5,shrinkB=.5,zorder=5))
    at(ax,0,-.7,'90°',6.1,color=GRAY)
    # Quiet grouping rule with a deliberate gap for the short direction cue.
    # These lines are editorial grouping, not physical gates or circuit time.
    for y0,y1 in ((8.0,53.4),(58.6,104.0)):
        fig.add_artist(Line2D([58.5/W,58.5/W],[y0/H,y1/H],
            transform=fig.transFigure,color='#bdbdbd',lw=.38,
            solid_capstyle='butt',zorder=0))
    fig.add_artist(FancyArrowPatch((56.5/W,56/H),(61.0/W,56/H),
        transform=fig.transFigure,arrowstyle='-|>',mutation_scale=7,color=GRAY,lw=.7))
    # (d) All 253 unchanged supports, with a common physical scale.
    text(62,108,'(d)  Verified layouts',8.0,color='#000000')
    handles = [Patch(facecolor=to_rgba(c,.42),edgecolor=INK,lw=.45,label=k.capitalize())
               for k,c in COLORS.items()]
    legend=fig.legend(handles=handles,loc='center',bbox_to_anchor=(122.5/W,5.8/H),
        ncol=3,frameon=False,fontsize=7.5,labelcolor='#000000',handlelength=1.05,handletextpad=.45,columnspacing=1.5)
    labels.append(legend)
    left,right,gap,pad = 64.,2.,1.7,1.4
    units=[2*(D-1+pad) for D in DS]
    scale=(W-left-right-4*gap)/sum(units)
    widths=[u*scale for u in units]
    centers=[];cursor=left
    for width in widths:
        centers.append(cursor+width/2)
        cursor+=width+gap
    for D,x in zip(DS,centers):
        text(x,100.5,rf'$D={D}$',7,ha='center')
    for d,y in ((3,78),(5,31)):
        text(61,y,rf'$d={d}$',7,ha='center',rotation=90)
        n_label_y=y-max(widths)/2-3.0
        for D,x,width in zip(DS,centers,widths):
            c=index[d,D];L=D-1
            ax=axes(x-width/2,y-width/2,width,width,(-L-pad,L+pad),(-L-pad,L+pad))
            boundary(ax,D,lw=.55)
            pts=np.asarray(c['allocation'])-[L,0]
            ax.scatter(*pts.T,s=.32,c=LIGHT,linewidths=0,zorder=1)
            for i,s in enumerate(c['sites']):
                footprint(ax,site_support(c,i),COLORS[s['location_class']],size=.48,lw=.40)
            nlabel=rf'$N={c["N"]}$'
            text(x,n_label_y,nlabel,7.0,ha='center')
            layout_axes.append(ax)

    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    for lab in labels:
        box=lab.get_window_extent(renderer)
        assert 0<=box.x0<box.x1<=fig.bbox.width and 0<=box.y0<box.y1<=fig.bbox.height, getattr(lab,'get_text',lambda:'legend')()
    scales=[]
    for ax in layout_axes:
        o,x,y=ax.transData.transform([(0,0),(1,0),(0,1)])
        assert np.isclose(np.linalg.norm(x-o),np.linalg.norm(y-o))
        scales.append(np.linalg.norm(x-o))
    assert len(layout_axes)==10 and np.allclose(scales,scales[0])
    for dots,pts in exact_points:
        assert np.array_equal(np.asarray(dots.get_offsets()),pts)
    for ext in ('png','pdf','svg'):
        fig.savefig(OUT/f'{STEM}.{ext}',dpi=450,facecolor='white')
    fig.savefig(OUT/f'{STEM}_preview.png',dpi=270,facecolor='white')
    plt.close(fig)
    summary = dict(verified_layouts=10, verified_sites=253, new_samples=0,
                   common_physical_scale=True, shared_interface_data=2,
                   all_displayed_XZ_pairs_commute=True,
                   local_interface_only=True, figure_mm=[W,H])
    (OUT/'geometry_validation.json').write_text(json.dumps(summary, indent=2)+'\n')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('reproduced/geometry'))
    render(parser.parse_args().output)
