"""Draw the implemented winner branches from their actual stabilizer supports.

Run through tests/test_escape_process_figure.py using collab.sh check.
The display transform is u=(x+y)/2, v=(x-y)/2 for every panel. It changes
the view of the lattice, not the physical circuit or the selected IC location.
"""
import hashlib
import inspect
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Polygon, Rectangle, FancyArrowPatch, FancyBboxPatch
import numpy as np
from scipy.spatial import ConvexHull

import gen
from cultiv.direct_graft_escape import make_direct_graft_escape, DirectGraftEscapeSampler
from cultiv._construction._color_code import make_color_code
from cultiv._construction._direct_graft import load_direct_graft_candidate, ablate_reference_graft
from cultiv._construction._interior_three_boundary import load_three_boundary_candidate
from cultiv._construction._escape_stage import make_hybrid_color_surface_code, make_post_escape_matchable_code
from cultiv._construction._positioned_escape import SiteFrame

INK='#172b40'; MUTED='#607080'; BORDER='#9caab7'
IC='#7551ad'; GRAFT='#168c96'; THIRD='#dc7b21'; XCOL='#3576b9'; ZCOL='#c55d69'
KINDS=('corner','edge','interior')
NAMES={'corner':'코너','edge':'변','interior':'내부'}
LETTERS={'corner':'C','edge':'E','interior':'I'}


def xy(q):
    return ((q.real+q.imag)/2,(q.real-q.imag)/2)


def checks(code):
    return [(t.basis,t.data_set) for t in code.tiles if t.data_set]


def canonical(cs):
    return {(b,frozenset(qs)) for b,qs in cs}


def load_model():
    """Cross-check plotted stages against the public, connected circuit."""
    params=inspect.signature(DirectGraftEscapeSampler).parameters
    assert params['sites'].default==tuple((k,0) for k in KINDS)
    assert params['dsurface'].default==15
    examples={k:make_direct_graft_escape(kind=k) for k in KINDS}
    target=examples['corner'].target
    assert all(e.target==target for e in examples.values())
    seed={k:make_color_code(3,obs_location='all').with_transformed_coords(e.frame)
          for k,e in examples.items()}
    c0=make_hybrid_color_surface_code(dcolor=3,dsurface=15,obs_location='right')
    cf=make_post_escape_matchable_code(dcolor=3,dsurface=15)
    edge,_=load_direct_graft_candidate('edge',halo=True,dsurface=15)
    i0,_=load_direct_graft_candidate('interior',halo=True,dsurface=15)
    i1,ifinal,_,cert=load_three_boundary_candidate(dsurface=15)
    stages={'corner':[checks(c0),checks(cf)],
            'edge':[edge.all_checks,ablate_reference_graft(edge).all_checks],
            'interior':[i0.all_checks,i1.all_checks,ifinal.all_checks]}
    for k in KINDS:
        assert canonical(stages[k][-1])==canonical(examples[k].final_checks)
    for k,part,index in [('edge','growth',0),('interior','growth',0),
                         ('interior','third_attachment',1)]:
        actual={(next(iter(set(f.end.values()))),frozenset(f.end.keys()))
                for f in examples[k].physical_parts[part].flows
                if f.end and f.obs_key is None}
        assert actual==canonical(stages[k][index])
    assert cert['three_interface_witness_passed']
    third=(8+2j,9+3j)
    third_check=frozenset([9+1j,10+1j,10+3j,11+2j,*third])
    assert ('Z',third_check) in canonical(stages['interior'][1])
    assert ('Z',third_check) not in canonical(stages['interior'][0])
    # The corner reference counts the ablation round separately from r_end.
    # The two direct implementations count it as the first final round.
    schedule={'corner':['graft/stabilize: 3','ablation: 1','post-ablation: 2'],
              'edge':['direct graft/stabilize: 3','ablation plus final: 2'],
              'interior':['first common graft: 3','third attachment: 3','ablation plus final: 2']}
    return dict(examples=examples,target=target,seed=seed,stages=stages,
                third_check=third_check,third=third,schedule=schedule)


def support(ax,qs,color,alpha=.15,lw=.5,z=2):
    pts=np.array([xy(q) for q in sorted(qs,key=lambda q:(q.real,q.imag))])
    if len(pts)==1:
        ax.scatter(*pts.T,s=12,c=color,zorder=z)
    elif len(pts)==2 or np.linalg.matrix_rank(pts-pts[0])<2:
        ax.plot(*pts.T,color=color,alpha=max(alpha,.45),lw=lw,zorder=z)
    else:
        hull=pts[ConvexHull(pts).vertices]
        ax.add_patch(Polygon(hull,facecolor=matplotlib.colors.to_rgba(color,alpha),
                             edgecolor=matplotlib.colors.to_rgba(color,min(.8,alpha*2)),
                             linewidth=lw,zorder=z))


def seed_outline(ax,seed,*,solid=False,active=True,label=None):
    pts=np.array([xy(q) for q in seed.data_set])
    hull=pts[ConvexHull(pts).vertices]
    color=IC if active else '#bec5cd'
    ax.add_patch(Polygon(hull,closed=True,facecolor=matplotlib.colors.to_rgba(color,.32 if solid else 0),
                         edgecolor=color,lw=1.6,linestyle='-' if solid else '--',zorder=9))
    if solid:
        ax.scatter(*pts.T,s=10 if active else 5,color=color,zorder=10)
    if label:
        cx,cy=pts.mean(axis=0)
        ax.text(cx,cy+.15,label,ha='center',va='center',color=INK,fontsize=11,
                fontweight='bold',zorder=12,
                bbox=dict(facecolor='white',edgecolor='none',pad=1.5,alpha=.87))


def patch_map(ax,model,*,winner=None,stage=None,parallel=False,zoom=False,basis_colors=False):
    ax.set_aspect('equal')
    ax.add_patch(Rectangle((0,0),14,14,facecolor='#f6f8fa' if stage is None else 'none',
                           edgecolor=BORDER,lw=.9,linestyle=(0,(4,3)),zorder=0))
    if stage is None:
        # Future common background only; no surface stabilizers are active here.
        for k in KINDS:
            seed_outline(ax,model['seed'][k],solid=True,
                         active=parallel or k==winner,label=LETTERS[k] if parallel or k==winner else None)
    else:
        cs=model['stages'][winner][stage]
        seed=model['seed'][winner].data_set
        data=set()
        for b,qs in cs:
            data.update(qs)
            color=(XCOL if b=='X' else ZCOL) if basis_colors else '#869baa'
            is_join=bool(qs&seed) and not qs<=seed
            if not basis_colors and is_join:color=GRAFT
            support(ax,qs,color,alpha=.12 if not is_join else .27,lw=.5)
        pts=np.array([xy(q) for q in data])
        ax.scatter(*pts.T,s=4 if zoom else 2,color='#667684',zorder=4,alpha=.7)
        if winner=='interior' and stage>=1:
            if stage==1:
                highlighted=[model['third_check']]
            else:
                full=model['third_check']
                highlighted=[qs for b,qs in cs if b=='Z' and qs<=full and len(qs) in (2,4)]
            for qs in highlighted:support(ax,qs,THIRD,alpha=.42,lw=1.5,z=7)
        seed_outline(ax,model['seed'][winner],solid=False)
    if zoom:
        pts=np.array([xy(q) for q in model['seed'][winner].data_set])
        lo=pts.min(axis=0)-2.4;hi=pts.max(axis=0)+2.4
        mid=(lo+hi)/2;half=max(hi-lo)/2
        ax.set_xlim(mid[0]-half,mid[0]+half);ax.set_ylim(mid[1]-half,mid[1]+half)
        ax.tick_params(labelsize=9,length=2,color=BORDER)
        for sp in ax.spines.values():sp.set_visible(False)
        ax.set_xlabel('u',color=MUTED,fontsize=9,labelpad=0)
        ax.set_ylabel('v',color=MUTED,fontsize=9,labelpad=0)
    else:
        ax.set_xlim(-2.2,15);ax.set_ylim(-2.2,15)
        ax.axis('off')


def text(fig,x,y,s,size=13,color=INK,ha='left',weight='normal',**kw):
    return fig.text(x,y,s,fontsize=size,color=color,ha=ha,va='center',fontweight=weight,**kw)


def arrow(fig,a,b,color=BORDER,lw=1.5):
    fig.add_artist(FancyArrowPatch(a,b,transform=fig.transFigure,arrowstyle='-|>',
                                  mutation_scale=13,linewidth=lw,color=color,clip_on=False))


def box(fig,rect,label,color=IC,size=13):
    x,y,w,h=rect
    fig.add_artist(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.004,rounding_size=0.008',
        transform=fig.transFigure,facecolor=matplotlib.colors.to_rgba(color,.08),
        edgecolor=matplotlib.colors.to_rgba(color,.35),linewidth=1))
    text(fig,x+w/2,y+h/2,label,size=size,ha='center')


def export(fig,out,stem):
    for suffix in ('png','svg','pdf'):
        fig.savefig(out/f'{stem}.{suffix}',dpi=190,facecolor='white')
    plt.close(fig)


def render_overview(model,out):
    fig=plt.figure(figsize=(16.8,13.2),facecolor='white')
    text(fig,.04,.97,'병렬 IC에서 선택된 위치의 Escape까지',size=23,weight='bold')
    text(fig,.04,.939,'현재 기본 구현  ·  d1=3, D=15  ·  코너 C / 변 E / 내부 I 각 1개',size=12,color=MUTED)
    text(fig,.04,.900,'1.  같은 시간에 Injection + Cultivation',size=17,weight='bold')
    ax=fig.add_axes([.035,.728,.245,.153])
    patch_map(ax,model,parallel=True)
    text(fig,.157,.721,'점선 외곽: 이후 사용할 공통 패치',size=10,color=MUTED,ha='center')
    for j,k in enumerate(KINDS):
        yy=.852-j*.049
        text(fig,.31,yy,NAMES[k]+' '+LETTERS[k],size=13)
        box(fig,(.385,yy-.015,.135,.030),'Injection',size=12)
        arrow(fig,(.525,yy),(.552,yy))
        box(fig,(.556,yy-.015,.155,.030),'Cultivation',size=12)
        arrow(fig,(.718,yy),(.754,yy))
        text(fig,.77,yy,'IC 통과 여부 측정',size=12)
    text(fig,.55,.716,'성공한 IC 중 하나를 균일하게 선택  ·  성공 k개이면 각각 1/k',size=13,ha='center')
    # These connectors denote alternatives, not three simultaneous Escapes.
    fig.add_artist(plt.Line2D([.185,.815],[.682,.682],transform=fig.transFigure,color=BORDER,lw=1.2))
    arrow(fig,(.50,.700),(.50,.682))
    for cx in (.185,.50,.815):arrow(fig,(cx,.682),(cx,.658))
    text(fig,.04,.631,'2.  선택된 IC에 따른 세 가지 경우',size=17,weight='bold')
    text(fig,.96,.631,'한 시행에서는 이 중 하나만 실행',size=11,color=MUTED,ha='right')
    for k,cx in zip(KINDS,(.185,.50,.815)):
        text(fig,cx,.596,NAMES[k]+'의 IC가 성공하여 선택됨',size=14,ha='center',weight='bold')
        ax=fig.add_axes([cx-.14,.423,.28,.171])
        patch_map(ax,model,winner=k)
        arrow(fig,(cx,.423),(cx,.410),color=IC)
    text(fig,.50,.400,'선택된 IC의 위치·상태·측정 기록 유지  /  선택되지 않은 IC는 reset',size=12,ha='center',color=MUTED)
    text(fig,.04,.365,'3.  같은 자리에서 공통 패치로 Escape',size=17,weight='bold')
    for k,cx in zip(KINDS,(.185,.50,.815)):
        ax=fig.add_axes([cx-.14,.176,.28,.171])
        patch_map(ax,model,winner=k,stage=1 if k=='interior' else 0)
        if k=='corner':
            title='원본 코너 graft · 안정화 3R'
            desc='ablation 1R → 후속 측정 2R'
        elif k=='edge':
            title='변에서 직접 graft · 안정화 3R'
            desc='ablation 포함 최종 측정 2R'
        else:
            title='두 면 graft 3R → 세 번째 면 추가 3R'
            desc='ablation 포함 최종 측정 2R'
        text(fig,cx,.172,title,size=12,ha='center',weight='bold')
        text(fig,cx,.148,desc,size=12,ha='center')
        arrow(fig,(cx,.133),(cx,.113),color=GRAFT)
        text(fig,cx,.099,'Matchable code → doublet / MWPM / gap',size=11,ha='center')
    text(fig,.04,.060,'보라: IC 위치   청록: IC와 외부를 잇는 체크   주황: 내부의 세 번째 접합   회색: 나머지 체크',size=10,color=MUTED)
    text(fig,.04,.039,'3단계의 패치 그림은 ablation 전 grafted code입니다. 체크의 데이터 지지영역을 표시했고, 보조 큐비트와 CNOT은 생략했습니다.',size=10,color=MUTED)
    text(fig,.04,.019,'R = stabilizer 측정 라운드. 화살표 길이는 시간 비례가 아닙니다. 모두 실패한 시행은 폐기합니다. 패자 reset은 현재 이상적·0시간 모델입니다.',size=9.5,color=MUTED)
    export(fig,out,'multiplexed_escape_timeline')


def render_detail(model,out):
    fig=plt.figure(figsize=(16.5,13.5),facecolor='white')
    text(fig,.04,.971,'Escape 접합부 확대: 실제 stabilizer 데이터 지지영역',size=21,weight='bold')
    text(fig,.04,.942,'세부 그림  ·  같은 물리 위치를 고정하여 비교  ·  파랑 X / 붉은색 Z / 주황 새 세 번째 접합 및 분할 체크',size=11,color=MUTED)
    rows=[('corner',.655,[0,1],['graft · 안정화 3R','ablation 1R + 후속 2R']),
          ('edge',.365,[0,1],['공통 패치로 직접 graft 3R','ablation 포함 최종 2R']),
          ('interior',.075,[0,1,2],['먼저 두 접합면으로 3R','세 번째 접합 추가 후 3R','ablation 포함 최종 2R'])]
    for k,y,indices,titles in rows:
        text(fig,.035,y+.215,NAMES[k],size=17,weight='bold')
        for j,(index,title) in enumerate(zip(indices,titles)):
            x=.13+j*.285
            ax=fig.add_axes([x,y,.24,.222])
            patch_map(ax,model,winner=k,stage=index,zoom=True,basis_colors=True)
            text(fig,x+.12,y+.241,title,size=12,ha='center',weight='bold')
            if j<len(indices)-1:arrow(fig,(x+.246,y+.11),(x+.278,y+.11))
        if k!='interior':
            text(fig,.81,y+.13,'같은 IC 위치에서\n체크 유지·제거·분할',size=13,ha='center',linespacing=1.6)
            text(fig,.81,y+.058,'→ matchable code',size=13,ha='center',color=GRAFT)
    text(fig,.04,.043,'점선 사각 외곽 = 공통 패치 기준선 / 보라 점선 = 원래 IC 데이터 영역 / 점 = 데이터 큐비트. 다각형 변은 CNOT 연결선이 아닙니다.',size=10,color=MUTED)
    text(fig,.04,.022,'표시 좌표 u=(x+y)/2, v=(x-y)/2는 전 패널에 공통인 시점 변환입니다. 실제 회로의 큐비트를 이동한 것이 아닙니다.',size=10,color=MUTED)
    export(fig,out,'multiplexed_escape_graft_detail')


def build(out,font):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    font_manager.fontManager.addfont(str(font))
    name=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'font.family':name,'axes.unicode_minus':False,'pdf.fonttype':42,'svg.fonttype':'path'})
    model=load_model()
    render_overview(model,out);render_detail(model,out)
    paths=['code/src/cultiv/direct_graft_escape.py','code/src/cultiv/positioned_escape.py',
           'code/src/cultiv/_construction/_positioned_escape.py',
           'code/src/cultiv/_construction/_staged_three_boundary.py',
           'code/src/cultiv/_construction/_interior_three_boundary.py',
           'code/src/cultiv/_construction/_direct_graft.py',
           'code/src/cultiv/_construction/_escape_stage.py',
           'code/src/cultiv/_construction/_three_boundary_recipe.json',
           'code/src/cultiv/_construction/_direct_graft_halo_recipes.json',
           'code/tools/draw_multiplexed_escape_process.py']
    root=Path(__file__).resolve().parents[2]
    document=dict(dcolor=3,target_size=15,sites={k:[e.frame.origin.real,e.frame.origin.imag] for k,e in model['examples'].items()},
        coordinate_transform='u=(x+y)/2, v=(x-y)/2',schedule=model['schedule'],
        single_winner_per_shot=True,selection='uniform among passed ICs; all fail => discarded',
        view='static check supports, not gate edges; common outer reference is fixed',
        stages={k:[dict(checks=[dict(basis=b,data=sorted([[q.real,q.imag] for q in qs])) for b,qs in cs])
                   for cs in stages] for k,stages in model['stages'].items()},
        source_sha256={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in paths},
        font_sha256=hashlib.sha256(Path(font).read_bytes()).hexdigest())
    (out/'multiplexed_escape_figure_data.json').write_text(json.dumps(document,indent=2,ensure_ascii=False)+'\n')
    return document
