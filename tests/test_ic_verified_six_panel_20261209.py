"""Evidence-linked six-panel map of the latest jointly validated layouts."""
from pathlib import Path
from itertools import combinations
import csv
import hashlib
import json
import shutil
import numpy as np
from cultiv._construction._surface_code import make_surface_code
from test_ic_escape_validation_map_20261208 import hull

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'code/docs/ic_verified_six_panel_20261209'
CASES=[
    (3,15,12,'ic_d3_d15_spaced_escape_20261209/mixed'),
    (3,19,20,'ic_d3_spaced_scale_20261209'),
    (3,23,24,'ic_d3_d23_central_escape_20261209'),
    (5,15,5,'ic_d5_spaced_scale_20261209/center'),
    (5,19,8,'ic_d5_spaced_scale_20261209'),
    (5,23,16,'ic_d5_d23_direct_completion_20261209'),
]


def test_verified_six_panel_figure():
    OUT.mkdir(exist_ok=True)
    sources={}
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    def record(p):
        sources[str(p.relative_to(ROOT))]=sha(p)
        return sources[str(p.relative_to(ROOT))]
    def read(p):
        record(p)
        return json.loads(p.read_text())
    cases=[];rows=[]
    for d,D,n,stem in CASES:
        folder=ROOT/'code/docs'/stem
        lp=folder/f'layouts/d{d}_D{D}.json';layout=read(lp)
        vp=folder/f'validation/d{d}_D{D}'
        ic=read(vp/'ic_million.json');branch=read(vp/'branch_validation.json')
        selected=layout['layout']['selected']
        assert ic['completed'] and branch['completed']
        assert sha(lp)==ic['layout_sha256']==branch['layout_sha256']
        assert len(selected)==len(branch['sites'])==branch['validated_branches']==n
        assert branch['unresolved_branches']==branch['trials_with_unresolved_winner']==0
        assert ic['shots']==1000000 and branch['adaptive_trials']==10000
        assert all(ic[k] for k in ('noisy_per_wire_trace_equal','projected_detector_DEM_equal',
            'no_cross_IC_noise_mechanisms','nearest_neighbor_CX','no_simultaneous_CX_collisions'))
        for i,(site,b) in enumerate(zip(selected,branch['sites'])):
            assert b['site']==i and b['index']==site['index'] and b['passed']
            assert all(b[k] for k in ('projected_full_DEM_equals_single','winner_IC_data_never_reset',
                'no_cross_IC_fault_terms','full_prefix_matches_frozen_IC_run','ideal_256_shots'))
            jp=vp/'jobs'/f"{site['job']:04d}.json";job=read(jp)
            assert sha(jp)==branch['job_evidence_sha256'][str(jp.relative_to(ROOT))]
            assert job['passed'] and job['audit']['complete_channel']['quantum_channel_preserved']
            assert all(job['audit']['single_faults'][k]==0 for k in
                ('misdecoded','undetected','opposite_observable_collisions'))
            assert record(jp.with_suffix('.stim'))==b['canonical_circuit_evidence_sha256']
            rows.append(dict(d=d,D=D,label=f'N{i}',job=site['job'],origin_x=site['origin_xy'][0],
                origin_y=site['origin_xy'][1],turn=site['turn'],IC_verified=True,direct_Escape_verified=True))
        supports=[np.asarray(s['support_xy']) for s in selected]
        gap=min(float(np.abs(a[:,None,:]-b[None,:,:]).sum(axis=2).min()) for a,b in combinations(supports,2))
        assert gap>=2
        assert record(vp/'branch_trials.npz')==branch['trials_sha256']
        counts={k:layout['layout'][k] for k in ('corner','edge','interior')}
        assert sum(counts.values())==n
        cases.append(dict(d=d,D=D,N=n,counts=counts,sites=selected,allocation=layout['allocation_xy'],
            minimum_support_distance=gap,verified=n,layout_path=str(lp.relative_to(ROOT)),
            accepted=sum(s['accepted_trials'] for s in branch['sites']),
            accepted_errors=sum(s['accepted_errors'] for s in branch['sites']),adaptive_trials=10000))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.patches import Polygon,Patch
    from matplotlib.lines import Line2D
    font=Path('/tmp/NanumGothic-Regular.ttf')
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),
        'pdf.fonttype':42,'svg.fonttype':'path','axes.unicode_minus':False})
    green='#087f5b';ink='#243449';muted='#52657b'
    fig,axes=plt.subplots(2,3,figsize=(20,16))
    fig.subplots_adjust(left=.065,right=.985,top=.838,bottom=.13,wspace=.045,hspace=.24)
    for ax,r in zip(axes.flat,cases):
        d,D,n=r['d'],r['D'],r['N'];L=D-1
        ax.add_patch(Polygon([[-L,0],[0,-L],[L,0],[0,L]],facecolor='#f7f9fb',edgecolor='#687a90',lw=1.2,zorder=0))
        for t in make_surface_code(D,D).tiles:
            pts=np.array([[q.real-L,q.imag] for q in t.data_set])
            if len(pts)>=3:ax.add_patch(Polygon(hull(pts),facecolor='#6994b7' if t.basis=='X' else '#d78e8e',edgecolor='none',alpha=.08,zorder=1))
        pts=np.asarray(r['allocation'])-[L,0]
        ax.scatter(*pts.T,s=3.2,c='#cdd5df',linewidths=0,zorder=2)
        for i,s in enumerate(r['sites']):
            pts=np.asarray(s['support_xy'])-[L,0]
            outline=hull([(x+dx,y+dy) for x,y in pts for dx,dy in ((-.22,-.22),(-.22,.22),(.22,-.22),(.22,.22))])
            ax.add_patch(Polygon(outline,facecolor=green,edgecolor='none',alpha=.17,zorder=3))
            ax.add_patch(Polygon(outline,facecolor='none',edgecolor=green,lw=1.2,zorder=4))
            ax.scatter(*pts.T,s=7.5,c=green,linewidths=0,zorder=5)
            ax.text(*pts.mean(axis=0),f'N{i}',ha='center',va='center',fontsize=7.5 if d==3 else 9,
                fontweight='bold',color='white',zorder=6,
                bbox=dict(boxstyle='round,pad=.16',facecolor=green,edgecolor=green,lw=.2))
        ax.set_title(f'D = {D}   |   {n}/{n} 검증',fontsize=20,fontweight='bold',pad=26,color=ink)
        counts=r['counts']
        ax.text(.5,1.015,f"코너 {counts['corner']} · 변 {counts['edge']} · 내부 {counts['interior']}",
            transform=ax.transAxes,ha='center',fontsize=12,color=muted)
        ax.set(xlim=(-25,25),ylim=(-25,25),aspect='equal');ax.axis('off')
    for row,d in enumerate((3,5)):
        box=axes[row,0].get_position()
        fig.text(.025,(box.y0+box.y1)/2,f'd = {d}',ha='center',va='center',rotation=90,
            fontsize=25,fontweight='bold',color=ink)
    fig.text(.5,.975,'IC와 같은 자리의 직접 Escape · 검증 완료 배치',ha='center',va='top',
        fontsize=26,fontweight='bold',color=ink)
    fig.text(.5,.935,'최신 대표 배치 6개 · 모든 패널에 동일한 좌표 축척 적용',ha='center',fontsize=14,color=muted)
    fig.legend(handles=[Patch(facecolor=green,edgecolor=green,alpha=.65,label='초록: IC + 같은 자리의 직접 Escape 검증'),
        Line2D([],[],color='#687a90',lw=1.2,label='회색선: 최종 surface-code 데이터 경계')],
        loc='upper center',bbox_to_anchor=(.5,.91),ncol=2,frameon=False,fontsize=12.5)
    fig.text(.5,.103,'초록 영역은 IC의 데이터·측정 보조 큐빗입니다. 한 실행에서는 선택된 승자 한 곳만 최종 D로 직접 Escape합니다.',
        ha='center',fontsize=11.7,color=muted)
    fig.text(.5,.078,'검증된 대표 구성이며 최대 수용량을 뜻하지 않습니다. 빈 공간은 불가능 판정이 아닙니다. N 번호는 패널별 번호입니다.',
        ha='center',fontsize=11.7,color=muted)
    fig.text(.5,.049,'기존 Clifford/Y 대체 회로·단일 오류 기준. d=5는 원본 최종 정적 k=2 기준을 유지합니다.',
        ha='center',fontsize=11,color=muted)
    fig.text(.5,.027,'실제 T 상태 충실도와 전체 회로 거리 D 인증은 별도입니다.',ha='center',fontsize=11,color=muted)
    for ext in ('png','pdf','svg'):fig.savefig(OUT/f'ic_direct_escape_d3_d5_D15_D19_D23.{ext}',dpi=240,facecolor='white')
    plt.close(fig)
    with (OUT/'sites.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    record(Path(__file__))
    (OUT/'summary.json').write_text(json.dumps(dict(completed=True,cases=cases,source_sha256=sources,
        all_shown_sites_IC_and_inplace_direct_Escape_verified=True,existing_evidence_only=True,
        common_axis_limits=[-25,25],unrestricted_capacity_claimed=False),indent=2)+'\n')
    evidence=OUT/'check_evidence';evidence.mkdir(exist_ok=True)
    shutil.copyfile(__file__,evidence/Path(__file__).name)
    report=['Latest representative IC + in-place direct Escape layouts (2026-12-09)','',
        'Rows: d3,d5. Columns: D15,D19,D23. All panels use the same physical coordinate scale.',
        'Green marks the full IC data/ancilla support with both IC and its own in-place Escape validated.',
        'Grey outlines mark the final surface DATA boundary; corner IC protrusions are the previously permitted ones.',
        'This is a map of six compatible representative layouts, not a union of mutually overlapping alternatives.',
        'Unshaded regions are not proved impossible. Counts are not unrestricted capacity bounds.',
        'Exactly one passing IC is selected to Escape in each trial. No circuits or measurements changed here.','',
        'd  D  total  corners  edges  interiors  accepted/10000  accepted_errors']
    for r in cases:
        k=r['counts'];report.append(f"{r['d']} {r['D']} {r['N']} {k['corner']} {k['edge']} {k['interior']} {r['accepted']} {r['accepted_errors']}")
    report+=['','Source layout/job/circuit/trial hashes and all winner branch flags were checked before plotting.',
        'Existing evidence only; no additional samples. In particular, d3 D15 observed one accepted logical error',
        'in its stochastic 10000-shot run; green does not mean zero stochastic error rate.',
        'Scope: Clifford/Y proxy, specified depolarizing model, ideal zero-duration loser reset,',
        'original d5 final static k2. Actual T fidelity and full circuit distanceD are not certified.',
        'All output is local; no commit or push.']
    (OUT/'REPORT_EN.txt').write_text('\n'.join(report)+'\n')
