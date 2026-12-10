"""Evidence-linked D27 layouts; requires all IC and direct-Escape winner evidence."""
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
OUT=ROOT/'code/docs/ic_d27_extension_20261210'
CASES=[(3,27,48,'ic_d27_extension_20261210/compatible'),
       (5,27,20,'ic_d27_extension_20261210')]


def test_verified_d27_figure():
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
        exact=read(vp/'canonical_acceptance.json');assert exact['completed']
        assert set(exact['exact_signed_channels'])=={str(j) for j in layout['canonical_jobs']}
        assert all(t['holds'] and not t['opposite_holds']
            for channel in exact['exact_signed_channels'].values() for t in channel.values())
        selected=layout['layout']['selected'];canonical_faults={}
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
            canonical_faults[str(site['job'])]=job['audit']['single_faults']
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
            accepted_errors=sum(s['accepted_errors'] for s in branch['sites']),adaptive_trials=10000,
            IC_shots=ic['shots'],individual_IC_acceptance=ic['individual_acceptance'],
            IC_at_least_one_passed=ic['at_least_one_passed'],no_passing_IC=branch['no_passing_IC'],
            noise_p=branch['noise_p'],decoder_gap=branch['gap'],
            canonical_single_faults=canonical_faults))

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
    fig,axes=plt.subplots(1,2,figsize=(18,11))
    fig.subplots_adjust(left=.065,right=.985,top=.80,bottom=.19,wspace=.04)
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
        ax.set_title(f'd = {d}   |   D = {D}   |   {n}/{n} 검증',fontsize=20,fontweight='bold',pad=30,color=ink)
        counts=r['counts']
        ax.text(.5,1.015,f"코너 {counts['corner']} · 변 {counts['edge']} · 내부 {counts['interior']}",
            transform=ax.transAxes,ha='center',fontsize=12,color=muted)
        ax.set(xlim=(-29,29),ylim=(-29,29),aspect='equal');ax.axis('off')
    fig.text(.5,.975,'D = 27 · IC와 같은 자리의 직접 Escape',ha='center',va='top',
        fontsize=26,fontweight='bold',color=ink)
    fig.text(.5,.925,'검증을 완료한 대표 배치 · 두 패널에 동일한 좌표 축척 적용',ha='center',fontsize=14,color=muted)
    fig.legend(handles=[Patch(facecolor=green,edgecolor=green,alpha=.65,label='초록: IC + 같은 자리의 직접 Escape 검증'),
        Line2D([],[],color='#687a90',lw=1.2,label='회색선: 최종 surface-code 데이터 경계')],
        loc='upper center',bbox_to_anchor=(.5,.90),ncol=2,frameon=False,fontsize=12.5)
    fig.text(.5,.15,'초록 영역은 IC의 데이터·측정 보조 큐빗입니다. 한 실행에서는 선택된 승자 한 곳만 최종 D로 직접 Escape합니다.',
        ha='center',fontsize=11.7,color=muted)
    fig.text(.5,.11,'검증된 대표 구성이며 최대 수용량을 뜻하지 않습니다. 빈 공간은 불가능 판정이 아닙니다. N 번호는 패널별 번호입니다.',
        ha='center',fontsize=11.7,color=muted)
    fig.text(.5,.072,'기존 Clifford/Y 대체 회로·단일 오류 기준. d=5는 원본 최종 정적 k=2 기준을 유지합니다.',
        ha='center',fontsize=11,color=muted)
    fig.text(.5,.042,'실제 T 상태 충실도와 전체 회로 거리 D 인증은 별도입니다.',ha='center',fontsize=11,color=muted)
    for ext in ('png','pdf','svg'):fig.savefig(OUT/f'ic_direct_escape_d3_d5_D27.{ext}',dpi=240,facecolor='white')
    plt.close(fig)
    with (OUT/'sites.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    record(Path(__file__))
    record(OUT/'METHOD_EN.txt')
    (OUT/'summary.json').write_text(json.dumps(dict(completed=True,cases=cases,source_sha256=sources,
        all_shown_sites_IC_and_inplace_direct_Escape_verified=True,existing_evidence_only=False,
        common_axis_limits=[-29,29],unrestricted_capacity_claimed=False,
        rendering_font=dict(path=str(font),sha256=sha(font))),indent=2)+'\n')
    evidence=OUT/'check_evidence';evidence.mkdir(exist_ok=True)
    shutil.copyfile(__file__,evidence/Path(__file__).name)
    report=['D27 extension: IC + in-place direct Escape layouts (2026-12-10)','',
        'Left: d3. Right: d5. Both panels use the same physical coordinate scale.',
        'Green marks the full IC data/ancilla support with both IC and its own in-place Escape validated.',
        'Grey outlines mark the final surface DATA boundary; corner IC protrusions are the previously permitted ones.',
        'This is a map of two compatible representative layouts, not a union of mutually overlapping alternatives.',
        'Unshaded regions are not proved impossible. Counts are not unrestricted capacity bounds.',
        'Exactly one actual passing IC is uniformly selected to Escape in each trial. Existing measurement families are retained.','',
        'd  D  total  corners  edges  interiors  accepted/10000  accepted_errors']
    for r in cases:
        k=r['counts'];report.append(f"{r['d']} {r['D']} {r['N']} {k['corner']} {k['edge']} {k['interior']} {r['accepted']} {r['accepted_errors']}")
    report+=['','Source layout/job/circuit/trial hashes and all winner branch flags were checked before plotting.',
        'Each final layout has a fresh 1000000-shot IC run and 10000 adaptive trials.',
        'Green indicates passing the stated acceptance gates, not zero stochastic error probability.',
        'Scope: Clifford/Y proxy, specified depolarizing model, ideal zero-duration loser reset,',
        'original d5 final static k2. Actual T fidelity and full circuit distanceD are not certified.',
        'D3 proposal had 52 IC sites; orbit job1189 failed the current fixed-logical constructor.',
        'The 48-site subset excludes only that orbit; this is not a global impossibility proof.',
        'D5 finite geometry optimum is 20 under the chosen even-even nonreflected C4 and gap>=2 family.',
        'D3 finite geometry optimum is 52 before Escape constraints, not a 52-site Escape result.',
        'D27 allocation is standard surface hardware plus the four original d5 corner circuit footprints.',
        'Legacy D15/19/23 allocations have eight additional unused edge padding sites; all six prior',
        'representative layouts fit the standard-plus-corners set. No noncorner circuit uses the padding.',
        'All noncorner rotated full circuits were checked within standard D27 used_set.',
        'D3 rounds: edge [3,2], interior [3,3,2]; d5 rounds [5,2]. Original corner circuits retained.',
        'Grown k=1; final static k=1 for d3 and original k=2 for d5.',
        'Fixed logical supports, input syndrome, signed XYZ, physical single-fault decoding and every winner branch checked.',
        'No new post-data cat measurements, hardware, state transport, smaller-L Escape/growth or IC repreparation.',
        'Counts are validated constructions, not universal maxima or a scaling theorem; the D27 search is broader',
        'than selecting only previously solved seams, so comparison with D23 is not an isolated size-only capacity study.',
        'All output is local; no commit or push.']
    (OUT/'REPORT_EN.txt').write_text('\n'.join(report)+'\n')
