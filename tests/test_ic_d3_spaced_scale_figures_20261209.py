"""Evidence-reconciled d3 spaced-layout figures for D15, D19 and D23."""
import csv
from itertools import combinations
from pathlib import Path

import numpy as np

import test_ic_d3_spaced_scale_20261209 as experiment
from test_ic_escape_validation_map_20261208 import hull

ROOT=experiment.ROOT
OUT=experiment.OUT
GREEN='#087f5b'
ORANGE='#bd6a17'


def test_render_scale_results():
    sources={}
    def record(p):
        sources[str(p.relative_to(ROOT))]=experiment.study.sha(p)
        return p
    def read(p):
        return experiment.read(record(p))
    cases=[];summaries=[];site_rows=[]
    for D in (15,19,23):
        folder=ROOT/'code/docs/ic_d3_d15_spaced_escape_20261209/mixed' if D==15 else OUT
        lp=folder/f'layouts/d3_D{D}.json';layout=read(lp)
        vp=folder/f'validation/d3_D{D}'
        ic=read(vp/'ic_million.json');branch=read(vp/'branch_validation.json')
        assert ic['completed'] and branch['completed'] and ic['shots']==1_000_000
        assert branch['layout_sha256']==ic['layout_sha256']==experiment.study.sha(lp)
        for key in ('noisy_per_wire_trace_equal','projected_detector_DEM_equal','no_cross_IC_noise_mechanisms',
                    'nearest_neighbor_CX','no_simultaneous_CX_collisions'):
            assert ic[key]
        selected=layout['layout']['selected']
        assert len(selected)==len(branch['sites'])==layout['layout']['N']
        assert min(experiment.previous.distance(a,b) for a,b in combinations(selected,2))>=2
        A={complex(*q) for q in layout['allocation_xy']}
        assert A==experiment.study.allocation(D)
        center=D-1
        supports={frozenset(experiment.previous.support(s)) for s in selected}
        assert {frozenset(center+1j*(q-center) for q in support) for support in supports}==supports
        sites=[];canonical={}
        for n,(site,b) in enumerate(zip(selected,branch['sites'])):
            assert b['site']==n and b['index']==site['index']
            jp=vp/'jobs'/f"{site['job']:04d}.json";j=read(jp)
            assert experiment.study.sha(jp)==branch['job_evidence_sha256'][str(jp.relative_to(ROOT))]
            verified=b['passed'] and j['passed']
            if verified:
                assert j['audit']['complete_channel']['quantum_channel_preserved']
                assert all(j['audit']['single_faults'][k]==0 for k in ('misdecoded','undetected','opposite_observable_collisions'))
                for key in ('projected_full_DEM_equals_single','winner_IC_data_never_reset','no_cross_IC_fault_terms',
                            'full_prefix_matches_frozen_IC_run','ideal_256_shots'):
                    assert b[key]
                assert experiment.study.sha(record(jp.with_suffix('.stim')))==b['canonical_circuit_evidence_sha256']
                assert b['escape_tested_trials']>0
            canonical[site['job']]=dict(passed=j['passed'],single_faults=j['audit']['single_faults'],
                                      static_stages=j['fresh_static_stages'])
            sites.append(dict(site,label=f'N{n}',verified=verified))
            site_rows.append(dict(d=3,D=D,label=f'N{n}',index=site['index'],job=site['job'],
                                  origin_xy=str(site['origin_xy']),turn=site['turn'],
                                  location=site['location_class'],IC_verified=True,direct_Escape_verified=verified))
        n_verified=sum(s['verified'] for s in sites)
        assert n_verified==branch['validated_branches']
        counts={k:layout['layout'].get(k,0) for k in ('corner','edge','interior')}
        summary=dict(d=3,D=D,total=len(sites),verified=n_verified,pending=len(sites)-n_verified,**counts,
            new_IC_shots=0 if D==15 else ic['shots'],IC_shots_in_evidence=ic['shots'],
            branch_trials=branch['adaptive_trials'],
            accepted_trials=sum(s['accepted_trials'] for s in branch['sites']),
            accepted_errors=sum(s['accepted_errors'] for s in branch['sites']),
            minimum_support_distance=layout['minimum_support_manhattan_distance'],canonical=canonical)
        summaries.append(summary)
        cases.append(dict(D=D,sites=sites,allocation_xy=layout['allocation_xy'],counts=counts,
                          title=f'd = 3  |  D = {D}',
                          subtitle=f"{len(sites)}자리 · 검증 {n_verified} · 미검증 {len(sites)-n_verified}",
                          note=f"코너 {counts['corner']} · 변 {counts['edge']} · 내부 {counts['interior']}"))

    old_cases={}
    scope=read(ROOT/'code/docs/ic_escape_scope_audit_20261208/manifest.json')
    contract=read(ROOT/'code/docs/ic_inplace_direct_escape_20261208/contract.json')
    with record(ROOT/'code/docs/ic_escape_scope_audit_20261208/sites.csv').open() as f:
        rows=list(csv.DictReader(f))
    for D in (19,23):
        frozen=contract['layouts'][f'd3_D{D}']
        frozen_path=ROOT/frozen['path']
        old=read(frozen_path)
        assert experiment.study.sha(frozen_path)==frozen['sha256']
        source_rows=[r for r in rows if r['d']=='3' and r['D']==str(D)]
        sites=[]
        for n,(site,r) in enumerate(zip(old['layout']['selected'],source_rows)):
            assert int(r['site'])==n and int(r['index'])==site['index']
            verified=r['direct_in_place_to_D']=='True'
            if verified:
                for field in ('job_evidence','canonical_circuit'):
                    p=record(ROOT/r[field]);assert experiment.study.sha(p)==scope['source_sha256'][r[field]]
                j=experiment.read(ROOT/r['job_evidence'])
                assert j['passed'] and j['audit']['complete_channel']['quantum_channel_preserved']
                assert all(j['audit']['single_faults'][k]==0 for k in ('misdecoded','undetected','opposite_observable_collisions'))
            sites.append(dict(site,label=str(n),verified=verified))
        total=len(sites);nv=sum(s['verified'] for s in sites)
        assert (total,nv)=={19:(33,6),23:(49,12)}[D]
        old_cases[D]=dict(D=D,sites=sites,allocation_xy=old['allocation_xy'],title=f'D = {D} · 기존 배치',
                          subtitle=f'{total}자리 · 검증 {nv} · 미검증 {total-nv}',note='기존 위치 번호 유지')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon
    font=Path('/tmp/NanumGothic-Regular.ttf');assert font.is_file()
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),
                         'pdf.fonttype':42,'svg.fonttype':'path','axes.unicode_minus':False})

    def render(panels,name,limit=25):
        fig,axes=plt.subplots(1,len(panels),figsize=(7.3*len(panels),9.5),squeeze=False)
        for ax,case in zip(axes.flat,panels):
            D=case['D'];L=D-1
            ax.add_patch(Polygon([[-L,0],[0,-L],[L,0],[0,L]],facecolor='#f6f8fa',edgecolor='#667789',lw=1.3,zorder=0))
            hardware=np.array(case['allocation_xy'])-np.array([L,0])
            ax.scatter(*hardware.T,s=5,c='#ccd4de',linewidths=0,zorder=1)
            for site in case['sites']:
                points=np.array(site['support_xy'])-np.array([L,0])
                color=GREEN if site['verified'] else ORANGE
                outline=hull([(x+dx,y+dy) for x,y in points for dx,dy in ((-.22,-.22),(-.22,.22),(.22,-.22),(.22,.22))])
                ax.add_patch(Polygon(outline,facecolor=color,edgecolor='none',alpha=.17 if site['verified'] else .08,zorder=2))
                ax.add_patch(Polygon(outline,facecolor='none',edgecolor=color,lw=1.05,
                    linestyle='-' if site['verified'] else (0,(3,2)),zorder=3))
                ax.scatter(*points.T,s=9,c=color,linewidths=0,zorder=4)
                ax.text(*points.mean(axis=0),site['label'],ha='center',va='center',fontsize=8,fontweight='bold',
                    color='white' if site['verified'] else '#8c4b0c',zorder=6,
                    bbox=dict(boxstyle='round,pad=.16',facecolor=color if site['verified'] else 'white',edgecolor=color,lw=.5))
            ax.set_title(case['title'],fontsize=19,fontweight='bold',color='#233247',pad=31)
            ax.text(.5,1.015,case['subtitle'],transform=ax.transAxes,ha='center',fontsize=12,color='#3e4f62')
            ax.text(.5,-.035,case['note'],transform=ax.transAxes,ha='center',fontsize=11,color='#3e4f62')
            ax.set(xlim=(-limit,limit),ylim=(-limit,limit),aspect='equal');ax.axis('off')
        fig.text(.5,.98,'간격을 둔 IC 배치와 직접 Escape 검증',ha='center',va='top',fontsize=24,fontweight='bold',color='#233247')
        fig.text(.5,.913,'d = 3  |  기존 하드웨어 · IC 사이 최소 한 격자칸 · 90도 회전대칭',ha='center',va='center',fontsize=13,color='#576678')
        handles=[Line2D([],[],c=GREEN,marker='o',lw=2,label='초록: IC → 직접 Escape 검증'),
                 Line2D([],[],c=ORANGE,marker='o',linestyle='--',label='주황: 직접 Escape 미검증'),
                 Line2D([],[],c='#667789',lw=1.3,label='최종 surface 데이터 외곽선')]
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.88),ncol=3,frameon=False,fontsize=11.5)
        fig.text(.5,.125,'같은 축척. N은 각 새 배치의 위치 번호. 색 영역은 IC 데이터·보조 큐빗이며, Escape 전체 사용 범위는 아닙니다.',ha='center',fontsize=10.5,color='#3e4f62')
        fig.text(.5,.097,'각 배치에서 IC를 병렬 수행하고, 선택된 승자 한 곳이 그 자리에서 고정된 최종 D 패치로 직접 Escape합니다.',ha='center',fontsize=10.5,color='#3e4f62')
        fig.text(.5,.069,'IC 백만 회 · 모든 승자 분기 · X/Y/Z 상태 보존 · 단일 오류 검증. Clifford/Y 대체 회로 기준입니다.',ha='center',fontsize=10.5,color='#3e4f62')
        fig.text(.5,.041,'실제 T 상태·완전한 회로 거리 D 인증은 별도. 이번 후보군에서 확보한 배치이며, 전체 최대 용량을 뜻하지 않습니다.',ha='center',fontsize=10,color='#657487')
        fig.text(.5,.015,'코너의 기존 돌출은 유지. 새 변·내부 회로는 표준 surface 하드웨어 안에 제한. 빈 공간은 불가능 판정이 아닙니다.',ha='center',fontsize=10,color='#657487')
        fig.subplots_adjust(left=.015,right=.985,top=.755,bottom=.19,wspace=.05)
        for ext in ('png','pdf','svg'):
            fig.savefig(OUT/f'{name}.{ext}',dpi=220,facecolor='white')
        plt.close(fig)
    render(cases,'spaced_d3_all')
    render(cases[1:],'spaced_d3_D19_D23')
    for case in cases[1:]:
        D=case['D'];render([old_cases[D],case],f'comparison_D{D}',limit=D+2)
    for p in (Path(__file__),Path(experiment.__file__)):
        record(p)
    with (OUT/'sites.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(site_rows[0]));writer.writeheader();writer.writerows(site_rows)
    experiment.study.atlas.write(OUT/'summary.json',dict(cases=summaries,source_sha256=sources,
        scope='Fresh D19/D23 spaced-layout IC and direct-Escape audits; D15 is previously verified reference.',
        old_frozen_layouts_changed=False,new_hardware=False,new_measurement_structure=False,
        unrestricted_maximum_claimed=False,arbitrary_T_or_circuit_distance_certified=False,
        figure_sha256={p.name:experiment.study.sha(p) for p in OUT.glob('*.png')}))
    flat_keys=('D','total','verified','pending','corner','edge','interior','IC_shots_in_evidence',
               'branch_trials','accepted_trials','accepted_errors','minimum_support_distance')
    with (OUT/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=flat_keys);writer.writeheader()
        writer.writerows({k:r[k] for k in flat_keys} for r in summaries)
    report=[
        'Spaced d3 IC and direct Escape at D=15, 19 and 23',
        '2026-12-09', '',
        'D15 is the previously verified mixed-layout reference. D19 and D23',
        'have fresh canonical circuit audits, one million parallel IC trials',
        'each, all selected winner branches and 10,000 adaptive noisy trials each.', '',
        'D  Total  Verified  Pending  Corner  Edge  Interior',
    ]
    for r in summaries:
        report.append(f"{r['D']:2d} {r['total']:5d} {r['verified']:9d} {r['pending']:8d} {r['corner']:7d} {r['edge']:5d} {r['interior']:9d}")
    report += ['',
        'Each IC has its full original data+ancilla support. Distinct ICs have',
        'Manhattan separation >= 2, and each layout has fourfold rotational',
        'symmetry and the original four corners. Existing corner extensions',
        'remain allowed; noncorner IC/Escape circuits use only the standard',
        'surface-code physical sites, including ordinary boundary ancillas.',
        'The final D and existing per-D allocation are unchanged.', '',
        'Packing is optimized only within saved direct-Escape witness orbits',
        'meeting the clearance and hardware conditions. Among maximum-count',
        'layouts we balance edge/interior counts and reduce close orbit pairs.',
        'These counts are not unrestricted capacity bounds. In particular,',
        'D23 having the same selected count as D19 does not establish saturation.',
        'Empty space is unselected space, not an impossibility claim.', '',
        'Every green site has verified IC placement/prefix, signed X/Y/Z',
        'channel preservation and zero misdecoded/undetected/colliding',
        'single-fault terms under the unchanged acceptance criteria. Stored',
        'graft recipes were reconstructed and checked for commutation/k=1.',
        'All selected parallel winner branches preserve the actual IC prefix,',
        'never reset the winner IC data, pass ideal trials, and have exactly',
        'the single-site projected full DEM, with no cross-IC fault terms.', '',
        'The protocol runs all ICs, selects uniformly from actual passing ICs,',
        'resets losers under the existing ideal zero-duration convention, and',
        'performs Escape once for the selected winner in place. There is no',
        'state transport, intermediate small-L Escape followed by growth,',
        'new allocation, or new measurement structure.', '',
        'Adaptive noisy trials: independent depolarizing p=0.0001, gap>=20.',
        'D  Trials  Accepted  Accepted logical errors',
    ]
    for r in summaries:
        report.append(f"{r['D']:2d} {r['branch_trials']:7d} {r['accepted_trials']:9d} {r['accepted_errors']:24d}")
    report += ['',
        'These finite stochastic counts are not zero-error guarantees or',
        'precise logical-error-rate estimates. The exhaustive single-fault',
        'criterion is separate and unchanged. All simulations use the',
        'Clifford/Y proxy; actual T-state fidelity and full circuit distance D',
        'are not certified. The green footprint is the IC starting footprint,',
        'not the full Escape hardware footprint.', '',
        'N labels are local to each new panel. Historical packed layouts and',
        'their orange/green coverage are unchanged. No commit or push was made.',
        'Machine-readable evidence: summary.json, summary.csv, sites.csv,',
        'layouts/, validation/, and check_evidence/.',
    ]
    (OUT/'REPORT_EN.txt').write_text('\n'.join(report)+'\n')
