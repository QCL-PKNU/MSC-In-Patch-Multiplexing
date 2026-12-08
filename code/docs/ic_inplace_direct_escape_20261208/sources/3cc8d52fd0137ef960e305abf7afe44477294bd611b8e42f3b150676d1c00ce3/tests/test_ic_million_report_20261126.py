"""Independently reconcile all six million-shot results and render artifacts."""
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from cultiv import ic_distance_comparison as cmp


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'code/docs/ic_million_operational_20261126'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def annotate_locations(row):
    """Geometric placement, independent of the Escape construction's name.

    The nominal final data patch has 0 <= u,v <= D-1, where
    u=(x-y)/2 and v=(x+y)/2. Count boundary segments touched by actual IC
    support qubits, including auxiliaries. Two adjacent sides mean corner,
    one side means edge, and no side means interior. Hardware padding is
    not a separate logical-patch boundary; this says nothing about graft
    interface count or logical-channel/fault-distance certification.
    """
    L = row['D']-1
    totals = dict(corner=0,edge=0,interior=0)
    for site in row['layout']:
        points = np.array(site['support_xy'])
        u = (points[:,0]-points[:,1])/2
        v = (points[:,0]+points[:,1])/2
        touched = []
        for name,coordinate,other,bound in [('u=0',u,v,0),('u=L',u,v,L),
                                            ('v=0',v,u,0),('v=L',v,u,L)]:
            if np.any(np.isclose(coordinate,bound) & (other>=0) & (other<=L)):
                touched.append(name)
        assert len(touched)<=2,(row['d'],row['D'],site['site'],touched)
        if len(touched)==2:
            assert touched[0][0]!=touched[1][0],touched
        kind = {0:'interior',1:'edge',2:'corner'}[len(touched)]
        if 'kind' in site:
            assert kind==site['kind']
        site.update(location_class=kind,nominal_boundary_segments_touched=touched,
                    support_bounds_uv=[float(u.min()),float(u.max()),float(v.min()),float(v.max())],
                    figure_label=f"{kind[0].upper()}{site['site']+1}")
        totals[kind] += 1
    assert sum(totals.values())==row['parallel_ICs']
    row['location_counts'] = totals


def test_report_all_six_million_trials():
    rows = []
    manifests = []
    inputs = {}
    for d in (3,5):
        for D in (15,19,23):
            folder = OUT/f'd{d}_D{D}'
            result_path = folder/'result.json'
            manifest_path = folder/'manifest.json'
            r = json.loads(result_path.read_text())
            m = json.loads(manifest_path.read_text())
            assert r['completed'] and r['shots']==1_000_000
            assert r['manifest_sha256']==sha(manifest_path)
            assert r['parallel_ICs']==(12 if d==3 else {15:4,19:8,23:9}[D])
            assert m['p']==1e-4 and m['gap_threshold']==20
            assert m['circuit_identity_matches_prior_audited_experiment']
            assert m['packing']['optimal']
            assert m['packing']['maximum_in_this_family']==r['parallel_ICs']
            for name,digest in m['source_sha256'].items():
                assert sha(ROOT/name)==digest
            for name,digest in m['evidence_sha256'].items():
                assert sha(ROOT/name)==digest
            counts = dict(shots=0,at_least_one_IC_passed=0,individual_IC_passes=0,
                          all_IC_failed=0,escape_postselection_failed=0,gap_below_20=0,
                          final_accepted=0,final_errors=0)
            by_site = [dict(IC_passed=0,chosen=0,accepted=0,accepted_errors=0)
                       for _ in range(r['parallel_ICs'])]
            assert len(r['shards'])==20 and len({x['seed'] for x in r['shards']})==20
            for evidence in r['shards']:
                path = folder/f"shard_{evidence['index']:02d}.npz"
                assert sha(path)==evidence['shots_sha256']
                assert sha(path.with_suffix('.json'))==evidence['json_sha256']
                with np.load(path) as data:
                    kept,errors,gaps,winners,passes = [data[k] for k in ('kept','errors','gaps','winners','passes')]
                    assert len(winners)==50_000 and passes.shape==(r['parallel_ICs'],50_000)
                    supplied = winners>=0
                    accepted = kept & (gaps>=20)
                    assert np.array_equal(supplied,passes.any(axis=0))
                    ids = np.flatnonzero(supplied)
                    assert passes[winners[ids],ids].all()
                    counts['shots'] += len(winners)
                    counts['at_least_one_IC_passed'] += int(supplied.sum())
                    counts['individual_IC_passes'] += int(passes.sum())
                    counts['all_IC_failed'] += int((~supplied).sum())
                    counts['escape_postselection_failed'] += int((supplied & ~kept).sum())
                    counts['gap_below_20'] += int((kept & (gaps<20)).sum())
                    counts['final_accepted'] += int(accepted.sum())
                    counts['final_errors'] += int((accepted & errors).sum())
                    for site,total in enumerate(by_site):
                        chosen = winners==site
                        total['IC_passed'] += int(passes[site].sum())
                        total['chosen'] += int(chosen.sum())
                        total['accepted'] += int((chosen & accepted).sum())
                        total['accepted_errors'] += int((chosen & accepted & errors).sum())
            for key,value in counts.items():
                assert r[key]==value,(d,D,key)
            for site,total in enumerate(by_site):
                assert all(r['by_site'][site][k]==v for k,v in total.items())
            assert sum(counts[k] for k in ('all_IC_failed','escape_postselection_failed','gap_below_20','final_accepted'))==counts['shots']
            assert r['final_acceptance_wilson95']==cmp.wilson(r['final_accepted'],r['shots'])
            assert r['conditional_escape_wilson95']==cmp.wilson(r['final_accepted'],r['at_least_one_IC_passed'])
            for p in (result_path,manifest_path):
                inputs[str(p.relative_to(ROOT))] = sha(p)
            annotate_locations(r)
            rows.append(r)
            manifests.append(m)
    report = dict(total_complete_trials=6_000_000,shots_per_condition=1_000_000,
        p=1e-4,gap_threshold=20,hardware_qubits={15:489,19:761,23:1097},
        protocol='disjoint parallel IC -> uniform actual passing winner -> same-state Escape -> postselection and gap >= 20',
        final_acceptance_denominator='all attempts, including all-IC-failed attempts',
        conditional_escape_denominator='attempts with at least one passing IC',
        no_retry_after_escape_failure=True,fresh_trials_exclude_prior_10000=True,
        statistical_intervals='pointwise 95% Wilson; logical-error intervals refer only to observed Clifford/Y proxy observable errors',
        capacity_scope='maximal cardinality within frozen audited candidate families; arbitrary new Escape designs not optimized',
        location_classification='Actual IC footprint touching two adjacent nominal final data-patch boundaries: corner; one: edge; none: interior. Geometry only, not an Escape interface certificate.',
        why_d3_count_is_constant='The d3 search used only fixed corner/edge/interior prototypes, four allocation-contained rotations each. Additional translations in larger patches were not given new Escape constructions.',
        limits=[
            'Clifford/Y proxy; not direct non-Clifford T-state fidelity.',
            'Output D is the intended patch size; these Monte Carlo yield results do not certify its circuit fault distance.',
            'd3 interior uses existing three-interface 3/3/2 schedule; d5 uses direct graft growth 5 and final 2 rounds.',
            'd5 retains the approved reference final code with two logical degrees of freedom; target X/Y/Z channel audited.',
            'Ideal zero-duration loser reset, independent depolarizing noise, no crosstalk.',
            'Changing D also changes the selected d5 layouts. Differences are for complete implementations, not D alone.',
            'An observed zero logical-error count is not proof of zero true logical error.',
        ],rows=rows,input_sha256=inputs)
    payload = json.dumps(report,indent=2,allow_nan=False)+'\n'
    (OUT/'report.json').write_text(payload)
    (Path(os.environ['COLLAB_METRICS_FILE']).parent/'million_report.json').write_text(payload)
    columns = ['d','D','allocation_qubits','parallel_ICs','shots','individual_IC_acceptance',
               'at_least_one_IC_passed','IC_supply_probability','all_IC_failed',
               'escape_postselection_failed','gap_below_20','final_accepted','final_acceptance',
               'escape_acceptance_given_IC_supply','final_errors','accepted_logical_error_rate']
    with (OUT/'comparison.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(columns+['corner_ICs','edge_ICs','interior_ICs','final_acceptance_ci_low','final_acceptance_ci_high',
                            'conditional_escape_ci_low','conditional_escape_ci_high'])
        for r in rows:
            w.writerow([r[k] for k in columns]+[r['location_counts'][k] for k in ('corner','edge','interior')]
                       +r['final_acceptance_wilson95']+r['conditional_escape_wilson95'])
    with (OUT/'by_site.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['d','D','site','kind_or_recipe','location_class','figure_label','touched_boundaries','turn','origin_x','origin_y',
                    'IC_passed','chosen','accepted','acceptance_given_chosen','accepted_errors'])
        for r in rows:
            for s,label in zip(r['by_site'],r['layout']):
                w.writerow([r['d'],r['D'],s['site'],label.get('kind',label.get('name')),label['location_class'],
                    label['figure_label'],';'.join(label['nominal_boundary_segments_touched']),label['turn'],
                    *label['origin_xy'],s['IC_passed'],s['chosen'],s['accepted'],
                    s['accepted']/s['chosen'] if s['chosen'] else '',s['accepted_errors']])
    lines = ['d3/d5 검증된 후보군의 배치: 조건별 100만 회 실제 병렬 IC -> Escape', '',
        'D=15/19/23, 동일 하드웨어 489/761/1097 큐비트, p=1e-4, 최종 gap>=20.',
        '여섯 조건 각각 새로 1,000,000회, 합계 6,000,000회. 이전 10,000회 결과는 합산하지 않음.',
        '통과한 IC 중 균등 선택 -> 같은 상태를 한 번 Escape. Escape 실패 후 다른 IC로 재시도하지 않음.',
        '실험 병렬 수는 동결된 검증 후보군 안에서의 최대. 전체 공간에 가능한 모든 Escape 배치를 최대화한 결과는 아님.',
        '위치 분류: IC 전체 사용 영역이 최종 데이터 패치의 인접한 두 경계에 닿으면 코너, 한 경계에 닿으면 변, 닿지 않으면 내부.',
        '경계는 u=(x-y)/2, v=(x+y)/2에서 [0,D-1]^2. 보조 큐비트용 외부 여유 영역은 논리 패치 경계와 구분함.',
        '코너 인근이라도 경계와 떨어져 있으면 내부로 집계. 이 기하학적 분류는 Escape 접합 면의 개수를 인증하지 않음.', '',
        'd | D | 코너 | 변 | 내부 | 실험 병렬 IC | IC 공급 횟수 | 최종 수락 횟수 | 전체 최종 수락률 (95% Wilson) | 공급 후 Escape 수락률 | 수락된 논리 오류 관측']
    for r in rows:
        lo,hi = r['final_acceptance_wilson95']
        c = r['location_counts']
        lines.append(f"{r['d']} | {r['D']} | {c['corner']} | {c['edge']} | {c['interior']} | {r['parallel_ICs']} | {r['at_least_one_IC_passed']:,}/1,000,000 | "
            f"{r['final_accepted']:,}/1,000,000 | {r['final_acceptance']*100:.4f}% ({lo*100:.4f}..{hi*100:.4f}%) | "
            f"{r['escape_acceptance_given_IC_supply']*100:.4f}% | {r['final_errors']}")
    lines += ['', 'd3의 병렬 수가 D에 무관하게 12인 이유:',
        '- 검증된 d3 원형은 코너 origin=(0,0), 변=(6,6), 내부=(8,0)의 3개뿐이며 각각 네 방향 회전만 사용했다.',
        '- D가 커져도 새 평행이동 위치와 그 위치의 Escape를 추가 탐색하지 않았으므로 후보 수가 12에 고정되었다.',
        '- 이는 하드웨어가 12개밖에 수용하지 못한다는 뜻이 아니다. 전체 공간 최대화 요청에는 미달하는 제한된 후보군 실험이다.',
        '- 별도 IC-only 실험에서는 같은 하드웨어 D=15/19/23에 d3 29/46/68개를 배치해 실행했다. 상한은 30/48/70이며 정확한 최대는 미확정이다.',
        '- 그 밀집 배치의 추가 위치들은 Escape까지 검증되지 않았으므로 이번 100만 회 최종 수락률을 적용할 수 없다.',
        '', '실제 위치 좌표 (그림 번호: C=코너, E=변, I=내부; 좌표는 IC 기준점 origin)',
        'd | D | 그림 번호 | 분류 | origin(x,y) | 90도 회전 수 | 회로 유형']
    for r in rows:
        for s in r['layout']:
            lines.append(f"{r['d']} | {r['D']} | {s['figure_label']} | {s['location_class']} | "
                         f"{tuple(s['origin_xy'])} | {s['turn']} | {s.get('kind',s.get('name'))}")
    lines += ['', '실패 단계 분해 (전체 시행 기준)',
              'd | D | IC 전부 실패 | Escape postselection 탈락 | gap<20 탈락 | 최종 수락']
    for r in rows:
        lines.append(' | '.join(str(r[k]) for k in ('d','D','all_IC_failed','escape_postselection_failed','gap_below_20','final_accepted')))
    lines += ['', '해석 범위:',
        '- Clifford/Y 대리 시뮬레이션. 최종 수락률은 T-state fidelity가 아님.',
        '- d3 내부는 3/3/2 단계적 접합, d5는 growth 5 + final 2. distance만의 효과를 분리한 비교가 아님.',
        '- D 변경 시 d5 후보 배치도 바뀌므로 D의 순수 효과로 해석하지 않음.',
        '- d5 최종 논리 자유도 2는 사용자가 승인한 기존 기준 구조를 유지함.',
        '- 패치 목표 크기 D의 회로 오류 거리 또는 극저율 논리 오류 성능을 이 실험만으로 입증하지 않음.',
        '- 이상적 무시간 loser reset, 독립 depolarizing 잡음, crosstalk 없음.',
        '- 관측 오류 0회는 실제 오류 확률 0을 의미하지 않음.', '',
        '검증: 기존 감사된 회로와 prefix/모든 winner 회로 해시 일치, 동일 하드웨어, IC 비중첩,',
        '승자는 실제 통과 IC, 총 120개 독립 seed shard의 원시 결과 재집계, 기존 증거/소스 해시 보존.',
        '파일: report.json, comparison.csv, by_site.csv, comparison.png/pdf, layouts.png/pdf.',
        '원시 결과: d{d}_D{D}/shard_00..19.npz 및 JSON; 재현 계약: 각 manifest.json.']
    (OUT/'report.txt').write_text('\n'.join(lines)+'\n')
    plot_results(rows)
    plot_layouts(rows,manifests)


def plot_results(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,3,figsize=(14,4.4),layout='constrained')
    for d,color in ((3,'#2166ac'),(5,'#b84326')):
        rs = [r for r in rows if r['d']==d]
        x = np.array([r['D'] for r in rs])
        axes[0].plot(x,[r['parallel_ICs'] for r in rs],'o-',color=color,label=f'IC d={d}')
        for ax,key,ci_key in [(axes[1],'IC_supply_probability','IC_supply_wilson95'),
                              (axes[2],'final_acceptance','final_acceptance_wilson95')]:
            y = np.array([r[key] for r in rs])*100
            ci = np.array([r[ci_key] for r in rs])*100
            ax.errorbar(x+(0.08 if d==5 else -0.08),y,
                yerr=np.maximum(0,np.array([y-ci[:,0],ci[:,1]-y])),fmt='o-',capsize=4,color=color,label=f'IC d={d}')
    for ax in axes:
        ax.set_xticks([15,19,23])
        ax.set_xlabel('Target patch size D')
        ax.grid(alpha=.25)
        ax.legend()
    axes[0].set_ylabel('Parallel IC count')
    axes[0].set_title('Tested count (fixed candidate family)')
    axes[0].set_ylim(0,14)
    axes[1].set_ylabel('At least one IC passes (%)')
    axes[1].set_title('IC supply probability (zoomed scale)')
    axes[1].set_ylim(99.85,100.01)
    axes[2].set_ylabel('Final acceptance per complete attempt (%)')
    axes[2].set_title('After Escape and gap >= 20')
    axes[2].set_ylim(60,100)
    fig.suptitle('1,000,000 fresh trials per condition; p=0.0001; 95% Wilson intervals; Clifford/Y proxy',fontsize=11)
    fig.savefig(OUT/'comparison.png',dpi=180)
    fig.savefig(OUT/'comparison.pdf')
    plt.close(fig)


def plot_layouts(rows,manifests):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig,axes = plt.subplots(2,3,figsize=(12,8),layout='constrained')
    colors = dict(corner='#2166ac',edge='#e08214',interior='#238b45')
    for r,m,ax in zip(rows,manifests,axes.flat):
        allocation = np.array(m['allocation_xy'])
        ax.scatter(allocation[:,0],allocation[:,1],s=5,c='#d0d0d0',zorder=1)
        L = r['D']-1
        ax.plot([0,L,2*L,L,0],[0,-L,0,L,0],'--',color='#777777',lw=.7,zorder=1)
        occupied = set()
        for i,site in enumerate(r['layout']):
            support = {tuple(q) for q in site['support_xy']}
            assert not occupied & support
            assert support<={tuple(q) for q in m['allocation_xy']}
            occupied.update(support)
            xy = np.array(site['support_xy'])
            ax.scatter(xy[:,0],xy[:,1],s=16,c=colors[site['location_class']],zorder=2)
            x,y = xy.mean(axis=0)
            ax.text(x,y,site['figure_label'],ha='center',va='center',fontsize=7,
                    bbox=dict(boxstyle='round,pad=.1',fc='white',alpha=.8,ec='none'))
        c = r['location_counts']
        ax.set_title(f"IC d={r['d']}, D={r['D']}: {r['parallel_ICs']} tested ICs\n"
                     f"Corner {c['corner']} / Edge {c['edge']} / Interior {c['interior']}",fontsize=10)
        ax.set_aspect('equal')
        ax.axis('off')
    axes[0,1].legend(handles=[Line2D([],[],marker='o',ls='',color=color,label=kind.title())
                             for kind,color in colors.items()],loc='upper center',ncol=3,fontsize=7)
    fig.suptitle('Actual tested layouts: corner / edge / interior\nDashed line: nominal final data-patch boundary; gray dots: allocated hardware',fontsize=11)
    fig.savefig(OUT/'layouts.png',dpi=180)
    fig.savefig(OUT/'layouts.pdf')
    plt.close(fig)
