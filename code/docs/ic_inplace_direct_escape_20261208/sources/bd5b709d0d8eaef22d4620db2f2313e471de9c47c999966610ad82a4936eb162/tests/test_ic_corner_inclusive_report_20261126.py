"""Independent raw-shot aggregation and explicit corner-inclusive reporting."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import ic_corner_inclusive_20261126 as study
import test_ic_site_atlas_million_20261126 as previous
from test_ic_million_operational_20261126 import summarize
from test_ic_corner_inclusive_packing_20261126 import is_original_corner

OUT=study.OUT/'final_report'
CASES=[(d,D) for d in (3,5) for D in (15,19,23)]


def read(path):return json.loads(path.read_text())


def verify_run(pointer,packing_path,record):
    folder=study.ROOT/pointer['experiment']
    mp=folder/'manifest.json';rp=folder/'result.json'
    manifest,result=read(mp),read(rp)
    assert study.sha(mp)==pointer['manifest_sha256']==result['manifest_sha256']
    assert study.sha(rp)==pointer['result_sha256']
    assert study.sha(packing_path)==manifest['packing_sha256']
    for name,digest in {**manifest['source_sha256'],**manifest['evidence_sha256']}.items():
        assert study.sha(study.ROOT/name)==digest
    d,D=manifest['d'],manifest['D']
    assert manifest['allocation_xy']==study.atlas.cmp.xy(study.allocation(D))
    pack=record['packing' if manifest['variant']=='maximum' else 'four_corner_packing']
    assert pack['optimal'] and pack['selected']==manifest['layout']
    examples,_=previous.load_examples(d,D,pack)
    assert len(examples)==manifest['parallel_ICs']
    arrays={k:[] for k in ('kept','errors','gaps','winners','passes')}
    contract=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    seeds=[]
    for i in range(20):
        p=folder/f'shard_{i:02d}.npz';row=read(p.with_suffix('.json'))
        assert row['completed'] and study.sha(p)==row['data_sha256']
        assert row['contract_sha256']==contract
        assert row['seed']==20261128000000+d*1000000+D*10000+manifest['variant_id']*100+i
        seeds.append(row['seed'])
        with np.load(p) as raw:
            got=summarize(**{k:raw[k] for k in arrays})
            assert all(got[k]==row[k] for k in got)
            for k in arrays:arrays[k].append(raw[k])
    got=summarize(**{k:np.concatenate(v,axis=1 if k=='passes' else 0) for k,v in arrays.items()})
    assert got['shots']==1000000 and all(got[k]==result[k] for k in got)
    counts=Counter();site_rows=[]
    for i,(s,e,stats) in enumerate(zip(manifest['layout'],examples,result['by_site'])):
        assert stats['site']==i and stats['chosen']>0
        seed={e.frame(q) for q in study.atlas.cmp.footprint(3)}
        kind=study.atlas.location(seed,D)
        counts[kind]+=1
        site_rows.append(dict(d=d,D=D,variant=manifest['variant'],site=i,
            location=kind,full_IC_location=s['location_class'],original_corner=is_original_corner(s,D),
            x=s['origin_xy'][0],y=s['origin_xy'][1],quarter_turns=s['turn'],reflected=s['reflected'],
            single_circuit_ticks=e.circuit.num_ticks,single_circuit_detectors=e.circuit.num_detectors,
            IC_passed=stats['IC_passed'],chosen=stats['chosen'],accepted=stats['accepted'],
            accepted_errors=stats['accepted_errors'],acceptance_given_chosen=stats['accepted']/stats['chosen']))
    corner_rows=[s for s in site_rows if s['original_corner']]
    selected=sum(s['chosen'] for s in corner_rows);accepted=sum(s['accepted'] for s in corner_rows)
    summary=dict(d=d,D=D,variant=manifest['variant'],physical_qubits=len(study.allocation(D)),
        added_qubits=len(study.allocation(D)-study.OLD_ALLOCATION(D)),N=manifest['parallel_ICs'],
        corner=counts['corner'],edge=counts['edge'],interior=counts['interior'],
        original_corners=len(corner_rows),geometry_upper_bound=record['geometry_upper_bound'],
        shots=result['shots'],single_IC_pass_probability=result['individual_IC_acceptance'],
        IC_supply_probability=result['IC_supply_probability'],IC_supplied=result['at_least_one_IC_passed'],
        final_accepted=result['final_accepted'],final_acceptance=result['final_acceptance'],
        conditional_Escape_acceptance=result['escape_acceptance_given_IC_supply'],
        final_acceptance_95_low=result['final_acceptance_wilson95'][0],
        final_acceptance_95_high=result['final_acceptance_wilson95'][1],
        accepted_errors=result['final_errors'],accepted_logical_error_rate=result['accepted_logical_error_rate'],
        accepted_error_95_low=result['accepted_logical_error_wilson95'][0],
        accepted_error_95_high=result['accepted_logical_error_wilson95'][1],
        accepted_without_logical_error_in_proxy=result['final_accepted']-result['final_errors'],
        original_corner_chosen=selected,original_corner_accepted=accepted,
        original_corner_acceptance_given_chosen=accepted/selected if selected else None,
        experiment=pointer['experiment'])
    return dict(summary=summary,sites=site_rows,manifest=manifest,result=result,seeds=seeds)


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def test_final_report():
    study.configure()
    records=[];capacities=[]
    for d,D in CASES:
        folder=study.OUT/f'd{d}_D{D}';path=folder/'packing.json'
        record=read(path);pointers=read(folder/'selected_experiments.json')
        assert pointers['completed'] and pointers['all_original_corners_actually_sampled']
        assert pointers['packing_sha256']==study.sha(path)
        assert read(folder/'search_summary.json')['completed']
        assert read(folder/'refinement_summary.json')['completed']
        for job,digest in record['job_evidence_sha256'].items():
            assert study.sha(folder/'jobs'/f'{int(job):04d}.json')==digest
        case_records=[verify_run(p,path,record) for p in pointers['experiments']]
        assert any(r['summary']['original_corners']==4 for r in case_records)
        records.extend(case_records)
        capacities.append(dict(d=d,D=D,all_IC_placements=record['all_IC_placements'],
            validated_positions=record['validated_positions'],status_counts=record['status_counts'],
            maximum_audited=record['packing']['lower'],maximum_with_four_original_corners=record['four_corner_packing']['lower'],
            geometry_upper_bound=record['geometry_upper_bound']))
    seeds=[s for r in records for s in r['seeds']]
    assert len(seeds)==len(set(seeds))
    coverage=read(study.OUT/'coverage_and_reuse_verification.json')
    assert {(r['d'],r['D']) for r in coverage['rows']}==set(CASES)
    assert all(r['no_missing_frames'] for r in coverage['rows'])
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[r['summary'] for r in records]
    sites=[s for r in records for s in r['sites']]
    write_csv(OUT/'summary.csv',rows);write_csv(OUT/'selected_positions.csv',sites)
    location_rows=[]
    for r in records:
        for kind in ('corner','edge','interior','original_corner'):
            ss=([s for s in r['sites'] if s['original_corner']] if kind=='original_corner'
                else [s for s in r['sites'] if s['location']==kind])
            if not ss:continue
            chosen=sum(s['chosen'] for s in ss);accepted=sum(s['accepted'] for s in ss)
            low,high=study.atlas.cmp.wilson(accepted,chosen)
            location_rows.append(dict(d=r['summary']['d'],D=r['summary']['D'],
                variant=r['summary']['variant'],location=kind,sites=len(ss),
                IC_pass_probability=sum(s['IC_passed'] for s in ss)/(len(ss)*1000000),
                chosen=chosen,accepted=accepted,acceptance_given_chosen=accepted/chosen,
                acceptance_95_low=low,acceptance_95_high=high,
                accepted_errors=sum(s['accepted_errors'] for s in ss)))
    write_csv(OUT/'location_summary.csv',location_rows)
    tradeoffs=[]
    for r in records:
        if r['summary']['variant']!='four_corners':continue
        d,D=r['summary']['d'],r['summary']['D']
        maximum=next(s for s in records if s['summary']['d']==d and s['summary']['D']==D and s['summary']['variant']=='maximum')
        main=maximum['manifest']['layout']
        for s in r['manifest']['layout']:
            if not is_original_corner(s,D):continue
            support={tuple(q) for q in s['support_xy']}
            if any(support=={tuple(q) for q in t['support_xy']} for t in main):continue
            overlaps=[]
            for i,t in enumerate(main):
                shared=support & {tuple(q) for q in t['support_xy']}
                if shared:overlaps.append(dict(site=i,location=t['location_class'],origin_xy=t['origin_xy'],shared_qubits=len(shared)))
            assert overlaps
            tradeoffs.append(dict(d=d,D=D,inserted_original_corner=s['origin_xy'],conflicting_maximum_sites=overlaps,
                maximum_N=maximum['summary']['N'],four_corner_N=r['summary']['N']))
    study.atlas.write(OUT/'corner_tradeoffs.json',dict(rows=tradeoffs))
    study.atlas.write(OUT/'summary.json',dict(rows=rows,capacities=capacities,
        shots_verified=len(records)*1000000,
        coverage_sha256=study.sha(study.OUT/'coverage_and_reuse_verification.json'),
        hardware=read(study.OUT/'hardware.json'),
        scope='All original d5 corners included and actually sampled. Exact maximum over current audited witnesses only.',
        conditions=dict(p=1e-4,gap=20,loser_reset='ideal zero-duration',simulation='Clifford/Y proxy',
            d3_final_k=1,d5_final_k=2),
        limitations=['No unrestricted Escape maximum proof.','No circuit-distance D certificate.',
            'Accepted is not guaranteed error-free.',
            'Physical allocation contains 24 more qubits than the previous atlas.']))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=dict(corner='#2166ac',edge='#e08214',interior='#238b45')
    def draw_layout(ax,r):
        row=r['summary'];D=row['D'];L=D-1
        a=np.array(study.atlas.cmp.xy(study.allocation(D)))
        extra=np.array(study.atlas.cmp.xy(study.allocation(D)-study.OLD_ALLOCATION(D)))
        ax.scatter(a[:,0],a[:,1],s=3,color='#cccccc')
        ax.scatter(extra[:,0],extra[:,1],s=25,facecolors='none',edgecolors='#c24d42',linewidths=.7)
        ax.plot([0,L,2*L,L,0],[0,-L,0,L,0],'--',color='#777777',lw=.8)
        for i,(s,stats) in enumerate(zip(r['manifest']['layout'],r['sites'])):
            a=np.array(s['support_xy']);kind=stats['location']
            ax.scatter(a[:,0],a[:,1],s=11,color=colors[kind])
            x,y=a.mean(axis=0)
            ax.text(x,y,f'{kind[0].upper()}{i+1}',ha='center',va='center',fontsize=6,
                bbox=dict(boxstyle='round,pad=.05',fc='white',alpha=.8,ec='none'))
        ax.set_title(f"d={row['d']}, D={D}: {row['N']} ICs, {row['physical_qubits']} qubits\n"
            f"C/E/I={row['corner']}/{row['edge']}/{row['interior']}, original corners={row['original_corners']}\n"
            f"Final acceptance {row['final_acceptance']:.4%}",fontsize=10)
        ax.set_aspect('equal');ax.axis('off')
    fig,axes=plt.subplots(2,3,figsize=(14,9),layout='constrained')
    for ax,r in zip(axes.flat,[r for r in records if r['summary']['variant']=='maximum']):
        draw_layout(ax,r)
    fig.suptitle('Corner-inclusive hardware: actual million-shot maximum audited layouts\nBlue: corner; orange: edge; green: interior. Red rings: 24 added physical qubits.',fontsize=12)
    for suffix in ('png','pdf'):fig.savefig(OUT/f'layouts.{suffix}',dpi=180)
    plt.close(fig)
    for r in records:
        if r['summary']['variant']!='four_corners':continue
        fig,ax=plt.subplots(figsize=(6,6),layout='constrained')
        draw_layout(ax,r)
        fig.suptitle('All four original corners required: actual million-shot layout')
        stem=f"four_corners_d{r['summary']['d']}_D{r['summary']['D']}"
        for suffix in ('png','pdf'):fig.savefig(OUT/f'{stem}.{suffix}',dpi=180)
        plt.close(fig)
    lines=['d5 원래 코너를 포함한 병렬 IC 실험',
        '공통 하드웨어는 기존 영역과 d5 원래 코너 네 곳의 전체 IC+Escape 영역의 합집합이다.',
        'D=15/19/23의 물리 큐비트는 513/785/1121개이며 각각 기존보다 24개 많다. 같은 D의 d3/d5에 같은 좌표를 사용한다.',
        '원래 코너 회로는 signed X/Y/Z 상태 보존, 국소 CX, 동시 충돌 없음, 이상 회로, 모든 DEM 단일 오류 항 검사를 통과했다.',
        '각 조건에서 원래 코너 네 곳 모두를 포함한 실제 병렬 IC->선택->같은 상태 Escape 실행 결과가 있다.',
        'N은 발견한 검증 후보 집합에서의 정확한 최대이다. 전역 물리 최대 증명이 아니며, 미검증 위치는 불가능으로 취급하지 않는다.',
        '', 'd | D | 배치 | N | 코너/변/내부 | 원래 코너 | 최종 수락률 | 수락 오류']
    for r in rows:
        lines.append(f"{r['d']} | {r['D']} | {r['variant']} | {r['N']} | {r['corner']}/{r['edge']}/{r['interior']} | {r['original_corners']} | {r['final_acceptance']:.4%} | {r['accepted_errors']}/{r['final_accepted']}")
    lines.extend(['','위치와 수락률 분석'])
    for r in rows:
        lines.append(f"d={r['d']}, D={r['D']}, {r['variant']}: 개별 IC 평균 통과율 {r['single_IC_pass_probability']:.4%}, "
            f"최소 1개 IC 공급률 {r['IC_supply_probability']:.4%}, 공급 후 최종 수락률 {r['conditional_Escape_acceptance']:.4%}, "
            f"원래 코너를 선택했을 때 수락률 {r['original_corner_acceptance_given_chosen']:.4%}.")
    for r in rows:
        if r['variant']!='four_corners':continue
        maximum=next(s for s in rows if s['d']==r['d'] and s['D']==r['D'] and s['variant']=='maximum')
        lines.append(f"d={r['d']}, D={r['D']}: 네 코너 포함 {r['N']}개 배치의 수락률은 최대 {maximum['N']}개 배치보다 "
            f"{100*(r['final_acceptance']-maximum['final_acceptance']):+.4f}%p 차이난다.")
    lines.extend(['개별 IC의 통과율, 최소 하나의 IC를 공급할 확률, 공급 후 Escape 수락률은 서로 다른 지표이다.',
        '이번 최적화 목적은 검증된 IC의 최대 개수이며, 동률에서 원래 코너 수를 우선한다. 최종 수락률 자체를 최대화한 배치라는 뜻은 아니다.',
        '성공 IC 중 균등 선택이므로 위치별 Escape 수락률이 낮은 후보를 추가하면 공급률이 개선되어도 전체 수락률은 낮아질 수 있다.'])
    lines.extend(['','각 배치 1,000,000회 신규 실행. 모든 원시 shard를 다시 집계하고 소스·회로·배치 해시를 확인했다.',
        '최대 개수에서 동률이면 원래 네 코너를 더 많이 포함하는 배치를 선택했다. 네 코너 강제 포함 시 개수가 줄어들면 그 배치도 따로 100만 회 실행했다.',
        '위치 분류는 초기 d3 IC 전체 영역이 최종 데이터 경계 2/1/0개에 닿는 코너/변/내부 기준이다.',
        'p=1e-4, 성공 IC 중 균등 선택, Escape 한 번, gap>=20. 정리 리셋은 이상적 0시간이며 Clifford/Y proxy이다.',
        '최종 수락률은 전체 시도에서 위 조건을 통과한 비율이며, 오류 없는 T-state 확률과 같지 않다.',
        '이전 표와는 하드웨어·배치가 달라졌으므로 수락률 차이를 코너 추가만의 인과 효과로 해석하지 않는다.'])
    (OUT/'report.txt').write_text('\n'.join(lines)+'\n')
