"""Reaggregate all raw trials and report the exact layouts actually simulated."""
from collections import Counter
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import numpy as np
import pytest
import ic_site_atlas_20261126 as atlas
import test_ic_site_atlas_million_20261126 as runs

OUT=atlas.OUT/'final_report'
CASES=[(d,D) for d in (3,5) for D in (15,19,23)]

def read(path):return json.loads(path.read_text())

def verify_case(d,D):
    case=atlas.OUT/f'd{d}_D{D}'
    packing=read(case/'atlas_packing.json')
    pointer=read(case/'selected_experiment.json')
    folder=atlas.ROOT/pointer['experiment']
    manifest=read(folder/'manifest.json')
    result=read(folder/'result.json')
    assert runs.sha(folder/'manifest.json')==pointer['manifest_sha256']==result['manifest_sha256']
    assert runs.sha(folder/'result.json')==pointer['result_sha256']
    assert runs.sha(case/'atlas_packing.json')==pointer['final_packing_sha256']
    assert read(case/'refinement_summary.json')['completed']
    status=read(case/'refinement_status.json')
    assert status['completed']==status['total']==read(case/'refinement_summary.json')['total']
    assert packing['all_representatives_completed'] and packing['packing']['optimal']
    assert manifest['parallel_ICs']==result['parallel_ICs']==packing['packing']['lower']
    valid={s['index']:s for s in packing['sites'] if s['status']=='validated'}
    actual_valid={int(p.stem) for p in (case/'jobs').glob('*.json') if read(p)['passed']}
    assert actual_valid=={s['job'] for s in valid.values()}
    assert len({s['index'] for s in manifest['layout']})==manifest['parallel_ICs']
    for s in manifest['layout']:
        assert all(valid[s['index']][k]==v for k,v in s.items())
    runs.load_examples(d,D,dict(selected=manifest['layout']))
    for name,digest in {**manifest['evidence_sha256'],**manifest['source_sha256']}.items():
        assert runs.sha(atlas.ROOT/name)==digest
    contract_hash=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    arrays={k:[] for k in ('kept','errors','gaps','winners','passes')}
    seeds=[]
    for i in range(20):
        path=folder/f'shard_{i:02d}.npz'
        row=read(path.with_suffix('.json'))
        assert row['completed'] and row['data_sha256']==runs.sha(path)
        assert row['contract_sha256']==contract_hash
        assert row['seed']==20261127000000+d*1_000_000+D*10000+i
        seeds.append(row['seed'])
        with np.load(path) as raw:
            got=runs.summarize(**{k:raw[k] for k in arrays})
            assert all(got[k]==row[k] for k in got)
            for k in arrays:arrays[k].append(raw[k])
    actual=runs.summarize(**{k:np.concatenate(v,axis=1 if k=='passes' else 0) for k,v in arrays.items()})
    assert actual['shots']==1_000_000 and all(actual[k]==result[k] for k in actual)
    counts=Counter(s['location_class'] for s in manifest['layout'])
    assert counts['corner']+counts['edge']+counts['interior']==manifest['parallel_ICs']
    summary=dict(d=d,D=D,N=result['parallel_ICs'],
        corner=counts['corner'],edge=counts['edge'],interior=counts['interior'],
        geometry_upper_bound=packing['universal_IC_geometry_upper_bound'],
        all_IC_positions_orientations=packing['all_IC_placements'],
        validated_positions_orientations=packing['validated_positions'],
        timeout_positions_orientations=packing['site_detailed_status_counts'].get('timeout_unknown',0),
        shots=result['shots'],single_IC_pass_probability=result['individual_IC_acceptance'],
        at_least_one_IC_passed=result['at_least_one_IC_passed'],
        IC_supply_probability=result['IC_supply_probability'],
        final_accepted=result['final_accepted'],final_acceptance=result['final_acceptance'],
        conditional_Escape_acceptance=result['escape_acceptance_given_IC_supply'],
        accepted_errors=result['final_errors'],
        accepted_logical_error_rate=result['accepted_logical_error_rate'],
        accepted_correct_proxy=result['final_accepted']-result['final_errors'],
        final_acceptance_95_low=result['final_acceptance_wilson95'][0],
        final_acceptance_95_high=result['final_acceptance_wilson95'][1],
        experiment=pointer['experiment'])
    return dict(summary=summary,statistics=result,manifest=manifest,atlas=packing,seeds=seeds)

@pytest.mark.parametrize('d,D',CASES,ids=[f'd{d}_D{D}' for d,D in CASES])
def test_case_evidence(d,D):
    row=verify_case(d,D)
    atlas.write(OUT/f'd{d}_D{D}_verified.json',dict(summary=row['summary'],
        raw_trials_reaggregated=True,source_and_circuit_digests_verified=True,
        current_validated_capacity_matched=True))

def test_generate_final_report():
    records=[verify_case(d,D) for d,D in CASES]
    seeds=[s for r in records for s in r['seeds']]
    assert len(set(seeds))==120
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[r['summary'] for r in records]
    with (OUT/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    site_rows=[]
    circuit_metrics={}
    for r in records:
        for i,(s,stats) in enumerate(zip(r['manifest']['layout'],r['statistics']['by_site'])):
            assert i==stats['site']
            kind=s['location_class']
            d,D=r['summary']['d'],r['summary']['D'];key=(d,D,s['job'])
            if key not in circuit_metrics:
                c=atlas.stim.Circuit((atlas.OUT/f'd{d}_D{D}'/'jobs'/f"{s['job']:04d}.stim").read_text()).flattened()
                factory=atlas.make_inject_and_cultivate_chunks_d3 if d==3 else atlas.make_inject_and_cultivate_chunks_d5
                split=atlas._split_tick_index(c,atlas._ic_measurement_count(factory(style='unitary')))
                suffix=c[split+1:]
                circuit_metrics[key]=dict(
                    Escape_CX_count=sum(len(op.targets_copy())//2 for op in suffix if op.name=='CX'),
                    Escape_tick_count=sum(op.name=='TICK' for op in suffix))
            site_rows.append(dict(d=r['summary']['d'],D=r['summary']['D'],site=i,
                plot_label=f'{kind[0].upper()}{i+1}',location=kind,
                x=s['origin_xy'][0],y=s['origin_xy'][1],quarter_turns=s['turn'],
                reflected=s['reflected'],inventory_index=s['index'],canonical_job=s['job'],
                IC_passed=stats['IC_passed'],chosen=stats['chosen'],
                final_accepted=stats['accepted'],accepted_errors=stats['accepted_errors'],
                acceptance_given_chosen=stats['accepted']/stats['chosen'],
                **circuit_metrics[key]))
    with (OUT/'selected_positions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(site_rows[0]));w.writeheader();w.writerows(site_rows)
    with (OUT/'all_positions.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['d','D','inventory_index','canonical_job','origin_x','origin_y',
            'quarter_turns_CCW','reflected','location','status','status_detail',
            'selected_in_actual_experiment','experiment_site','evidence'])
        total=0
        for r in records:
            d,D=r['summary']['d'],r['summary']['D']
            chosen={s['index']:i for i,s in enumerate(r['manifest']['layout'])}
            for s in r['atlas']['sites']:
                w.writerow([d,D,s['index'],s['job'],*s['origin_xy'],s['turn'],s['reflected'],
                    s['location_class'],s['status'],s['status_detail'],s['index'] in chosen,
                    chosen.get(s['index'],''),
                    f"code/docs/ic_site_atlas_20261126/d{d}_D{D}/jobs/{s['job']:04d}.json"])
                total+=1
        assert total==24096
    atlas.write(OUT/'summary.json',dict(rows=rows,
        capacity_scope='Exact maximum within the full-site scan audited witnesses; global operational capacity remains between N and the geometry upper bound.',
        protocol='1 million actual parallel IC trials per case; uniform choice among passing sites; one same-state Escape; gap>=20',
        packing_constraint='Only simultaneous IC footprints must be disjoint. Escape branches may overlap because exactly one is executed.',
        p=1e-4,proxy='Clifford/Y',loser_reset='ideal zero-duration',
        initial_scan_seconds_per_solver=20,refinement_seconds_per_solver=120,
        failed_initial_solver_repair_seconds=20,
        refinement_backend='HiGHS; later jobs also use 12-second SCIP preflight on identical constraints',
        d3_interior_rounds=[3,3,2],d5_rounds=[5,2],d3_final_k=1,d5_final_k=2,
        raw_trials_verified=6_000_000,unique_random_seed_streams=120,
        report_code_sha256=runs.sha(Path(__file__))))
    versions={name:importlib.metadata.version(name) for name in ('numpy','scipy','stim','pymatching')}
    extra={}
    for path in ('/tmp/ic-capacity-scip-20261126','/tmp/ic-capacity-sat-20261126','/tmp/ic-capacity-cryptosat-20261126'):
        for distribution in importlib.metadata.distributions(path=[path]):
            name=distribution.metadata['Name']
            if name.lower() in ('pyscipopt','python-sat','pycryptosat'):
                extra[name]=distribution.version
    atlas.write(OUT/'environment.json',dict(python=platform.python_version(),
        simulation_packages=versions,optional_search_packages=extra,
        source_hashes_match_experiment_manifests=True))
    (OUT/'reproduce.txt').write_text(
        'All scientific checks run from the existing isolated worktree through collab.sh.\n'
        'Verify all six raw million-trial results, source/circuit hashes and current packing cardinalities:\n'
        './collab.sh check pytest --target tests/test_ic_site_atlas_final_report_20261126.py\n\n'
        'Independently re-enumerate every translated, rotated and reflected IC frame:\n'
        './collab.sh check pytest --target tests/test_ic_site_atlas_20261126.py::test_inventory_exhaustive_frames\n\n'
        'The original single-million runner and atlas circuit helper are frozen because manifests hash them.\n'
        'Selected experiment paths are in summary.csv; each contains manifest.json and 20 raw NPZ shards.\n'
        'Optional alternate-search dependencies are pinned in environment.json and were installed only under /tmp.\n'
        'The current atlas excludes no location merely because a search timed out.\n')
    plot(records)
    lines=[
        '전체 공간 IC 위치 및 Escape 검증 / 병렬 IC 실험',
        '',
        '이전 d3 12개는 몇 가지 고정 위치 계열의 한계였다. 이번에는 같은 하드웨어 안에 들어가는 IC의 모든 평행이동·회전·반사를 열거했다.',
        '각 위치에서 기존 직접 graft 규칙으로 Escape 구성을 시도하고, 통과한 위치들 사이에서 겹치지 않는 최대 배치를 계산했다.',
        '겹치지 않아야 하는 것은 동시에 실행하는 IC의 활성 footprint뿐이다. 하나만 선택해 Escape를 실행하므로 후보별 Escape 영역의 중첩은 허용했다.',
        '추가 SAT 검증을 통과한 내부 위치도 합쳤다. 풀이기 설정 충돌로 계산이 누락된 위치는 동일한 설정으로 재실행했다.',
        '아래 N은 검증된 위치 집합 안에서 정확한 최대이다. 전체 물리 공간의 절대 최대는 아직 증명하지 못했다.',
        '전체 최대는 최소 N, 최대 기하 상한 이하이다. 시간 초과·특정 후보 실패는 위치 자체의 불가능을 뜻하지 않는다.',
        '',
        'd | D | N | 코너 | 변 | 내부 | 전체 최대의 상한 | IC 공급률 | 최종 수락률 | 수락 표본 내 논리 오류',
    ]
    for r in rows:
        lines.append(f"{r['d']} | {r['D']} | {r['N']} | {r['corner']} | {r['edge']} | {r['interior']} | {r['geometry_upper_bound']} | "
            f"{100*r['IC_supply_probability']:.4f}% | {100*r['final_acceptance']:.4f}% | {r['accepted_errors']}/{r['final_accepted']}")
    lines.extend([
        '',
        '최종 수락률 = 전체 1,000,000회 중 하나 이상의 IC가 실제로 통과하고, 그중 선택한 IC의 동일 상태가 Escape 및 gap>=20을 통과한 비율.',
        '이는 수락한 모든 상태가 무오류라는 뜻이 아니다. accepted_errors는 Y/Clifford proxy 시뮬레이터의 논리 오류 표본 수이다.',
        '조건부 Escape 수락률과 단일 IC 통과율, 95% Wilson 구간은 summary.csv에 별도로 기록했다.',
        '',
        '위치 분류: 최종 데이터 다이아몬드의 0/1/2개 변에 IC의 전체 활성 footprint가 닿는지를 기준으로 내부/변/코너를 구분했다.',
        'selected_positions.csv의 원점, 90도 회전 횟수, 반사 여부로 실제 실험 배치를 재현할 수 있다.',
        '회전은 반시계 방향 90도 단위다. 반사는 기준 IC 도형에 적용한 뒤 회전·평행이동한다.',
        'all_positions.csv는 여섯 조건의 24,096개 위치·방향 및 판정을 합친 표이며, 실제 실험에 선택한 위치도 표시한다.',
        'layouts.png/pdf는 실제 100만 회 실행에 사용한 배치이다. 코너/변/내부 개수는 이 배치의 개수이며 다른 동률 최대 배치는 구성이 다를 수 있다.',
        '수락률은 표시한 실제 배치와 균등 winner 선택 조건의 측정값이다. 같은 최대 개수의 다른 배치에서는 수락률도 달라질 수 있다.',
        '../regions.png/pdf는 IC 원점 지도다. 초록은 적어도 한 방향의 Escape가 검증되었음을 뜻한다.',
        '회색은 IC가 들어가지만 아직 통과한 Escape를 얻지 못한 원점이다. 각 방향의 상세 상태는 ../d*_D*/positions.csv에 있다.',
        '일부 후보는 기존 출력 논리 연산자가 IC 보조 큐비트와 겹치거나, graft에 필요한 보조 큐비트가 같은 하드웨어 밖으로 나간다.',
        '이 역시 기존 구성 방식의 한계이며, 다른 Escape 설계까지 불가능하다고 판정한 것은 아니다.',
        '',
        '통과 조건: 전체 회로의 동일 하드웨어 수용, 국소 CX 및 동시 충돌 없음, IC 데이터 리셋 없음, signed X/Y/Z 채널 보존,',
        '무잡음 256회 및 모든 DEM 단일 오류 항의 기존 디코더 검사. 실제 병렬 실험에서도 성공한 IC를 유지한 채 Escape를 실행했다.',
        'd3 내부는 3/3/2 round와 세 인터페이스 증명을 유지했다. d5는 승인된 원본 구조의 최종 논리 자유도 2개를 유지했다.',
        '',
        '해석 제한: Clifford/Y proxy 결과이며 직접 T-state fidelity 측정이 아니다. 최종 패치 크기 D의 회로 오류 거리를 증명한 것도 아니다.',
        '잡음은 기존 p=10^-4 독립 depolarizing, 실패 IC 정리는 기존 이상적 0시간 reset 조건이다. 단일 오류 검증은 임의 다중 오류 보장이 아니다.',
        'IC 공급률이 거의 1이면 병렬 개수를 더 늘려도 최종 수락률 상승은 작다. 새로 포함한 위치의 Escape와 균등 winner 선택이 최종 수락률을 바꿀 수 있다.',
        '',
        '증거: 각 실험 manifest의 소스·회로·위치 증거 해시와 120개 원시 NPZ shard를 대조하고 6,000,000회를 재집계했다.',
        '기존 고정 위치 계열의 원시 결과 및 이번 탐색 중 먼저 완료한 실험은 별도 폴더에 보존했다.',
    ])
    (OUT/'report.txt').write_text('\n'.join(lines)+'\n')

def plot(records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=dict(corner='#2166ac',edge='#e08214',interior='#238b45')
    fig,axes=plt.subplots(2,3,figsize=(14,9),layout='constrained')
    for row,ax in zip(records,axes.flat):
        r=row['summary'];D=r['D'];L=D-1
        a=np.array(atlas.cmp.xy(atlas.cmp.existing_allocation(D)))
        ax.scatter(a[:,0],a[:,1],s=3,color='#d5d5d5')
        ax.plot([0,L,2*L,L,0],[0,-L,0,L,0],'--',color='#777777',lw=.8)
        for i,s in enumerate(row['manifest']['layout']):
            xy=np.array(s['support_xy']);kind=s['location_class']
            ax.scatter(xy[:,0],xy[:,1],s=12,color=colors[kind])
            x,y=xy.mean(axis=0)
            ax.text(x,y,f'{kind[0].upper()}{i+1}',ha='center',va='center',fontsize=6,
                bbox=dict(boxstyle='round,pad=.05',fc='white',alpha=.85,ec='none'))
        ax.set_title(f"d={r['d']}, D={D}: {r['N']} parallel ICs\n"
            f"Corner {r['corner']} / Edge {r['edge']} / Interior {r['interior']}\n"
            f"Final acceptance {100*r['final_acceptance']:.4f}%",fontsize=10)
        ax.set_aspect('equal');ax.axis('off')
    fig.suptitle('Actual layouts used for one million trials per case\n'
        'Maximum over audited sites; unrestricted capacity remains unproved.',fontsize=13)
    for ext in ('png','pdf'):fig.savefig(OUT/f'layouts.{ext}',dpi=180)
    plt.close(fig)
