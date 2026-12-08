"""Analyze symmetry and periodic IC layouts using frozen inventories only.

This creates proposals, not new Escape circuits or Monte Carlo results.
"""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'code/docs/ic_corner_inclusive_20261126'
OUT = ROOT / 'code/docs/ic_regular_layout_analysis_20261207'
CASES = [(d, D) for d in (3, 5) for D in (15, 19, 23)]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def support(s):
    return frozenset(complex(*q) for q in s['support_xy'])


def rotate(q, D):
    return D-1 + 1j * (q-(D-1))


def original(s, D):
    return not s['reflected'] and complex(*s['origin_xy']) == D-1 - 1j**s['turn']*(D-1)


def seed_kind(s, D, seed):
    o = complex(*s['origin_xy'])
    qs = [o + 1j**s['turn']*(q.conjugate() if s['reflected'] else q) for q in seed]
    uv = [((q.real-q.imag)/2, (q.real+q.imag)/2) for q in qs]
    touches = sum(any(p[k] == bound and 0 <= p[1-k] <= D-1 for p in uv)
                  for k in (0, 1) for bound in (0, D-1))
    return {0:'interior', 1:'edge', 2:'corner'}.get(touches, 'other')


def describe(sites, D, seed, passed):
    counts = Counter(seed_kind(s, D, seed) for s in sites)
    known = sum(s['job'] in passed for s in sites)
    return dict(N=len(sites), corner=counts['corner'], edge=counts['edge'],
                interior=counts['interior'], audited_sites=known,
                sites_requiring_escape=len(sites)-known,
                original_corners=sum(original(s,D) for s in sites), selected=sites)


def check_layout(sites, available, D, seed, *, c4):
    occupied = set()
    for s in sites:
        qs = support(s)
        assert qs <= available and not qs & occupied
        occupied.update(qs)
    assert sum(original(s,D) for s in sites) == 4
    assert sum(seed_kind(s,D,seed)=='corner' for s in sites) == 4
    assert all(seed_kind(s,D,seed) in ('corner','edge','interior') for s in sites)
    if c4:
        footprints = {support(s) for s in sites}
        assert all(frozenset(rotate(q,D) for q in qs) in footprints for qs in footprints)


def make_orbits(sites, D, seed):
    by_support = {support(s):s for s in sites}
    seen, result = set(), []
    for s in sites:
        qs = support(s)
        if qs in seen:
            continue
        orbit = []
        for _ in range(4):
            if qs not in by_support:
                orbit = []
                break
            orbit.append(by_support[qs])
            qs = frozenset(rotate(q,D) for q in qs)
        if not orbit:
            continue
        seen.update(support(x) for x in orbit)
        if len({x['index'] for x in orbit}) != 4:
            continue
        bag = [q for x in orbit for q in support(x)]
        if len(set(bag)) != len(bag):
            continue
        if any(seed_kind(x,D,seed) in ('corner','other') and not original(x,D) for x in orbit):
            continue
        result.append(orbit)
    return result


def symmetric_pack(sites, D, seed, available, passed, seconds):
    orbits = make_orbits(sites,D,seed)
    qubits = {q:i for i,q in enumerate(sorted(available,key=lambda q:(q.real,q.imag)))}
    rr, cc = [], []
    lower = np.zeros(len(orbits))
    for i, orbit in enumerate(orbits):
        for q in {q for s in orbit for q in support(s)}:
            rr.append(qubits[q]); cc.append(i)
        if any(original(s,D) for s in orbit):
            assert all(original(s,D) for s in orbit)
            lower[i] = 1
    assert sum(lower) == 1
    a = coo_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(qubits),len(orbits))).tocsc()
    res = milp(-np.ones(len(orbits)),integrality=np.ones(len(orbits)),
               bounds=Bounds(lower,1),constraints=LinearConstraint(a,0,1),
               options=dict(time_limit=seconds,mip_rel_gap=0,threads=1))
    assert res.x is not None
    selected = [s for i in np.flatnonzero(res.x>.5) for s in orbits[int(i)]]
    check_layout(selected,available,D,seed,c4=True)
    row = describe(selected,D,seed,passed)
    upper = 4*math.floor(-res.mip_dual_bound+1e-6)
    row.update(upper=upper,optimal=len(selected)==upper,solver_status=int(res.status),
               solver_message=res.message,orbit_count=len(orbits),symmetry='Exact C4 full-IC supports')
    return row


def periodic_proposal(sites,D,seed,available,passed):
    """Repeat one translation lattice in a sector, rotate it four times.

    A single centered IC is allowed as an explicitly recorded exception to C4.
    The four corners are fixed outside the repeating lattice.
    """
    L=D-1
    by_support={support(s):s for s in sites}
    corners=[s for s in sites if original(s,D)]
    corner_support=frozenset(q for s in corners for q in support(s))
    shape=support(next(s for s in corners if s['turn']==0))
    width=int(max(q.real for q in shape)-min(q.real for q in shape))+1
    height=int(max(q.imag for q in shape)-min(q.imag for q in shape))+1
    eligible=[]
    for s in sites:
        if s['turn'] or s['reflected'] or seed_kind(s,D,seed) not in ('edge','interior'):
            continue
        qs=support(s)
        centroid=sum(qs)/len(qs)
        if qs & corner_support or not centroid.real-L < -abs(centroid.imag):
            continue
        orbit=[]
        for _ in range(4):
            if qs not in by_support:
                orbit=[];break
            orbit.append(by_support[qs]);qs=frozenset(rotate(q,D) for q in qs)
        bag=[q for x in orbit for q in support(x)]
        if (len(orbit)==4 and len(bag)==len(set(bag)) and
                not set(bag)&corner_support):
            eligible.append((s,orbit))
    centers=sorted((s for s in sites if L+0j in support(s) and seed_kind(s,D,seed)=='interior'
                    and not support(s)&corner_support),
                   key=lambda s:(abs(sum(support(s))/len(support(s))-L),s['index']))
    central=next(iter(centers),None)
    fallback=corners+([] if central is None else [central])
    best=((len(fallback),sum(s['job'] in passed for s in fallback),0,0,0),
          fallback,None,central)
    configs=0
    for a in range(width,width+5):
        for b in range(1,height+4):
            if a*b < len(shape):
                continue
            for shear in range(a):
                # Injectivity modulo the lattice proves all translated copies disjoint.
                def residue(q):
                    x,y=int(q.real),int(q.imag)
                    return ((x-(y//b)*shear)%a,y%b)
                if len({residue(q) for q in shape})!=len(shape):
                    continue
                buckets=defaultdict(list)
                for s,orbit in eligible:
                    buckets[residue(complex(*s['origin_xy']))].append(orbit)
                for phase,orbits in buckets.items():
                    configs+=1
                    chosen=corners+[s for orbit in orbits for s in orbit]
                    occupied=frozenset(q for s in chosen for q in support(s))
                    if len(occupied)!=sum(len(support(s)) for s in chosen):
                        continue
                    central=next((s for s in centers if not support(s)&occupied),None)
                    if central is not None:
                        chosen.append(central)
                    known=sum(s['job'] in passed for s in chosen)
                    key=(len(chosen),known,-a*b,-abs(a-b),-shear)
                    if best is None or key>best[0]:
                        best=(key,chosen,dict(a=a,b=b,shear=shear,phase=list(phase)),central)
    assert best is not None
    _,chosen,lattice,central=best
    check_layout(chosen,available,D,seed,c4=False)
    check_layout([s for s in chosen if central is None or s['index']!=central['index']],
                 available,D,seed,c4=True)
    row=describe(chosen,D,seed,passed)
    row.update(lattice=lattice,central_exception=None if central is None else central['index'],
               tested_configs=configs,
               scope='Best in enumerated one-sector translation lattices plus optional center; not a global maximum.',
               symmetry='C4 sector repetition, with at most one central IC orientation exception')
    return row


def aligned_grid_proposal(sites,D,seed,available,passed):
    """One translation lattice across the patch, clipped around four fixed corners."""
    corners=[s for s in sites if original(s,D)]
    reserved=frozenset(q for s in corners for q in support(s))
    shape=support(next(s for s in corners if s['turn']==0))
    width=int(max(q.real for q in shape)-min(q.real for q in shape))+1
    height=int(max(q.imag for q in shape)-min(q.imag for q in shape))+1
    eligible=[s for s in sites if not s['turn'] and not s['reflected']
              and seed_kind(s,D,seed) in ('edge','interior') and not support(s)&reserved]
    best=None
    configs=0
    for a in range(width,width+5):
        for b in range(1,height+4):
            if a*b<len(shape):continue
            for shear in range(a):
                def residue(q):
                    x,y=int(q.real),int(q.imag)
                    return ((x-(y//b)*shear)%a,y%b)
                if len({residue(q) for q in shape})!=len(shape):continue
                buckets=defaultdict(list)
                for s in eligible:buckets[residue(complex(*s['origin_xy']))].append(s)
                for phase,group in buckets.items():
                    configs+=1
                    chosen=corners+group
                    key=(len(chosen),sum(s['job'] in passed for s in chosen),-a*b,-abs(a-b),-shear)
                    if best is None or key>best[0]:
                        best=(key,chosen,dict(a=a,b=b,shear=shear,phase=list(phase)))
    assert best is not None
    _,chosen,lattice=best
    check_layout(chosen,available,D,seed,c4=False)
    row=describe(chosen,D,seed,passed)
    row.update(lattice=lattice,tested_configs=configs,
               scope='Best in enumerated global translation lattices with four fixed corners; not a global maximum.',
               symmetry='Uniform global translation lattice; exact C4 is not required')
    return row


@pytest.mark.parametrize('d,D',CASES)
def test_analyze(d,D):
    folder=SOURCE/f'd{d}_D{D}'
    inputs=[folder/'inventory.json',folder/'packing.json']
    before={str(p.relative_to(ROOT)):sha(p) for p in inputs}
    inv,pack=[read(p) for p in inputs]
    available=frozenset(complex(*q) for q in inv['allocation_xy'])
    seed_inv=read(SOURCE/f'd3_D{D}'/'inventory.json')
    seed=support(next(s for s in seed_inv['sites'] if original(s,D) and s['turn']==0))
    passed=set(pack['passed_jobs'])
    audited=[s for s in inv['sites'] if s['job'] in passed]
    current=describe(pack['four_corner_packing']['selected'],D,seed,passed)
    symmetry=symmetric_pack(audited,D,seed,available,passed,30)
    geometry=symmetric_pack(inv['sites'],D,seed,available,passed,30)
    periodic=periodic_proposal(inv['sites'],D,seed,available,passed)
    aligned=aligned_grid_proposal(inv['sites'],D,seed,available,passed)
    assert before=={str(p.relative_to(ROOT)):sha(p) for p in inputs}
    write(OUT/f'd{d}_D{D}.json',dict(d=d,D=D,allocation_xy=inv['allocation_xy'],
          current=current,audited_C4=symmetry,geometry_C4=geometry,periodic_geometry=periodic,
          aligned_grid=aligned,source_sha256=before,analysis_source_sha256=sha(Path(__file__)),
          new_escape_circuits=0,new_monte_carlo_shots=0))


def test_report():
    records=[read(OUT/f'd{d}_D{D}.json') for d,D in CASES]
    rows=[]
    for r in records:
        for kind in ('current','audited_C4','geometry_C4','periodic_geometry','aligned_grid'):
            x=r[kind]
            rows.append(dict(d=r['d'],D=r['D'],variant=kind,**{k:x[k] for k in
                ('N','corner','edge','interior','audited_sites','sites_requiring_escape')},
                upper=x.get('upper'),optimal=x.get('optimal'),
                lattice=x.get('lattice'),central_exception=x.get('central_exception')))
    with (OUT/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write(OUT/'summary.json',dict(rows=rows,analysis_date='2026-12-07',
          policy='Analysis only; keep four original corners and unchanged hardware/IC.',
          new_escape_circuits=0,new_monte_carlo_shots=0,
          warning='No new-layout acceptance rate is inferred from the old million-shot runs.'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    colors=dict(corner='#2166ac',edge='#dc8b28',interior='#25844f')
    def draw(ax,r,kind):
        x=r[kind];D=r['D'];L=D-1
        pack=read(SOURCE/f"d{r['d']}_D{D}"/'packing.json');passed=set(pack['passed_jobs'])
        seed_inv=read(SOURCE/f'd3_D{D}'/'inventory.json')
        seed=support(next(s for s in seed_inv['sites'] if original(s,D) and s['turn']==0))
        a=np.array(r['allocation_xy'])
        ax.scatter(a[:,0],a[:,1],s=3,color='#e0e4e8')
        ax.plot([0,L,2*L,L,0],[0,-L,0,L,0],'--',color='#8895a2',lw=.7)
        for i,s in enumerate(x['selected']):
            a=np.array(s['support_xy']);color=colors[seed_kind(s,D,seed)]
            known=s['job'] in passed
            ax.scatter(a[:,0],a[:,1],s=12,facecolors=color if known else 'none',
                       edgecolors=color,linewidths=.6)
        title={'current':'Current selection','audited_C4':'C4 using audited Escape sites',
               'geometry_C4':'C4 geometry only','periodic_geometry':'Periodic sectors + center',
               'aligned_grid':'Uniform lattice + fixed corners'}[kind]
        ax.set_title(f"{title}\nd={r['d']}, D={D}: {x['N']} ICs | C/E/I={x['corner']}/{x['edge']}/{x['interior']}\n"
                     f"New Escape needed: {x['sites_requiring_escape']}",fontsize=10)
        ax.set_aspect('equal');ax.axis('off');ax.set_xlim(-3,47);ax.set_ylim(-25,25)
    for kind in ('audited_C4','geometry_C4','periodic_geometry','aligned_grid'):
        fig,axes=plt.subplots(2,3,figsize=(15,11))
        for ax,r in zip(axes.flat,records):draw(ax,r,kind)
        fig.suptitle('Layout feasibility analysis: four original corners fixed',fontsize=16)
        fig.text(.5,.025,'Filled: existing per-site Escape audit. Hollow: Escape not yet validated.\n'
                 'No new Escape circuits or Monte Carlo runs. Uniform lattice does not require C4.',ha='center',fontsize=10)
        fig.subplots_adjust(top=.88,bottom=.09,hspace=.3)
        for suffix in ('png','pdf'):fig.savefig(OUT/f'{kind}.{suffix}',dpi=170)
        plt.close(fig)
    r=next(r for r in records if (r['d'],r['D'])==(3,23))
    fig,axes=plt.subplots(1,3,figsize=(15,5.5))
    for ax,kind in zip(axes,('current','audited_C4','aligned_grid')):draw(ax,r,kind)
    fig.suptitle('d3, D23: symmetry alone versus filling the center',fontsize=15)
    fig.text(.5,.015,'Filled dots: audited Escape site. Hollow dots: geometric IC placement only; new Escape required.',ha='center',fontsize=10)
    fig.subplots_adjust(top=.80,bottom=.07)
    for suffix in ('png','pdf'):fig.savefig(OUT/f'd3_D23_comparison.{suffix}',dpi=180)
    plt.close(fig)
    lines=['네 코너 고정·규칙적 IC 배치 가능성 분석 (2026-12-07)',
           '분석만 수행했다. 기존 선택 배치와 실험 결과는 변경하지 않았다.',
           '같은 하드웨어와 IC 전체 사용 큐비트를 유지하며 큐비트 중복과 네 코너 고정을 검사했다.',
           '기존 Escape가 검증된 위치끼리의 새 배치도 새 100만 회 실험을 했다는 뜻은 아니다.',
           '', 'd | D | 종류 | 코너/변/내부 | 총 IC | Escape 추가 구현·검증 필요 위치']
    for row in rows:
        lines.append(f"{row['d']} | {row['D']} | {row['variant']} | "
                     f"{row['corner']}/{row['edge']}/{row['interior']} | {row['N']} | {row['sites_requiring_escape']}")
    lines.extend(['', 'audited_C4: 기존 위치별 Escape 검증 후보에서 전체 IC 영역의 90도 회전 대칭을 요구.',
                  'geometry_C4: 모든 IC 기하 후보에서 90도 회전 대칭을 요구. Escape 가능성을 보장하지 않는다.',
                  'periodic_geometry: 한 구역의 반복 격자를 네 방향으로 회전. 중앙 IC 하나를 예외로 허용.',
                  'aligned_grid: 네 코너를 고정하고 나머지에 한 방향의 동일한 평행이동 격자를 적용.',
                  '반복 격자는 행 간격·열 간격·행별 가로 이동량이 일정하며 패치 경계와 고정 코너에서 잘린다.',
                  '수치의 반복 배치 최대는 이번에 열거한 격자 계열 안에서만 성립한다.',
                  '새 Escape 회로·병렬 실행 검증·새 배치의 수락률 실험은 아직 수행하지 않았다.'])
    (OUT/'report.txt').write_text('\n'.join(lines)+'\n')
