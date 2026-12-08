"""Packing and transparent position atlas from completed physical audits."""
from pathlib import Path
from collections import Counter
import csv
import json
import hashlib
import math
import os
import numpy as np
import pytest
from scipy.optimize import Bounds,LinearConstraint
from scipy.sparse import coo_matrix
import ic_site_atlas_20261126 as atlas

def pack_sites(sites,A,seconds=120):
    if not sites:return dict(lower=0,upper=0,optimal=True,selected=[])
    qi={q:i for i,q in enumerate(sorted(A,key=atlas.cmp.order))}
    rr=[];cc=[]
    for i,s in enumerate(sites):
        for xy in s['support_xy']:
            rr.append(qi[complex(*xy)]);cc.append(i)
    a=coo_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(A),len(sites))).tocsc()
    r=atlas.single_thread_milp(-np.ones(len(sites)),integrality=np.ones(len(sites)),
        bounds=Bounds(0,1),constraints=LinearConstraint(a,0,1),
        options=dict(time_limit=seconds,mip_rel_gap=0))
    assert r.x is not None
    selected=np.flatnonzero(r.x>.5).tolist()
    assert (a[:,selected].sum(axis=1)<=1).all()
    upper=math.floor(-r.mip_dual_bound+1e-6)
    return dict(lower=len(selected),upper=upper,optimal=len(selected)==upper,
                selected=[sites[i] for i in selected],solver_status=int(r.status),
                solver_message=r.message)

def analyze(d,D):
    folder=atlas.OUT/f'd{d}_D{D}'
    inv=json.loads((folder/'inventory.json').read_text())
    jobs={}
    for p in (folder/'jobs').glob('*.json'):
        r=json.loads(p.read_text())
        if r.get('completed') and r.get('revision')==atlas.REVISION:jobs[r['job']]=r
    failures={}
    for j,r in jobs.items():
        if r['passed']:continue
        reason=r['status']
        if reason=='construction_or_audit_failed':
            reason+=': '+r.get('error','unknown').split('\\n')[0][:220]
        elif reason=='no_witness_found':
            ev=r.get('construction',{})
            name=next((k for k in ('third_search','rank_constrained_search','first_search') if k in ev),None)
            if name:
                reason+=f": {name}, solver_status={ev[name].get('solver_status')}"
        elif reason=='fault_audit_failed':
            a=r['audit']['single_faults']
            reason+=f": undetected={a['undetected']>0}, collisions={a['opposite_observable_collisions']>0}, misdecoded={a['misdecoded']>0}"
        failures.setdefault(reason,[]).append(j)
    atlas.write(folder/'failure_summary.json',dict(
        counts={k:len(v) for k,v in failures.items()},jobs=failures,
        interpretation='Counts are canonical position/allocation representatives. These are failures or limits of the stated constructor/search, not proofs that a location admits no physical Escape.'))
    sites=[]
    for s in inv['sites']:
        r=jobs.get(s['job'])
        status='pending' if r is None else r['status']
        detail=status
        if r and status=='no_witness_found':
            ev=r.get('construction',{})
            info=next((ev[k] for k in ('third_search','rank_constrained_search','first_search') if k in ev),{})
            detail={1:'timeout_unknown',2:'infeasible_in_stated_constructor_constraints'}.get(info.get('solver_status'),'unknown')
        sites.append(dict(**s,status=status,status_detail=detail))
    valid=[s for s in sites if s['status']=='validated']
    for j in {s['job'] for s in valid}:
        r=jobs[j]
        circuit=atlas.stim.Circuit((folder/'jobs'/f'{j:04d}.stim').read_text())
        assert atlas.cmp.digest(circuit)==r['circuit_sha256']
        assert r['audit']['passed'] and r['audit']['complete_channel']['quantum_channel_preserved']
    packing=pack_sites(valid,atlas.cmp.existing_allocation(D))
    counts=Counter(s['location_class'] for s in packing['selected'])
    bound_path=folder/'geometry_upper_bound.json'
    if bound_path.exists():
        bound=json.loads(bound_path.read_text())
    else:
        bound=atlas.cmp.integer_cover(d,D)
        atlas.write(bound_path,bound)
    weights=dict(zip(sorted(atlas.cmp.existing_allocation(D),key=atlas.cmp.order),bound['weights']))
    assert all(sum(weights[complex(*q)] for q in s['support_xy'])>=bound['scale'] for s in sites)
    assert sum(weights.values())//bound['scale']==bound['upper_bound']
    upper=bound['upper_bound']
    upper_sources=[dict(kind='independently checked integer cover',value=upper)]
    if d==5:
        prior=atlas.ROOT/'code/docs/ic_distance_comparison_20261126'/f'd5_D{D}_{"packing" if D==15 else "independent_packing"}.json'
        previous=json.loads(prior.read_text())
        assert previous['allocation_xy']==inv['allocation_xy']
        assert previous['candidate_count']==len(sites)
        candidates=atlas.cmp.placements(d,D)
        occupied=set()
        for p in previous['placements']:
            frame,support=candidates[p['candidate_index']]
            assert atlas.cmp.xy(support)==p['support_xy']
            assert [frame.origin.real,frame.origin.imag]==p['origin']
            assert frame.x_axis==1j**p['quarter_turns'] and frame.reflected==p['reflected']
            assert not occupied & support
            occupied.update(support)
        assert len(previous['placements'])==previous['lower_bound']
        upper=min(upper,previous['upper_bound'])
        upper_sources.append(dict(kind='prior complete-domain MILP bound on identical hardware and candidates',
            value=previous['upper_bound'],source=str(prior.relative_to(atlas.ROOT)),
            sha256=hashlib.sha256(prior.read_bytes()).hexdigest()))
    r=dict(d=d,D=D,all_IC_placements=len(sites),symmetry_representatives=len(inv['jobs']),
        completed_representatives=len(jobs),all_representatives_completed=len(jobs)==len(inv['jobs']),
        site_status_counts=dict(Counter(s['status'] for s in sites)),
        site_detailed_status_counts=dict(Counter(s['status_detail'] for s in sites)),
        universal_IC_geometry_upper_bound=upper,geometry_upper_bound_sources=upper_sources,
        validated_positions=len(valid),packing=packing,selected_location_counts=dict(counts),
        scope='Exact packing only if lower==upper, over all validated witnesses discovered by the full-site constructor scan; rejected/unknown constructions are not globally impossible sites.',
        sites=sites)
    atlas.write(folder/'atlas_packing.json',r)
    with (folder/'positions.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['index','x','y','turn','reflected','location','status','status_detail','job','selected'])
        selected={s['index'] for s in packing['selected']}
        for s in sites:w.writerow([s['index'],*s['origin_xy'],s['turn'],s['reflected'],
            s['location_class'],s['status'],s['status_detail'],s['job'],s['index'] in selected])
    return r

@pytest.mark.parametrize('d,D',[(d,D) for d in (3,5) for D in (15,19,23)],
                         ids=[f'd{d}_D{D}' for d in (3,5) for D in (15,19,23)])
def test_pack(d,D):
    r=analyze(d,D)
    short={k:v for k,v in r.items() if k not in ('sites','packing')}
    short['packing']={k:v for k,v in r['packing'].items() if k!='selected'}
    atlas.write(Path(os.environ['COLLAB_METRICS_FILE']).parent/f'packing_d{d}_D{D}.json',short)

def test_region_figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    records=[json.loads((atlas.OUT/f'd{d}_D{D}'/'atlas_packing.json').read_text())
             for d in (3,5) for D in (15,19,23)]
    colors=dict(corner='#2166ac',edge='#e08214',interior='#238b45')
    fig,axes=plt.subplots(2,3,figsize=(14,9),layout='constrained')
    maps,map_axes=plt.subplots(2,3,figsize=(14,9),layout='constrained')
    summaries=[]
    for r,ax,mx in zip(records,axes.flat,map_axes.flat):
        d,D=r['d'],r['D'];L=D-1
        A=np.array(atlas.cmp.xy(atlas.cmp.existing_allocation(D)))
        for pane in (ax,mx):
            pane.plot([0,L,2*L,L,0],[0,-L,0,L,0],'--',color='#777777',lw=.8,zorder=1)
            pane.set_aspect('equal');pane.axis('off')
        ax.scatter(A[:,0],A[:,1],s=3,c='#d5d5d5',zorder=0)
        occupied=set()
        for i,s in enumerate(r['packing']['selected']):
            support={complex(*q) for q in s['support_xy']}
            assert not occupied & support
            occupied.update(support)
            xy=np.array(s['support_xy']);kind=s['location_class']
            ax.scatter(xy[:,0],xy[:,1],s=12,c=colors[kind],zorder=2)
            x,y=xy.mean(axis=0)
            ax.text(x,y,f'{kind[0].upper()}{i+1}',ha='center',va='center',fontsize=6,
                bbox=dict(boxstyle='round,pad=.05',fc='white',alpha=.8,ec='none'))
        origins={}
        for s in r['sites']:
            origins.setdefault(tuple(s['origin_xy']),[]).append(s['status'])
        bad=np.array([p for p,ss in origins.items() if 'validated' not in ss])
        good=np.array([p for p,ss in origins.items() if 'validated' in ss])
        if len(bad):mx.scatter(bad[:,0],bad[:,1],s=6,c='#cccccc',zorder=2)
        if len(good):mx.scatter(good[:,0],good[:,1],s=13,c='#238b45',zorder=3)
        c=r['selected_location_counts']
        ax.set_title(f"d={d}, D={D}: {r['packing']['lower']} ICs\n"
            f"Corner {c.get('corner',0)} / Edge {c.get('edge',0)} / Interior {c.get('interior',0)}",fontsize=11)
        progress='' if r['all_representatives_completed'] else ' [scan incomplete]'
        mx.set_title(f"d={d}, D={D}: {len(good)} valid origins\n"
            f"{r['validated_positions']} valid positions/orientations{progress}",fontsize=10)
        summaries.append(dict(d=d,D=D,all_IC_placements=r['all_IC_placements'],
            validated_positions=r['validated_positions'],valid_origins=len(good),
            completed_representatives=r['completed_representatives'],
            symmetry_representatives=r['symmetry_representatives'],
            scan_completed=r['all_representatives_completed'],
            parallel_lower=r['packing']['lower'],parallel_upper_validated=r['packing']['upper'],
            optimal_over_validated=r['packing']['optimal'],
            universal_IC_geometry_upper_bound=r['universal_IC_geometry_upper_bound'],
            timeout_positions=r['site_detailed_status_counts'].get('timeout_unknown',0),
            corner=c.get('corner',0),edge=c.get('edge',0),interior=c.get('interior',0)))
    fig.suptitle('Largest packing of audited IC -> Escape sites\nBlue: corner; orange: edge; green: interior. Gray: allocated hardware.',fontsize=13)
    maps.suptitle('IC reference origins with at least one audited Escape orientation\nGreen: validated; gray: IC fits but no validated Escape yet. Gray does not mean impossible.',fontsize=12)
    for name,f in [('layouts',fig),('regions',maps)]:
        f.savefig(atlas.OUT/f'{name}.png',dpi=180)
        f.savefig(atlas.OUT/f'{name}.pdf')
        plt.close(f)
    atlas.write(atlas.OUT/'summary.json',dict(rows=summaries,
        scope='All contained IC placements enumerated. Escape witnesses use the existing direct-graft rules; no global nonexistence claim for failures.',
        conditions=dict(p=1e-4,gap=20,d3_interior_schedule=[3,3,2],d5_schedule=[5,2],
                        d3_final_k=1,d5_final_k=2),
        validation='Local CX, no IC data reset, signed X/Y/Z preservation, ideal 256 shots, every DEM single-error term, existing decoder.',
        limits=['Clifford/Y proxy, not direct T-state fidelity.',
                'No circuit-distance D certification.',
                'Single-fault validation is not an arbitrary multi-fault guarantee.',
                'Current winner selection and loser reset retain the existing ideal conventions.']))
    with (atlas.OUT/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]))
        w.writeheader();w.writerows(summaries)


