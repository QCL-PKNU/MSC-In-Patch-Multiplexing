"""Corner-inclusive common hardware; preserve all earlier experiments."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import time
import traceback

import gen
import stim
import ic_site_atlas_20261126 as atlas
from cultiv._construction._positioned_escape import make_positioned_escape
from cultiv._construction._color_code import make_color_code
from cultiv._construction._surface_code import make_surface_code
import cultiv.ic_operational_comparison as operational
import cultiv._construction._anchored_graft as graft
import cultiv._construction._anchored_matchable as matchable

ROOT = atlas.ROOT
OLD = ROOT/'code/docs/ic_site_atlas_20261126'
OUT = ROOT/'code/docs/ic_corner_inclusive_20261126'
OLD_ALLOCATION = atlas.cmp.existing_allocation
OLD_CONSTRUCT = atlas.construct
BASE_BUILDER = atlas.make_base
THIRD_BUILDER = atlas.three_base
VERSION = 1


@lru_cache(maxsize=2)
def cached_base(d,D,o,A):
    return BASE_BUILDER(d,D,o,A)


@lru_cache(maxsize=2)
def cached_third(D,o,A):
    return THIRD_BUILDER(D,o,A)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(None)
def reference(d,D):
    return make_positioned_escape(dcolor=d,dsurface=D,frame=atlas.SiteFrame(),
                                 r_growing=d,r_end=2)


@lru_cache(None)
def allocation(D):
    old = OLD_ALLOCATION(D)
    center = D-1
    extra = {center+1j**turn*(q-center) for turn in range(4)
             for q in reference(5,D).required_qubits}
    return frozenset(old | extra)


@lru_cache(None)
def placements(d,D):
    available=allocation(D)
    result=[];seen=set()
    for reflected in (False,True):
        for turn in range(4):
            shape={1j**turn*(q.conjugate() if reflected else q) for q in atlas.cmp.footprint(d)}
            anchor=min(shape,key=atlas.cmp.order)
            for target in sorted(available,key=atlas.cmp.order):
                origin=target-anchor
                support=frozenset(origin+q for q in shape)
                if support<=available and support not in seen:
                    seen.add(support)
                    result.append((atlas.SiteFrame(origin,1j**turn,reflected),support))
    return tuple(result)


def original_corner(d,D):
    ref=reference(d,D)
    parts={f'escape_{i}':ch for i,ch in enumerate(ref.escape_chunks)
           if isinstance(ch,gen.Chunk)}
    e=atlas.DirectGraftEscape(frame=atlas.SiteFrame(),ic_chunks=ref.ic_chunks,
        circuit=ref.connected_circuit(),target=make_surface_code(D,D),
        final_checks=tuple((t.basis,t.data_set) for t in ref.final_code.tiles if t.data_set),
        physical_parts=parts,metadata=dict(dcolor=d,target_size=D,original_corner_reference=True))
    return e,make_color_code(d,obs_location='all'),ref.final_code


def configure():
    atlas.OUT=OUT
    atlas.cmp.existing_allocation=allocation
    atlas.cmp.placements=placements
    operational.existing_allocation=allocation
    atlas.make_base=cached_base
    atlas.three_base=cached_third
    graft.milp=matchable.milp=atlas.direct_graft_module.milp=atlas.single_thread_milp


def construct(job,seconds=20):
    if job['origin_xy']==[0,0]:
        e,initial,final=original_corner(job['d'],job['D'])
        A=allocation(job['D']);center=job['D']-1
        if job['reflected_allocation']:
            A=frozenset(center+(q-center).conjugate() for q in A)
        if e.required_qubits<=A:
            return e,initial,final,dict(original_corner_reference=True,schedule=[job['d'],2])
    return OLD_CONSTRUCT(job,seconds=seconds)


@lru_cache(None)
def old_jobs(d,D):
    folder=OLD/f'd{d}_D{D}'
    rows=json.loads((folder/'inventory.json').read_text())['jobs']
    return {(tuple(r['origin_xy']),r['reflected_allocation']):folder/'jobs'/f"{r['job']:04d}.json" for r in rows}


def unchanged_search_domain(job,old):
    """A changes only required-qubit admission and the candidate pool filter.

    A no-witness result is reusable only when every fixed qubit and every
    currently available pool ancilla also belonged to the old allocation.
    This preserves its unknown/in-constructor-infeasible meaning; it never
    turns a failed search into a physical impossibility claim.
    """
    if old.get('status')!='no_witness_found' or job['origin_xy']==[0,0]:return None
    ev=old.get('construction',{})
    last=next((ev[k] for k in ('third_search','rank_constrained_search','first_search') if k in ev),{})
    if last.get('solver_status') not in (1,2):return None
    d,D=job['d'],job['D'];o=complex(*job['origin_xy']);center=D-1
    new,prior=allocation(D),OLD_ALLOCATION(D)
    if job['reflected_allocation']:
        new=frozenset(center+(q-center).conjugate() for q in new)
        prior=frozenset(center+(q-center).conjugate() for q in prior)
    base=cached_base(d,D,o,new)
    final=atlas.ablate_reference_graft(base)
    required=set(base.data)|base.fixed.used_set|final.fixed.used_set|{o+q for q in atlas.cmp.footprint(d)}
    if not required<=prior or any(not set(t.ancillas)<=prior for t in base.pool):return None
    third_count=None
    if 'third_search' in ev:
        third=cached_third(D,o,new)
        if not (set(third.data)|third.fixed.used_set)<=prior or any(not set(t.ancillas)<=prior for t in third.pool):return None
        third_count=len(third.pool)
    return dict(first_pool=len(base.pool),third_pool=third_count,
        all_fixed_and_pool_qubits_in_old_allocation=True,
        previous_solver_status=last['solver_status'],
        previous_refinement_seconds=old.get('refinement_seconds',0),
        meaning='Same constructor inputs; preserves previous unknown or constructor-specific infeasibility, not a global exclusion.')


def worker(job):
    configure()
    folder=OUT/f"d{job['d']}_D{job['D']}"/'jobs'
    path=folder/f"{job['job']:04d}.json"
    if path.exists():
        cached=json.loads(path.read_text())
        assert cached['corner_inclusive_version']==VERSION
        if cached['completed']:return cached
    row=dict(**job,revision=atlas.REVISION,corner_inclusive_version=VERSION,
             completed=False,passed=False)
    start=time.monotonic()
    try:
        previous=old_jobs(job['d'],job['D']).get((tuple(job['origin_xy']),job['reflected_allocation']))
        old=json.loads(previous.read_text()) if previous else None
        if old and old['passed']:
            circuit=stim.Circuit(previous.with_suffix('.stim').read_text())
            assert atlas.cmp.digest(circuit)==old['circuit_sha256']
            A=allocation(job['D']);center=job['D']-1
            if job['reflected_allocation']:A={center+(q-center).conjugate() for q in A}
            assert {complex(*q) for q in old['required_xy']}<=A
            row.update(passed=True,status='validated',audit=old['audit'],construction=old['construction'],
                circuit_sha256=old['circuit_sha256'],required_xy=old['required_xy'],
                reused_witness=dict(source=str(previous.relative_to(ROOT)),sha256=sha(previous),
                    circuit_source_sha256=sha(previous.with_suffix('.stim'))))
            folder.mkdir(parents=True,exist_ok=True)
            path.with_suffix('.stim').write_text(str(circuit)+'\n')
        elif job['local_missing_xy']:
            row['status']='reference_local_support_outside_hardware'
        else:
            unchanged=unchanged_search_domain(job,old) if old else None
            if unchanged:
                row.update(status='no_witness_found',construction=old['construction'],
                    reused_no_witness=dict(source=str(previous.relative_to(ROOT)),sha256=sha(previous),certificate=unchanged))
            else:
                e,initial,final,evidence=construct(job)
                row['construction']=evidence
                if e is None:row['status']='no_witness_found'
                else:
                    row['audit']=atlas.audit(e,initial,final)
                    row['passed']=row['audit']['passed']
                    row['status']='validated' if row['passed'] else 'fault_audit_failed'
                    if row['passed']:
                        circuit=e.circuit.flattened()
                        folder.mkdir(parents=True,exist_ok=True)
                        path.with_suffix('.stim').write_text(str(circuit)+'\n')
                        row.update(circuit_sha256=atlas.cmp.digest(circuit),required_xy=atlas.cmp.xy(e.required_qubits))
    except Exception as ex:
        row.update(status='construction_or_audit_failed',error=repr(ex),traceback=traceback.format_exc())
    row.update(completed=True,seconds=time.monotonic()-start)
    atlas.write(path,row)
    return row
