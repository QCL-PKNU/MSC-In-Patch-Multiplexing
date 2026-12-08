"""Independent coverage and same-constructor reuse checks."""
import json
import ic_corner_inclusive_20261126 as study


def test_exhaustive_frames_and_search_reuse():
    study.configure()
    rows=[]
    for d in (3,5):
        for D in (15,19,23):
            folder=study.OUT/f'd{d}_D{D}'
            inv=json.loads((folder/'inventory.json').read_text())
            actual={(tuple(s['origin_xy']),s['turn'],s['reflected']) for s in inv['sites']}
            expected=set();A=study.allocation(D)
            for reflected in (False,True):
                for turn in range(4):
                    shape={1j**turn*(q.conjugate() if reflected else q) for q in study.atlas.cmp.footprint(d)}
                    anchor=min(shape,key=study.atlas.cmp.order)
                    for target in A:
                        o=target-anchor
                        if {o+q for q in shape}<=A:expected.add(((o.real,o.imag),turn,reflected))
            assert actual==expected
            old=study.OLD_ALLOCATION(D);center=D-1
            checked_types=set();checked=[];hashes=0
            for path in sorted((folder/'jobs').glob('*.json')):
                r=json.loads(path.read_text())
                reused=r.get('reused_witness') or r.get('reused_no_witness')
                if reused:
                    assert study.sha(study.ROOT/reused['source'])==reused['sha256'];hashes+=1
                if 'reused_no_witness' not in r:continue
                key=(r['reflected_allocation'],'third_search' in r['construction'],r['reused_no_witness']['certificate']['previous_solver_status'])
                if key in checked_types:continue
                checked_types.add(key)
                new_A,old_A=A,old
                if r['reflected_allocation']:
                    new_A=frozenset(center+(q-center).conjugate() for q in A)
                    old_A=frozenset(center+(q-center).conjugate() for q in old)
                o=complex(*r['origin_xy'])
                # Build both inputs independently through the unchanged
                # production constructor, then compare every dataclass field.
                assert study.BASE_BUILDER(d,D,o,new_A)==study.BASE_BUILDER(d,D,o,old_A)
                if key[1]:assert study.THIRD_BUILDER(D,o,new_A)==study.THIRD_BUILDER(D,o,old_A)
                checked.append(r['job'])
            rows.append(dict(d=d,D=D,all_frames=len(actual),no_missing_frames=True,
                reused_evidence_hashes_checked=hashes,independent_old_new_input_equality_checked_jobs=checked))
    study.atlas.write(study.OUT/'coverage_and_reuse_verification.json',dict(rows=rows,
        note='Input-equality regression covers each reflection/stage/status type present; every reused negative also has its allocation/pool inclusion certificate.'))
