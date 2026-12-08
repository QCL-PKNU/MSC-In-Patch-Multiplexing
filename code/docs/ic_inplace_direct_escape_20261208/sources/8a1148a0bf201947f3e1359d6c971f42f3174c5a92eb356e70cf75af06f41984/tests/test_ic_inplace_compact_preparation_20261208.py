"""Search concrete geometric X/Z exterior preparation patterns; no IC moves."""
import json,time
import gen
import ic_corner_inclusive_20261126 as study
from cultiv._construction._inplace_encoded_site import make_encoded_site_graft
from cultiv._construction._inplace_preparation_repetition import candidate,unsafe_preparations,protect_preparations
from cultiv._construction._inplace_preparation_patterns import compatible_preparation,initial_syndromes_recoverable
from cultiv._construction._inplace_transition_diagnostic import preparation_fault_screen
from test_ic_inplace_direct_escape_20261208 import OUT,write


def search_compact(g):
    c=candidate(g);new=set(c.data)-g.initial.data_set;seen=set();best=None;tested=0;compatible=0
    anchors=[g.anchor,g.frame.origin]
    for anchor in anchors:
      for orientation in ('xy','uv'):
       for dx in (-2,-1,0,1,2):
        for dy in (-2,-1,0,1,2):
         for rule in ('quadrants','half_x','half_y'):
          for flip in (False,True):
            def basis(q):
                z=q-anchor;x,y=z.real,z.imag
                if orientation=='uv':x,y=x-y,x+y
                u=x<dx;v=y<dy
                zprep=(u==v) if rule=='quadrants' else u if rule=='half_x' else v
                return 'Z' if zprep^flip else 'X'
            init={q:basis(q) for q in new};sig=frozenset(q for q in new if init[q]=='Z')
            if sig in seen:continue
            seen.add(sig);tested+=1
            if not compatible_preparation(c,init):continue
            assert not initial_syndromes_recoverable(c,init)
            compatible+=1;unsafe=unsafe_preparations(g,init)
            score=(len(unsafe),sum(abs(q-g.anchor) for q in unsafe))
            if best is None or score<best[0]:
                best=(score,init,dict(anchor_xy=[anchor.real,anchor.imag],orientation=orientation,dx=dx,dy=dy,rule=rule,flip=flip))
    return best,dict(tested=tested,compatible=compatible)


def test_compact_preparation():
    study.configure();jobs=json.loads((OUT/'contract.json').read_text())['jobs']
    for key in ('d3_D15_j0075','d5_D15_j0119','d5_D15_j0280'):
        j=jobs[key]['input'];d,D=j['d'],j['D'];A=study.allocation(D)
        if j['reflected_allocation']:A=frozenset(D-1+(q-(D-1)).conjugate() for q in A)
        row=dict(input=j,physical_accepted=False);start=time.monotonic()
        try:
            g=make_encoded_site_graft(d,D,complex(*j['origin_xy']),A,reflected=j['reflected_allocation'],reuse_measurement_pair=False,preferred_contraction_basis='X',protect_input_channel=True)
            best,info=search_compact(g);row['search']=info
            if best:
                score,init,pattern=best;row.update(unsafe=score[0],pattern=pattern,initialization=[[q.real,q.imag,b] for q,b in sorted(init.items(),key=lambda v:(v[0].real,v[0].imag))])
                g,init,protection=protect_preparations(g,init,A,distance=d,D=D);row['repetition']=protection
                c=candidate(g);c.dcolor=d;c.dsurface=D
                row['ideal_preparation_and_input_faults']=preparation_fault_screen(c,init,input_data_errors=True)
        except Exception as e:row['error']=repr(e)
        row['seconds']=time.monotonic()-start;write(OUT/'compact_preparation'/f'{key}.json',row)
