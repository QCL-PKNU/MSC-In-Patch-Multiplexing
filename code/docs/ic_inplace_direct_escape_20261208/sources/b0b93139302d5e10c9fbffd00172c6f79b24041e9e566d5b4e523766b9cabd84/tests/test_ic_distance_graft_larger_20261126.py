"""Search larger-hardware sites instead of reusing only D15-local origins."""
from dataclasses import replace
import json
import os
from pathlib import Path
import time
import traceback
from cultiv import ic_distance_comparison as cmp
from cultiv._construction._anchored_graft import make_anchored_graft_candidate
from cultiv._construction._direct_graft import (
    reserve_ablation_ancillas,protect_reference_bulk,solve_syndrome_preserving_graft,ablate_reference_graft)
from cultiv._construction._positioned_escape import SiteFrame

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'code/docs/ic_distance_comparison_20261126'


def test_larger_hardware_candidates():
    rows=[]
    for D,origin in [(19,10+6j),(19,12+0j),(19,10-6j),
                     (23,14+10j),(23,16+0j),(23,14-10j)]:
        start=time.monotonic()
        row=dict(d=5,D=D,origin_xy=[origin.real,origin.imag],accepted_escape=False)
        try:
            available=cmp.existing_allocation(D)
            base=make_anchored_graft_candidate(dcolor=5,dsurface=D,
                frame=SiteFrame(origin=origin),local_policy='reference',seam_extent='to_boundaries')
            base=protect_reference_bulk(reserve_ablation_ancillas(base))
            final=ablate_reference_graft(base)
            required=set(base.data)|base.fixed.used_set|final.fixed.used_set
            required.update(origin+q for q in cmp.footprint(5))
            row['missing_fixed_qubits']=cmp.xy(required-available)
            if not row['missing_fixed_qubits']:
                base=replace(base,pool=[t for t in base.pool if set(t.ancillas)<=available],added=[])
                candidate,init,info=solve_syndrome_preserving_graft(
                    base,time_limit=60,require_final_degree_two=True,require_single_logical=False)
                row['search']=info
                if candidate is not None:
                    row['final_diagnosis']=ablate_reference_graft(candidate).diagnose()
                    row['eligible_for_circuit_audit']=(candidate.diagnose()['encoded_qubits']==1 and
                        row['final_diagnosis']['encoded_qubits']==2)
                    row['selected']=[dict(basis=t.basis,data=cmp.xy(t.data),
                        ancillas=[[q.real,q.imag] for q in t.ancillas]) for t in candidate.added]
                    row['initialization']=[dict(xy=[q.real,q.imag],basis=b) for q,b in init.items()]
        except Exception as ex:
            row['error']=repr(ex);row['traceback']=traceback.format_exc()
        row['seconds']=time.monotonic()-start
        rows.append(row)
        text=json.dumps(rows,indent=2)+'\n'
        (OUT/'d5_larger_hardware_graft_search.json').write_text(text)
        (Path(os.environ['COLLAB_METRICS_FILE']).parent/'d5_larger_hardware_graft_search.json').write_text(text)

