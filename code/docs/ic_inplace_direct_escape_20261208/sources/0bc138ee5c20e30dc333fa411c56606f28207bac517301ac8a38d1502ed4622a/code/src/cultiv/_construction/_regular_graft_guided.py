"""Retain valid Gidney measurement blocks while rebuilding missing boundaries."""
from dataclasses import replace
import gen
from ._escape_stage import make_hybrid_color_surface_code, make_post_escape_matchable_code
from ._regular_layout_graft import SURFACE_FLAGS
from ._routed_regular_graft_v2 import adaptive_base,make_routed_round


def local_reference(c,final=False):
    ref=(make_post_escape_matchable_code(dcolor=c.dcolor,dsurface=c.dsurface) if final else
         make_hybrid_color_surface_code(dcolor=c.dcolor,dsurface=c.dsurface,obs_location='right'))
    return [t.with_transformed_coords(c.frame) for t in ref.tiles if not t.flags&SURFACE_FLAGS]


def reference_constraints(c):
    available={(t.basis,t.data) for t in c.pool}|set(c.all_checks)
    return [(t.basis,t.data_set) for t in local_reference(c) if t.data_set and (t.basis,t.data_set) in available]


def promote_reference(c,*,final=False):
    """Use reference gate blocks when their complete parity pair is selected.

    This changes only the physical measurement realization of already chosen
    checks. The exact flow check is performed again by make_routed_round.
    """
    local=local_reference(c,final=final)
    by_m={t.measure_qubit:t for t in local}
    checks=set(c.all_checks)
    existing={t.measure_qubit for t in c.fixed.tiles}
    fixed=list(c.fixed.tiles);promoted=set()
    def available(ts):
        return all((not t.data_set or (t.basis,t.data_set) in checks) and
                   t.data_set<=set(c.data) and t.measure_qubit not in c.data and
                   t.measure_qubit not in existing for t in ts)
    for t in local:
        m=t.measure_qubit
        if m in existing:continue
        pair_flags={'cycle=superdense','cycle=bell-flagged-X','cycle=bell-flagged-Z'}
        if t.flags&pair_flags:
            if t.basis!='X' or m+1 not in by_m:continue
            ts=[t,by_m[m+1]]
        else:ts=[t]
        if not available(ts):continue
        fixed.extend(ts);existing.update(t.measure_qubit for t in ts)
        promoted.update((t.basis,t.data_set) for t in ts if t.data_set)
    return replace(c,fixed=gen.StabilizerCode(stabilizers=fixed,logicals=c.fixed.logicals),
        added=[t for t in c.added if (t.basis,t.data) not in promoted])
