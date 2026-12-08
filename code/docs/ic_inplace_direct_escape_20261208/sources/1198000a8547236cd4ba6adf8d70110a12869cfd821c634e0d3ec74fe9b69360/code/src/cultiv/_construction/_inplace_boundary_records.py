"""Exact stabilizer-basis bookkeeping for new direct-D ablation boundaries.

This changes measurement-record relations, not quantum gates or data locations.
All requested measured products are retained and the basis is completed with
old generators; no syndrome is silently discarded to obtain acceptance.
"""
from ._anchored_graft import _add
import gen


def complete_reflow_basis(old,products):
    old=list(old);indices={p:i for i,p in enumerate(old)};pivots={};mapping={}
    for output,factors in products.items():
        mask=0
        for p in factors:mask^=1<<indices[p]
        if not _add(mask,pivots):
            raise ValueError('dependent requested boundary products')
        mapping[output]=factors
    for p,i in indices.items():
        if p not in mapping and _add(1<<i,pivots):mapping[p]=[p]
    assert len(mapping)==len(old)==len(pivots)
    result=gen.ChunkReflow(out2in=mapping);result.verify()
    assert set(result.removed_inputs)==set(old)
    return mapping
