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


def product_color_flags(pauli,factors,check_colors):
    bases=set(pauli.values())
    if len(bases)!=1:return {'stage=cultivation'}
    basis=next(iter(bases));charge=0
    for factor in factors:
        assert set(factor.values())=={basis}
        color=(check_colors or {}).get((basis,frozenset(factor.keys())))
        charge^={None:0,'r':1,'g':2,'b':3}[color]
    color={0:'_',1:'r',2:'g',3:'b'}[charge]
    return {f'basis={basis}',f'boundary-product-color={color}'}


def inplace_flow_coordinates(flow):
    from ._integration import flow_to_extra_coords
    derived={f.split('=',1)[1] for f in flow.flags if f.startswith('boundary-product-color=')}
    if not derived:return flow_to_extra_coords(flow)
    assert len(derived)==1
    color=next(iter(derived))
    flags={f for f in flow.flags if not f.startswith(('color=','boundary-product-color='))}
    if color!='_':flags.add('color='+color)
    return flow_to_extra_coords(flow.with_edits(flags=flags))
