"""Fail closed for the user's fixed-layout, no-transport Escape experiments.

Old experiments remain readable evidence. They are never a fallback route for
this task. A complete-layout run may start only after EVERY frozen site has a
validated direct-to-D circuit and its actual parallel winner branch evidence.
"""
import hashlib
import json
from pathlib import Path
from test_ic_inplace_direct_escape_20261208 import OUT,ROOT


class DirectEscapeNotReady(RuntimeError):
    pass


def current_route_manifest():
    contract=json.loads((OUT/'contract.json').read_text());cases=[]
    for name,layout in contract['layouts'].items():
        lp=ROOT/layout['path']
        assert hashlib.sha256(lp.read_bytes()).hexdigest()==layout['sha256']
        sites=[]
        for site in layout['sites']:
            key=f"{name}_j{site['job']:04d}";record=contract['jobs'][key]
            jp=ROOT/record['old_evidence'];payload=jp.read_bytes()
            assert hashlib.sha256(payload).hexdigest()==record['old_sha256']
            old=json.loads(payload)
            direct=record['original_direct']
            if direct:
                assert old.get('selected_protocol','previous_direct_graft')=='previous_direct_graft'
                assert old['passed'] and old['audit']['passed'] and not old.get('geometry')
            sites.append(dict(index=site['index'],job=site['job'],turn=site['turn'],reflected=site['reflected'],
                origin_xy=site['origin_xy'],location=site['location_class'],
                requested_direct_route_available=direct,
                evidence=record['old_evidence'] if direct else None,
                status='retained_prior_direct_evidence' if direct else 'missing_validated_direct_design'))
        cases.append(dict(case=name,layout_sha256=layout['sha256'],sites=sites,
            direct_sites=sum(s['requested_direct_route_available'] for s in sites),
            total_sites=len(sites),all_sites_ready=all(s['requested_direct_route_available'] for s in sites)))
    return dict(protocol='fixed-D graft / stabilization / ablation at the selected IC position',
        automatic_fallback_allowed=False,layouts_changed=False,new_circuits_adopted=0,
        all_positions_verified=all(c['all_sites_ready'] for c in cases),cases=cases)


def require_complete_direct_layout(d,D):
    case=next(c for c in current_route_manifest()['cases'] if c['case']==f'd{d}_D{D}')
    missing=[s['index'] for s in case['sites'] if not s['requested_direct_route_available']]
    if missing:
        raise DirectEscapeNotReady(f'd{d}, D={D}: {len(missing)} frozen IC sites lack a validated direct Escape. '
            'State-transfer and small-L fallback routes are disabled. Missing site indices: '+str(missing))
    return case
