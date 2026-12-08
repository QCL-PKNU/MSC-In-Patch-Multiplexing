"""Do not launch new full-layout experiments using the superseded fallbacks."""
import pytest
from ic_inplace_direct_gate_20261208 import current_route_manifest,require_complete_direct_layout,DirectEscapeNotReady
from test_ic_inplace_direct_escape_20261208 import OUT,write,test_freeze_direct_contract as freeze
from test_ic_escape_scope_audit_20261208 import test_current_escape_scope as reconcile
from test_ic_inplace_initialization_fault_control_20261208 import test_original_preparation_fault_control as preparation_control


def test_direct_gate_and_preserved_evidence():
    freeze();reconcile();preparation_control()
    manifest=current_route_manifest()
    assert sum(c['total_sites'] for c in manifest['cases'])==141
    assert sum(c['direct_sites'] for c in manifest['cases'])==39
    assert not manifest['all_positions_verified']
    for d in (3,5):
        for D in (15,19,23):
            with pytest.raises(DirectEscapeNotReady,match='fallback routes are disabled'):
                require_complete_direct_layout(d,D)
    write(OUT/'direct_only_routes.json',manifest)
