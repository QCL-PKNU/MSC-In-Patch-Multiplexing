"""Forks registered during stage A of plan-08 (``_forks.py`` is byte-pinned while the legacy checks run; stage B
merges this registry into ``_forks.FORKS``).  Same schema: original file / function, original sha256 (must equal
the byte-frozen draft), reason, audit item, outer replacement."""

FORKS: dict[str, dict[str, str]] = {
    'winner_dimension_status_all': {
        'original_file': 'cultiv/_construction/_surface_finish_bundle.py',
        'original_function': 'winner_dimension_status',
        'original_sha256': 'd5c22445ff1eeb70d7b74b77bf21c588def80edf7085fca67c157ee2c2396ec8',
        'replacement': 'cultiv._outer._search.winner_dimension_status_all',
        'audit_item': 'A4',
        'reason': ('F12: the draft stops a (winner, dimension) unit at its first chain that is neither eliminated nor '
                   'certified, so later chains carry no C_pre / identity / instrument / D-glob / D-code evidence.  The fork '
                   'separates the winner verdict (derived exactly as the draft: the first decisive event in draft order) '
                   'from the enumeration (every chain of the unit is evaluated and recorded).'),
    },
    'timeline_check_scoped': {
        'original_file': 'cultiv/_construction/_surface_finish_circuit.py',
        'original_function': 'production_timeline_check',
        'original_sha256': 'e9e710fec991f2f2c84eddde3999016b912941e00cb5c79c51f70cc13973e1ba',
        'replacement': 'cultiv._outer._diagnosis.scoped_timeline_check',
        'audit_item': 'A3',
        'reason': ('A3 (d5 c2 / c3): without IF-3 the production event list ends at B_conv, but the draft model still appends '
                   'the merge wait and the N_T rounds completing in it, so the check fails although block counts, N_T '
                   'periodicity and every event up to B_conv agree.  The fork compares inside the production scope.'),
    },
    'production_block_layers': {
        'original_file': 'cultiv/_construction/_surface_finish_timeline.py',
        'original_function': 'stage_layer_counts',
        'original_sha256': 'd6039041a180836f653a53e0f519ab0856c14064f9323c95b6293c531417d86d',
        'replacement': 'cultiv._outer._diagnosis.production_block_layers',
        'audit_item': 'A3',
        'reason': ('A3: the timeline model counts block-stage layers with a LOCAL scheduler; where that differs from the '
                   'production compilation (diagnosed per cell by _diagnosis.diagnose) the model and every C_full window built '
                   'from it do not follow production.  The fork takes the per-stage layer counts from the production stream.'),
    },
    'production_symbolic_refs': {
        'original_file': 'cultiv/_construction/_surface_finish_circuit.py',
        'original_function': 'build_production',
        'original_sha256': 'e9e710fec991f2f2c84eddde3999016b912941e00cb5c79c51f70cc13973e1ba',
        'replacement': 'cultiv._outer._contract.build_production_symbolic',
        'audit_item': 'R2',
        'reason': ('R2 production contract: the draft tracker exposes neither its state at B_if nor the N_T logical, so the '
                   'B_if X / Z / Y and B_out O2 / O3 / O4 / O_Y correction contracts cannot be stated.  The fork keeps the '
                   'physical stream (byte-identical circuits, checked) and mirrors every tracker update into a second tracker '
                   'with a symbolic REF_NT (X_REFNT X_N, Z_REFNT Z_N bound to h_BX / h_BZ at t = 0) and B_if / B_out copies.'),
    },
}
