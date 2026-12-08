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
    # ── plan-16 (four-sided connection): exactly these three entries are added (R0) ──
    'merged_code_oriented': {
        'original_file': 'cultiv/_construction/_surface_finish_interface.py',
        'original_function': 'merged_code',
        'original_sha256': 'f275f00d42198a9db3e331170d6adb54b6848afa0658bb67dcfe837a32dca6d4',
        'replacement': 'cultiv._outer._four_interface.merged_code_oriented',
        'audit_item': 'R3',
        'reason': ('The draft merged code joins a standard rect P to the top neighbour only and rebuilds the tiles of the '
                   'merged region.  The fork adds the native branch for any side s (rho_s orientation): the kept tiles K of '
                   'P and N_s are unchanged, the facing slots are completed into the strip, new strip tiles follow the draft '
                   'region rule, and split restores the original P / N_s bytes.  Standard rect input with the top N_T must '
                   'reproduce the draft merged code byte for byte.'),
    },
    'four_production_symbolic_refs': {
        'original_file': 'cultiv/_outer/_contract.py',
        'original_function': 'build_production_symbolic',
        'original_sha256': 'aa64a70439e62f192aaae495fd599f28148b68f34a87e39ca1c3f63d19f58da4',
        'replacement': 'cultiv._outer._four_production.build',
        'audit_item': 'R4',
        'reason': ('The top-only symbolic tracker fork follows the draft builder (one neighbour, top seam).  The four-sided '
                   'production (G_pad, four neighbours from t0, direct seam or the basis-adaptation frame H1 / H2) needs the '
                   'same mirror / symbolic-reference contract on the new builder; inside [B_H1, B_H2) the CSS mirror runs in '
                   'the frame, outside it the unframed general Pauli group is checked by an independent stim flow.'),
    },
    'timemap_multi': {
        'original_file': 'cultiv/_construction/_surface_finish_interface.py',
        'original_function': 'TimeMap',
        'original_sha256': 'f275f00d42198a9db3e331170d6adb54b6848afa0658bb67dcfe837a32dca6d4',
        'replacement': 'cultiv._outer._four_timeline.TimeMapMulti',
        'audit_item': 'R6',
        'reason': ('The draft TimeMap tracks the single top neighbour.  The fork keeps one map per neighbour (data / ancilla, '
                   'completed rounds, layer phase, pending flags and records, accumulated waiting including failed attempts) '
                   'and the frame of P, at every boundary, without restarting or rounding a round.'),
    },
}
PLAN16_ENTRIES = ('merged_code_oriented', 'four_production_symbolic_refs', 'timemap_multi')
