# TCMS inherited contracts (plan-33 rev 6)

TCMS replaces only the construction of the grafted-side seam. Every earlier contract stays in force unchanged.

| Contract | Source | Where it is enforced for TCMS rows |
|---|---|---|
| frozen internal IC / S_act, byte preservation | R0, plan-21 | `_freeze`, `_ic_internal_packing_test::test_scope_preserved` (unchanged); `_four_geometry.py` not edited |
| signed g_c constants / record parity (sigma_k) carried separately from Code supports | plan-19 / 21 R1 | P's extension rows (`frame_rows(prior, ...)`) go to `realise`; the instrument decides the signed group exactly |
| fragment record preservation (record relation, not OBSERVABLE line identity) | user answer 2026-11-10 | pending until G6 (production contract), unchanged |
| honest operation label (XX / ZZ / XZ / ZX, original frame) | Q1–Q3 | `evaluate_design` names Pi from (BA, relabel); the independent original-frame group in `instrument_case` |
| four neighbours present, spectators preserved, no reset / move / re-preparation | Q1 / Q2 | common layout L_d (`_four_seam.select_layout`): one neighbour per side for all corners; flow adapter (alpha) spectator identity |
| common footprint (theta, theta_g) = (0, 0) for d3 and d5 | plan-28 rev 5 | `candidate_patch(d, c, 0, 0)` in `seam_domain`; R_d covers its realisation support |
| distance >= 15 (outer requirement only), exact static distances, merge window | R2 / R3 | `fg.static_distance`, `instrument_case(window=True)` |
| R14 hardware (unit-diagonal CX, no ancilla on data, no layer conflict, exact production flows) | R14 | `fg.realise` on the merged round |
| retry k0..6, async boundary state (actual flow space), P2 / P2-T, Phi / Psi | R6 / R7 | G2-pre adapter (`flow_space`, `boundary_snapshot`, `stitch`; fail-closed), production stage G6 |
| R/RX cumulative-active cost ledger, no comparison before certification | user answer 2026-11-09 | G7 (unchanged) |
| C_full | open user decision | unchanged (not decided by TCMS) |
| V7 / S11 / REG | not approved | not used |

**Fail-closed rule (P11).** Two independent full-flow paths are compared on the actual input:
1. stim `flow_generators`;
2. the own symbolic simulation.

If either path is unavailable on that input, or the two disagree, G2-pre and G2 stay blocked or pending. Toy oracles
(`adapter_controls`) validate the implementation only. They never replace this comparison.
