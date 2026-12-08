# Outer logical-patch connection (plan R0–R12): implementation state

This is the code and artifacts of the outer connection work. It is separate from the reviewed internal IC milestone and from the unaccepted outer draft (39 `*surface_finish*` files, byte-frozen, read-only imports).

Nothing here is an accepted physical result unless `_artifacts.status` derives it. The derived status is currently `full_goal_complete = false`.

## plan-33 rev 10 (A stage): implementation state (2026-11-14, KST from check directory names)

The independently reviewed plan-33 rev 10 (approved at plan level, 00:22 KST) implements the A stage. For the B stage
(D4), only the document `tcms_d4.md` exists: no code, no toy test and no judge connection.

**A1. Domain**
- Manifest `tcms_domain_manifest.json` (hand-declared).
- 18 placements (`CANDIDATES`); `LEVELS` D1–D3.
- Role one-hot over both site classes; R_d interior sites; rho production ancillas (ancilla only); D3 with two
  sub-rounds per ancilla.
- `manifest_domain` is a separate enumeration path. `coverage_problems` checks equality with `seam_domain` and the
  class-restricted conditions.

**A2. R-OB**
- `reach_set` (F_A^reach over Δ_max), `class_capture_certificate_v2` with its assumption checks, `obstruction_review`
  (four negatives).
- Generator: `test_obstruction_review`, writing `tcms_obstruction_review.json`.
- G-OB is reported as `pending_independent_review` at most. (2) needs Codex review.

**A3. Gate path**
- `tcms_round_circuit`: the adopted round is rebuilt and its digest checked.
- `tcms_program` and `verify_tcms_program`: two full-flow paths, fail-closed, alpha and beta.
- `window_correspondence`:
  - mechanism ledger W;
  - (a)–(c) structure;
  - C_map with F_j solved by GF(2) (minimum weight, then lexicographic);
  - 1:1 comparison of identity, probability, response, duplicates and shared randomness;
  - raw-flip diagnostic only.
- `case_ok` requires the three gate certificates for a TCMS row. Until the actual-instance program and window
  ledger exist, they are `pending` (fail-closed).

**A4. DAG**
- `_store.linked_footprint_entry` (generator `test_four_footprint`) binds the footprint to its four current corner
  digests.
- `footprint_parent_problems`, `REQUIRED_PARENTS` / `parent_problems`.
- `source_dag_audit` (generator `test_source_dag_audit`, writing `tcms_dag_audit.json`).
- The registry edits (`_provenance`, `_store`) are in every kind's closure. All earlier v2 records are therefore
  superseded, and the FINAL source must be regenerated once.

**A5.** `common_frame` compares the regular edge rows (D1 edges). d3 and d5 share one frame (E_c = identity).

**Code review fixes (2026-11-14 09:00–09:12 KST)**
- F42: D3 two sub-rounds survive localisation and the structural judge (`centre_load_problems`).
- F43: a design whose only open items are the actual-instance gate certificates is
  `candidate_pending_gate_certificates`. It gets no no-good. The actual-instance program / window assembly is
  still not implemented, so A3 is complete only for the generic tools and toys.
- F44: `verify_tcms_program` requires the logical contract and compares the logical instrument with the ideal one:
  exactly the target is measured and every commuting product is transmitted. Over-measurement is rejected.
- F45: the manifest is pinned in the source (`PINNED_DOMAIN_MANIFEST`), and `manifest_sha256` is recorded in the
  obstruction review.
- F46: the audit counts the required identities as current, ambiguous, stale or missing, and adds `four_frame`
  parents. Pre-audit and final R-DAG are reported separately; the current state is 0 / 0 / 10 / 78-10 = 68 missing,
  so `final_r_dag_pass=false`.
- F47: the M-A search state is saved atomically and resumed.
- F48: the window certificate keeps the full W / C_map ledgers, the record map and the digests, and the judge
  re-verifies them. Summary-only certificates are rejected.

## plan-33 rev 6 (TCMS, common layout L_d): implementation-39 state (2026-11-13, KST from check directory names)

The user's answer 「구현해.」 approved the §E bundle. Under it:
- the grafted sides go to TCMS (`_four_seam.py`);
- G_ext is a historical diagnostic (`gext_historical.md`);
- the five-kind store contract is in place: four_reservation, four_layout_candidate, four_interface_eval, four_layout, then four_interface (chain_ref `evaluation`, inputs (4) and (3));
- the paused d5 G_ext was stopped by the operator.

`_four_geometry.py` is unchanged, so the four_patch and footprint records keep their fingerprints.

**Implemented**
- **Flow adapter (G2-pre).** The complete flow space is computed by two independent paths: stim `flow_generators` and an own forward symbolic simulation with record variables. Completeness is checked as two items: the Choi Pauli part, and the record-only relations against the deterministic-measurement count. The adapter is fail-closed. It also provides `boundary_snapshot` and `stitch`, with (alpha) spectator identity. Toy oracles (validation only): 3 positives and 10 negatives.
- **L1 algebra.** `tcms_algebra` checks R-a / R-b against an independent decision: `code_check` and the 15-element span. The lemma is in `tcms_lemma.md`, a proposed lemma still to be reviewed.
- **TCMS synthesis.** Domain D1 / D2, with Z_new candidates S ⊆ W(a) and one operation per ancilla. Methods M-A0 (checkerboard seed), M-C (distance-order seed) and M-A (HiGHS MILP with lazy R-b superset cuts and exact no-goods). After the search come X-side localisation, the structural certificate, then `realise`, the static distance and the instrument (heavy).
- **Common frame, R_d, Res_s and the Res lemma.** Layout candidates `g{1,2}o{0,m1,p1}k{A,B}` sit beyond R_d. The joint selection consumes (3) lazily and is made once. Judge dispatch and entry switch: `seam_case` / `case_payload` / `representative` go to TCMS, and `case_entry` goes to `final_entry`.
- **M0** (`m0_witness`, generator `test_seam_witness`), diagnostic only.

**Finding (finite-domain certificate, not an impossibility)**
- The class-separation certificate (`class_capture_certificate`, proof in `tcms_lemma.md` §4) re-verifies on all eight grafted sides.
- It is absent on the six d3 regular negative controls (check 20261113-231619-175341).
- Consequence: no class-pure single-centre check family, i.e. the approved TCMS D1–D3, captures T on any grafted side. Z boundary-tile extensions do not help either.
- The d3 c0 W probe agrees: every candidate and level is domain_infeasible with a re-verified R-a dual witness (check 20261113-231328-651365).
- This is plan S14's "infeasible with witness" replan condition. Further progress needs a mixed-class (multi-ancilla) native check family. That family is outside the approved domain and is raised as an open question.
- The regular 24 sides, the store contract, the adapter and the production / packing stages are unaffected.

## plan-16 (four-sided connection): M0 state (2026-11-10)

The scope is now the four-sided connection (plan-16). Every record written before it — the top-only v2 records, plus the legacy archive — is **historical**. These records are hidden from the current view and are read only through `_store.get_historical`, which verifies each one and marks it `historical=True`. Four-sided judgement paths refuse such records (`_store.require_four_evidence`). The exact `_outer` bytes that produced the historical records are pinned in `code/.outer_locks/v2/top_only_source_pin.json`.

- **Noisy projection (R1).** `_noisy_projection.py` builds a canonical form. Record references become producer ids, a correlated chain is one unit, SHIFT_COORDS are absolute, and each TICK block is ordered as the lexicographically smallest topological order of its dependency DAG. `_freeze.prefix_projection(noiseless=False)` uses it.
- **block26 atom7 diagnosis** (all 8 cells × 4 ICs, k = 0, current circuits):
  - The block26 atom7 difference is a serialisation difference (a).
  - With the OBSERVABLE_INCLUDE annotations removed, the canonical forms are identical: gates, noise, measurement noise, detectors with coordinates and producers.
  - The only remaining difference: the production prefix does not emit the sampler's per-IC open-fragment observable annotations.
  - This is counted as a mismatch until the comparison rule for these annotations is decided (open question).
- **Open-fragment record preservation (plan-19 R1, S1b).** Following the user answer of 2026-11-10 (compare by record preservation), the open-fragment lines leave the literal comparison, and `_noisy_projection` checks the recorded relation instead:
  - **reference relation:** (1 → L_i ⊕ rec F_i, b_ref). b_ref is derived exactly on the frozen sampler prefix, never assumed.
  - **(1) physical preservation:** exact on the production prefix of every retry stream; has_flow and a two-seed Tableau are cross-checks.
  - **(3) mapping:** the producer-id map μ_k is complete and injective, stays inside the successful attempt, and inside the IC support.
  - **(d) record equivalence:** a different fragment record set is accepted only within the detector span.
  - **(2) contract reflection** (`contract_reflection`): B_open input generators with verified signed prefix relations, the interval relation on [test-only generator MPP + body], substitution, then an end-to-end exact flow.
  - Toy controls: positives p1–p5 (p5: SWAP on the code Z0Z1 = +1) and negatives n1–n17.
  - On actual cells, (2) needs the four production tracker (S7). Until then it is `pending_contract` and R1 stays failing.
  - Actual-cell results (2026-11-10, 8 cells × 4 ICs × k = 0..6):
    - The literal canonical comparison without the fragment lines is equal in every cell.
    - d3 (all four cells): b_ref is derived exactly, (1) holds exactly with has_flow and Tableau agreeing, and (3) is complete.
    - **d5: there is no reference relation.** Backward propagation of Y_L ⊕ rec F (L from `ic_output_logicals`, uniform Y on 19 qubits; F = 20 records) stops at an RX reset of an L-support data qubit inside the IC (IC0 qubit 50 at 5+3j; IC1 464, IC2 348, IC3 164).
    - The d5 fragment therefore fixes a different Pauli at B_open (most likely Y_L times stabilizers whose signs sit in last-round tile records).
    - A detector-span completion cannot repair this, because detectors are deterministic in the noiseless prefix.
    - **Resolved by plan-20 S1c (provenance).** The reference relation is now taken from the sampler's compiled E2E circuit (`fragment_flow_provenance`):
      - Exact backward propagation of the suffix records of the same observable gives the boundary Pauli P_cut at the split.
      - A_true = (1 → P_cut ⊕ rec F) holds exactly in every IC of d3 and d5.
      - d5: P_cut is a 9-qubit mixed X/Y/Z Pauli inside the L support. The uniform-Y label of `ic_output_logicals` is not the compiled boundary relation. Classification: (i) representative mismatch.
      - d3: P_cut differs from Y_L by a record-free deterministic stabilizer (equivalent relation).
      - The earlier stabilizer-multiplication repair was withdrawn: valid signed relations never change validity (control n18). Control n19 rejects an eigenvalue assumed from a label.
    - **Compiler Flow provenance (review F23, `chunk_flow_provenance`).** The observable flow of the IC chunks that `make_end2end_cultivation_circuit` compiles is composed chunk by chunk: t_s, P_start, start/end per chunk, sign, measurement indices, record offsets, o2i.
      - (E_chunk, F_chunk) holds exactly. For d5 this is uniform Y on 19 qubits with 10 records and b = 0; for d3 it uses 4 records.
      - (P_cut, F_true) holds exactly as well.
      - The two relations are connected by an exact signed stabilizer relation.
      - The extra compiled records (d5: 10, d3: 1) all come from the last IC chunks.
      - So call-062 paired the chunk-level Pauli Y_L with the compiled records F_true. That mixed-source pairing was the defect (iv). Both consistent pairs are valid, and the reference uses (P_cut, F_true), which matches the merged-prefix fragment lines.
      - The validator rejects a missing chunk, a changed observable index and dropped suffix records.
      - Metric: `outer_fragment_reference_provenance_mismatch_count`.
      - The full vectors are stored (per-chunk start/end PauliMaps, measurement indices and start layers; F_chunk, F_true and the difference; a provenance digest).
      - The compiled chunk Flows are unsigned (sign None), so the exact evaluation is the only sign source, and a claimed sign is checked against it.
      - The whole compiled observable (prefix fragment + suffix records) is deterministic on the full circuit.
      - Negatives rejected by the validator itself: chunk omitted, o2i changed, suffix records dropped, claimed sign flipped.
- **S2 tools (toy level, 2026-11-10).**
  - `_four_frame.py`: the BA frame. The frame group is CSS inside [B_H1, B_H2). `unframe` applies H on P∪R_P with exact signs. `verify_group` checks the result by exact flows, with has_flow and Tableau cross-checks. The toy (H1, frame merge Z_P Z_N, H2) gives the mixed reference relation (−1)^m X_RP Z_RN, and 10 negative controls are rejected.
  - `_four_timeline.py`: the `timemap_multi` fork. One TimeMap per neighbour, with offsets, failed-attempt waiting and P's frame at every boundary; acceptance windows start at B_prep. Negative controls are rejected.
  - `_four_interface.py`: the `merged_code_oriented` fork.
    - Native seam: K kept, only band tiles added; built via ρ_s, plus an independent direct construction in physical coordinates.
    - Toy (standard rect P), all passing:
      - byte-identical to the draft `merged_code` on matched input;
      - ρ_s and direct constructions agree on all four sides;
      - k = 1 and commuting tiles with the per-side band colouring (E/W need the other colouring, because a 90° rotation flips the checkerboard parity);
      - split restores P and N.
    - Negatives detected: K interior tile changed, seam tile deleted, rebuilt band.
  - `_four_geometry.py`: the side/slot table of every grafted W_c (+ signed extra generators = S_act).
    - S_act has k = 1 and commuting tiles in all 8 cells.
    - In d5 the measured tiles alone give k = 2. The one tracking-only signed generator is needed, and G_pad must keep it in its signed span.
    - β_s^P (N, S, E, W):

      | corner | N | S | E | W |
      |---|---|---|---|---|
      | c0 | X | X | Z | – |
      | c1, c2 | – | Z | X | X |
      | c3 | Z | – | X | X |

      The same in d3 and d5. "–" means no 2-body slot on that side (the grafted boundary).
  - **G_pad (`_four_geometry.g_pad`, 2026-11-10 18:40).**
    - Construction:
      - Strips run over the actual edge row of each padded side. A corner block appears only between two padded sides. The grafted side (β = None) is never padded.
      - Boundary tiles (centre beyond the edge) are completed outward in their own basis.
      - The other new cells get bulk-colouring tiles; the new outer edges get β_s slots.
      - A strip end against an unpadded side continues that side's type. A strip end against the grafted side is chosen from {none, X, Z}, first valid, recorded.
      - New qubits are reset in β_s; corner blocks follow GROW_E.
      - Tracking-only signed generators and the original logicals are extended through new qubits reset in their own basis (GF(2) solve).
    - `g_pad` itself checks support, commutation, k = 1 and the logical pair only. It returns the reset layer and the extension map (input generator → output generator, added qubits with reset basis; kept tiles map to themselves).
    - **Signed span (review F29, 2026-11-10 19:45).** `validate(d, c, s_act, gp)` joins the map with the signed producer relations:
      - W_c tiles: the compiled Escape (`escape_body`) with the compiler's open-flow records; b is derived exactly, because compiler flows are unsigned.
      - g_c: the H_esc prefix circuit with the existing b and records.
      - Every changed relation (1 → (−1)^b output, records) is decided exactly: backward propagation through the appended reset layer, then the exact sign bit of the input on its producer.
      - It also recomputes the reset layer (once per new qubit, never on S_act data), the padding rectangle, the strip basis rule, coverage of every S_act generator, unchanged kept tiles, and k = 1.
      - Negatives that must be rejected: g_c b flipped, g_c omitted, internal change, double initialisation, strip basis, padding boundary, a dropped record, swapped records.
    - Checks per corner candidate (`corner_candidate`):
      - ⓪ construction + `validate`
      - ① k = 1
      - ② occupancy (`resource_violations`)
      - ③ identity (`identity_certificate`)
      - ④ C_pre from `H_conv@B_prep` (S_act prep harness → reset layer → r rounds, r ∈ {2, 15}; `pw.evaluate(both_endpoints=True)`)
      - ⑤ static exact distance (graphlike BFS; for a non-graphlike type, MILP with a proven optimum, cross-checked against the BFS on graphlike candidates)
    - Results (θ ∈ {0, 1, 2} on the pure sides, all 8 corners): all 24 candidates are constructed.
      - d3: exact dX/dZ = 17/16 (θ = 1) and 17–19/17 (θ = 2).
      - d5: exact dZ = 16 (θ = 1) and 17 (θ = 2). dX is `upper_bound_only` already for the unpadded W_c: the graphlike BFS does not certify the grafted colour-code region, so check ⑤ counts d5 as a shortfall.
    - Exact static distance methods (2026-11-10 20:00): graphlike BFS, the T-join split (`split_distance`, exact when few qubits lie in > 2 checks) and HiGHS MILP with a proven optimum (`milp_distance`). The three agree on d3 (17 / 16). d5 c0 θ = 1: the split is unresolved (30 non-graphlike qubits), and the MILP proves dX = 17.
    - Stored records: `_four_run_test.py::test_four_patch[d-c]` writes the corner record and `test_four_footprint[d]` the common footprint. `test_four_patch_records` judges them (`patch_problems`).
  - **S4 seams (`_four_interface`, 2026-11-10 20:20).**
    - β_s^N comes from the majority of the corner side tables (tie → c0). d3: N X, S Z, E X, W X.
    - Each (d, c, s) case enumerates a finite family: lateral offset, strip span (`overlap`, `p_row`, `keep_outside`), neighbour colouring, gap ∈ {1, 2}, band.
    - The work frame rotates side s to the top and relabels X ↔ Z when the facing type is Z, so the existing ZZ instrument tooling applies. BA additionally uses P^H.
    - Checks: D1 (k = 1, commuting, exactly one logical product in the seam span), Π named in the original frame, P1, ρ_s = direct, K / split, and the signed instrument with exact observables, m relation and split correction.
    - The independent original-frame group check (`_four_frame.independent_group`) prepares P in the original frame, puts H on the P data at B_H1 / B_H2, and decides `unframe`d generators exactly. BA negatives must be rejected: H1 missing, H2 missing, R_P frame missing, unframe sign error.
    - First results at uniform θ = 1:
      - d3 c0 N (direct), c0 S (BA), c1 E (direct) and c1 W pass.
      - c0 E and c1 S: P's facing row is 17 wide (both lateral sides padded) against the 15-wide neighbour. One concave-notch pair anticommutes for every member of the family.
    - θ vectors (`theta_vectors`, approved objective order: fewest added rows first):
      - In d3 every 0/1 vector with at most one padded lateral side per facing side gives D1 / P1 on all three non-grafted sides.
      - Both lateral sides padded leaves two seams. The θ = 2 vectors tried leave none.
    - **Tentative representative choice: θ = 0** (S_act itself; static 15 / 15 exact). All six non-grafted d3 cases pass every check:

      | case | map | Π (original frame) |
      |---|---|---|
      | c0 N | direct | Z_P Z_N |
      | c0 S | BA | Z_P X_N |
      | c0 E | BA | X_P Z_N |
      | c1 S | direct | X_P X_N |
      | c1 E | direct | Z_P Z_N |
      | c1 W | direct | Z_P Z_N |

      The checks are D1, P1 = 15, ρ_s = direct, K / split, the signed instrument (15 merge rounds, r_end 2), the independent original-frame group and the BA negatives. The merge-window distances are exactly 15 for all four observables (≥ 15).
      - With θ (S1, E1) / (S1, W1) the same six cases also pass (merge windows 15–16).
    - The grafted sides (d3 c0 W, c1 N; one side per corner, 8 of the 32 cases) are neither direct nor BA:
      - the outermost data carry half-integer graft keys (protruding 0.5 in d3, 1.0 in d5);
      - no unit-edge ancilla can measure a tile that mixes integer and half-integer keys;
      - the native band lives on the integer lattice.
      - This was raised as a question in call-073. The user chose native continuation, and plan-21 replaced the conclusion; see below.
  - **plan-21 (2026-11-11, user answer: keep the native goal; review and repair the exclusions and the irregular-boundary implementation first).**
    - **D2 hardware realisation (`realisation`, 01:51–01:57).**
      - One G_pad round is built as a gate circuit:
        - unchanged W_c tiles: the actual production round `code3_round_chunk`;
        - changed / new tiles: a unit-diagonal centre-ancilla primitive, or a closure extension (a unit-edge CX from a production pair ancilla, inserted after one of its operations; every flow of the pair re-checked exactly);
        - the pair of a removed changed tile is dropped together with its partners.
      - Checks:
        - edges are unit diagonals or `winner_round_edges` (no whitelisted edges);
        - no qubit is used twice in one layer;
        - no ancilla sits on G_pad data;
        - every kept production flow holds exactly with its sign;
        - every primitive passes measure / prepare / non-destructive flows;
        - logicals are preserved and every tile is realised.
      - θ = 0 (the actual production round) passes at all 8 corners (451 / 456 flows). θ = 1 also passes everywhere.
      - Negatives that must be rejected: artificial edge, missing closure gate, ancilla on data, layer conflict, CX direction, sign error.
      - The old centre-ancilla `occupancy` (which failed even at θ = 0) was an adapter defect. It is kept as a diagnostic only, and check ② is now `realisation`.
    - **D3.** `common_footprint` evaluates every corner × θ (no early stop).
    - **D1 (`boundary_classification`, 02:00).**
      - Classification uses the regular integer edge row (the outermost integer row holding at least half of the longest row; d5 grafts own a few integer qubits beyond it), the graft data and tiles beyond it, the logical along the outer layer (GF(2)) and K.
      - Every grafted side gets a single β that agrees with (c). For example, d3 c0 W: Z slots with an X logical along the side.
    - **D4 (`pad_grafted`, `grafted_candidate`, 02:05–02:31).**
      - The strip starts at the first integer row beyond the maximal protrusion. Production ancilla positions stay empty, and no cell is centred on a graft qubit or a production ancilla.
      - Region rule with the bulk colouring.
      - Boundary tiles (regular slots and graft tiles) are completed by GF(2). Candidates are tried in realisability order: unit-adjacent to the centre, then to a pair ancilla, then the neighbourhood. Completion order is a family parameter.
      - Strip qubits left without both X and Z tiles are pruned.
      - Adaptive retry: an unrealisable strip qubit becomes a hole.
      - Results: all 8 grafted sides have an accepted θ_g = 1 member (signed `validate` 0, realisation ok, static 15 / 15 exact; the d5 dX is from the MILP).
      - θ_g = 2 and 3 fail at construction (finite family). d3 leaves the graft bump uncompleted: holes at (−1,0..5), strip at v = 6..14. The d5 strips shrink to the qubits completing the bump.
      - **Whether these sides can be seamed is decided in S4'. These records are not seam certificates.**
      - Negatives that must be rejected: β relabelled, guard removed without completion, graft qubit as a tile centre, D1 conflict.
    - **S4' grafted seams (`grafted_seam_case`, `merge_grafted`, 02:36–02:50).**
      - The early `construction_invalid` of `seam_case` is replaced by enumeration.
      - BA uses the production round conjugated by H (`_chunk_view(h=True)`: the same edges, CX reversed, R ↔ RX, M ↔ MX).
      - Family: offset × neighbour colouring × gap × band per cell row × completion order (144 members), with adaptive holes. N keeps its facing slots above holes.
      - d3 c0 W and d3 c1 N (both BA, β^P = Z, β^N = X): **finite-family failure.**
        - On the θ = 0 P, no member constructs. The graft tile at (−1, 2) has no completion. With holes the best member commutes but has k = 2, i.e. the strip no longer joins the patches.
        - On the θ_g = 1 padded P, D1 gives `classification_conflict`: the bump left as holes means no full logical runs along the outer layer.
      - Next family members (within the approved closure extension): several CX insertions for one strip qubit chosen jointly. The six non-grafted d3 cases are unchanged (all pass).
    - **Review F30–F33 (2026-11-11 06:33–06:55).**
      - F30: the regular-side seam now realises its merge round with the D2 model, and `case_ok` requires it.
        - The P tiles the merge removes have no extension row, so their production measurement is dropped with its pair; partners are re-measured by primitives.
        - The P frame is BA ⊕ relabel.
        - All six non-grafted d3 cases pass: 437 production flows reproduced, 247 primitives, no bad edge, no layer conflict.
        - Negatives that must be rejected: artificial edge, missing closure gate.
      - F31: candidates are (θ, θ_g) in objective order (`candidate_keys`, `candidate_patch`).
        - The footprint is the bounding box of the actual realised support (data with protrusion and strips, production / extension / primitive ancillas; `footprint`, `footprint_problems`).
        - The common footprint compares corner-independent extents and counts (`fp_signature`).
        - A data-rect footprint, or one dropping the grafted side, is rejected (`test_footprint_support`).
      - F32: `representative` seams every side on the same patch with the same extension rows. The input-patch digest is checked.
      - F33: `footprint_node` stores the footprint for a θ = 0 selection.
      - F34 (13:00–13:06):
        - A grafted row is accepted only with its own structural certificate (`grafted_structure`: K kept, seam complete, split restored). A regular row must carry the regular certificates and no grafted one.
        - The judge recomputes the construction kind from the S_act D1 (`construction_kind`), and rebuilds a grafted seam from its stored member to compare the certificate.
        - Forged or dropped flags and K / seam / split tampering are rejected (`test_case_acceptance_negatives`).
      - A completion stage with radius 2 was added to `merge_grafted`. d3 grafted seams still construct 0 of 144 (best k = 2).
      - D1 (c) now also counts the per-lateral outermost data as the outer layer. The θ_g = 1 padded grafted sides still have no logical along their outer layer (slots Z, along []), so their seams stay a recorded D1 conflict.
    - **plan-24 G_ext (native candidate expansion; CSS, R14, four neighbours and 32 cases unchanged; 2026-11-11).**
      - E1 (`e1_solutions`): each boundary tile's completion is an affine GF(2) space (`e1_tile_space`); tiles are combined by backtracking under β consistency. Prunes are only `E1-unsolvable` and `E1-beta-conflict`; more than `limit` solutions is a truncation (→ `unresolved`). A toy oracle with the full non-linear check gives the same sets (4/4, 16/16).
      - E2/E3 (`search_space`, `schedule_search`, `realisation_search`): σ = (pair-ancilla subset of size 1–2, CX direction by basis, absolute slot) per (extended tile, added qubit). Pruning only by K1 (layer conflict), K2 (missing reset) and K3 (flow closed in its backward light cone). Partial failures are diagnostics only; acceptance is on complete schedules. The manifest (domain sizes, prunes per rule with pruned weight, K3 evidence, coverage digest) is checked by `check_manifest`.
      - E4 strip offset Δ ∈ {0, −1, +1} and lateral ∈ {neighbour, p_edge, union}; E5 gap, colouring, band and offset (`gext_modes`).
      - `gext_case` evaluates lazily: (a) k = 1 and commuting, (b) `grafted_structure`, D1, complete realisation search, P1 ≥ 15 exact, instrument with merge window. The first passing member is adopted with its member tuple (mode, E1 solution, σ). Status is `finite_family_failure` only when every mode and solution was explored without truncation or budget overflow; otherwise `unresolved`.
      - `gext_reconstruct` rebuilds M, the structural certificate and the round digest from the tuple alone; a tampered solution or mode does not reproduce them (`test_gext_tuple_reconstruction`).
      - Negatives that must be rejected (`test_gext_negatives`): β conflict, missing reset, pair layer overlap, multi-CX artificial edge, multi-CX parity, graft-centred connection cell, Δ = −1 overlap.
    - **Review F35–F37 and the tests-23 diagnosis (2026-11-12).**
      - tests-23: all 8 grafted sides were `unresolved` at the member budget 2000 with ok_a = 0.
      - Mode-level (a) (`fixed_noncommuting`): E1 only adds qubits to the boundary tiles, so an anticommuting pair inside the fixed set (P kept, N kept, band) fails (a) for every member of the mode. This is decided once per mode, exactly. In d3 c0 W, 447 of the first 460 modes fail this way (band–band, band–N, band–P).
      - One tile per centre: G_ext band cells now skip the centres of P tiles (kept or completed by E1) and of kept N tiles, the same region rule as `pad_grafted_once`. Before this, a band tile could sit at the centre of a P boundary tile.
      - E4 adaptive holes (`gext_construct(adaptive=True)`, the rule of `pad_grafted`): a strip qubit that no band tile and no E1 completion within the radius can put in both an X and a Z tile is uncovered in every member. Such a member fails (b) and leaves a free qubit. That qubit becomes a hole, and the mode is rebuilt deterministically (at most 12 rounds; holes recorded and reproduced by the reconstruction).
      - Class (a) by rank (`class_k`): once the fixed set commutes, every E1 class commutes, so (a) is k = n − rank = 1. The full `code_check` is still run for k = 1 classes, and any disagreement is counted and makes the case `unresolved`. Budgets: 200000 classes, 2000 variants, 20000 schedule nodes per member.
      - Group classes (`e1_classes`, `e1_variants`): each tile's kernel is split into W (its Pauli lies in span(fixed); adding it keeps the group) and a complement. (a), D1 and the static distances are decided once per class. Only passing classes are expanded into their β-consistent variants for the structure check and the realisation. Toy: the variants of all classes equal the solution set, and every variant generates its class's group (2 classes / 4 solutions in the fixed-span toy).
      - F35 ρ: one variable per connection cell (a primitive on a production ancilla). The value is (anchor, sub-layer 1..K_max with K_max = number of cells, reset or none). The greedy position is the first value. Slots are `j` (σ) or `(j, s)` (ρ). The built circuit re-indexes the production record map and the primitive records (`scheduled_rc`). K2 is decided by the ρ value alone: a production ancilla re-used after its measurement without its own reset.
      - F36 manifest: every prune is stored (rule, prefix, flow), together with every leaf. `check_manifest` uses the actual domains, re-derives each prune, checks that the branches are prefix-free, recomputes the pruned weight, the coverage and the coverage digest, and compares the stated counts with the evidence. Search stopped at the first acceptance is allowed only for an `accepted` claim. Negatives: open-cone K3, out-of-list prune, forged coverage, dropped evidence, counts without evidence, forged domain sizes, forged digest, K1 relabelled as K3.
      - F36 resume: `gext_case(checkpoint_dir=...)` saves the progress atomically after every mode (temporary file, fsync, rename) under a writer lock. A call with the same key resumes after the last finished mode. A corrupt checkpoint is ignored, and a held lock refuses a second writer (`test_gext_checkpoint_resume`).
      - **(Superseded: computed before the two V1 defects were fixed; the c3 S rows and the rank-only k distributions are void, see plan-26 below.)** **All 8 grafted sides on the θ = 0 patch (01:39–01:54 KST, `test_gext_case_d3`, `_d3_c23`, `_d5`, `_d5_c23`).** Every mode was visited. There was no truncation, no budget overflow and no rank/full-check disagreement. No class has k = 1, so every side ends as `finite_family_failure` of the G_ext family (never an impossibility).

        | side | modes | invalid | fixed set not commuting | E1 unsolvable | classes | k of the classes |
        |---|---|---|---|---|---|---|
        | d3 c0 W, c1 N, c2 N (each) | 1296 | 384 | 816 | 0 | 1384 | 3: 1344, 2: 40 |
        | d3 c3 S | 1296 | 384 | 912 | 0 | 0 | – |
        | d5 c0 W, c1 N (each) | 2592 | 544 | 1820 | 28 | 6144 | 3: 5568, 2: 576 |
        | d5 c2 N | 2592 | 544 | 1876 | 28 | 2560 | 3: 1984, 2: 576 |
        | d5 c3 S | 2592 | 672 | 1826 | 24 | 3168 | 4: 2048, 5: 1024, 3: 80, 2: 16 |

        The D1 classification of d3 c0 W shows a mixed boundary: slots Z, but an X graft tile centred at (−0.5, 1.5) and a production ancilla beyond the edge at (−1, 2).
      - **Every candidate patch of d3 c0 (01:41–01:50 KST, `test_gext_candidates_d3c0`).** The four constructing candidates (θ/θ_g = 0/0, 1/0, 0/1, 2/0) all end as `finite_family_failure`:

        | θ/θ_g | classes | k = 2 | k = 3 |
        |---|---|---|---|
        | 0/0 | 1384 | 40 | 1344 |
        | 1/0 | 4120 | 24 | 4096 |
        | 0/1 | 56 | 48 | 8 |
        | 2/0 | 2584 | 24 | 2560 |

        The closest members keep a 15-site strip row with full X/Z cover and no adaptive hole, yet have k = 2: P and N are not joined into one logical qubit. (In 0/0 the closest is Δ = +1, gap 2, whose second row lies on N's data and is listed as holes.) The other 8 candidates already fail at the grafted padding (`grafted_finite_family_failure`).
    - **plan-26 (2026-11-12): completing plan-24 / F35-F36 and an independent review of the G_ext verdict.**
      - S3a (F35):
        - σ centre-primitive values are part of the domain. They are statically excluded for extended tiles, which are by definition changed tiles failing the centre-primitive edge rule; candidates, allowed values and exclusion reasons are recorded.
        - ρ chooses its ancilla among the kept production ancillas with unit-diagonal edges to every cell qubit; the others are excluded and counted. Primitive rows and K2 use the chosen ancilla.
        - `test_realisation_search_rho_real`: the actual d3 c0 θ = 0 round has no ρ cell, so the check uses the minimal production-chunk configuration (two patch tiles centred on kept production ancillas).
          - Each cell's domain is 8 (2 ancillas × 2 sub-layers × reset/none).
          - The pruned search accepts exactly the 12 digests of the exhaustive one; K2 pruned 20 branches; the greedy-position leaf is accepted.
          - Negatives: a non-unit ρ ancilla and an artificial-edge centre primitive are rejected.
      - S3b (F36):
        - `schedule_search(resume=…)` continues a truncated manifest at its resume prefix without re-counting the decided ancestors.
        - `gext_case` resumes at mode, (mode, class, variant) or inside a variant's schedule search (pending manifest). An adopted search is stored and returned as such.
        - Checkpoint keys exclude the budgets. Budget stops are kept apart from genuine `unresolved` states. Member manifests are not truncated.
        - `test_gext_resume_midway`: the toy schedule space truncated at every one of its 16 budgets and resumed equals the single run; on regular d3 c0 N, class-budget and member-budget stops resumed equal the single run.
      - S3c (F37): `test_gext_call_graph` asserts at run time that `case_payload`, `seam_case` and `representative` route the grafted side to `gext_case`, and that `corner_candidate` and `grafted_candidate` realise through `realise`.
      - S3d (review V1–V8, `gext_review`, `v1_regular`, `logical_quotient`, `review_verdict`; generator nodes `test_gext_review_d3/d5` → `code/docs/outer/gext_review_d<d>.json`):
        - V1: G_ext on regular sides must contain a k = 1 structural member and a member with the native seam's stabiliser group.
        - V2: `code_check` on every minimal-k class of each mode plus a deterministic sample of at most 64.
        - V3: commuting, noncommuting and β-zero classes are counted separately; noncommuting classes never enter the k distribution.
        - V4: applied gives the logical quotient beyond P's logical pair, with representatives and their regions; not_applicable gives the mode reason table, linked to V3/V5/V6/V7.
        - V5: fixed-set pairs are recomputed, no E1 tile may be involved, and the cause qubits are checked against the approved adaptive-hole rule.
        - V6: the invalid reasons and the band rule are checked against the native seam.
        - V7: the unreduced pipeline (no holes, no fixed shortcut, every E1 solution, full check) is compared with the reduced one, one mode per reason.
        - V8: group equality of a class's variants.
        - The gate (S3f) asks the user only when V1 passes, there is no defect, and all 8 sides are verified family failures.
      - **V1 found two constructor defects (2026-11-12 03:43–04:01 KST); both are fixed.** All results before the fix that involve an S or E side, or a Z-facing boundary, are void; this includes the earlier "all 8 grafted sides fail" tables.
        - `neighbour_at` used the physical lateral range as the top-frame u range. On S (u = −x) and E (u = −y) the axis is reversed, so the neighbour sat beside P, displaced by its own width. Both lateral ends are now mapped.
        - The weight-2 face rule of the band is stated in the native seam's work frame (facing boundary X: an edge across the seam is Z). G_ext applied it in the physical frame without the swap, so every face tile of a Z-facing side was dropped (e.g. native X (−0.5, −0.5) on d3 c0 S).
        - Regression checks: `test_neighbour_at_orientation` (4 sides × 2 bases × 2 colourings × 3 ranges); `test_gext_v1_regular_d3` (V1 passes on all six regular sides after the fix, 03:59–04:01).
      - **d3 review after the fixes (04:02–04:41 KST, `test_gext_review_d3` → `gext_review_d3.json`).** V1 passes on all 6 regular sides. All 4 grafted sides (c0 W, c1 N, c2 N, c3 S) are `verified_family_failure` with no gate problem:
        - V2, V3, V6, V7, V8 pass; V5 is `family_limit`; V4 is `applied`.
        - Each side: 1296 modes = 384 invalid + 816 fixed-set noncommuting + 96 with classes. Their 1384 classes are 896 noncommuting and 488 commuting (k = 3: 448, k = 2: 40). β-consistent k > 1 classes: 448; β-zero: 40.
        - V4 (c0 W): the minimal-k member (k = 2) has exactly one logical qubit beyond P's pair. Its small representatives are weight-15/16 diagonal strings mostly inside N (beyond radius 2: 27 qubits), i.e. N's logical stays independent and the strip does not measure the product.
        - The same picture holds on every constructing candidate patch of d3 c0 (θ/θ_g = 0/0, 1/0, 0/1, 2/0; 04:08–04:17) and on the θ_g = 1 padded c0 W / c1 N (04:17–04:23).
      - **d5 review after the fixes (04:07–05:16 KST, `test_gext_review_d5` → `gext_review_d5.json`).** All 4 grafted sides are `verified_family_failure` with no gate problem: V2, V3, V6, V7, V8 pass; V5 is `family_limit`; V4 is `applied`.
        - c0 W and c1 N (each): 2592 modes = 544 invalid + 1820 fixed-set noncommuting + 28 E1-unsolvable + 200 with classes. Their 6144 classes are 5106 noncommuting and 1038 commuting; β-consistent k > 1: 982, β-zero: 56.
        - c2 N: 2560 classes, 2194 noncommuting and 366 commuting (all β-consistent, k > 1).
        - c3 S: 3664 classes, 2912 noncommuting and 752 commuting.
        - V4 on every side: the minimal k is 2, with exactly one logical qubit beyond P's pair. Its representatives lie mostly beyond radius 2 inside N (24–27 support qubits), plus 3–5 near production-ancilla holes and 1–2 at the strip's lateral ends.
      - **plan-27 (2026-11-12, after call-094: none of the S11 options approved; the question stays open).**
        - Scope of the verdict: every verdict is a diagnosis of the current candidate family. Each side's record lists its evaluated patch set (every constructing (θ, θ_g) candidate searched by the resumable G_ext), its non-constructible candidates and its unevaluated candidates (`evaluated_patches`).
        - V4 is a diagnosis of the minimal-k member of that family, not a statement about every conceivable patch.
        - Each review record also stores its input fingerprints: four_interface source, S_act digests, production chunk, neighbour bases and size. A record with another source fingerprint is not current.
        - The review pack `gext_review_pack.md` gives (a)-(h) with file:line references computed from the source and the numbers extracted from the stored records; `test_gext_review_pack` checks it.
        - V1-V8 are an internal review by the implementer; the independent Codex code_review is the approval step.
      - **S3f gate (05:17 KST).** V1 passes (6/6 regular d3 sides), there is no defect, and all 8 grafted sides are verified family failures. Per plan-26, the S11 scope question went to the user (call-094). None of its options was approved; the question stays open until the independent code_review and the remaining checks of plan-27 are done. No new family is implemented before an answer. S2f, S5 and the steps after them stay blocked.
      - F37: `realise` is the realisation of every candidate path (padding candidates, grafted padding with adaptive holes, regular seams, the footprint judge). A greedy failure goes to the complete search. An `unresolved` search propagates as `unresolved` (`grafted_unresolved`), never as a failure. The plan-21 grafted family (`use_gext=False`) is kept only as a historical diagnostic.
      - **plan-28 (2026-11-12, technical restart after the controlled stop of call-097; no S11 option approved).** The plan-27 "8 sides verified_family_failure" verdicts (source fingerprints db2d3f8cd5…, ab53efa0c4…, 6fdfa03403…) are **not current and void as evidence**: their V7 counted skipped comparisons (`agree=None`, more than 4096 unreduced solutions; d5 c0/W mode 6, c1/N mode 11, c2/N mode 0) as pass, the gate refused only `defect`, the E1 class list was cut at 4096 (d5 c0 W expanded patch 16e9ec3c: `e1_truncated=192`, unresolved), and only the θ = 0 patch was reviewed. Their bytes are kept (archive under `code/.outer_locks/gext_review_archive/`, append-only `index.json`, `non_current`).
        - D1 V7 per reason category (`v7_review`, `v7_status`): one comparable mode per category (V7_LIMIT 4096); skipped modes recorded; a category without one is `not_evaluated` → V7 `incomplete` (never pass). A sample sanity check, not a proof.
        - D2 gate (`review_verdict`): allowed item states, substantive linked states, a V7-linked reason needs its own category compared; open searches (budget stop, truncated E1, rank disagreement, unresolved realisation, illegal / missing E1 manifest) are `unresolved`.
        - D3 / D4 E1 classes (`e1_class_stream`, `check_e1_manifest`): every class enumerated lazily (anticommuting-prefix pruning, interval manifest covering [0, total)), independently re-verified, stored content-addressed under `code/.outer_locks/gext/e1/`; node budgets stop inside a mode and resume at the next class number.
        - F2 padding (`realise` in units with saved truncated manifests; `padding_status`; `grafted_member` evaluates both declared `GRAFT_ORDERS`): `construction_rejected` / `padding_family_failure` / `padding_unresolved` / `padding_unverified` (retry limit) — only the first two are decisive.
        - F4 footprint (`select_footprint`): `selection`, `construction_certified` (own checks only, no new condition) and `minimality` (`established` / `undetermined`) are separate fields; per side `side_verdict` over every candidate patch with its own review (D5).
        - Generation on the plan-28 source (2026-11-12 KST): `four_patch` d3 c0–c3 (08:17–08:34) and d5 c0–c2 (08:34–09:04) regenerated; d5 c3 did not finish in two 2-hour windows (09:04–10:34, 11:58–13:58; no internal checkpoint) — **not generated**. d3 common footprint (10:36): `selected 0/0`, `construction_certified true`, `minimality established`. d5 footprint / `test_common_footprint` not generated (need d5 c3).
        - code-review-26 fixes (2026-11-13): F36 schedule-manifest verifier (leaf equal to a full-length pruned branch, leaf values outside the domains); F39 review cache keyed by the current sha256 of every E1 evidence file it read; F40 padding family failure only with a complete legal kept manifest on every try (`realise` writes the full manifest under `code/.outer_locks/realise/manifests/`); F41 E1 stream units stop after budget + depth nodes also inside a run of leaves. These edits change `_four_geometry` / `_four_interface`, so every record and review generated on bccd9e48… (four_patch, footprints, gext_review_d3, the running d5 review) is not current and is regenerated.
        - plan-28 rev. 5 (2026-11-13 02:22 user answer: stop the pre-fix runs, fix first). N1: the plan-27 record negatives (first changed row's first record dropped; row 0 given row 1's records) were valid alternative relations (one sign holds exactly, accepted by `derive`) at c1 and c3 of d3 and d5, rejected elsewhere; no validate defect. `negative_detail` now selects, deterministically, the first (row, record) / ordered row pair whose record set has no flow of either sign (exact) with has_flow agreeing; `negative_evidence` checks not-a-no-op, rejection and the kind's reason (flip_b_g_c: original sign holds, flipped fails); the stored details are regenerated by `patch_problems`. All 8 corners pass at theta 1. F40: `verify_padding_manifest` (file, key = patch input, coverage digest / name / summary, `check_manifest` on the re-derived space) gates every decided try; files `realise/manifests/<coverage>-<key sha16>.json`, other bytes under the same name refused. Focused set 15 passed (02:51–02:58). Fixed sources: `_four_geometry.py` c7ec9f17…, `_four_interface.py` bace0fe1…. The d3 records of 01:05 are therefore not current; every record is regenerated by the operator (S7).
        - `gext_review_d3.json` (15:03, source bccd9e48…): all four grafted sides **`unverified_failure`** (not a verified family failure). Per side the constructing patches 0/0, 1/0, 0/1, 2/0 were searched to the end (E1 streams, no truncation); 0/0 and 0/1 are `verified_family_failure`; 1/0 and 2/0 are `unverified_failure` because V7's `classes_a_fail` category has no mode with at most 4096 unreduced E1 solutions (`not_evaluated` → V7 `incomplete`); the other eight candidates are `construction_rejected`. No member accepted on any patch. `gext_review_d5.json` not regenerated (the plan-27 bytes are archived and not current).
- **Registries.** Kinds `four_*` are registered with explicit closures, and an unregistered kind is refused. The forks `merged_code_oriented`, `four_production_symbolic_refs` and `timemap_multi` are registered with their original digests.
- **Status.** `_artifacts.status` now derives only the four-sided stage lines. Each line reads `not_generated` until its module and records exist.

## Stage B (2026-11-10)

The legacy checks ended (progress log: `dimension_d3` / `dimension_d5` / `circuit_d3_c1` / `circuit_d5_c1` done) and no legacy writer lock was held, so stage B started:

- **S7.** The 181 pre-v2 records were moved byte for byte to `outer/legacy/dda9b4474543a938ea7c000e/` with `index.json` (label `provenance_unverified_legacy`). They are never read as evidence.
- **S8.** Every generator node now runs in a separate process from a content-addressed, read-only snapshot of `code/src` (`code/.outer_snapshots/<id>/`, hash-verifying import finder). Records go to `outer/v2/` and carry the snapshot id, the kind's import-closure fingerprint and the digests of the records they were derived from (`_provenance.View`). The acceptance tests read only the *current* v2 records: current sources, every input current, unique per (kind, key, chain_ref).
- The dimension units use the registered search fork (every chain evaluated). The selection record carries the approved common-size table and the C_full-conditional bundle (never an adoption).
- The connection records hold the plan-08 `certificate_v2` (REF_NT contract; at k = 0 also the six final-entry negatives), together with the R1 prefix projections (noiseless for every attempt, noisy at k = 0), the padding ledger and the retry-stream verification.
- R10 uses the cumulative R/RX rule (`_cost`) and stores uncertified ledger rows only.
- Φ records (`_phi.phi_entry`) cover Φ1–Φ6 for every phase × model on the actual windows. Ψ is not generated yet, so no Φ record is `ok`.

Generation order: see `_run_test.py`. The legacy section below describes the pre-v2 results; it is kept for the record.

## Layout

| Path | Content |
|---|---|
| `code/src/cultiv/_outer/` | Implementation, acceptance tests, `_nodes.py` (generator bodies), `_run_test.py` (generator entry points) |
| `code/assets/gen/lifetime_cost/outer/v2/` | v2 records (snapshot-bound) and `manifest.json` |
| `code/assets/gen/lifetime_cost/outer/legacy/<id>/` | archived pre-v2 records + `index.json` (`provenance_unverified_legacy`) |
| `code/.outer_snapshots/<id>/` | execution snapshots (read-only) |
| `code/.outer_locks/` | legacy writer locks / `progress.jsonl`; `v2/` holds the v2 locks, `progress.jsonl` and node logs |
| `code/docs/outer/freeze_record.json` | R0 digests, written once |
| `code/docs/outer/phi_proof_v2.md` | R6 Φ proof (window-family step) and its mechanical premises |
| `code/docs/outer/phi_lemma.md` | the earlier one-direction draft (superseded by `phi_proof_v2.md`) |

## Provenance (per record kind)

Each record kind has its own source fingerprint (`_store.KIND_SOURCES`). It covers:

- the outer modules that generate or judge that kind;
- `__init__.py`, `_store.py` and the generator file `_run_test.py`;
- every `cultiv/_construction/*.py` source and the production / internal files the draft functions read.

`phi_lemma.md` is part of the retry / connection kinds. Editing a module invalidates exactly the kinds that list it. A record from other bytes is never current. `test_manifest` removes stale records (`prune_stale`); they are regenerated by their nodes.

## Generation order

Run each node through the configured check (several nodes of independent cells may run in parallel; every node holds its own writer lock):

```
./collab.sh check pytest-packing --target 'code/src/cultiv/_outer/_run_test.py::<node>'
```

1. `test_freeze`, `test_audit`, `test_injection_fixtures`
2. `test_retry[d{3,5}-c{0..3}]` — retry streams k = 0..6, R2 certificates, prefix projections, padding ledger
3. `test_circuit[cell]` — R7 policy / decoder and R8 injection / P3 on the evaluation chain (needs step 2: the policy's retry-stream verdict reads the connection records)
4. `test_conversions[cell]` — every conversion candidate (1440 per cell)
5. `test_dimension[d3|d5]` — 9 dimensions × 4 winners = 36 units per dcolor, each stored as it completes (resume computes only the missing units)
6. `test_cell[cell]`, `test_selection[d]`, `test_p2_comparison[d]` (needs steps 3 and 5)
7. `test_packing[d]` — R9 packing and R10 resources (needs step 2)
8. `test_manifest`

The nodes resume: an existing current record is returned unchanged.

## Scope of the S7–S10 evidence

- **Search (R4).** Every (winner, dimension) unit runs the draft unit `_surface_finish_bundle._winner_job` on stored conversion rows. It applies the E0–E3 eliminations on the chain's actual target, records the D0/D1/D2 domains, and computes C_pre, identity, output and the IF-3 instrument, plus C_full D-glob / D-code for six phases. A unit stops at its first chain that is neither eliminated nor certified. The winner status is exact while C_full is unresolved (no chain can be certified), but later chains carry no D-glob / D-code. The R5 stage reports this coverage gap.
- **Circuit evidence (R7 / R8).** The draft composition of `cell_circuit_payload` runs with the evaluation chain passed explicitly (never `chain_for_cell`). It produces:
  - the original-DEM ledger (re-derived by the acceptance test from the rebuilt circuit);
  - P-keep re-verification;
  - single-mechanism classes with an independent exact MWPM oracle for one and two defects;
  - judgement A and B1–B4;
  - Y / ZZ injections;
  - P3 bounds (only re-injection-verified bounds are bounds).
- **Packing (R9).** Units are the actual retry streams U_d(c, k), with c in 0..3 and k in 0..6. Footprints are full-schedule. The lattice is the smallest rectangular integer lattice with every neighbour pair disjoint. N_T is included in the primary area; the area without it is also reported.
- **Resources (R10).** The ledger is IC-conditioned only. It uses:
  - the internal C_per_attempt as C_fail;
  - C_success(c, r) = C_fail + the activated qubit × layer count after B_open of the stream with phase residue r;
  - the closed form, checked against the series;
  - delta-method intervals.

  There are no comparison rows while no configuration is certified.
- **Audit (R3).** Obligations without a fixture are discharged only by actual-cell evidence (`_obligations`).

## Results on the evaluation chain (2026-11-09; intermediate evidence, not acceptance)

All results below are on the draft's evaluation chain (`default_chain`), which is not an adopted bundle. They are Clifford / Y-proxy results; T fidelity is not claimed. Distance 15 is never claimed for an individual internal d3 / d5 IC.

| Item | d3 | d5 |
|---|---|---|
| R2, k = 0..6 | c0, c1 pass; c2, c3 fail (IF-3 not built: no typed seam) | c0, c1 pass; c2, c3 fail (same); c2 also fails P5 (N_T–block coupling before B_if) |
| R7 policy (judgement A + B1–B4 + retry streams) | adopted: c0, c2, c3 | adopted: c0, c3; c2 not adopted (B1–B4 false, retry streams fail) |
| R7 decoder (P-keep) | available: c0. c2, c3: DEM construction fails (composite error with > 15 symptoms) | available: c0. c2, c3: same failure |
| Single mechanisms, c0 (scientific record, not a gate) | corrected 375 601, logical_error 140, rejected by frozen mask 1 037, N0 1; independent oracle agrees on 101 911 (≤ 2 defects), mismatch 0 | corrected 456 945, logical_error 140, rejected 6 425, N0 1; oracle agrees 122 166, mismatch 0 |
| R8 Y injections / signed Y | as expected, Y consistent: c0, c2, c3 | as expected: c0, c3; c2 fails (Y harness not deterministic, Y unresolved) |
| R8 ZZ injections | c0 only (c2, c3: IF-3 not built) | c0 only |
| R4 dimensions | c0: all 9 failed (every chain eliminated by E0–E3 inside the approved family). 16×16: all four winners failed. 15×16: c1–c3 failed (288 chains each, about 2.3 h per unit). Remaining exchanged-winner units: still being computed when this was written | c0: all 9 failed. 16×16: all failed. 15×16: c1–c3 failed (320–352 chains, about 2.7 h per unit). Remaining: still being computed |
| R9 packing (28 units per dcolor) | 31 × 61 = 1891 with N_T, 31 × 34 = 1054 without; 0 collisions, 0 cross-unit gates | 33 × 61 = 2013 with N_T, 1054 without; same checks |
| R3 A3 timeline | model = production on every built cell | model ≠ production on c2, c3 (draft defect finding; no fork yet) |

"Failed" for a dimension means failed inside the finite approved family. It is never a global impossibility. c1 circuit evidence (R7 / R8) was still being regenerated when this table was written.

## What the acceptance tests count

Every metric counts both of these:

- tool and fixture mismatches;
- **missing required evidence**: a cell, retry boundary, dimension, ledger, table or packing record that the approved plan requires but that is not stored.

Several outer metrics are therefore non-zero until the corresponding stage is generated. This is intentional. Fixture passes never stand in for evidence.

## R2 certificate

The test-only harness does the following:

- t = 0: N_T tile MPPs (separate instructions), and h_BX, h_BZ with ref_B prepared in |+⟩.
- B_open: h_AX and h_AZ.

The certificate has two sections and a contract check:

- **Section 1** (B_open → B_if): X/Z/Y flows, tile determinism, leakage, R_if_pred ≡ R_if_direct, the B_prep compiler-frame connection, and the interface=False draft-readout cross-check.
- **Section 2** (B_if → B_out): O1–O4, O_Y = O3·O1·O2, ZZ parity, and the single Y_A Y_out recorded as not determined.
- **Production correction contract** (required): the draft tracker's relations at the end of the stream must reproduce the derived relations, by relation equivalence on the harnessed circuit. These relations are Z_P Z_N (IF-3 parity) and REF_prod Z_out (Z_out frame, composed with the harness Z_A Z_in frame at B_prep). A missing contract fails the certificate. Dropped-record and flipped-sign forgeries of the contract are rejected.

Retry streams carry:

- a complete record map: success-path block records, N_T records by rounds before B_if, and IF-3 tail records;
- regenerated annotations: round-0 N_T detectors are kept, and the steady N_T pattern is re-emitted for inserted rounds;
- a detector-count derivation, a noiseless determinism check (stim DEM) and k = 0 production equality.

Their `ok` is derived from all of these.

The certificate's scope is the evaluation chain (`default_chain`). It certifies Clifford / Y-proxy logical identity and the IF-3 instrument. It does not certify T fidelity.

## Open items (blocking `full_goal_complete`)

- **Four-sided grafted sides (plan-24 G_ext, plan-26 review).** After the two constructor defects (S/E neighbour placement, Z-facing face rule) were fixed, all 8 grafted sides are verified family failures of the approved G_ext family, with V1 passing and no defect (`gext_review_d3.json`, `gext_review_d5.json`). The S11 scope question is with the user. Four-sided production, comparison, packing and the ledger (S5–S12) are not generated.
- **C_full.** The approved P2 asynchronous mapping is a pending user decision.
- **Exchanged corners (c2, c3).** The evaluation chain has no typed seam, so IF-3 is not built.
- **d5/c2.** An N_T–block CX occurs before B_if, so premise P5 fails.
- **R4 / R5.** Exchanged-winner (c1–c3) dimension units other than 16×16 are not completed (more than 2 h per unit, and each check run is stopped at 2 h). The cell records of c1–c3, the common-size selections and the P2 vs P2-T comparisons are therefore not generated; the nodes refuse to build them from partial units.
- **R5 coverage.** A unit stops at its first chain that is neither eliminated nor certified, so later chains carry no D-glob / D-code.
- **R7 / R8.** Decoders of c2 / c3 cannot be built (DEM failure). ZZ injections need IF-3 (c0 / c1 only). d5 c2 fails the Y harness.
- **R3.** A3 finds a timeline-model / production mismatch on d5 c2 / c3 (no fork yet). Other obligations without a fixture are discharged only by actual-cell evidence (`_obligations`).
- **R6.** The Φ lemma is not proved (premise P6).
- **R10.** No comparison rows: no configuration is certified.
- **Provenance.** A record's fingerprint is taken when its node's Store is constructed. A source edited after a module was imported but before the Store was built would be mislabelled. During this round such runs were regenerated after the edit; snapshotting at import time is a follow-up (it changes `_store.py` and therefore every kind).
