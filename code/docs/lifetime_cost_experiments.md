# Lifetime-cost experiments and Phase-I inward-placement investigation

```
original_inward_d15_objective: INCOMPLETE
inset15_production: not_started
```

Phase I (collab run 20261027-095234-748f73, approved plan-19) delivers a
**limited investigation and a data-first pipeline**.  The original objective
(four inward IC rectangles inside the d=15 patch, in-place grafted Escape at the
placed IC, and the activated-qubit cost of that circuit) is **not** completed by
this phase: no inward-layout Escape circuit exists, nothing here adopts a
candidate placement, parity, hardware boundary or surface distance, and no
large statistical experiment or final figure was run.  Everything numeric below
is a measured fact of the current sources or a validated upper bound, never a
distance or performance claim.

## 1. The two planned experiments and their data contract

### 1.1 Experiment A — Fig.15-style Single vs 4-corner in-patch Multiplexing

Per stage (upstream layer of `circuit_to_layers`): survival, activated qubits,
qubit·rounds per kept output, attempts per kept shot.  IC-only quantities and
end-to-end (IC → Escape → final gap selection) quantities are kept apart.

* **Single** = corner 0's connected noisy circuit `N_0`
  (`SharedQubitCultivationSampler.e2e_noisy_local_circuits[0]`) alone, under the
  same schedule, noise model, decoder and postselection as the multiplexed run.
  This is the fair same-condition Single chosen by the user (2026-10-27); it is
  **not** the upstream paper's layer-optimised Single, which was not run.  The
  per-corner IC marginal of a multiplexed run (`corner_marginal_ic_only`) is a
  different quantity and is never presented as a Single run.
* **Multiplexing** = four corners on the shared patch: merged noisy IC prefix,
  any-survivor selection during the IC, one winner (no re-selection), loser
  reset, winner suffix, winner decoder.  Failed corners keep running until the
  IC ends (no early abort), and their activated qubits stay in the cost.

Cost (plan R1, module `cultiv/_lifetime_cost.py`): upstream
`make_lifetime_plot.py` lines 47–86 (`qs` = cumulative unique R/RX targets,
`ts` = survivors per layer) and 125–134 (cost integral, reproduced verbatim in
`fig15_cost_integral`).  Per shot, with `F` the first layer whose postselected
detector fired (`L+1` if none) and `L` the number of layers of the full E2E
stream:

| shot | original_last_two_layers (default) | full_rounds (optional) |
|---|---|---|
| kept (all detectors silent and gap ≥ threshold) | terms k = 0..L | k = 0..L |
| not kept, detectors silent, gap < threshold | k = 0..L−2 | k = 0..L |
| failed at layer F | k = 0..min(F, L−1)−1 | k = 0..F−1 |

`per_shot_cost(eff) = Σ_{k<eff} qs[min(k, len(qs)−1)]` keeps the upstream
off-by-one pairing (`ts[k]` with `qs[k]`).  The last-two-layer replacement is
applied at the end of the full E2E path only; an attempt whose corners all fail
in the IC has `F ≤ L_ic < L−1` and keeps exactly its executed IC cost (no Escape
cost, nothing removed retroactively).  The separate IC-only accounting
(`ic_only_cost`, `L = L_ic`, kept = any-pass) is a different formula; under the
original mode a shot failing at the last IC layer contributes `L_ic−1` terms
there, which is why the two must not be interchanged.  Zero kept shots give
`None`, never a finite cost per success.  Costs are reported for every gap
threshold 0..40 dB; **the representative threshold is undecided** (user decision
before the real experiment).  No whole-patch charge and no extra ×4.

### 1.2 Experiment B — elapsed time T vs accepted-output production / waiting time

Only raw circuit-time data are stored (layer index, TICK counts per layer and
per stream, detector→layer map, event order per shot).  `device_time_model` is
`null` and `undecided_time_items` lists what still has to be decided (gate and
measurement durations, decoder latency, feedback latency, reset reuse, queueing
between attempts).  Simulator wall time is never used as device time.

### 1.3 Stored data (plan R4–R6, R9; `cultiv/_lifetime_store.py`)

```
<run>/manifest.json      schema 1, code/circuit/source hashes, upstream reference (commit, URL,
                         SHA-256, local byte identity), versions, full parameters, seed policy
                         (rng = default_rng([base_seed, batch]); FlipSimulator seed; winner draw;
                         four Escape copy seeds), batch_size 256, shots_per_file (whole batches),
                         layout metadata, stage/cost/winner/final-selection policies, units,
                         record schema, size estimate, device_time_model = null
<run>/circuits/*.stim    merged IC prefix, per-corner [loser reset]+suffix, C_c, N_c, N_0
<run>/static_map.json    per-layer instruction/TICK/measurement/detector spans, detector table
                         (corner, coords, layer, referenced measurements), corner measurement
                         positions, postselected sets, A_k sizes and N_k positions per branch,
                         site roles, boundary classification (B449/B481/Hull/H4E2E) of every site
<run>/batches/part_*.npz whole generation batches; per shot: corner first-fail layer+detector (×4),
                         winner, Escape first-fail layer+detector, decoder_ran, prediction,
                         actual observable, float64 gap   (42 B/shot multiplex, 24 B/shot single)
<run>/progress.json      completed parts with sha256, recovery log (atomic writes)
<run>/summary.json       raw-only re-aggregation (`analyze`), multiple gap thresholds
```

Every run carries a **generation identity** (sha256 of the configuration hash,
the generation source fingerprint of the lifetime sampler / store / cost /
decoder / construction sources, the sampler's circuit hashes, the sha256 of
`static_map.json` and of every circuit file, and the record dtype); it is
stored in the manifest and in every part header.  Resume is two-staged
(manifest equality including the generation fingerprint, then `static_map.json`
and circuit-file hash verification, then part validation); an orphan part is
adopted only with the same generation identity, dtype and exact expected
batch/shot ranges, and any other file inside `batches/` (foreign, corrupt,
unexpected name) is a rejection that preserves the file bytes.  Nothing on
disk is modified before validation passes.  Before anything is built or
written, `check_sampler_config` rejects a `RunConfig` whose generation
parameters (dcolor, dsurface, basis, r_growing, r_end, inject_style,
noise_strength, layout) differ from the sampler that would produce the records,
so a manifest can never pair a `config`/`config_hash` with foreign
`sampler_params`.  `analyze`/`load_records` re-verify
the same hashes, so a tampered static map or circuit never silently changes a
cost.  Other configurations, altered files, non-empty foreign directories and
`resume=False` on an existing run are rejected.  Changing `shots_per_file`
never changes the records; the last batch may be shorter (`shots % batch_size`)
and its range is part of the manifest.  Decoder-unrun rows carry `-1`/NaN
sentinels and are never presented as error-free.
Expected size at the upstream shot count (102 400 shots): ≈ 4.3 MB per
(d, multiplex) run and ≈ 2.5 MB per (d, single) run before npz compression.

Record validation (`_decoding/_lifetime_sampler_test.py`, d3 and d5): the four
metric checks (layer alignment, activated sets, postselection rule, record
consistency at shots=4/seed=0) and the store round trip (4-shot and 5-shot runs,
the latter with a real one-shot tail batch: identical records to direct
sampling, identical regeneration on resume, file-split invariance) are asserted
exactly 0.  Non-metric: 64-shot reproducibility, and the deterministic
injection table on noiseless streams per corner — A1 Z(apex) before the last IC
two-qubit gate (IC fail), A2 back-propagated logical at T0 (kept, decoder
error), B0 nothing (kept, no error), B1 X_L at T1 (kept, decoder error), B2–B7
single Paulis at T1 (one fires a −9 boundary detector in the first hybrid
layer, decoder not run, no re-selection), C1 Z on a new Escape data qubit after
the first suffix TICK (kept, corrected), C2 X(apex) after the third suffix TICK
(the approved plan fixes only "C2@T3"; this Pauli/qubit choice is declared in
the test; observed on all 8 corner×distance cases: −9 boundary detector of the
first hybrid layer fires, decoder not run), LIC Z on an IC ancilla before its
last MX (corner fails at layer L_ic; all four injected → IC-all-fail attempt
with F = L_ic, E2E cost = L_ic layers, IC-only original mode = L_ic − 1).
Rejection cases: tampered `static_map.json` (qs curve), altered or missing
circuit files, orphan part with another generation identity, foreign part file
and stray file in `batches/`, altered part, other configuration, `resume=False`,
non-empty foreign directory, unsupported layout, and a configuration whose
noise_strength / r_end / r_growing / basis / dsurface / inject_style differ from
the sampler (new run and resume) — each leaves the directory byte-identical (a
new directory is never created).

Entry points: `code/run_lifetime_cost.py run|analyze|geometry|tip-interface`
and `run_experiment.py` Part 6 (`collect_lifetime_cost_data(layout='paper')`,
no figure, resume-only, nothing overwritten).  Only `layout='paper'` is
runnable; any other layout raises because no Escape circuit exists for it.

## 2. Upstream reference (lifetime cost only)

| item | value |
|---|---|
| commit | `871e68ff6df2f75190b1bfd6351459d1b5a037e3` |
| file | https://github.com/Strilanc/magic-state-cultivation/blob/871e68ff6df2f75190b1bfd6351459d1b5a037e3/src/cultiv/make_lifetime_plot.py |
| SHA-256 | `02952e828abb4d798031d3eb577b0c446cb322ba2ac5935b3ce1fbe3af829a98` |
| local copy | `code/src/cultiv/make_lifetime_plot.py`, byte identical (asserted in `_lifetime_cost_test.py`) |

The identity covers the lifetime-cost reference only; it says nothing about the
current connected IC→Escape construction, which already differs from the
upstream schedule (unoptimised layers, merged idle noise; see SETUP_NOTES).

## 3. Boundaries and coordinates

`u = (x−y)/2`, `v = (x+y)/2`.  Every count names its boundary:

| name | definition |
|---|---|
| B449 | `make_surface_code(15,15).used_set` (449 sites) and its measurement–data edges |
| B481 | checkerboard `(u,v) ∈ [−0.5, 14.5]²` on both sublattices (481 sites); comparison envelope introduced in plan-13, **not** an approved hardware boundary |
| Hull | convex hull of the B449 sites in (u,v) |
| H4E2E | union of the four paper-layout E2E circuit positions (485/510 sites for d3/d5) and their actual two-qubit gate edges |
| data square | `(u,v) ∈ [0,14]²` (the IC reservation square) |

A bare patch-containment statement is never made without one of these names.

## 4. Measured footprint table (plan section 1; `geometry_footprint.json.gz`)

Corner frames `T_c(q) = L_c(q + shift) + tip_c` with linear
`L = (id, −conj, −i·q, +i·q)` and tips `(0, 2(D−1), (D−1)(1+i), (D−1)(1−i))`
(tips of the d=15 patch in every row).  Union over four corners; corner 1 =
mirror (the baseline transform).  Columns: union sites / outside B449 /
outside B481 / outside Hull / added sites vs paper / added edges vs paper.

| layout (construction dsurface, shift) | d3 | d5 |
|---|---|---|
| paper (15, 0) | 485 / 36 / 8 / 12 / 0 / 0 | 510 / 61 / 33 / 37 / 0 / 0 |
| inset14 (14, (2,0)) | 461 / 13 / 0 / 1 / 0 / 0 | 463 / 15 / 0 / 1 / 0 / 0 |
| inset14 (14, (1,−1)) | 460 / 27 / 0 / 3 / 0 / 1 | 462 / 27 / 0 / 3 / 0 / 1 |
| shift15 (15, (1,−1)) | 553 / 105 / 73 / 81 / 71 / 137 | 553 / 105 / 73 / 81 / 55 / 110 |
| shift15 (15, (2,0)) | 589 / 140 / 108 / 116 / 104 / 201 | 589 / 140 / 108 / 116 / 81 / 163 |

These equal the operator F3 measurements exactly (metric
`ic_packing_resource_count_mismatch_count = 0`).  Corner-1 **rot180**
(`−q`) is recorded for comparison only (all configurations compile): paper
469/510→505 union, inset14 (2,0) 449 sites with 0 outside B449 for both d3 and
d5, inset14 (1,−1) 449 sites with 28 outside B449, shift15 (1,−1) 569, shift15
(2,0) 577.  None of the inset14 rows is adopted: dsurface 14 is a construction
parameter and no distance or decoder-performance result exists for it.

IC geometry (plan R0, metric `ic_packing_geometry_mismatch_count = 0`): IC
support 15/42 sites (declared = gated), minimum (u,v) rectangles for the
primary candidate P1 (shift uv (1,0) = physical 1−i):

| | d3 | d5 |
|---|---|---|
| c0 / c1 / c2 / c3 | [0,3]×[0,2.5] / [11.5,14]×[11,14] / [0,2.5]×[11,14] / [11.5,14]×[0,3] | [0,5]×[0,5.5] / [8.5,14]×[9,14] / [0,5.5]×[9,14] / [8.5,14]×[0,5] |
| reserved lattice sites / padding per corner | 21 / 6 | 66 / 24 |
| continuous (u,v) area per corner | 7.5 | 27.5 |

All four P1 rectangles lie in the data square, are pairwise disjoint (discrete
reserved sites and closed continuous rectangles), and all reserved sites and
actual IC gate edges belong to B449.  The paper placement rectangles
(d3 c0 [−1,2]×[0,2.5] …) are not contained (1/4 IC sites per corner outside
B481).  Sweep (P1, d5): dsurface 9–12 rejected (12 shares 5 reserved sites
although `2·max(w,h) ≤ D−1` holds), 13/15/17/19 feasible.  Site counts and
areas are distinct quantities; no global optimality is claimed.

## 5. Static grafted-interface investigation (plan R15; stabilizer level only)

Definitions are in the docstring of `cultiv/_construction/_inset_tip_interface.py`
(sets `R+s`, `C_a`, `C_d`, `N1`, `S`, `Drop`/`Q_patch`/`Q_eff`/`F_patch`,
`D_univ`, `A_fixed`, `M`, edge set `E_H`).  Candidate grammar shared by the
generator, verifier and artifact verification:

* **S**: one tile at `m ∈ M`, support ⊆ `D_univ ∩ N_H(m)`, size 2..4.
* **B**: `X@m` and `Z@m+b` (b = Bell direction), both in `M` and free,
  `{m, m+b} ∈ E_H`, each support ⊆ `D_univ ∩ (N_H(m) ∪ N_H(m+b))`, size 2..6,
  supports independent (superdense ladder, `_color_code.py:123–162`).
* Search: DFS over `M` in (u,v) order, 'none' < S-X < S-Z < B, pruning by
  anticommutation only, complete assignments checked D1 → k=1 → intended
  logicals; limits 5000 complete assignments / 5·10⁵ nodes; family S first,
  S∪B only after an exhaustive no-solution.

Role partition (all six instances): invariants hold; the F25 counterexample
(d3, P1, P15: patch Z tile with measure 3−2i is in `Q_patch` and `Drop`, not
in `Q_eff`/`F_patch`; 3−i ∈ `C_a`) is asserted.  Fixed sets `F` commute in all
six instances (no `fixed_set_inconsistent`).

| instance | \|M\| | \|S\| | \|D_univ\| | F anticommuting pairs | operator-definition collisions (pairs/roles) | search status | complete / nodes / D1-rejected |
|---|---|---|---|---|---|---|---|
| d3-P1-P15 | 18 | 16 | 225 | 0 | 11 / 1 | candidate_limit | 5000 / 71 639 / 5000 |
| d3-P1-P15p | 18 | 16 | 225 | 0 | 2 / 1 | candidate_limit | 5000 / 89 948 / 5000 |
| d3-P2-P15 | 20 | 21 | 225 | 0 | 2 / 1 | candidate_limit | 5000 / 94 249 / 5000 |
| d5-P1-P15 | 29 | 24 | 224 | 0 | 21 / 2 | candidate_limit | 5000 / 77 330 / 5000 |
| d5-P1-P15p | 29 | 24 | 224 | 0 | 4 / 2 | candidate_limit | 5000 / 94 745 / 5000 |
| d5-P2-P15 | 30 | 29 | 224 | 0 | 3 / 2 | candidate_limit | 5000 / 94 746 / 5000 |

The operator-definition collision counts reproduce the operator probes
(P1: 11/1, 21/2; P2: 2/1, 3/2; duality P1: 2/1, 4/2) and are comparisons, not
assertions.  All six searches stopped at the complete-assignment cap with every
evaluated assignment rejected by D1 and no solution found: **unresolved**, not
impossible.  With the plan's fixed enumeration order ('none' first) and D1
checked only at complete assignments, the 5000 evaluated assignments all leave
most replaceable sites empty; a different order, D1-aware pruning or larger
caps would be a separate explicit decision, not something this phase may
change.  Hand-verified fixtures (a)–(f) of the plan reproduce their expected
counts (a: 101/12/8/3/1; b: 45/4/4/0; c: 12/9/3/3/3) and agree with an
independent brute-force oracle.

## 6. Logical-error witnesses (validation then numeric report; no fixed gate)

Code-capacity circuits at p = 10⁻³, `search_for_undetectable_logical_errors`
with degree/detection-set limits 3.  A reported error is accepted only after the
reconstructed physical Pauli commutes with every stabilizer and anticommutes with
the selected observable; the weight is then a **validated upper bound**, not an
exact distance.  No result within the limits is recorded as
`unknown_within_limits`.  Measured in this run (`witness_<code>.json`, X and Z
each; all `found_verified`, i.e. the reconstructed Pauli was re-verified
against every stabilizer and the observable):

| code | X weight | Z weight |
|---|---|---|
| hybrid_right d3 / d5, dsurface 15 | 15 / 15 | 15 / 15 |
| post-escape matchable d3 / d5, dsurface 15 | 15 / 15 | 15 / 15 |
| hybrid_right d3 / d5, dsurface 14 | 14 / 14 | 14 / 14 |
| post-escape matchable d3 / d5, dsurface 14 | 14 / 14 | 14 / 14 |

These are validated upper bounds of the code-capacity logical-error weight
within the search limits; they are not exact distances, not circuit-level
fault distances and not decoder performance.  The operator's earlier 16-case
measurement (weights 14/15 for dsurface 14/15) is a cross-reference only.  No candidate witness artifact exists because no instance
produced a solution (`not_applicable(no_solution)` in the manifest).

## 7. Artifact contract (plan R16)

`code/assets/gen/lifetime_cost/phase1/`: `geometry_footprint.json.gz`,
`tip_interface_search_<label>.json` ×6, `witness_<code>.json` ×8, conditional
`witness_candidate_<label>.json`, `phase1_manifest.json`.  Every artifact
carries schema version, exact inputs/limits, generator node id, generation id,
metrics directory, versions, SHA-256 fingerprint of the generating/dependent
sources and the status lines above.  `verify` rejects altered files, changed
inputs, changed fingerprints, missing files, extra files, `status != completed`,
missing witness bases and unverifiable solutions; `unknown_within_limits` is
accepted.  A search artifact counts as completed only with status `found`,
`exhaustive_no_solution`, `candidate_limit`, `node_limit` or
`fixed_set_inconsistent`, with a termination reason and counters consistent
with that status and the plan limits; `not_run` (never attempted) and `error`
(tool failure) are serialisable, distinguished in the message, and both
rejected by the final verification.

## 8. Phase II (not started) — what the original objective still needs

1. A concrete in-place grafted Escape construction from the placed IC support
   (interface stabilizers, preparation bases, measurement flows, schedule,
   noise boundaries, detector/observable flows, decoder) for d3/d5 and all four
   winners, with compile, flow, ideal-state continuity and circuit-fault checks.
2. A resolved search outcome (or a different construction) for the interface
   tiles; the Phase-I searches are unresolved within their fixed limits.
3. The full physical footprint of that circuit per winner and union, classified
   against B449/B481/Hull/H4E2E, with any extra sites/edges presented for user
   decision rather than assumed.
4. Lifetime records and Fig.15 costs on that circuit (`layout='inset15'` of the
   same pipeline), then the two planned experiments.

## 9. Paper 4-corner whole-patch packing — Stage 0 (collab plan-10 + check-split plan-03; tools, geometry, certificates)

```
stage0_complete: true by the measured checks of 2026-10-28 (both checks passed, 29 metrics 0,
                 every required analysis completed; see 9.7) — independent code review pending
full_goal_complete: false
next_stage_implementation_approved: false
```

The inward/inset15 objective of sections 1–8 is **not** this goal.  Stage 0 keeps
the paper placement exactly (`T_c(q) = L_c(q) + tip_c`, no inward shift, the
four IC rectangles, the winner Escaping at its own corner, the grafted Escape)
and only provides verification tools, geometry and candidate classification.
No packed circuit, common interface, neighbour-patch operation or cost exists;
nothing below is a circuit fault distance of a packed construction, and no
candidate is adopted.  Padding and envelope sites are reservations, never
active cost.

Sources: `cultiv/_patch_packing.py` (geometry, envelopes, winner types, P_c/P*),
`cultiv/_construction/_common_interface.py` (codes, distances, channels,
certificates, fields, transfer judgement, G5 circuits), `cultiv/_packing_artifacts.py`
(contract).  Artifacts: `code/assets/gen/lifetime_cost/packing/` (closed
inventory, packing-specific source fingerprint of 21 files, manifest).
Generators: `_patch_packing_run_test.py::test_geometry[d3|d5]`, `::test_manifest`,
`_construction/_common_interface_run_test.py::test_gate[size]`,
`::test_candidates[size]`, `::test_protection[size]`, `::test_negatives`.
Acceptance (six metrics, all 0; check `pytest-packing`): `_patch_packing_test.py`,
`_construction/_common_interface_gate_test.py`, `_packing_artifacts_test.py`.

### 9.1 Baseline re-extraction (R1/R2; `(u, v)` as in section 3)

| | d3 | d5 |
|---|---|---|
| B449 / H4E2E union (= production sampler qubits) | 449 / 485 | 449 / 510 |
| union outside B449 / B481 / Hull | 36 / 8 / 12 | 61 / 33 / 37 |
| union bounds `[u_min, u_max, v_min, v_max]` | [−1, 14.5, −1, 15] | [−1.5, 14.5, −1.5, 15.5] |
| outside-B449 positions by first-using stage (IC / growth / hybrid transition / matchable transition) | 11 / 1 / 24 / 0 | 28 / 7 / 22 / 4 |
| per corner: IC / loser reset (winner w) | 15 / 45 | 42 / 126 |

The outside-B449 counts are **positions**, not additional qubits of any packed
construction and not an IC-only overhang.  Stage sets are chunk-level gate
supports (IC, loser reset, growth, hybrid transition, hybrid rounds, matchable
transition, matchable `r_end` rounds) placed by `T_c`; the identities "corner
E2E gate sites = IC ∪ Escape stages", "union = H4E2E", the first-use partition
of the protrusion and the loser-reset identities hold for both dcolors.  The
production `SharedQubitCultivationSampler` master positions, per-corner Escape
gate supports and loser-reset targets equal the extracted sets exactly.  The
paper IC rectangles reproduce `EXPECTED_PAPER_BOUNDS` and are pairwise disjoint
(no shared reserved site).

The actual two-qubit gate edges are stored next to the sites
(`sets_uv.edges`: per-corner IC edges, per-corner per-stage Escape edges, H4E2E
edges; loser reset is single-qubit only).  "Corner E2E gate edges = IC edges ∪
Escape stage edges" (845 per corner for d3, 854 for d5) and "edge union over
corners and stages = H4E2E edges" (911 / 953) hold; the acceptance recomputes
every corner's IC edges and corner 0's per-stage Escape edges from the sources.

### 9.2 Envelope problem and minimality (R3)

Candidate `E = (u0, v0, Du, Dv)`; reserved sites `Du·Dv + (Du+1)(Dv+1)`;
constraint: H4E2E ⊆ E; objective (reserved sites, `Du·Dv`); families rectangle
/ square; exhaustive domain `Du, Dv ∈ 1..24`, `u0, v0 ∈ −4..4` (46 656 rectangle
candidates).  Minimality holds only inside this family/domain/objective.

| family | d | size | origins | uv area | reserved | used | unused | P* data / measure positions not used by the union |
|---|---|---|---|---|---|---|---|---|
| rect | 3 | 16×17 | (−1,−1) only | 272 | 578 | 485 | 93 | 39 / 26 |
| rect | 5 | 16×17 | (−1,−1) only | 272 | 578 | 510 | 68 | 22 / 20 |
| square | 3 | 17×17 | (−2,−1), (−1,−1) | 289 | 613 | 485 | 128 | 56 / 43 (origin (−2,−1)) |
| square | 5 | 17×17 | (−2,−1), (−1,−1) | 289 | 613 | 510 | 103 | 39 / 37 (origin (−2,−1)) |

The bounding-box lower bound equals the optimum in all four cases, every
one-unit-smaller candidate has a recorded violating site, the minimum
circumscribed envelope of every cumulative stage set equals the same optimum,
and three synthetic oracles plus two circumscription examples reproduce their
hand values.  The P* columns are static positions of a code that does not
exist as a circuit; they are not activated qubits or cost.

### 9.3 Winner types and code compatibility (R4)

Absolute colouring of the winner's shingle tiles (A: basis Z iff
`floor(cu)+floor(cv)` even) and its boundary-slot bases (standard = u-sides Z /
v-sides X), computed from the sources for d3 and d5:

| corner | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| computed type (= prediction) | A / standard | A / exchanged | B / exchanged | B / exchanged |

For the rectangle and both square envelopes: every winner's shingle tile equals
the restriction of `P_c` (corner c's standard-frame `(A, standard)` rectangle on
`T_c^{-1}(E)` moved by `T_c`) to the 15×15 square, `P_c` has exactly the winner's
type, the union lies inside E, the shingle data/measure roles lie on the
integer/half-integer sublattices (the grafted colour-code region does not and
is only recorded), and `P* = (A, standard)` on E is a commuting k=1 code with
exact static distances dX = Dv, dZ = Du (16×17: 17/16; 17×17: 17/17; graphlike
BFS, witness re-verified, Stim cross-check).  `(B, exchanged) = XZ-flip(A,
standard)` tile by tile.

### 9.4 Candidate channels (R5; ideal MPP channels, static codes)

Gate instances W×H ∈ {3×3, 3×5, 4×3, 4×4, 5×5, 5×7, 6×6, 6×7, 7×7}: all four code
types are commuting k=1 codes with exact distances, and for n ≤ 16 exhaustive
enumeration = BFS = Stim.  Candidates (none adopted): `BR_c1 = S_sync((A,
exchanged) → (A, standard))` (c1), `BR_fwd` (comparison), `H1` (transversal H on
`(B, exchanged)`), `D1` (direct measurement of the P* tiles); `D2` unexplored;
`C0` optional and not run.

`S_sync` used by the BR candidates is the **parity-aware alternative**
(`parity_aware_valid_cuts`), not the approved literal formula.  The user
approved it only as a Stage-0 comparison investigation candidate ("대체 순서를
비교 조사 대상으로 포함"); it is not adopted and carries no no-transfer
certification, and every BR record is labelled `schedule:
parity_aware_valid_cuts`, `user_scope: stage0_comparison_investigation_only`.
Per side its valid run boundaries are the slot cuts (counted from the growing
end) whose last grown slot has the shrinking colour; interior boundaries step by
2 slots, the first/last step is parity-aware so that `t = T` reproduces C_to
exactly.  Where 1-slot moves occur the number of active boundary stabilizers
changes and intermediate steps are not k = 1 codes; this is a property of this
alternative schedule, **not** a proof that BR paths are impossible in general.

The literal formula `c_s(t) = c_s^from + sign·2·floor(t·K_s/T)`, `K_s = |Δ_s|/2`
(Δ_s = number of slots on a changing side, cuts counted from the same growing
end) is evaluated for every gate size × direction and BR candidate
(`literal_formula_comparison`: Δ, K, cut lists and their run-rule fit, positions
of the alternative, both T; when the literal schedule is valid also both
schedules' per-step added/removed tiles, k, channel validity, signed map and
step distances).  Measured classification (BR_c1 / BR_fwd):

| size | BR_c1 | BR_fwd |
|---|---|---|
| 3×3 | identical (T 1) | literal valid but different: literal T 1 (direct switch) valid, min 3/3, map I; alternative T 2 passes a k = 5 code |
| 3×5, 5×5, 5×7, 7×7 | identical (T 2, 2, 3, 3) | literal run-rule violation (two neighbouring active slots of opposite basis) |
| 4×3, 4×4, 6×6, 6×7 | literal undefined (odd Δ) | literal undefined (odd Δ) |

So the literal formula's endpoint defect (odd Δ) and its run-rule violations are
recorded separately from the choice of the alternative path; where both are
valid and identical the results coincide.

| size | BR_c1 | BR_fwd | H1 | D1 |
|---|---|---|---|---|
| 5×5 | valid, min dX/dZ 3/3, map I | algebraically_invalid (k≠1 mid-schedule) | valid 5/5, map X→Z, Z→X, Y→−Y | valid 5/5, map I |
| 5×7 | valid, min 5/3, map I | algebraically_invalid | valid 5/5, map H | valid 5/5, map I |
| 6×7 | algebraically_invalid (k≠1 mid-schedule) | algebraically_invalid | valid 6/6, map H | information_loss |
| 7×7 | valid, min 5/5, map I | algebraically_invalid | valid 7/7, map H | valid 7/7, map I |

Distances in this table are minimum exact static distances over the declared
step codes; for odd×odd sizes the common pair `X_D/Z_D` is confirmed (oracle).
The acceptance rebuilds every step code (S_sync, literal schedule, candidates)
from the current source and requires, per X/Z distance, the graphlike
precondition, a re-verified witness, BFS = Stim, and exhaustive = BFS for
n ≤ 16 (a non-graphlike step may only be an exhaustive exact value or a bounded
value with evidence); tampered intermediate-step oracle values are rejected.
Certificates: every valid channel's signed flows (X, Z, Y) pass
`stim.Circuit.has_flow(unsigned=False)`, fail with the sign flipped, and the
ordered replay of the logged factors in the final frame reproduces the signed
output.  Fields are independent: `execution_status`, `channel_validity`,
`distance_status`, `protection_comparison`, `spatial_confinement`,
`transfer_certification`, `non_localization_diagnostic`.  Only `tool_error`,
`not_run` or a missing required analysis fail acceptance.

### 9.5 Transition-window protection (G5; ideal MPP, one DEPOLARIZE1 layer)

Detectors come only from code-tile syndrome relations (tracker from the empty
group, the latest record replaces its generator); r_in, r_out and the
certificate frame form observable 0 only, and no detector contains them.
Checks (1) noiseless determinism, (2) verified-logical injection (no detector,
observable flips), (3) syndrome injection between the two C_from rounds
(exactly the expected round-2 detectors), (4) baseline graphlike distance =
static BFS distance passed for every valid channel.

| size | channel | static d (C_from, by observable) | transition-window verified upper bound | comparison |
|---|---|---|---|---|
| 5×5 | D1 | 5 / 5 | 1 / 1 | degraded |
| 5×5 | BR_c1 | 5 / 5 | 1 / 1 | degraded |
| 5×5 | H1 | 5 / 5 | 5 / 5 | not_determined_within_limits |
| 5×7 | D1 | 7 / 5 | 1 / 1 | degraded |
| 5×7 | BR_c1 | 7 / 5 | 1 / 1 | degraded |
| 5×7 | H1 | 7 / 5 | 7 / 5 | not_determined_within_limits |

(X-observable / Z-observable.)  "degraded" = a re-verified weight below the
certified static lower bound under the same single-layer model; an upper bound
not below it is never reported as equal-or-better.  These are not physical
schedule fault distances.

### 9.6 No-transfer judgement (R7)

`spatial_confinement` only says whether every operation stays in the region.
`transfer_certification = certified` only for compositions of F_U (transversal
single-qubit Clifford layer) and F_S (every measured operator lies in the
propagated actual stabilizer group, by GF(2)/sign computation).  The recorded F_S
evidence (records, reset factors, sign) is re-checked without the tracker:
(a) the factors moved through the actual unitary stages sum to the measured
operator, (b) `has_flow(I → sign·P, measurements=records, unsigned=False)` holds on
the actual ideal prefix circuit and the sign-flipped flow does not.  A
`stim.TableauSimulator` expectation check (c) is auxiliary only: for `S = <Z1>`
a forged F_S membership of `M(Z0)` (records `[]`, sign +1) passes (c) because Z0
is +1 in |00⟩, and is rejected by (a) and (b); the artifact verifier rejects the
same kind of forgery on a certified D1 record.  Everything else is `out_of_scope` = not verified;
this is not a general no-transfer theorem and does not extend to Stage 1/2.
The judgement takes no declared codes, removal sets or labels; declarations
are only compared with the derived sets (touched, `Q_reset`, `Q_removed` = every
single-qubit measurement target).  Results: transversal H, representative
change and Bell-resource re-measurement certified; Codex's fixed-data
teleportation (`S0 = <X1X2, Z1Z2>`, MPP X0X1 then Z0Z1) and its tile-declared
variant `out_of_scope (code_changing_measurement_not_certified)` — the plan-09
F_fix predicate would have passed it; right-column growth + left-column
removal `out_of_scope (footprint_changing, code_changing)` under all four
declarations, false declarations rejected by the verifier; ZZ-merge
teleportation to another patch `region_violation`; band Bell preparation and
SWAP `out_of_scope`.  Candidates: H1 certified; BR_c1, BR_fwd and D1 are
`out_of_scope` — their no-transfer property is **not verified**.

### 9.7 Validation and timing (measured 2026-10-28)

By the user's decision the validation is split into two checks of 300 s each
with the same 3 fixed targets: `pytest` (7 existing targets, 23 metrics) and
`pytest-packing` (3 new acceptance targets, 6 metrics).  No test, criterion,
shot count or seed was reduced.

| run (`./collab.sh check …`) | result | seconds |
|---|---|---|
| `pytest-packing`: common-interface generators (16 nodes) | passed | 6.5 |
| `pytest-packing`: geometry generators d3 + d5 + manifest | passed | 102.0 |
| `pytest-packing`: three acceptance files (+ 3 fixed) | 10 passed, 6 metrics 0 | 20.4 |
| `pytest`: seven existing targets (+ 3 fixed) | 93 passed, 23 metrics 0 | 289.7 (earlier today 271.5, 282.0) |

The existing check has little margin (257–290 s measured) and may time out under
host load; that would be reported, not fixed by changing targets or limits.

### 9.8 Interpretation limits and remaining goals

Fig. 15 of arXiv:2409.17595v1 states an optimistic cost that excludes packing
efficiency; §3.3 says Fig. 1 uses more conservative packing-aware assumptions;
Fig. 16 / the conclusion discuss the grafted final code versus a regular surface
code and growth/consumption — this Stage 0 does not claim the paper ignored
packing and claims no novelty.  The operator diagnostics (slot-swap 3×3 dX = 1,
reproduced exactly; boundary-swap conflicts; colour-code transversal H) and the
literature leads (Geher et al. 2024; Brown et al. 2017) are cited as leads, not
adopted.  Remaining (each needs its own approved plan): Stage 1 normalisation
and common-interface instances for both envelopes × d3/d5 (including a
certifiable no-transfer family for code-switching/growth paths, and a
distance- and k-preserving boundary schedule), Stage 2 physical circuits,
packed sampler and lifetime cost, Stage 3 lattice-surgery merges with
neighbours for all four winners.  IC/Escape-boundary changes such as C0 are not
adopted without explicit user approval.

Open items recorded by Stage 0: the parity-aware S_sync is a comparison
investigation only (neither it nor the literal formula is adopted); BR_c1 / D1
transition windows are `degraded` (verified weight-1 undetected logical errors at
5×5 / 5×7) and H1's logical map is H rather than identity; the no-transfer
property of BR_c1, BR_fwd, D1 and of both S_sync schedules is **not verified**
(only F_U/F_S compositions are certified); the full-process fault distance is
unknown; Stage 1–3 metrics have no production check yet.
