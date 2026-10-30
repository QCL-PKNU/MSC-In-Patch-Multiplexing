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

## 10. Stage 1 — candidate-circuit validation of the packed normalisation (collab plan-12, round 2; verdict/evidence repairs plan-14–16)

```
stage: stage1_candidate_circuit_validation
scope_change: candidate_validation_first_no_transfer_followup
              (user-approved proposal sha256 a5be91154abb2f25db05d79ec0e8ecb36b2b65c44d68165ea2ed8695884b7d53)
no_transfer_certification: unresolved_followup
adopted_candidates: none
full_goal_complete: false
stage2_implementation_approved: false
input_contract: k1_contract_kept; cells violating it are unresolved:input_contract pending the user decision
superseded_artifacts: packing_stage1/ (impl-01) superseded, preserved unmodified, excluded from verify
```

User decision (2026-10-29): "후보 회로 검증부터 진행, 비운반 인증은 후속 해결".  Stage 1
validates concrete candidate circuits for every cell (dcolor 3/5 × envelopes rect 16×17
(−1,−1), square 17×17 (−2,−1), square 17×17 (−1,−1) × winners c0..c3 = 24 cells), keeping
the paper IC corners, the winner's own original grafted Escape (Y production, unchanged) and
the common output P*(E).  No-transfer certification is a separate unresolved follow-up and
not a completion gate here.  **비운반 미인증은 불가능성이나 도구 실패가 아니다.**
**채택된 후보 없음, 전체 목표 미달성.**  User answer to code-review-01: "기존 기준 유지, 실제
출력 규명 후 d5 판단" — the k = 1 input contract is kept; no subsystem/gauge interpretation is
adopted.

**Withdrawn (impl-01).**  The impl-01 conclusion "all 24 cells candidate_failed_within_family"
(artifacts `packing_stage1/`, kept byte-for-byte, no longer verified) is withdrawn.  Reasons
(code-review-01 F1–F7): d5 was evaluated by reading the static k = 2 tile code as a gauge code
(not the approved k = 1 contract); the conditional rank/detector/preparation checks were not a
mandatory gate for every judged window; the protection windows measured extra tile rounds that the
gate/R14/R15 circuits did not contain; the Y-frame and closure checks were unsigned; per-path OPP
evidence was not stored; non-exact upper bounds could become R6 failures; h3 and the candidate slice
diagnostics were missing.  Every result below is from the round-2 inventory.

Sources: `cultiv/_packed_contract.py` (R1/R2/R8 h3/R10), `cultiv/_construction/_packed_certification.py`
(R4–R7 tools), `cultiv/_construction/_packed_normalisation.py` (R3/R9, propagation, parallel
evaluation), `cultiv/_construction/_packed_realisation.py` (R14/R15, R2 extraction),
`cultiv/_stage1_artifacts.py` (R11).  Artifacts: `code/assets/gen/lifetime_cost/packing_stage1_r2/`
(closed inventory of 78 files: contract, R2 extraction, 24 cells, 12 best-path, 12 slice and 24 OPP
files for d3, fixtures, 2 layout SVGs, manifest; fingerprint = the Stage-0 21 files + 6 Stage-1
sources).  Generators: `_construction/_packed_normalisation_run_test.py::test_contract`, `::test_r2`,
`::test_cell[…]`, `::test_best[…]`, `::test_slices[…]`, `::test_opp[…]`, `::test_fixtures`,
`::test_manifest`.  Acceptance (check `pytest-packing`, six Stage-1 metrics, all 0):
`_construction/_packed_normalisation_test.py`, `_stage1_artifacts_test.py`.  Stage-0 sources, tests
and artifacts are unchanged.

### 10.1 Common output contract and winner inputs (R1, R2)

| envelope | reserved (formula) | P* dX/dZ (exact, witness re-verified, = Stim) | G_hw unit edges | H4E2E inside / non-unit edges |
|---|---|---|---|---|
| rect 16×17 (−1,−1) | 578 (578) | 17 / 16 | 1088 | yes / 0 (d3 and d5) |
| square 17×17 (−2,−1) | 613 (613) | 17 / 17 | 1156 | yes / 0 |
| square 17×17 (−1,−1) | 613 (613) | 17 / 17 | 1156 | yes / 0 |

P*(E) = `rect_code(E, A, standard)`: L/R faces Z-type slots, T/B X-type; X_L = X on column
u0, Z_L = Z on row v0; one ancilla per tile centre; idle reserved sites are never cost.  H4E2E u
ranges are [−1, 14.5] (d3) and [−1.5, 14.5] (d5): both dcolors need the data columns u ∈ [−1, 14];
a square has one spare column at u = −2 or u = 15, so both tied origins are evaluated to the end.
Minimality is the Stage-0 family/domain result only, not a code distance.

W_c (all 8 = Stage-0 `winner_code3`).  Conflict classes against T15 (a/b/c/d/e): d3
4/4/5/4/7, d5 12/12/16/12/20; against P*(rect) d3 5/6/5/51/6 (c1: e = 13), d5 14/16/14/57/16
(c1: e = 25).

**R2 actual Escape output** (`stage1_r2_escape_outputs.json.gz`; harness: reference qubit R,
noiseless MPP of every code1a tile and X_R X̄_cc, Z_R Z̄_cc; body = the unmodified Y-production
Escape chunks of the corner; TableauSimulator, 2 seeds, seed independent for all 8):

| (d, c) | Q0 | k_tile | rank S_act / k_act | S_tile ⊂ S_act | extra generators of S_act | entangled outside Q0 | designated pair valid | evaluated with k = 1 contract |
|---|---|---|---|---|---|---|---|---|
| d3 c0–c3 | 226 | 1 | 225 / 1 | yes (225/225) | 0 | none | yes | yes (S_act = S_tile) |
| d5 c0–c3 | 229 | 2 | 228 / 1 | yes (227/227) | 1, Z type | none | yes | **no → unresolved:input_contract** |

For d5 the Escape body fixes one more Z-type operator than the static tile code: its value is the
parity of body records (c0: 17 records, the first at body record 1046 and the rest in the final
rounds; c1: 3 records), it is not re-measured by the final chunk alone, and with it the actual output
has k_act = 1 with the designated logical pair as its logical pair (actual logical weights 15–16).
So the extra degree of freedom of the static d5 tile code is *not* a free gauge qubit after the
Escape: it is a stabilizer whose sign is carried by records.  Under the kept contract (k_tile = 1
and S_act = S_tile) the 12 d5 cells are `unresolved:input_contract`; no path is classified and the
verifier rejects any verdict on them.  **Contract amendment for the user's decision (not
adopted):** evaluate d5 with the actual output group S_act = ⟨S_tile, g_c⟩ (k = 1) as the input
code, where g_c is the extra Z generator valued by the listed body records; every normalisation
path must then keep g_c (or measure it into its record frame), and b must be recomputed on S_act.
Regressions: an outside qubit entangled by the body (CX 0→2) is detected (S(Q0 ∪ R) = 1, pair
invalid); a body measurement fixing an extra stabilizer of a k_tile = 2 code gives k_act = 1 and
S_act ≠ S_tile.  Acceptance recomputation (code review F4): the whole contract artifact (P* of the
3 envelopes × 2 dcolors, winner records, reserved ledgers, h2, h3) and the eight Escape output
extractions are recomputed by the generator payload functions and compared field by field with the
stored artifacts; every cell's R2 record must equal the recomputed extraction, and an R2 artifact
missing one of the eight (dcolor, corner) records is rejected.

b (d3, all four winners): exact static distance of W_c = 15/15 (graphlike BFS = Stim, witness
re-verified); the baseline window (W_c → W_c, 2 rounds) reproduces 15/15 exactly.

### 10.2 Candidate family, S_cand and counts (R3)

REG (20 = order × width × ρσ), GROW / GROW_deferred (sim, seq), BR / BR_B (8 = CW/CCW × sync/seq
× odd first/last, perimeter cuts moved by 2 slots), DIRECT.  Paths: c0 80, c1 1040, c2/c3 720 each
(2560 per (d, E), 15 360 total).  Membership A / D / D_bulk is recomputed by regenerating the path
id and comparing the stage list exactly (a Bell measurement inserted or the order reversed gives
`none`); it is a family label, never a no-transfer argument.

S_cand (one operation list per path, `Cell.path_schedule`): every step's R/M stages followed by its
code's tile rounds as explicit M stages (r_mid = r_end = 2); the path list equals the concatenation
of the segment lists.  R4/R5/R6 windows, R14 and R15 report the hash and n_meas they consumed and R3
compares them (d3 best paths: all equal, e.g. rect c0 n_meas 1073).  Controls: in the 3-qubit fixture
dropping the 2nd-round M(Z_bZ_c) gives an R3 mismatch (4 vs 3) while R5 passes (⟨Z_aZ_b, Z_bZ_c⟩,
rank 2); on d3 rect c0 dropping the last tile measurement of the final round gives one R3 mismatch
(1073 vs 1072) and R5 passes.

α (transversal H on the colour code around the Escape) is a comparison record only (`adoption =
deferred_by_user`): its signed flows give the logical map H (X↔Z) for d3 and d5; γ appears only as
negative-control fixtures; h2 (the BR_B output (B, standard)) is recorded: valid k = 1, distances
17/16 (rect), 17/17 (squares), 240/256 bulk tiles differ from P*.

**h3 static seam diagnostic (R8)** (`stage1_contract.json.gz`, static stabilizer level only): the
hand fixture (P = 2×2, N = 2×2 at u 3–4, gap column u = 2, M = 5×2) reproduces the plan sets
(removed {Z(3,0)Z(3,1)}, 4 added tiles, |T_M| = 9, n = 10, k = 1, Π(added X)·X̄_P·X̄_N = product of
P's X tiles); the malformed seams are rejected ((m1) X-initialised gap fails criterion 3, (m2) a
missing Z seam tile gives k = 2, (m3) N in colouring B removes 3 non-face tiles).  (a) P*(E) with a
standard neighbour on each face (3 E × 4 faces = 12 records): no non-commuting pair, k(P) = k(N) =
k(M) = 1, criteria 3–5 hold, n_nonface_removed = 0 and removed/added/keep equal the expected formulas
in all 12.  (b) the (B, standard) output against the same neighbours is recorded without expectations:
criterion 3 fails in all 12 and 263–264 (rect) / 280 (squares) non-face tiles are removed.

### 10.3 Tools (R4–R6)

* Fast CSS tracker (X/Z sectors as GF(2) masks, signs only in records); Choi harness with a
  noiseless reference qubit (input tiles, X_R X_L, Z_R Z_L measured noiselessly; the two reference
  generators never pivot, so no detector contains r_x/r_z).
* Logical preservation (R4) at the body end τ_B (after the last S_cand operation, before the
  harness terminal measurements), without collapse: correlation matrix C (rows X_R, Z_R; columns
  the designated X̄, Ȳ, Z̄ of the output) and the reference entropy S(R), each by m1 (tracker
  membership), m2 (TableauSimulator peeks, 2 seeds) and m3 (signed flows X_in/Z_in → X̄/Ȳ/Z̄ by an
  independent GF(2) solver over `flow_generators` + signed `has_flow`; an absent flow carries a
  verified certificate row).  Classification: identity; information_loss (S(R) = 0);
  non_identity_unitary (S(R) = 1, a different one-to-one map, e.g. H); output_mismatch (S(R) = 1,
  information outside the designated pair).  Stim 1.14.0 `flow_generators()` gives wrong record
  indices for fused multi-product MPP instructions, so every solver circuit has one measurement per
  instruction plus TICK.
* Gates (R6): G_tool (i) M_B − #random_B = rank(body projection of [D; O_present; T_rel]), (ii) D
  independent, (iii) all independent, (iv) preparation group and tableau signs, (v) noiseless parities
  (D, O_present 0; T_rel the tracker-predicted sign; reference sample + 2 TableauSimulator seeds),
  (vi) C/S(R) agree across m1/m2/m3, (vii) first terminal determinism = C[X][X̄] and O_present bases
  = {b : C[b][b̄] = 1}; a failure is `tool_failure` and the window is never used for a verdict or
  pruning.  The verifier (code review F1) requires every item's fields and re-derives each item's
  result from its stored quantities ((i) ok ⇔ M_B − random_B = rank_body and D / O_present / T_rel
  equal the window record; (iv) ok ⇔ tracker group and tableau signs; (vi) C_m3 and m3_problems from
  the m3 evidence, ok ⇔ m1 = m2 = m3 agreement; (vii) from the terminal record and C) and then `ok` /
  `failed` from the items; a summary that hides a failed or missing item is an evidence error.  The
  m3 evidence of every analysed window (segment units and full windows) is re-checked on the actual
  window circuit: each absent flow's certificate rows annihilate every `flow_generators()` vector
  and hit the target flow, each present flow holds with its stored sign and records (signed
  `has_flow`) and fails with the opposite sign.  The record-space ranks, preparation signs and
  noiseless parities are not re-simulated by the verifier; their stored results are checked for
  consistency.  G_lp: a non-identity class is fail:R4 (distances not applicable).  G_obs: two independent
  observables, then d_win.  T_rel are relations made deterministic by the sequential terminal
  measurements (not emitted as DETECTOR/OBSERVABLE).
* M2 window: ideal measurements, X_ERROR + Z_ERROR per active qubit per slice (after the
  preparation, between rounds, after every reset stage).  d_win exact only for a graphlike DEM (stim
  shortest graphlike error = own BFS); witnesses are re-injected (probability-1 errors: no detector,
  observable flips).  fail:R6 needs a re-injected witness below b or an exact value below b; a
  non-exact upper bound ≥ b is `not_determined`.  Criterion X̄ ≥ b_Z and Z̄ ≥ b_X with b = 15/15; this
  is not a circuit-level fault distance.
* Propagation segment → path: only information_loss (R4) and a verified below-b witness on a
  G_lp/G_obs window (R6), each with (p1) G_tool passed, (p2) the actual tracked group at the segment
  start (R included) equal to ⟨tiles(c_prev), X_R X̄_prev, Z_R Z̄_prev⟩ with no cross generators, and
  (p3) every qubit outside data(c_prev) reset before its first use.  non_identity_unitary and
  output_mismatch are never propagated (the full window decides).
* Fixture results (all as fixed in the plan, harness rounds 0): H → G_tool passes, C = {X→Z̄, Z→X̄},
  S(R) = 1, M_B 2, random 1, O_present 0, T_rel 1, fail:R4(non_identity_unitary); M(Z) → S(R) 0,
  M_B 3, random 2, D 0, O_present {Z}, information_loss, classical correlation [Z]; CE2 bell code with
  M(X0X1), M(Z0Z1) → output_mismatch; plus M(X1X2), M(Z1Z2) → identity; deleted DETECTOR, deleted X
  observable, duplicate detector, missing preparation MPP and dependent observable → tool_failure;
  propagation [CE2, restoration] not pruned (full window identity), [M(Z), any] propagated with
  (p1)–(p3), a (p3) violation not propagated.  Kept regressions: 1-qubit identity (M_B 2, random 0,
  rank 2); ⟨Z0⟩ → M(X0)M(Z0) no detector; 1-qubit H d_win = 1 (stim = BFS = exhaustive); 2×2 window
  exhaustive = BFS = stim = 2; Stage-0 single-layer model: D1 and BR_c1 at 5×5/5×7 give weight 1
  (matches §9.5).
* Parallel evaluation: the per-unit segment windows, per-path OPP rows, slice diagnostics and the
  best-path full checks run in 8 spawned worker processes (`parallel_map`); each job is a
  deterministic function of its arguments and the sources, and results are reassembled in job order.
* Verdict derivation (R9, plan-14–16; `_stage1_artifacts.derive_row` / `derive_full_verdict`, shared
  by the generator and the verifier, never reading a stored verdict).  Stage 1: every performed
  check record must have its status-specific fields and no evidence error (window records, the R3
  consumer hashes, R14 via `r14_check`, R15 via `r15_check`, propagation items with (p1)–(p3), the
  row R2/Pa fields); any error makes the path `tool_failure` and the valid scientific items are
  kept as `secondary`.  Stage 2: the representative verdict is the highest of the valid items in the
  order tool_failure > not_evaluated:input_contract > fail:R4 > fail:R5 > fail:R6 > fail:R14 >
  fail:R15 > fail:R2 > fail:Pa > not_determined > pass; the others stay in `secondary`.  `pass` needs
  a stage-'all' full check (window, R5, R14, R15, R3) plus R2 and Pa, all passing.
* Two terminal paths of a cell (plan-16).  (A) evaluable (the 12 d3 cells): `evaluate_cell` writes
  a pending cell (`integration = pending_best`); the best node computes the class best paths' full
  checks (`best_path_evidence`), writes `stage1_best_*` and then the final cell by the pure
  `integrate_cell` (`integration = final`, `integration_path = best_integrated`,
  `integrated_best_generation_id` = the best file's generation id), which re-derives every row with the
  best evidence and recomputes classes and aggregates.  (B) input contract violated (the 12 d5 cells):
  no best exists; the cell node writes the final cell directly (`integration_path =
  input_contract_not_applicable`, an explicit reason, `integrated_best_generation_id = null`, no
  classes / full checks, every path `not_evaluated:input_contract`).  The verifier decides the
  terminal path from the R2 record and rejects a pending cell, a mismatched id, a swapped path, a d5
  cell with classes or an id, and a d3 cell without its best file.
* Pure recheck (R11): for d3 rect c0/c1/c2 the acceptance test recomputes pending cell → best →
  integration with `final_cell_pipeline` (reading only the separately verified R2 artifact, never the
  stored cell or best) and compares the whole final cell and the whole best with the stored files,
  excluding only `timing`, `seconds`, `generated_at`, per-phase second keys (`*_s`) and the
  provenance id `integrated_best_generation_id` (checked separately by the integration check).
* User Q2 comparison (not a criterion): the original Escape growth transition (colour code → hybrid
  code with the Escape's own reset-basis rule) in the same M2 window gives d_win 3/3 (d3) and 5/5
  (d5) for all four corners (non-graphlike, verified upper bounds), equal to the colour-code static
  distance; the post-Escape criterion b = 15/15 is not replaced by this comparison.

### 10.4 Results per cell (R9; all within the approved family only)

| status | cells |
|---|---|
| `candidate_failed_within_family` (every path an evidence-based fail) | the 12 d3 cells |
| `unresolved:input_contract` (no path classified; §10.1) | the 12 d5 cells |
| `candidate_validated` | none |

No d3 path is `tool_failure`, `not_determined` or `pass`; this is a result for the approved
family only, not a general impossibility, and says nothing about d5.  All 24 final cells have
`integration = final`: the 12 d3 cells `best_integrated` (id = their best file's generation id), the
12 d5 cells `input_contract_not_applicable` (no best, every path `not_evaluated:input_contract`).

Unit of the counts: paths of one cell, each counted once by its representative verdict (R9
priority); "propagated" counts paths whose representative item is a segment result propagated
under (p1)–(p3).  Values from the final cells and the manifest summary of `packing_stage1_r2/`.

| d3 cell | paths | representative verdicts | propagated | best-ordered path (class) | its representative / secondary | full window X̄ / Z̄ (b 15/15) |
|---|---|---|---|---|---|---|
| rect c0 | 80 | fail:R6 80 | 80 | A1 REG(tip_first, all, XX) + GROW sim (A) | fail:R6 (segment) / fail:R6 full window | 15 / 12 exact |
| rect c1 | 1040 | fail:R4 80, fail:R5 800, fail:R6 160 | 240 | A1 REG + GROW sim + BR_before CCW sync first (D) | fail:R6 (segment) / fail:R6 full window, fail:R6 segment | 7 / 7 exact |
| rect c2, c3 | 720 | fail:R4 80, fail:R5 640 | 80 | A1 REG + GROW sim + DIRECT (D_bulk) | fail:R4 information_loss (segment) / fail:R4 full window, fail:R6 segment | information_loss (not applicable) |
| square_a c0 | 80 | fail:R6 80 | 80 | A2 REG(tip_first, all, nb nb) + GROW sim (A) | fail:R6 (segment) / fail:R14, fail:R6 full window | 13 / 14 witnessed upper bounds |
| square_a c1 | 1040 | fail:R5 480, fail:R6 560 | 560 | A1 REG + GROW sim + BR_after CW sync first (D) | fail:R6 (segment) / fail:R6 full window, fail:R6 segment | 9 / 9 witnessed upper bounds |
| square_a c2, c3 | 720 | fail:R5 320, fail:R6 400 | 400 | A1 REG + GROW sim + BR_B CCW sync first (D_bulk) | fail:R6 (segment) / fail:R6 full window, fail:R6 segment | 9 / 9 witnessed upper bounds |
| square_b c0 | 80 | fail:R6 80 | 80 | A1 REG(tip_first, all, XX) + GROW sim (A) | fail:R6 (segment) / fail:R6 full window | 15 / 12 witnessed upper bounds |
| square_b c1 | 1040 | fail:R5 480, fail:R6 560 | 560 | A1 REG + GROW sim + BR_after CCW sync first (D) | fail:R6 (segment) / fail:R6 full window, fail:R6 segment | 9 / 9 witnessed upper bounds |
| square_b c2, c3 | 720 | fail:R5 320, fail:R6 400 | 400 | A1 REG + GROW sim + BR_B CW sync first (D_bulk) | fail:R6 (segment) / fail:R6 full window, fail:R6 segment | 9 / 9 witnessed upper bounds |

* fail:R5 is in every case `construction_invalid`: a BR / BR_B step violates the run rule (e.g.
  rect c1 "side L: slots 1,2 active with bases Z,X").
* fail:R4 (rect c1/c2/c3, 80 paths each) is in every case `information_loss` propagated from the one
  segment unit per cell whose window loses the logical (multi-propagation, plan-14).  The plan-12
  inventory reported these 80 paths per cell as fail:R6; with the R9 priority (fail:R4 > fail:R6)
  the information loss is now representative and the R6 item is kept in `secondary` (e.g. the rect
  c2/c3 best path: representative fail:R4 segment propagation; secondary fail:R4 full window and
  fail:R6 segment).  The full window of that path (DIRECT on 16×17) is independently
  `information_loss`.  Paths with a non_identity_unitary or output_mismatch result: 0.
* Window units per cell (62–81): 60–69 `degraded` (each with a re-injected below-b witness; each is
  the fail:R6 source of some path), 0–4 `protected`, 0–4 `not_determined`, 0–12 construction-invalid,
  0–1 information_loss.  Range of the per-unit minimum witness weight over a cell's source units:
  11–12 (rect c0, square_b c0), 11–13 (square_a c0, rect c2/c3), 1–13 (rect c1, square_a c1/c2/c3,
  square_b c1/c2), 1–12 (square_b c3); b = 15 (requirement X̄ ≥ b_Z, Z̄ ≥ b_X).
* tool_failure: 0 paths, 0 windows.  Full checks: every class best path has a stage-'all' record
  (window, R5, R14, R15, R10, R3, slices) from its best file; no other path needed a full check
  (all have segment evidence first).  The full-check selection (`required_full_checks`) is not limited
  by elapsed time: only segment evidence and the first passing path of a class stop it.
* Best-path full windows (`stage1_best_*`) confirm the degradation independently with the same
  S_cand; G_tool passes in all of them, R5 terminal equality holds for every logical-keeping best path
  (and fails for the information-losing rect c2/c3 best path, whose verdict is fail:R4).

Fields per path: `membership`, `technical` ∈ {pass, fail:<requirement>, not_determined,
tool_failure, not_evaluated:input_contract}, `transfer_cert` = unresolved_followup, `adoption` ∈
{not_adopted_pending_certification (A), pending_user (D, D_bulk, α)}, `overall_goal` =
not_achieved.  A (d, E) common output would be `common_output_candidates_validated` only if all four
corners were candidate_validated (none is).  Slice diagnostics (recorded only, never a criterion) are
stored for the 60–69 fail:R6 source units of every d3 cell (representative or secondary items of the
final cell) and for every logical-keeping best path.

### 10.5 Physical realisation (R14) and the actual Escape junction (R15)

R14 (whole S_cand, including the intermediate tile rounds): centre-ancilla primitives (X: RX, CX
a→q, MX; Z: R, CX q→a, M) reproduce measure, prepare (post-sign), non-destructive and ancilla flows
with unit G_hw edges; the primitive negatives (sign error, missing edge, wrong CX direction, ancilla on
data) are rejected.  Occupancy (plan-16): `resource_violations(initial_live_data, stages, centres,
env_sites)` starts from the actual winner input W_c.data, adds a qubit at its reset and removes it at a
single-qubit measurement, and reports per multi-qubit record `ancilla_is_live_data`,
`ancilla_reused_in_stage`, `non_unit_edge` and `outside_E` with {stage, record, kind, site};
`compile_gate_stages` calls the same function, and the verifier's `r14_check` recomputes it with
W_c.data (never the S_cand code metadata).  Regressions on one 2×2 Z tile with centre (0.5, 0.5):
O-1 (four data) 0 violations, O-2 (centre also live) 1 `ancilla_is_live_data`, O-3 (centre live, then
measured singly) 0, O-4 (centre reset before the tile) 1; the compiled gate stages give the same
violations in all four.  The verifier recomputes the per-record primitive failures (basis and offsets
from the path's S_cand and centre map) and the violations; the controls R14-a … l are rejected:
deleted logical flows, a flipped stored boolean, `physical_ok = false` without failures, a passing
pattern listed as a failure, a wrong `records_checked`, a wrong not-applicable reason, a changed record
number, a failure pattern replaced by another record's, an emptied failure list together with its
boolean, a duplicate failure, a dropped violation and a violation moved to another record.  Every best path: records checked = gate records = n_meas (e.g. rect c0 1073
records, 271 ancillas, 1022 edges) and the gate circuit's data-only flow space equals the ideal MPP
circuit's (rect c0 rank 1537) with a signed sample.  **The square_a c0 best path (A2: REG(tip_first,
all, nb nb) + GROW sim) fails R14** (valid candidate result, no evidence error): 26 `non_unit_edge`
violations and 10 primitive failures (records whose basis/offset pattern is not a unit-edge
centre-ancilla primitive); its
representative verdict stays fail:R6 (R9 priority) and fail:R14 is in `secondary`.  Every other d3
best path has `physical_ok = true` (0 violations, 0 primitive failures).  Superdense tiles
of W_c (12 flows per d3 winner, 37 per d5 winner): for every superdense pair the dependency closure
is extracted by a backward Pauli pass of each pair flow through the actual code3 round chunk; it
reproduces every pair flow with the chunk's own sign, the sign-flipped flow fails, and dropping one
dependent gate is rejected — all 8 winners.  The closures reach 3–10 ancillas beyond the pair (the
flows pass through the CX gates of overlapping opposite-type checks); the impl-01 pair-only
extraction missed these gates and did not reproduce 2 of 12 flows per d3 winner (e.g. the prepare
flow `1 → X·rec[6]` of the tile whose output support differs from its input support).

R15 (every logical-keeping d3 best path; d3 rect c0: 225 actual `a` records, 2040 body records, N =
1073 normalisation records with 1581 detectors): the compiled Escape with `mpp_end_chunk` equals
`gen.compile_chunks_into_circuit(chunks, add_mpp_boundaries=True)` exactly; the actual `a` records
of W_c initialise the detector tracker of N (DEM with allow_gauge_detectors=False is deterministic,
noiseless samples 0 for 2 seeds); the minimum-weight W_c logicals injected at the B/N boundary fire
no detector and flip the observable; a single syndrome error fires a detector; `a` offset, a dropped
`a` record and input re-initialisation are rejected.  On B‖N the signed Y flow holds and its sign
flip fails; the difference Δ between the solver Y frame and F_Y(B) ⊕ F_X(N) ⊕ F_Z(N) lies in the
span of the emitted DETECTORs and its deterministic parity equals the signed sign difference
(reference sample and TableauSimulator); the four negatives (constant sign flip, preparation-record
mismapping, parity outside the detector span, dropped emitted records) are rejected.  The rect c2/c3
best paths lose the logical (DIRECT on 16×17, full window `information_loss`): their gate circuits pass
R14 (`physical_ok = true`), and R15 is `not_applicable` with the reason recomputed from the window
classification (no Y junction exists); the path verdict is fail:R4.  `r15_check` separates evidence
errors (tool failure: missing keys or an empty record, a schedule mismatch, `logical lost` on an
identity window, a non-rejected negative control, a not-applicable reason that differs from the
recomputed classification) from a valid candidate result fail:R15 (non-deterministic DEM, non-zero
noiseless samples, broken error continuity, absent X/Z flow, unsigned Y, Δ not ok).  Δ is re-derived
from its own evidence (code review F2): `parity_matches_sign` ⇔ the compiler-frame sign is ±1 and the
sampled parities are exactly {0} (sign +1) or {1} (sign −1); `ok` ⇔ `in_detector_span` and
`parity_matches_sign`; a contradiction is an evidence error.  Controls: R15-a/b/e/f/g (negatives
emptied, a Y negative deleted, a syndrome control deleted, a wrong reason, an identity window marked
not_applicable) and R15-i/j/k/l (Δ out of span / parity mismatch / parities changed with ok kept true,
ok false with passing details) are evidence errors; R15-c/d/h (DEM not deterministic, the injected
logical not flipping the observable, Δ outside the detector span with ok false) give fail:R15 with no
evidence error and are rejected because the stored verdict or secondary list differs from the
re-derivation.  This is
noiseless gate logic, not a Stage-2 schedule.

R10 (d3 rect c0 best path): cumulative activated positions 543, all inside E; identity holds; no
extra ×4, no cost.

### 10.6 No-transfer: diagnostics only (R7)

History: I(R:K), RES, RT/Lemma T, S and ANC were each refuted as no-transfer criteria by
counterexamples; none is used.  OPP proves only that the eigenvalue of the product O_L = L_K ⊗ F_L
equals the input logical value without records; it does not claim L_K alone, the location of the
information, no-transfer or the absence of re-encoding.  Per-path evidence (`stage1_opp_d3_*`,
every d3 path with valid segments, on its S_cand): the coordinate sets Q0, T_R, T_M1, K, F (stored
once per distinct value) and the reset basis of every F position, and per basis either L_K, F_L,
O_L with its S_0 combination coefficients (α) or the certificate rows of the infeasible GF(2)
system, plus signed
`has_flow(L_K → O_L, [])` and the failure of its sign flip.  The verifier checks the path list of
every part (ids and order = the regenerated path list; status `not_evaluated_invalid_segment` exactly
for the paths whose cell row has an invalid segment, `completed` otherwise) and, for **every**
completed path, first the stored algebra (L_K ⊆ K, F_L ⊆ F with its reset basis, O_L = L_K ⊗ F_L,
L_K = L_in · ∏ α tiles, sign fields, non-empty certificate rows) and then a recomputation on the
path's actual S_cand (sets, the GF(2) system with its solution or certificate rows, and the signed
`has_flow` and its sign flip on the ideal circuit); every stored field must equal the recomputation
(code review F3; before, only one path per file was recomputed).  Rejected: an L_K qubit, an F_L
Pauli, the O_L sign or certificate rows changed; on non-first completed paths of actual parts: the
certificate rows of a stored infeasible basis replaced (the first such path of the d3 rect parts, e.g.
`stage1_opp_d3_rect_c1_p0` paths[16] `A1|REG:tip_first,1,nbnb|GROW:sim|DIRECT`, X basis, 31 rows),
α changed on the last completed feasible path of rect c0 p0, a deleted path, a completed path
relabelled not-evaluated, and an extra forged field.  Fixtures (expectations fixed by hand,
all reproduced; K = Q0 \ (T_R ∪ T_M1), F = T_R \ T_M1):

| fixture | K | F | OPP (X/Z) | Pa |
|---|---|---|---|---|
| CE1: R_Z(1), R_X(2), M(X0X1X2), M(Z0Z1Z2) | {0} | {1,2} | ✓/✓ (X0X2, Z0Z1) | ✓ — logical recoverable from {1,2} |
| CE2: fixed-data teleport (Stage-0 fixture unchanged) | {0,1,2} | ∅ | ✓/✓ (X0X1X2, Z0Z1Z2) | ✓ |
| tile-declared teleport variant | {0,1,2} | ∅ | ✓/✓ | ✓ |
| reviewer 4-qubit | {0} | {1,2,3} | ✓/✗ | ✓ |
| entanglement swapping | ∅ | {2} | ✗/✗ | ✗ |
| collar merge/split | {0} | ∅ | ✗/✓ | ✓ |
| in-channel resource teleport | {0} | {1,2} | ✗/✓ | ✓ |
| grow-then-shrink move = γ (measurement form) | cols 1,2 | col 3 | ✓/✗ | ✗ |
| SWAP; Bell prep + CX; γ (SWAP form, 2×2) | Q0 / {0} / Q0 | ∅ / {1,2} / column u=2 | ✓/✓ | ✗ (multi-qubit U) |
| 3×3→3×4 growth; representative change; product-only growth (3×3 grown down) | Q0 | new column / ∅ / new row | ✓/✓ | ✓ |

CE1 and CE2 pass OPP and Pa although the logical becomes recoverable elsewhere: OPP, Pa, Pb and
membership do not exclude transfer.  `transfer_cert = unresolved_followup` for every path; the
artifact verifier rejects any other value, `instance`/`adopted` labels, failures citing the
missing proof, tool failures classified as scientific failures and `overall_goal = achieved`.

Cases: A (own-corner IC → winner selection / loser reset → own-corner original grafted Escape →
local normalisation and outer extension) is the reviewed family (membership A); B (moving the
winner before Escape) is structurally excluded (every Stage-1 channel starts after the original
Escape at the winner's corner); C (measurement-mediated move to another subsystem while the patch
stays connected) cannot be excluded in general by the present diagnostics (CE1/CE2) — it belongs
to the certification follow-up; D (in-place boundary variants: BR, boundary-only DIRECT) and
D_bulk are computed candidates with `adoption = pending_user`.

### 10.7 Validation and timing (measured 2026-10-30)

| run (`./collab.sh check …`) | result | seconds |
|---|---|---|
| `pytest-packing` generator nodes (contract + r2; 24 cells; 12 best; 12 slices; 24 OPP; fixtures; manifest), 12 calls, 2–3 concurrent | passed | 3–243 per call; every node then asserted < 240 (assertion removed in the code-review-03 repairs; node times are recorded only) |
| `pytest-packing`: `_stage1_artifacts_test.py` alone (+ 3 fixed), plan-12 recheck (stored-cell based) | 5 passed | 99.4 (genuine verify 85.3, of which recheck 13.2 / 37.1 / 14.6 and OPP semantic 18.1) |
| `pytest-packing`: `_stage1_artifacts_test.py` alone (+ 3 fixed), plan-16 pure recheck | 5 passed | 262.2 |
| `pytest-packing`: `_packed_normalisation_test.py` alone (+ 3 fixed), plan-16 | 9 passed | 20.8 |
| `pytest-packing`: 3 Stage-0 + 2 Stage-1 acceptance files (+ 3 fixed), plan-16 final | 16 passed, 12 metrics 0 | 288.2 (artifact test phases: pure regeneration 127.7, genuine verify 22.5, semantic forgeries 39.1, four file-level tamper verifies 15–16 each) |
| `pytest`: seven existing targets (+ 3 fixed), plan-16 worktree | 93 passed, 23 metrics 0 | 267.4 |
| `pytest-packing` generator nodes after the code-review-03 repairs (contract + r2 + 24 cells; 12 best, 12 slices, 18 OPP; remaining 6 OPP + fixtures + manifest) | passed (the middle call was interrupted after its nodes were written; the rest completed in the last call) | 1011.2; —; 142.3 |
| `pytest-packing`: 3 Stage-0 + 2 Stage-1 acceptance files (+ 3 fixed), after the code-review-03 repairs | 16 passed, 12 metrics 0 | 629.2 (artifact test phases: pure regeneration 127.3, genuine verify 300.8 — every OPP path and every window's m3 evidence now recomputed —, semantic forgeries 37.7, four file-level tamper verifies 18.8–20.2 each) |
| `pytest`: seven existing targets (+ 3 fixed), after the code-review-03 repairs | 93 passed, 23 metrics 0 | 284.6 |
| follow-up (code-review-04 F1, full-check time limit removed): science digests before the source change (`.collab/checks/20261030-214722-264697`) and after the regeneration (`.collab/checks/20261030-223341-023524`), `_stage1_artifacts_test.py::test_stage1_science_digest_record` | equal: combined `883040ea…a6b3`, all 78 files (76 JSON rewritten, 2 SVG byte-identical) | 15.3; 15.3 |
| follow-up generator nodes: contract + r2 + 24 cells; 12 best; 12 slices + fixtures ‖ 24 OPP (2 concurrent); manifest | passed | 1042.7; 433.6; 1154.6 ‖ 387.7; 5.4 |
| follow-up `pytest-packing`: 3 Stage-0 + 2 Stage-1 acceptance files (+ 3 fixed; `.collab/checks/20261030-223413-503208`) | 18 passed, 12 metrics 0 | 669.1 (pure regeneration 121.9, genuine verify 327.3, semantic forgeries 40.1) |
| follow-up `pytest`: seven existing targets (+ 3 fixed; `.collab/checks/20261030-224601-151079`) | 93 passed, 23 metrics 0 | 273.5 |

Before the runtime repair the artifact acceptance alone took 242.3 s (the serial recheck of the three
d3 rect cells took 206 s), above the plan's 200 s stop-and-ask threshold; the user answered "기준
유지, 병목 보완 후 계속".  The repair parallelises the deterministic per-unit evaluations (§10.3); no
check, criterion or recheck was removed.  The plan-16 pure recheck recomputes pending cell → best →
integration for the three cells (serial measurement for rect c1: evaluate 44 s, best 36 s,
integration 0.3 s), which raised the artifact test to about 262 s; under the operator-confirmed
operating policy of 2026-10-30 the 200/240/300 s figures are recorded only and are no longer stop
conditions.  A measured alternative (the three cells' pipelines in three concurrent processes: 91 s
versus 134 s for the batched pipeline) was not adopted; the recheck scope is unchanged.

### 10.8 Limits and follow-ups

Statements are ideal-measurement M2 window results and noiseless gate logic; no circuit-level
fault distance, schedule, hook error, decoder or cost is claimed.  What was performed: every d3 path
has segment evidence (a construction-invalid unit or a propagated segment result); the full window,
R5, R14, R15, R10, R3 and slices were run on the best-ordered path of every (cell, class) and
integrated into the final cell; OPP evidence for every d3 path with valid segments.  d5 was not
classified (input contract; no best evidence exists for it).  Hypotheses that remain hypotheses:
whether any normalisation outside the approved family keeps b (the d3 failures are of this family:
every cell has 60–69 degraded window units with witnesses of weight 1–13 < 15); topological
obstruction for c2/c3; whether the d5 amendment of §10.1 changes the d5 picture.  The full-check stage
records elapsed time but does not skip a required path because time has elapsed (the former per-cell
limit was removed on 2026-10-30; it had never been reached in this inventory).  Follow-ups (each needs its own approved plan or user decision): the d5 input
contract amendment, the no-transfer certification, user adoption decisions for D / D_bulk / α, a
normalisation family that keeps the post-Escape protection (not proposed here), Stage 2 (physical
schedule, packed sampler, lifetime cost) and Stage 3 (neighbour-patch operations).
