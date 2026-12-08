# D4: mixed-class two-centre checks (implementation authorized 2026-11-18)

Status: implementation and verification in progress; no production adoption. The following prerequisites have
been met (see `codex_d4_review_20261118.json` and `codex_d4_authorization_20261118.json`):
1. G-OB = (2): the certificate, A1 coverage and assumptions hold, and Codex accepts T-cp.
2. This document has been independently reviewed.
3. The actual user has approved it.

Codex implements the V-rev primitive in `_four_d4.py`, the native-round composition adapter in
`_four_d4_round.py`, and exact algebra searches in `_four_d4_synthesis.py` / `_four_d4_sat.py`.
The 98 primitive support/basis cases and an actual G_pad composition pass two complete signed flow paths.
A small physical merge/split control also passes, including rejection of a deleted split correction.
An actual d3/c0/W g3o0kA merged round now passes the frozen hardware oracle and both complete signed
instrument paths (`20261118-095220-803293`): no bad edges or layer conflicts, 432 kept production flows,
473 base records retained, projected rank 1010 in both paths. Its static Z distance is **1**, with a verified
single-qubit logical error at (-2.5, 7.5), so this candidate is **not adopted**.

A later **g3o0kB** candidate has exact static distances **X=32, Z=15**
(`20261118-104556-506528`, existing exact T-join split, one non-graphlike qubit per type).
Its actual hardware and signed D4 round instrument pass (`20261118-104747-514322`):
15 added single checks, 29 D4 checks, no retained-native fallback, 459 base records retained,
projected rank 977 in both signed paths. This compares the native base plus added checks;
the complete window and actual production instrument are checked separately below.
The round digest is `2b8f8ee107e3541bf1e1e7e5518607c5701613541957f1a0bdf3a283c341f24e`.
The candidate is stored in `d4_d3c0W_g3o0kB_distance_candidate_20261118.json` and remains **not adopted**.

The c0W g3B shared-input body has a fresh 51-body-row plus 3-output-row frame repair.
All 8640 signed relations, 17870 data-error responses and required minimum measurement-flip
responses agree. Complete signed instruments agree in both independent paths before and after
the terminal harness (`20261118-110028-710271`). Deleted output corrections and altered body signs
are rejected. The runtime application binds the complete verified payload, circuit and mapping hashes.
This certifies the shared-code-input body; actual-production-to-window correspondence remains pending.

Its unchanged phenomenological P2 window now has **exact distance 15 for all four observables**
(`20261118-113709-008274`). The earlier fractional bound left observable 3 at 14–15.
The new integer certificate projects every original mechanism onto a necessary detector subset,
enumerates all 16383 nonempty subsets of its 14 hyperedges, and solves the remaining parity T-joins.
12911 subsets are pruned by an exact cardinality bound and 3472 are checked by matching.
Unit-only odd walks are checked separately, including disconnected components. The complete
threshold algorithm also agrees with exhaustive fault-subset enumeration on small controls.
Every observable's weight-15 upper bound is re-injected into the full unchanged circuit.
The portable report is `d4_d3c0W_g3o0kB_P2_certificate_20261118.json`; this is not gate-level distance.

Individual c1N g3A, c2N g3B and c3S g3A candidates also have exact static X=32/Z=15
and pass actual hardware and both signed round paths. Their four P2 observables are each
exactly 15 (`20261118-113838-411257`), with fresh threshold proofs and re-injected upper bounds.
The unchanged declared ideal instrument, split correction and original-frame checks also pass
(`20261118-115039-166926`, `20261118-115450-049822` c1/c2, `20261118-115956-352789` c3).
The first c3 follow-up encountered a not-yet-produced input file; the cited c3 rerun occurred
after that source artifact was complete. Each raw mapping needs its own 51+3 frame repair.
c1's repaired full instrument passes before and after the terminal harness
(`20261118-114651-747803`), and its own sign/output-frame negatives pass
(`20261118-115909-307613`). c2/c3 full frame checks also pass
(`20261118-115410-023237`), including their own sign/output-frame negatives
(`20261118-120516-183199`, `20261118-121137-662654`). All four pinned runtime
frame APIs and protected-source checks pass (`20261118-121327-089184`).
These individual candidates do **not** yet define a common layout:
c1N and c2N use different north-neighbour colours. Common-colour synthesis remains unresolved.
d5 has no accepted candidate; a locally valid trial with verified Z distance 3 was rejected.
The attempted d3 reflection is explicitly rejected for d5 because its physical input tiles
are not isometric. A subsequent c2N search imports only universally necessary ambient-vector
constraints and times out (`20261118-122115-693330`); it establishes no impossibility result.

The actual c0W production logical program passes separately from window correspondence.
Its assembly contains 2368 qubits and 2863209 measurement records. Two explicit computational
adapters produce an identical physical program. The original global-symbol reference assembled
the same counts but was interrupted during its slow prefix check; no completed whole-program
equality result is claimed for that reference. Record-origin rebasing and exact repeated-round reuse preserve
100-round operation/annotation/symbol/state traces, including cache invalidation on changed
corner/CX order (`20261118-121612-581023`, `20261118-121941-721368`,
`20261118-122220-632160`). Early prefix extraction equals the original full-layer extraction
and preserves the exact prefix judges (`20261118-122756-342288`). These are computational
optimizations only, with no changed physical schedule or scientific acceptance rule.

The **actual c0W production input prefix is now verified**: all 225 declared relations
pass the frozen exact backward oracle and both-sign Stim cross-check
(`20261118-125619-723043`). The complete global signed flow spaces also agree
(`20261118-130031-828577`): rank 29823, Pauli rank 3204, record-only dimension 26619,
zero sign disagreements, and all 225 relations in the signed span. The second path
simulates spatially disconnected components independently and lifts every qubit and
record back before global comparison. It preserves every signed generator on small
controls. The actual prefix has 2281 qubits and 27632 records; no spectator is omitted.
The portable evidence is `d4_d3c0W_actual_prefix_certificate_20261118.json`.
Reuse requires exact circuit/relation hashes and a pinned independent proof; changed
signs, records, missing rows and rehashed proof forgeries are refused
(`20261118-130535-972292`). This does not certify the merge/split suffix.

The four actual individual D4 rounds also pass independent packed-operation projection,
cumulative activation accounting and collision/unowned-operation negatives
(`20261118-125052-144338`, including R0/preservation). The diagnostic contains 12032
operation atoms, 2093 records and 4001 declared qubits. Its 52-by-52 pitch is minimal
in the declared positive-integer rectangular family with both tested neighbour
colourings reserved. See `d4_d3_individual_round_packing_20261118.json`. This is a
round-level geometric/composition check; full production packing is still unverified.

The actual c0W full merge/split program passes the unchanged logical instrument, complementary
channel, signed target claim, boundary-state and spectator-decomposition checks
(`20261118-124335-342246`, `20261118-130640-837509`). The target is X_P Z_N in the
original frame; the P-N subcircuit contains 997 qubits and 10041 records. Whole-program
comparison of both computational adapters passes (`20261118-131726-090925`), with digest
`678ea063c04b84bef09c4d9ec8c26f86bbd3669615405dfe3d2b59d4ae024397`.
This is k=0 in the tentative spectator layout, **not full production adoption**.
That earlier program had one 12-layer P post round and two 6-layer N post rounds, whereas
the approved P2 window has two rounds of each. The user subsequently approved the concrete
24-layer proposal in `d4_post_cadence_proposal_20261118.json`. Its implementation and actual
verification are recorded in the approved 2:2 post-cadence section below.
Common layout, d5 and the full required production/packing evidence remain incomplete.

The earlier g3A fixture has five signed window-relation mismatches among all 8859 relations
(`20261118-104354-030463`); these were independently confirmed by the protected backward oracle.
The old fixed g1/N 54-record repair is not transplanted to a different D4 window.
Detailed results and withdrawn intermediate tool outputs are in
`codex_full_padding_packing_20261118.json`.

The optional SAT solver is pinned to z3-solver 4.12.2.0 in `.collab/tools/d4_z3`; the original
research virtual environment is unchanged. Its `pkg_resources` dependency is pinned to setuptools 75.8.0 in
the same isolated folder (`d4-solver-requirements.txt`).

D4 does not use REG, does not replace Z tiles, and uses no non-CSS or twist operations. The lemma assumptions
A1–A5 of `tcms_lemma.md` are unchanged.

The frozen L1 builder can erase a required strip-flux generator by minimizing it modulo a kernel containing
itself. Its source and historical evidence are preserved. `_four_d4_algebra.py` independently constructs the
measurement-update space and the full deformation/flux space and requires agreement; a four-qubit regression
also verifies the missing flux with both complete signed channel paths.

Joint synthesis keeps the Z-selection variables separate from the R-a combination coefficients, enforces
both-centre roles and capacity, and requires the complete local X span, including flux. Verified short logical
errors generate exact necessary distance constraints. Optional strip X-coverage is explicitly a search
restriction; a solver timeout or unverified UNSAT result is never a full-domain impossibility certificate.
The distance witness generator also batches short odd closed walks and stabilizer-equivalent supports;
every support is independently checked. Empty batches are not distance lower bounds. The successful
g3B search accumulated 769 checked short-error cuts in 15 iterations.

## Primitive Π2(a_B, a_A)

**Sites.** a_B (half-integer, class B) and a_A (integer, class A) are free sites that are unit-diagonal neighbours of
each other. Both are reset before use and are never live data.

**Support.** S = S_A ∪ S_B, where:
- S_A ⊆ diag(a_B) is class-A data or strip;
- S_B ⊆ diag(a_A) is class-B data or strip;
- S_A ≠ ∅, S_B ≠ ∅, at least one strip qubit, and |S| ≤ 6.

**Z type, V-rev**
1. R a_B; R a_A
2. CX q→a_B (q ∈ S_A, one per layer); CX q→a_A (q ∈ S_B)
3. CX a_B→a_A
4. CX q→a_B (q ∈ S_A, reverse order): a_B returns to 0
5. M a_A → r1 = parity of Z(S)
6. M a_B → r2. Its deterministic record-only relation is r2 = 0.

**Z type, V-mx**
- Steps 1–3 as in V-rev.
- MX a_B → m_B, which is random. It leaves the data byproduct Z(S_A)^{m_B}, tracked as a signed frame.
- M a_A → r1.
- The instrument before correction is Z(S_A)^{m_B} · Π_{r1}(Z(S)).

**X type.** The full Hadamard dual of the above:
- RX ancillas; CX a→q; CX a_A→a_B (direction reversed); MX.
- The V-mx dual measures M a_B, giving byproduct X(S_A)^{m_B}.

**No individual parity.** Let M_in = {P_in : flow P_in → I whose records ⊆ this primitive's records}. M_in must be
exactly ⟨Z(S)⟩ (respectively ⟨X(S)⟩); Z(S_A) and Z(S_B) must not be measured. This is checked by both full-flow
paths (`flow_space`, fail-closed).

**Retained native checks.** A kept original P/N check can lose its superdense partner when the other check is
removed in the merge. The round adapter first uses the native realization. Only a retained check for which that
adapter actually produces nonlocal fallback edges may be re-realized with V-rev on an existing production pair.
This measures the identical original Pauli; membership in the original input code, both ancillary roles/capacity,
and the complete signed instrument are checked. The original-check path may have no strip support; it does not
add a new Z_new or X-domain candidate. New seam-domain candidates retain the strip-support requirement above.

## Record map for the window correspondence (A3 ③–④)

- **V-rev**
  - The window's Z(S) record w maps to {r1} with sign 0.
  - r2 belongs to no window record. It is a gate-only record-only detector, reported by the raw-flip diagnostic and
    never a G2 condition.
  - F_j for w: solve M·F = e_w. The minimum-weight solution is {r1}, because r2 does not appear in any row.
- **V-mx**
  - w maps to {r1} with sign 0. m_B enters only the signed frame of the following checks that contain S_A.
  - Any window record whose gate image contains the frame correction carries m_B in its R_j. F_j is then solved
    with these shared rows. Example: w1 = r1 ⊕ m_B and w2 = m_B give F_2 = {r1, m_B}, not {m_B}.
  - The correspondence must hold under the mechanism ledger: same identity, probability, response and
    independence, as for the A3 toy with a shared map.

## Hardware, domain and search

- Hardware:
  - every CX is unit-diagonal (q–a_B, q–a_A, a_B–a_A);
  - no live information is reset;
  - a production ancilla may be reused only under the rho conditions (K2 reset, not occupied in that layer);
  - no site is used twice in one layer;
  - every site lies in Res_s ∪ R_d.
- Finite domains:
  - D4a: pairs within radius 2 of the graft, |S| ≤ 4;
  - D4b: every pair in the region, |S| ≤ 6.
- Search:
  - first the R-a dual pre-check (Pi_full ∪ U), which filters out a domain with a certificate;
  - then the MILP-CEGAR search: units of 50, stagnation review after 3 units, conservative counting.
- The X side uses X-type Π2 for mixed-class deformations and flux.

## Verification contract (unchanged from A3)

- The rebuilt round circuit must match the adopted digest.
- The program flow certificate uses two paths and is fail-closed. It covers alpha (spectators), beta (the
  instrument and the complementary channel) and split restoration.
- The static distance must be at least 15. The window correspondence ①–⑥ must hold with the 1:1 mechanism ledger.
  The window distance is labelled as phenomenological only.
- The gate-level hook effect is reported as a diagnostic, never a new criterion.

## Approval boundary

Π2 uses the same hardware pattern as a production superdense pair: two opposite-class ancillas joined by a
unit-diagonal CX. The actual user approved D4 implementation and verification on 2026-11-18. The authorization
record declares the initial test changes; the subsequent round-composition, full merge/split positive control,
and independent integer/Boolean search checks are recorded in the Codex progress records. Production adoption
still requires all original acceptance conditions.

The proposal-only capacity-three diagnostic (`20261118-131139-331896`, six tests passed)
finished without an accepted candidate. The common d3c2N colour-A search timed out
at its first solve. The d5c0W search produced an incumbent requiring one additional
full-span constraint, then timed out at the next solve. Both remain unresolved.
This diagnostic does not adopt capacity three or certify physical impossibility.

## Approved 2:2 post cadence (2026-11-18)

The user approved two 12-layer P rounds, with the selected N running six layers
then idling six layers in each stage. `_four_d4_post.py` implements this as an
explicit extension of the preserved assembler. The other three neighbours
continue their native schedules. The actual d3 c0 W program passes both complete
signed calculation paths with the same program digest:
`eba1c8cfcd012e69e7c21a00a0e57c2afb123560072b05fa0904008ae01d63b9`.

The input prefix and P-N circuit before layer 25391 are byte-identical to the
previous verified program. The post interval is [25391, 25415), N completes at
25397 and 25409, and the cadence gap is empty. All 902 physical post records
transport to the existing window. Six of its 898 declared rows also use earlier
merge records; the complete body check includes these dependencies.

The completed body check transports all 49,942 physical atoms and 8,694 raw
records, all 8,240 body rows and the three output controls. The actual schedule
reproduces all 17,870 data and 8,240 measurement responses over 8,640 relations.
Wrong-qubit and wrong-record controls are rejected. The unchanged window digest
binds the four exact P2 distances of 15. Both complete signed instrument paths
agree before and after terminal readout, including output-frame and sign controls.

The actual premerge 449 input stabilizer signs are verified and mapped into
global records. The four logical Paulis propagate without additional record or
sign corrections. For the formal input comparison only, the existing measurement
splitting with zero SHIFT_COORDS resolves the preserved bundled-MPP flow-generator
issue. Physical gates, records and TICKs stay unchanged. All three output corrections
are translated to the original physical frame after the actual H2 layer and checked
against all 453 terminal rows and the final selected-neighbour reset support.

The independently checked cumulative R/RX cost is 36,729,868, an increase of 17,400
for 12 layers with 1,450 activated qubits. This remains an uncertified-configuration
cost. See `d4_d3c0W_post2_certificate_20261118.json` and
`d4_d3c0W_actual_global_frame_candidate_20261118.json`.

The actual noiseless input/body composition now also passes before and after
terminal readout (`20261118-151004-569361`, six tests passed). The actual side
contains no virtual code-preparation MPPs: all 449 are replaced by the proven
real prefix parities, including constant and dependent rows. Both complete
calculation paths agree, and the projected signed spans have equal ranks
10,704 and 11,157, with no missing or extra flows. A wrong input sign is rejected
by both span membership and exact backward checking. The four logical reference
measurements remain comparison harness operations, never physical records.
Upstream noise-policy correspondence and adopted pipeline integration, common
layout, d5, all 32 required production cases and full packing remain incomplete.

After this input substitution, all 17,870 declared data responses and 8,240
measurement responses still agree over 8,640 relations
(`20261118-151640-774373`, five tests). The data count includes 1,352 mechanisms
at the two initial logical-reference harness slices and 16,518 at physical body
slices. This explicitly does not certify noise throughout the upstream actual
premerge interval or change the declared noise policy.

The same approved 24-layer cadence also passes actual d3c3S production
(`20261118-145014-775137`, five tests passed). Its fresh 225-relation prefix,
complete P-N logical instrument and all boundary states pass. The program digest
is `3c437c881459b94b38ae90209d57b2bc27d4515e656c77acf78c9c6c300cb662`.
This does not yet certify c3's complete actual frame/mechanism transport; see
`d4_d3c3S_actual_post2_certificate_20261118.json` for that explicit scope.

Generalization exposed two concrete limits. The original million-record memory
symbol namespace overflowed during c2 assembly. An explicit private namespace
with five disjoint unbounded symbol classes now resolves to the same physical
records; all four corner schedules, five concurrent slots, cross-limit record
references and the previous memory regressions pass (`20261118-150250-872367`,
15 tests). The actual c2 program passes with this computational repair
(`20261118-150524-414121`, five tests): fresh 225-relation prefix, complete P-N
logical instrument, all boundaries and the 24-layer 2:2 post cadence. Its digest
is `6547082a95d413eb88157897ba880e44ee89db687da77c5c2280a2ee99f4e597`.
The captured physical body now passes complete signed instrument comparison
before and after terminal readout, plus all 18,158 data and 8,384 measurement
responses over 8,774 relations (`20261118-182951-518286`, six tests). Exact
event-graph transport covers 50,935 atoms and 8,913 raw records; all four P2
distances remain 15. Actual upstream input/global-frame bridging remains
separate. See `d4_d3c2N_actual_post2_certificate_20261118.json`.

The adopted c1 P round is 16 layers, while c0/c2/c3 are 12. The approved 12-layer
guard correctly rejected c1. A concrete 32-layer 2:2 proposal is saved in
`d4_c1_post32_proposal_20261118.json`: each 16-layer P stage runs N for 6 layers
then idles N for 10, preserving all existing gates and acceptance criteria.
The user explicitly approved this extension; the authorization is preserved in
`d4_c1_post32_authorization_20261118.json`. The implementation now runs the
unchanged 16-layer P round twice, with N active for six layers and idle for ten
in each stage. The elapsed-clock alignment tail is omitted because N has
already completed exactly two rounds. Local schedule, preserved-gate and 144
retry/offset/frame/side controls pass (`20261118-182613-681010`, 15 tests).
The actual c1 program passes (`20261118-182702-448379`, five tests): the fresh
225-relation prefix, complete two-path P-N logical instrument, all boundaries
and P:N=2:2 cadence agree. Its post interval is [26131,26163); N completes at
26137 and 26153, then idles ten layers per stage. No four-layer alignment tail
is appended. Other cases retain their approved 24-layer cadence.

The actual body also passes complete signed comparison before and after
terminal readout (`20261118-184656-964391`, six tests). Exact event-graph
transport covers 50,332 atoms and 8,769 records. All 17,870 declared data and
8,240 measurement responses match over 8,640 relations; all four P2 distances
remain exactly 15. Frame/sign and wrong-qubit/record controls are rejected.

The actual input/global-output bridge passes (`20261118-185023-449007`, five
tests). All 449 input stabilizer signs, all 10,567 P-N record mappings, the
8,769 directly captured body records, and four logical input witnesses are
verified. The actual side replaces all 449 virtual code preparations with real
prefix parities. Complete signed input/body spaces agree before and after
terminal readout at ranks 10,928 and 11,381, with no missing or extra relations.
The four logical witnesses need no additional records or signs. All three
output corrections are translated to global records and original physical
coordinates and checked against 453 terminal rows each, the actual H2 layer,
and final reset support. Declared responses remain unchanged after actual-input
substitution: 1,352 data mechanisms belong to initial reference-harness slices
and 16,518 to physical body slices. Upstream premerge noise-policy acceptance
is still separate.

The initial bridge attempt correctly stopped at a c0-only prefix-cache miss
(`20261118-184656-645636`). A separate immutable c1 certificate now pins the
completed fresh-prefix check; changed circuits, relations, signs, evidence
hashes and incomplete proofs are rejected. Final evidence and preservation
controls pass (`20261118-185051-064113`, seven tests). No physical gates or
acceptance criteria were changed to address that verification-tool issue.

Independent cumulative activation scans agree with K=37,737,434; the 32-layer
post contributes 46,304 with 1,447 active qubits. The eight layers beyond a
24-layer reference account for 11,576; this remains an uncertified-configuration
cost. Program digest:
`13d269e70c1d7e18923ced8a147f8169d2c2dfab1b2c9703c5cb221ec01fb887`.
See `d4_d3c1N_actual_post2_certificate_20261118.json` for evidence hashes and
explicit limits. Common d3 layout, d5, remaining production/frame cases,
upstream noise policy, adopted pipeline integration and full packing remain
incomplete.

Longer unchanged-capacity searches for common d3 and d5 timed out; the separate
capacity-three d5 proposal continuation also timed out after nine new necessary
full-span cuts (`20261118-144639-704880`). No search timeout establishes
impossibility, and no capacity-three candidate has been accepted or adopted.

## Solo continuation: c2/c3 actual bridges and constrained repair (2026-11-18)

Fresh c2 and c3 actual programs pass (`20261118-204204-757439`,5 tests/1065.53s;
`20261118-204206-416004`,5 tests/1047.04s), with unchanged physical program hashes,
post24 and P:N=2:2. Independent whole-program/post activation scans agree:
c2 K=39,083,086 and post K=35,088; c3 K=37,568,009 and post K=34,776.
These remain uncertified-configuration costs, not adopted resource results.

Complete signed body instruments and all declared window responses pass on the
fresh captures (`20261118-210039-267393`,c2,6 tests/140.54s;
`20261118-210002-241163`,c3,6 tests/138.08s). c2 has50,935 physical atoms,
8,913 captured records,18,158 data mechanisms,8,384 measurement mechanisms and
8,774 relations. c3 has50,375 atoms,8,783 records,17,838 data mechanisms,
8,224 measurement mechanisms and8,626 relations. Both exact event graphs,
preterminal/terminal signed instruments and wrong-qubit/record negatives pass.

Actual input/global-record/body/output composition passes for c2
(`20261118-210039-842562`,5 tests/258.61s) and c3
(`20261118-210629-979776`,5 tests/262.98s). Each uses449 actual input sign rows
and four logical input witnesses. c2 maps10,487 P-N records; its complete ranks
are10,847/11,300. c3 maps10,357 P-N records; its complete ranks are10,689/11,142.
All three physical output corrections are checked against453 terminal rows.
Declared P2 correspondence stays exact; upstream preparation-noise policy,
common layout and production adoption remain separate.

The first c3 bridge check (`20261118-210003-635788`) failed only at the output
suffix verifier after input/composition/response checks had passed. It wrongly
assumed the last P-N layer was H2 even for BA=false; c3 actually ends at its
last post measurement. The verifier now slices at actual B_split_end, requires
zero suffix layers without H2 or one with H2, checks exact H support and reset
exclusion, and rejects extra operations. Synthetic negatives and real c1/c2/c3
captures pass (`20261118-210548-102604`,7 tests;
`20261118-210629-513645`,10 tests including preservation). No circuit changed.

Constrained target repair around validated d3 templates found no accepted
common d3 or d5 candidate (`20261118-204244-322476`,
`20261118-204242-183555`). Restricted UNSAT responses are unverified solver
results, and wider-budget timeouts are not impossibility proofs. A second d5
search around its own rejected distance-three local candidate explicitly cuts
that fault and preserves the distance>=15 requirement
(`20261118-205800-375643`). Budget4 is solver-UNSAT/unverified; budget16 yields
two SAT incumbents and three new necessary full-X-span cuts, then times out;
budget48 also times out. The final checkpoint preserves34 full-span and258
short-error constraints. None of these harness passes is physical acceptance.
Budget assumptions now reuse one model while disabling previous restrictions;
exhaustive small-assignment tests verify retained necessary constraints and
release of earlier budgets (`20261118-204956-511556`,8 tests).

All four individual d3 bridges are now evidenced. Common d3 geometry, accepted
d5, upstream policy/adopted production integration, all32 production cases,
full packing and final resource/decoder/injection/comparison acceptance remain
unfinished. See `codex_remaining_work_20261118.json` for exact check IDs and the
c2/c3 actual-post certificates for hashes. No approval is currently pending.


## Whole-program packing continuation (2026-11-18, Codex solo)

The generic packer now consumes one layer at a time and can omit append-call
origin lists. A separate streaming verifier checks every operation atom,
absolute measurement reference, noise argument, detector coordinate, sweep
input and observable ownership against its source unit. Output Pauli frames
are transported separately, with exact affine-parity/sign and Pauli pullback
checks. Exhaustive small-bit tests and tampered sign/record/qubit/ownership
negatives pass together with existing packing tests and preservation
(`20261118-213942-956698`:20 tests,40.07s).

All four actual k=0 programs have been extracted, including internal IC,
Escape, four neighbour memories, D4 merge, approved post cadence and H2 when
present. Their noiseless hashes exactly match the already checked full
programs. Separate noisy captures preserve the existing frozen internal
IC/Escape channels (`20261118-212400-350370`,6 tests,1171.94s;
`20261118-212401-664355`,6 tests,1250.71s). This does not claim an adopted
full noise policy.

The first full packing attempt failed because Production.q2i is a copy made
before suffix assembly; c0 lacked87 later merge-ancilla coordinates. The
packing input now binds the final q2i from the prior complete body audit to
the exact whole-program hash, requires agreement with every earlier entry,
unique positions and complete index coverage. Protected assembly is unchanged.

The corrected c0/c2 whole-program noiseless pair passes
(`20261118-213525-776359`,5 tests,791.28s):39,726,783 operation atoms,
5,887,475 measurements,5,867,382 detectors,4,746 qubits and26,828 layers.
The minimum integer rectangular reservation lattice is52x52, proven over all
nonzero lattice translations in that declared family. The independently
recomputed activation cost is77,860,354, including2,047,400 from the earlier
finishing unit's tail. Collision and cross-unit CX negative controls fail as
required. The four-program noisy/frame-inclusive check is tracked separately
in codex_remaining_work_20261118.json; this pair result predates its frame
transport check.

These are complete individual programs with differing neighbour choices.
Neither common d3 geometry, d5, all32 production cases, retry policy, final
noise/decoder/injection/comparison/resource acceptance, nor overall completion
is implied by packing preservation.


The four-program noisy packing check has now finished
(`20261118-214504-410951`:7 tests,1548.58s). It checks79,682,576 operation
atoms,11,767,951 measurements and11,727,820 detectors. All12 transported
output corrections have exact Pauli/affine-parity pullbacks. The resulting
9,480-qubit,26,832-layer circuit has uncertified activation cost155,307,542,
including4,189,145 tail occupancy. Collision and cross-unit-gate negatives
and protected-source checks pass. See
`d4_full_program_packing_20261118.json` for report/artifact/source hashes.

Actual retry-prefix work exposed a separate issue in the literal legacy
first-touch rule: frozen DEPOLARIZE1 channels touch unused master sites before
reset. It is not valid simply to remove noise and call retries accepted. The
new diagnostic reset-dominance checker instead checks the complete noisy
success circuit: every tracked qubit must be reset before any operation other
than an unobserved single-qubit noise channel, and every retained output must
be initialized. A local trace-preserving channel before reset is erased by
that reset; a site never subsequently used or retained can be traced out.
Measurements, controls and correlated channels before initialization are
rejected. No physical noise channel, gate or reset is changed.

All four whole-success dominance scans have passed as part of the retry work.
The first new schedule test incorrectly expected explicit resets of neighbour
data at startup. The preserved native memory takes its data state as input
and resets check ancillas; the corrected test requires no data resets across
any retry prefix. Live-prefix comparison also distinguishes Stim's rounded
detector-coordinate text (15/7 becomes2.14286) from physical parameters: every
gate/noise probability, target and record argument remains exact. The current
28-case retry-prefix check is tracked in codex_remaining_work_20261118.json.
These checks do not bypass the legacy full-production restart guard or certify
a complete retry merge/output instrument; that integration remains separate.

The corrected actual retry-prefix check now passes
(`20261118-221355-943896`:17 tests,257.63s), covering all28 cases
(c0..c3, k=0..6). Each k=6 prefix has427 layers and65,600 records;
336 failed internal records are excluded from all success-path references.
Each source k=0 prefix matches the captured physical/noise/record arguments
exactly, with only detector-coordinate text rounding handled explicitly.
All four complete-success reset-dominance scans pass, and all retry prefixes
keep neighbour data unreset, avoid mixed physical operations and retain the
same spatial support. Mutating a fixed failed-attempt reset is rejected.
The hash-bound evidence bundle is `d4_actual_retry_prefixes_20261118.json`.
The full-production legacy restart guard is not changed by this evidence;
complete retry merge/output and final adoption remain open.
