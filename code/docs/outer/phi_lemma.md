# Φ: round-deletion lemma for retry streams (R6)

**Status:** this is a corrected draft. It is **not** a completed proof.

- Premise P6 (below) is not verified on any actual cell.
- The lemma has no independent review.

Until both hold:

- `_artifacts.status` keeps `R6_retry_phi` incomplete.
- Every stream is reported for the finite k = 0..6 only.

An earlier version claimed an equivalence. The review (code-review F4) gave a direct counterexample to the
reverse direction. The statement below is only the one direction that a distance lower bound needs.

## Setting

`W_k` is the retry stream with `k` failed attempts. N_T runs its six-layer round continuously from t = 0. The attempt length is A layers.

`W_{k+6}` equals `W_k` with A complete N_T rounds inserted before B_prep. These rounds are inserted during attempts that the success path never reads. When `6 | A`, `W_{k+1}` already equals `W_k` with A/6 complete rounds inserted.

## Premises

The checks are made per cell × phase, on the actual stream (`_retry.py`).

| Premise | Statement |
|---|---|
| P1 | During an inserted interval, every operation that touches N_T acts on N_T qubits only. |
| P2 | No success-path detector, observable or correction references a record of a failed attempt. |
| P3 | Before B_if, the N_T schedule is 6-periodic. Every round after round 0 has the same operations. |
| P4 | Inserted rounds carry the same per-round operations as the other rounds. |
| P5 | No operation couples N_T and the block before B_if. |
| **P6 (not verified)** | For every single fault mechanism f of the declared noise model inside an inserted round R*, take its data residue E_f at the end of R*. In the round before it, R⁻, the model must contain one mechanism that leaves exactly E_f at the end of R⁻. Two cases matter: (a) single-qubit data residues are covered by idle / after-gate depolarisation at the round boundary; (b) a hook (weight-2) residue needs a single two-qubit mechanism with that residue. The noiseless periodicity checks P3 and P4 do **not** establish P6. |

## Statement (one direction)

Assume P1–P6. There is a map Φ from fault sets of `W_{k+6}` to fault sets of `W_k` with these properties:

1. If F is undetected in `W_{k+6}`, then Φ(F) is undetected in `W_k`.
2. If F flips a window observable, then Φ(F) flips the same observable.
3. `|Φ(F)| ≤ |F|`.

It follows that the minimum weight of an undetected logical fault set in `W_{k+6}` is at least that of `W_k`. So `d(W_{k+6}) ≥ d(W_k)`. With explicit evaluation of k = 0..5, all k are then covered.

The reverse implication is false. A lone measurement flip in R* fires two detectors of `W_{k+6}`, yet it maps to the empty set. This does not matter for the lower bound.

## Proof sketch, valid only under P6

Delete one inserted round R*. R⁻ and R⁺ are its neighbours, which are identical by P3.

**Detectors.** The detectors D(R*, R⁻) and D(R⁺, R*) of `W_{k+6}` are replaced by D(R⁺, R⁻) of `W_k`, their XOR. Every other detector is kept. P1 and P5 ensure that no block detector involves R*.

**Faults.**

- A fault outside R* is kept.
- A fault f inside R* is replaced by the P6 mechanism f' that leaves its data residue E_f at the end of R⁻. Its record flips in R* are dropped.

**Undetected ⇒ undetected.** Let F be undetected, so every detector of `W_{k+6}` is 0. Check the detectors of `W_k`:

- D(R⁻, R⁻⁻) is unchanged. f' acts after the R⁻ measurements, provided its flips on R⁻ records are absent. That proviso is itself part of P6. Requirement: f' flips no R⁻ record.
- D(R⁺, R⁻) receives the XOR of the two original detectors, which is 0.
- All later detectors see the same data frame.

**Logical action.** By P2, no observable contains an R* record. The data frame after R⁻ in Φ(F) equals the frame after R* in F, because a CSS round leaves data Paulis on the data.

**Weight.** Each fault maps to at most one fault, by P6.

## Cross-checks only (not part of the proof)

- `retry_lemma_fixture` (exhaustive on a reduced toy)
- witness re-injection
- `d(W_k)` monotonicity in k

## Scope

- Outside P1–P6 the lemma is not applied, and the stream is reported at finite k.
- The lemma concerns window distances and the undetected-logical relation under the declared model. It makes no statistical claim and no T-fidelity claim.
