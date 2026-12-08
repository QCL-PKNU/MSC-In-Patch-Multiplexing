# Φ: monotonicity of the C_full window distance in the waiting rounds (plan-08 R6, v2)

Status: proof of the window-family step + mechanical checks on the toy family. Actual-cell premise checks (Φ1–Φ6 per cell × phase × model) and Ψ are **not generated yet** (stage B). Until they are, R6 claims only the finite streams k = 0..6.

During stage A this file is separate from `phi_lemma.md`, because that file is part of the provenance of records that are still being generated. In stage B it replaces `phi_lemma.md`.

## Setting

The approved P2 phenomenological window family is built by `_surface_finish_timeline.c_full_program`. Write

window(n, φ, model) = Prep_N@t0 · W^n · Body(φ, model).

- Prep_N: the noiseless N_T tiles and the reference pairs, then the preparation slice s0.
- W: one N_T tile round (measurements with flip probability p), then its slice (X/Z errors with probability p on the active data).
- Body: the block preparation, the production event order for phase φ, IF-3, and the terminal harness.

**Θ (builder structure).** For the pinned builder sources (`_phi.builder_pin`), W and Body do not depend on n. The relative record offsets of W are the same in every repetition after the first.

There are two mechanism kinds (Φ2): a slice Pauli, and a measurement flip.

## The maps

Let T be the number of N_T tiles, R1 the first waiting round of window(n+1), and s1 the slice after R1.

**δ_n.** Deleting R1 and s1 from window(n+1) gives window(n), with the records after R1 renumbered by −T.

**M** maps detectors of window(n+1) to detectors of window(n):

- i ↦ i for i < T: D(R1) is "prep vs R1" and becomes D'(R1') = "prep vs old R2".
- i ↦ i − T for i ≥ T: D(R2, R1) also lands on D'(R1'), and the two contributions are added by XOR. All later detectors shift by T.

Observables are unchanged.

**Φ** maps mechanisms of window(n+1) to window(n):

- a Pauli in s1 ↦ the same Pauli in s0;
- a Pauli in s0 ↦ itself;
- a flip of an R1 record ↦ ∅;
- any other mechanism ↦ the same mechanism one slice (and T records) earlier.

## Lemma

For every mechanism e of window(n+1): symptom_n(Φ(e)) = M(symptom_{n+1}(e)), and the observable flips are equal.

**Proof sketch.** All detectors before the block body compare consecutive N_T rounds tile by tile (Φ5). Consider each kind of mechanism in turn.

- **Pauli in s0.** It flips R1 and every later round of the affected tiles. Only D(R1) fires, and D(R1) ↦ D'(R1'). In window(n) the same Pauli in s0 flips R1' onward and fires D'(R1').
- **Pauli in s1.** It flips R2 onward. D(R2, R1) fires, and D(R2, R1) ↦ D'(R1'). In window(n) the image Pauli in s0 fires D'(R1'). The supports agree because s0 acts on a superset of the qubits of s1 (Φ3).
- **Flip of an R1 record.** It fires D(R1) and D(R2, R1) of the same tile. Both map to D'(R1') and cancel. No observable contains an R1 record (Φ4).
- **Later mechanisms.** By Θ the circuits after R1 are identical up to the renumbering. Their detectors are reindexed by M, and the detectors that compare the first body round with the last waiting round have the same relative records.

## Consequence

Φ is linear on mechanism sets and maps each mechanism to at most one mechanism. Take an undetected logical error E of window(n+1), i.e. M(Σ symptoms) = 0 with an observable flipped. Then Φ(E) is undetected in window(n), flips the same observable, and |Φ(E)| ≤ |E| (mechanisms may cancel in pairs).

The distance is the minimum mechanism count of this model (Φ6). Hence d(n, φ) ≤ d(n+1, φ) for every n. By induction on n, and because the retry stream k has n_wait(k) = ⌊B_prep(k)/6⌋ and φ(k) = B_prep(k) mod 6 (`_phi.wait_and_phase`), the distance of stream k is at least the distance of the stream with the same phase and the smallest n_wait. The k = 0..6 streams cover every phase.

## Premises checked mechanically (`_phi.premises`, `_phi.check_window_pair`)

| Premise | Check |
|---|---|
| Φ1 | the builder digests equal `PROVEN_BUILDER_PIN` (the sources this proof is for), and Θ holds instruction by instruction (annotations removed) for every consecutive n of the evaluated range: window(n+1) = window(n) with one extra waiting segment, equal to window(n)'s first waiting segment |
| Φ2 | the circuit has no noise instruction other than single-qubit X_ERROR / Z_ERROR, and no noisy measurement other than MPP / M / MX; every circuit-level mechanism (stim `explain_detector_error_model_errors`, all representatives) is one qubit flipped in its channel's basis, or one flip of such a measurement |
| Φ3 | per channel (qubit, basis, probability), the channels of s0 contain those of s1 |
| Φ4 | no R1 record in an observable or probe |
| Φ5 | D(R1) uses prep + R1 records; D(R2, R1) uses R1 + R2 records |
| Φ6 | the distance is the mechanism count of this independent-mechanism model; a hook / correlated model needs a new Φ2 |

## Toy family (tests)

All six phases × D-glob/D-code × n = 1..3 pass: 36 window pairs and 17 070 mechanisms, every one with symptom_n(Φ(e)) = M(symptom_{n+1}(e)). Θ holds for n = 1..14 in all 12 phase/model families. The negative controls are rejected:

- an R1 record placed in an observable;
- the preparation slice removed, and one channel (Z) dropped from it;
- a window from another builder configuration;
- a hook (two-qubit correlated) error, and a DEPOLARIZE2 channel;
- a builder that changes only for n ≥ 13. The full range n = 1..14 catches it; a range n = 1..3 would not, which is why Φ1 checks the whole evaluated range;
- a builder digest that differs from the pin.

## Ψ (noiseless connection for every k)

An inserted failed attempt starts with resets and none of its records is referenced. N_T rounds act as the identity on the code space. The R2 certificate of stream k therefore transfers to k + 6. The mechanical check (certificate of k vs k + 6 under the record map) is part of stage B.
