"""Preserve a parity measurement's record when adjoining data initialization.

After resetting new data, both I -> P and I -> P xor m can be valid ideal
flows. Solving the first flow again with ``auto`` can select the empty record.
Its actual measurement then becomes a separate, unclassified relation instead
of the first endpoint of the repeated-check detector. Use the record of the
measurement round, before adding data resets, to keep that endpoint explicit.
This changes detector bookkeeping, not physical gates or the decoder's rules.
Correctly identified surface-code syndromes are decoded instead of being
mistaken for mandatory discard flags.
"""


def with_round_measurement_records(flows, round_chunk, *, measurement_offset=0):
    """Attach the raw measurement-round record to each start-only/end-only flow.

    The caller's basis, color, center and Pauli support are retained. The raw
    round must measure the same Pauli flow; no detector is relabeled to fit the
    matcher. An offset accounts for physical measurements before the raw round.
"""
    records = {}
    for f in round_chunk.flows:
        if f.obs_key is None and bool(f.start) != bool(f.end):
            key = (f.start, f.end)
            if key in records:
                raise ValueError('ambiguous check flow in measurement round')
            if f.measurement_indices == 'auto':
                raise ValueError('unresolved measurement round')
            records[key] = tuple((m if m >= 0 else m + round_chunk.circuit.num_measurements)
                                 + measurement_offset for m in f.measurement_indices)
    result = []
    for f in flows:
        if f.obs_key is not None or bool(f.start) == bool(f.end):
            raise ValueError('expected start-only or end-only stabilizer flow')
        try:
            indices = records[f.start, f.end]
        except KeyError as ex:
            raise ValueError('stabilizer is not measured by the supplied round') from ex
        result.append(f.with_edits(measurement_indices=indices))
    return result
