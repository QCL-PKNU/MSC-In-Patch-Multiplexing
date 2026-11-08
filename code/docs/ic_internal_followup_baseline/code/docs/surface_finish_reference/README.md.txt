# Surface-finish reference plan (provenance)

The surface-finish implementation follows the approved plan-26 of run 20261103-062430-c9cdfc and its
independent review, amended by the 2026-11-06 continuation plan (Stage A: P2 kept as the acceptance model,
C_full acceptance `approved_p2_async_mapping_unresolved`, D-glob / D-code diagnostics only).

| file | sha256 | source in this run |
|---|---|---|
| `plan-26.json` | `c2436c691a1f0ac2f409e6e6405277a2aaf17d23ed20ec969a16005835486ceb` | `.collab/prior-run-context/plan-26.json` |
| `plan-review-26.json` | `1d02b18237911ee6043eddd25631cbfca1ec92e9e93402a17ab3e3c1f4de23c8` | `.collab/prior-run-context/plan-review-26.json` |

The operator copied both files byte-for-byte next to this README and verified the SHA-256 values above.

## Frozen pre-optimisation normalisation reference (R13)

| file | sha256 | provenance |
|---|---|---|
| `code/src/cultiv/_construction/_surface_finish_normalise_ref.py` | `234c6c4f49f833438b5894ff17faf4a47064b925d18879d352853ede2b7344f7` | byte copy of `_surface_finish_normalise.py` before the R13 memoisation edit |

- Created before any edit of `_surface_finish_normalise.py`; `git diff --no-index` of original and copy was empty, and
  the official check 20261107-033726-633191 (`test_ref_frozen`) computed the SHA-256 above.
- Independent cross-check: `surface_finish_fixtures.json` generated 2026-11-06T16:14:54Z under source fingerprint
  `8f69a88588f5217eb33dd08c467419562644735cbe43e12a19cb1e55c441d9fc` records the same per-file digest for
  `cultiv/_construction/_surface_finish_normalise.py`.
- The reference is never edited (``test_ref_frozen``), is not part of the source fingerprint and is imported only
  by the equivalence tests (ref / memo / no-memo comparison).
