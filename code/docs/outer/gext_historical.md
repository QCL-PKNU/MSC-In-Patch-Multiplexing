# G_ext review outputs: historical diagnostic (plan-33 rev 6, §E item 2)

Status: historical. The actual user approved the plan-33 §E bundle ("구현해.", 2026-11-13), which turns the G_ext
family into a historical diagnostic.

- `gext_review_d3.json`, `gext_review_d5.json` and `gext_review_pack.md` are kept byte for byte. Their sha256 values
  are in the append-only archive index `code/.outer_locks/gext_review_archive/index.json`, and the archived copies
  are verified by `_four_interface.archive_problems`.
- These outputs and every G_ext checkpoint are never used for any verdict:
  - not for a four_interface certificate;
  - not for a family failure;
  - not for an impossibility claim;
  - not for the layout selection.
- The judge `_four_interface.interface_problems` rejects every row of family `G_ext` as historical.
- The grafted sides go to TCMS (`_four_seam.tcms_case`). G_ext is reachable only through
  `grafted_seam_case(method='gext')`, for diagnosis.
- The d5 G_ext search was stopped by the operator with user approval. Its checkpoints and logs are preserved
  (`/tmp/tcms-d5-retirement-20261113`). Progress made after the last checkpoint is lost, and the user accepted that
  loss. The d5 report is an older-source, non-current record.
- The line numbers in the pack's references belong to the archived source. The references are kept by function name
  only.

The M0 diagnosis (`tcms_m0_d3c0W.json`, `_four_seam.m0_witness`) reads these records only to reconstruct and check
the recorded V4 witness. It is a statement about the historical family only.
