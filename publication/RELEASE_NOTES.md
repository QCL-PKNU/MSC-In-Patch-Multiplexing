# Release notes

## January 2, 2027 — approved Figure 12

The geometry renderer and README preview now use the final style approved on December 30: fainter gray allocation dots, black panel titles and legend labels, and a 7.5 pt legend. The three principles, ten layouts, 253 sites, coordinates, and scientific inputs are unchanged. The output name remains `Figure12` for the existing plotting command.

The experiment implementation, selected circuits, decoder policies, fixed sample plans, and stored results were checked against the current research sources. No scientific update was missing from the December 30 release. Earlier draft figures and manuscript-review files remain outside the reproducibility checkout.

## December 30, 2026 — reproducible experiments

The current checkout now contains the code and inputs needed for the revised paper. The original English introduction, four-corner illustration and attribution, license, and Git history are retained.

- Corrected reflected Escape ordering used by the latest four-corner results.
- Ten optimized full layouts and 253 physical winner branches with their adopted decoder policies.
- Portable full-layout and four-corner runners, fixed plans, small validation runs, and durable checkpoints.
- Exact sufficient statistics for 80 absolute arms and 40 trade-off comparisons.
- One final renderer each for Figures 7, 11, 12, and 13, including the tight Figure 13 PDF.
- Removal of obsolete exploration outputs, duplicate snapshots, earlier renderers, and failed-candidate tests from the current checkout.
- Pinned environment, release regression checks, clean-clone verification, and CI.

The numerical data and scientific acceptance criteria are unchanged. Fresh simulations are independent replicates; stored aggregates reproduce the published estimates and intervals. Historical optimization searches remain in the prior Git commit and the original local research worktree.

See [REPRODUCING.md](REPRODUCING.md) for commands and scope. A compact final validation record is stored alongside this file.
