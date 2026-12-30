# Cultivation implementation

This directory retains the required implementation from **Magic state cultivation: growing T states as cheap as CNOT gates**, together with the in-patch multiplexing extensions. Its original [license](LICENSE) is preserved.

Use the repository-root [setup instructions](../README.md) and [reproduction guide](../publication/REPRODUCING.md). The maintained workflows are `python -m msc_multiplexing ...` from the editable checkout. Old dated entry points have been replaced by portable commands; their history remains in Git.

`src/gen/` supplies circuit chunks, layers, noise and geometry; `src/cultiv/` supplies cultivation and decoding; retained `src/latte/` modules support baseline utilities. `src/msc_multiplexing/` contains the paper workflows. `tools/make_circuits` remains available for supported baseline circuit families, separately from the selected optimized full-layout inputs.
