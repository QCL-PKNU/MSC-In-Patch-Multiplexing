# Working on this reproduction repository

- Read README.md and publication/REPRODUCING.md before changing scientific code.
- Validate with `./collab.sh check publication`. The check launcher does not invoke AI models.
- Preserve the paper's noise model, decoder policies, winner selection, failed-attempt accounting, and fixed sample plans. Do not change acceptance criteria to make a test pass.
- The representative layouts have d3 site counts 12/20/24/48/72 and d5 counts 5/8/16/20/28 for D=15/19/23/27/31. They are not optimal-capacity claims or a theorem for arbitrary D.
- Distinguish four-corner Figure 7/11 experiments from full-layout Figure 13 experiments. Their stage counts, layouts, and reference samples differ.
- Frozen inputs and measured aggregates are scientific evidence. New runs belong under an ignored output directory and must not overwrite or pool into the paper data.
- The validated scope is the Clifford/Y proxy; actual T-state fidelity and full physical distance D are not certified here. The original d5 final static k=2 criterion is retained.
- Existing corner protrusions are permitted. Do not generalize that allowance to arbitrary added Escape hardware.
- Preserve the original English introduction, four-corner illustration attribution, and upstream license.
- No machine-specific worktree or AI tool installation is needed to clone, test, plot, or sample.
