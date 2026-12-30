# Figure 13: end-to-end qubit-rounds cost and completion speedup

The final landscape plot contains 40 matched (d,D,p) conditions. Colors are blue d3/red d5,
shades are p=0.1/0.2/0.3/0.4%, and shapes are D=15/19/23/27/31.
C is mean qubit-rounds per accepted output, multiplexing/single. S is mean completion
rounds single/multiplexing. Both include failed attempts, IC, same-state direct Escape,
Memory10 and Gap20 acceptance. A wall-clock interpretation requires equal round duration
and does not include separately unmodeled classical processing.
Horizontal/vertical bars are the released pointwise 95% intervals including both controls;
they are not a joint confidence region. S=C compares factors, not universal net benefit.
Separate d-specific controls are not an equal-LER or absolute-resource comparison.
d3 uses the completed independent 5,509,120-attempt precision release; d5 uses the unchanged
completed precision releases. Four-corner Figure7/11 samples are not pooled into this study.

Run `python -m msc_multiplexing plot --figure tradeoff --output results` from the checkout.
Figure13_tight.pdf is the final manuscript output (183 x 90.2776 mm). The unchanged 183 x100 mm
PNG/SVG/PDF are also rendered; only the final PDF's empty vertical margins are cropped.
The data points, full intervals, linear axes beginning at 0.5 and all styling are preserved.
Dependencies: NumPy, Matplotlib, pypdf. This renderer reads released estimates; it does not
rerun experiments or recompute precision intervals from raw blocks.
ratios.csv/scatter_points.csv contain the final estimates and reciprocal intervals;
absolute_data.csv/source_comparisons.csv retain their underlying released summaries.
Input/reference hashes are in manifest.json and the exact crop box is in crop.json.
