# Figure 11: cumulative correct/error fractions

The same final six four-corner conditions each contain 2,000,000,000 attempts.
Single-site counts retain their separate recorded totals. measured.csv has 228 observed rows.
Correct and erroneous fractions use all attempts as their denominator, unlike Figure 7's E/K.
The d=5 sparse tail uses the single-site E/N curve scaled at the last threshold with >=10 errors
(labels 80/85/70 at p=0.05/0.1/0.2%). Its bands are scaled pointwise Clopper–Pearson intervals,
holding the scale and continuation model fixed; these are not measured multiplexed intervals.
Zero-reference-error thresholds retain upper shading only. Extrapolation is for display only.

Run `python -m msc_multiplexing plot --figure figure11 --output results` from the checkout.
Outputs: complete Figure11 and lower-row Figure11_d5 PDF/PNG/SVG plus separate projected CSV.
Dependencies: NumPy, SciPy and Matplotlib. No circuit execution or old renderers are required.
Input hashes and the accepted PNG reference hash are in manifest.json.
