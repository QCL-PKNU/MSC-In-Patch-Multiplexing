# Figure 7: logical error rate versus attempts

Final corrected four-corner data: d=3/5, D=15, p=0.05/0.1/0.2%, r2=5.
Each multiplexed condition has 2,000,000,000 attempts (12 billion total).
Single-site attempt counts differ by condition; they are recorded in measured.csv.
The renderer verifies 240 observed rows, including G=0 and zero-error rows.
The x-coordinate uses the manuscript convention (N+1)/(K+1), not an unmarked N/K substitution.
For d=5, fewer than ten remaining errors trigger a display-only single-site-scaled continuation.
The 21 projected points and scaled pointwise intervals are recomputed and saved separately.
They exclude anchor/model uncertainty and must not be used as measurements.

Run `python -m msc_multiplexing plot --figure figure7 --output results` from the checkout.
Outputs: Figure7 PDF/PNG/SVG, an observations overlay, measured/projected CSVs.
Dependencies: NumPy and Matplotlib. No circuit execution or original study folders are required.
Input hashes and the accepted PNG reference hash are in manifest.json.
