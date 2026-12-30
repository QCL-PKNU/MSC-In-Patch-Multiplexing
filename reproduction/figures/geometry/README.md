# Figure 12: geometry principles and verified layouts

Final user-approved geometry: short filled arrow, aligned N labels, lower centered legend.
The ten layouts contain 253 verified sites: d3 N=12/20/24/48/72, d5 N=5/8/16/20/28
for D=15/19/23/27/31. Panel (d) uses one physical scale. The d5,D15 central singleton
is added separately to four corners; it is an exception to four-site rotation groups.
Support includes all IC data and measurement-ancilla positions across IC time.
Panel (a) uses exact shortest Manhattan distances, not footprint-center distances.
Panel (b) shows six actual color-derived checks and four retained surface checks at one
Escape stage; blue X and surface Z share two data qubits. It is not the full Escape circuit.
Red Z and blue X have expanded supports; input checks are not all unchanged.
Panel (c) rotates both location and orientation. Its face colors differ in meaning from
the corner/edge/interior colors of (d). The center arrow is editorial, not a gate or timing.
These are finite verified configurations, not maximum capacities or a theorem for arbitrary D.
The original d5 final static k=2 criterion is retained. Geometry rendering is not a new
circuit-validation run or a certification of noisy T-state fidelity.

Run `python -m msc_multiplexing plot --figure geometry --output results` from the checkout.
Dependencies: NumPy and Matplotlib. Frozen coordinates/check supports replace live construction.
The renderer rechecks displayed commutation, three distances, rigid rotations and common scale.
verified_sites.csv/coverage.csv preserve the saved site-level validation record.
JSON whitespace was compacted without changing values; manifest.json pins these exact inputs.
The release verification reproduced the accepted Figure12 PNG byte for byte.
