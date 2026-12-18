Paired image bootstrap for AP@0.5

Settings
- Seed: 42
- Resamples: 1,000
- Images per resample: 500, sampled with replacement.
- Pairing: the same image draws were used for every pipeline within each detector, and were also shared across detectors.
- Bootstrap calculation runtime: first 1,000 = 209.48 seconds. The planned second 1,000 was not run because the first pass exceeded the 180-second threshold.
- Full same-seed replay check: 209.90 seconds.
- Processing chunk: 4 resamples.
- Tie handling: each condition was stably sorted once by descending score; original cache order breaks equal-score ties.
- AP: project all-points interpolation with reverse precision envelope; weighted TP and detection cumulative sums use float64.
- Differences and intervals are in AP percentage points. Point estimates use the saved full-sample AP values. No p-values were computed.

Checks
- Unit weights reproduced all 24 saved AP values within 1e-12.
- Explicit expanded-list AP matched the weighted method for 20 resamples × 24 conditions; maximum absolute difference was 1.55e-15.
- Self-comparisons are exactly 0 with interval [0, 0].
- Every comparison point-estimate sign matches the difference between the saved AP values.
- Full rerun with the same seed produced identical bootstrap AP arrays.
- Cache image IDs and order were consistent across all conditions.

Unexpected behavior
- The main process exited with code 134 while producing the figures, after all numerical checks and CSV/distribution writes had completed. Both figures were then generated successfully in a separate lightweight pass from the saved comparison CSV. Numerical outputs were not recomputed or changed in that pass.
