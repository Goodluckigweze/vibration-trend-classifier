# Vibration Trend Classifier

Entry for the make.fun competition **"Vibration Trend Classification and
Onset Estimation"** ($20, closes Dec 6 15:00 WAT).

## What it does

`main.py` (Python 3.13, standard library only) reads one JSON line per `.in`
file from `MAKEFUN_INPUT_DIR` (default `/input`) — keys `timestamps` and
`values` — and writes one JSON line per matching `.out` file to
`MAKEFUN_OUTPUT_DIR` (default `/output`) with keys `label` and
`onset_time`.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`. `onset_time` is a number inside the input time range
for a change, otherwise `null`.

## Method

All work is on log-amplitudes, so multiplicative level changes become
additive shifts.

1. **Floor detection.** Inactive periods log a low "floor" level
   (~0.02–0.12) far below any active baseline. The largest log-gap in the
   sorted values splits floor from active when the split is wide (≥0.35
   log) and the low cluster is either interleaved through the series or a
   single contiguous block with a tiny median. The split search runs to
   `n−3`, not `n//2`, so a floor that is the majority of readings is
   still found (10 active among 80 floor readings is
   `insufficient_data`, not `no_change`).
2. **Glitch flagging.** An active reading more than 3× away from the
   medians of its neighbours on both sides is an isolated sensor glitch.
   Glitches stay in the active set for the insufficient-data counts but
   are excluded from level estimation.
3. **Rules A/B.** Fewer than 15 active readings, or an active span under
   14 days, is `insufficient_data` regardless of shape.
4. **Block medians** (≤60 blocks) summarise the cleaned series.
5. **Spike scan.** An elevated middle region that returns to (near) its
   earlier baseline, with an upper-envelope check so operating-level
   cycles cannot masquerade as a spike. The scan uses finer blocks
   (≤120) so a multi-day spike in a 365-day series is not diluted away,
   takes the earliest window among near-max scores (a sub-window of the
   true spike can score higher than the full spike), expands to adjacent
   elevated blocks, and requires a sustained recovery (the lower quartile
   of the 10 days after the spike near the baseline, so a ramp-step is
   not called a spike). Onset is the first reading above 1.35× the
   pre-spike level.
6. **Step scan.** The split minimising |block median − segment median|
   cost, with plateau / pre-level stability and a return-to-an-earlier
   regime guard; the onset is refined by a noise-adaptive sustained
   threshold crossing, else by a median-deviation cost. When the split
   sits across an inactive gap and the level changes across that gap,
   the onset is anchored at the last pre-gap active reading instead of
   wherever the refinement drifted to afterwards.
7. **Rise scan.** A flat baseline plus a linear-in-value fit, scored by
   a winsorised sum of log residuals. The onset blends the fitted knot
   with a 7-reading-median crossing (baseline from the first quarter of
   readings, threshold above the upper noise tail, gap-aware so a change
   inside a sampling gap is placed at the gap midpoint). When the blend
   is much later than the iterated back-extrapolation of the fitted
   post-onset line to the baseline (the crossing fires late on slow or
   accelerating rises), the onset is pulled toward that intersection —
   fully for a clearly accelerating (convex) post segment, mostly
   otherwise.
8. A step whose post segment keeps rising is a `sustained_rise`.
9. **Rule C.** A clear upward departure only at the very end with 2–5
   elevated readings is `insufficient_data`.
10. Otherwise `no_change`.

Confirmed changes must have ≥6 readings spanning ≥10 days before the
onset and ≥7 readings spanning ≥14 days after it. Output is
deterministic; one bad case cannot crash the others (it is reported as
`insufficient_data`).

## Verification

- 8/8 public examples pass (label + onset within the checker's 4-day
  tolerance): dev-1 sustained_rise 38.85 (ref 42.09), dev-4 step_stable
  74.088 (exact), dev-6 step_stable 50.39 (ref 50.99), dev-7
  spike_recovery 38.71 (ref 38.99), dev-2/5/8 no_change, dev-3
  insufficient_data.
- 37/54 on a 54-case synthetic probe suite mimicking the observed
  patterns (linear / slow / accelerating / two-stage rises, steps incl.
  across gaps, spikes incl. 3-day spikes in 365-day series, no-change,
  rules A/B/C). Per-defect results: rule-A floor-majority now passes;
  all 6 dense-365 3-day spikes pass (within ±0.3d; the original missed
  4 of 6); all 6 step-across-gap cases pass (the gap-end small step was
  +7.4d, now −8.0d inside its wide bracket); accelerating rises improved
  (quadratic +17.6d → +9.3d at day 30, gentle +14.3d → +5.2d at day 42)
  and a 1%/day linear rise at day 42 now passes (−0.5d, was +12.0d).
  Known remaining weakness: slow (0.5%/day) and two-stage rises are
  still late (+11 to +23d) and slow rises are mislabelled step_stable —
  near the onset the rise signal is smaller than the operating-cycle
  amplitude, so no local estimator separates it reliably; see the
  session notes for the experiments (quadratic fits, rolling slopes and
  changepoint scans were all tried and are less stable than the
  iterated intersection kept here).
- Runtime ~0.24 s on a 30,000-reading series (limit 1.2 s per test).
  Deterministic (byte-identical reruns). Edge cases (4 readings,
  constant series, two alternating levels) do not crash.

## Files

- `main.py` — the entry (stdlib only: `json`, `math`, `os`,
  `statistics`, `sys`).
- `README.md` — this file.
- `LICENSE` — MIT.
