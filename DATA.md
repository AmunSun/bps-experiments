# From records to figures

All paths below are relative to this repository. The runner works in
`output/`. It never edits `records/` or `reference/`. The latter contains
the statistical summaries used for comparison, not inputs to plotting.

## A and B · Query cost (Appendices E.2–E.3)

[trials.py](scripts/trials.py) uses [bps_parameters.py](scripts/bps_parameters.py)
for calibration. The Gaussian pilot uses seeds `1100 + j` for 32 starts per
window scale. Evaluation seeds are `200000 + 1000*d + j` for A and
`600000 + 1000*n + j` for B. Here `j = 0,...,255`, and `n` counts tolerances
from 0.05 down to 0.000001 starting at zero. Starts match across methods.

- [design.csv](records/design.csv): the 20 method and parameter combinations.
  `B0` bounds initial chi-square divergence, `C` bounds the reciprocal
  stationary acceptance probability and `F` is the stationary cost coefficient.
  A blank `bias` for the Gaussian signifies no smoothing. [intervals.py](scripts/intervals.py)
  uses 72-place fixed-point bounds to check each horizon and tolerance.
- [window_pilot.csv](records/window_pilot.csv): mean calls for each of seven
  window scales per dimension. The chosen width minimizes this pilot cost.
- [trials.csv](records/trials.csv): 5,120 outputs. A row includes all attempts
  through acceptance. `proposals` counts bounce candidates, `bounces` the
  accepted subset, `refresh` velocity refreshes, `calls` gradients and
  `queries` block queries. `first` and `radius2` are endpoint diagnostics.

[costs.py](scripts/costs.py) checks the call identities. A charges one query
per gradient. B charges two plus three queries per terminal test for the
corrected arm. The windowed method charges one anchor per window, including
the initial one. The cost per trial divides total queries by total attempts.
Intervals in Figure 4 use Student's t with 255 degrees of freedom.

## C · Matched endpoints (Appendix E.4)

[terminal.py](scripts/terminal.py) uses 192 independent batch seeds,
2854101–2854292, with 4,096 paths each. [paths.csv](records/paths.csv)
contains one row per seed and horizon (3,072 rows). Counts at the 16
horizons share paths; observing a checkpoint does not change the trajectory.
`hits` counts coordinates in the central interval and `seven` counts paths
with at least seven coordinates in the smaller interval. The `kept_`
columns restrict these counts to accepted endpoints.

[summarize.py](scripts/summarize.py) checks the event counts, integrates
the reference probabilities and computes paired delete-batch jackknife
intervals. The errors are signed probability differences for specific
events, not estimates of total variation distance.

## D · Truncated Gaussian ball (Appendix E.5)

[ball.py](scripts/ball.py) integrates in radius and independently checks
the result using squared radius divided by two. It compares ten dimensions,
at a common smoothing scale and at a fixed acceptance floor. The peeled
rejection probability is saved separately when acceptance rounds to one.

## E · Logistic regression (Appendix E.6)

[draw.py](scripts/draw.py) uses the first three sections of
[logistic.json](records/logistic.json) for E1–E3. E1 and E3 retain the original
summary data; their seeds and individual trajectories are not available.
E2 replaces the old nominal comparison. Its [design](E2.md) and [individual
records](records/e2.csv) are included.

Each E2 row is one independent output. Seeds start at 25122500 and increase
by one in file order, over the six decreasing tolerances, then the four arms
below, then 128 replicates. All tests and restarts use the same output's
random stream. Replicates are independent across arms.

| Arm key | Bounce clock | Terminal test | Sampler |
| --- | --- | --- | --- |
| direct | Uniform | off | Moreau BPS |
| unif | Uniform | on | TR-BPS |
| plain | Crossing | off | Moreau BPS |
| cross | Crossing | on | TR-BPS |

`attempts` counts trajectories, including failed terminal tests. `refresh`,
`bounces` and `rejected` count refreshes, true bounces and rejected bounce
proposals across all attempts. `calls` is their sum plus `attempts`.
`queries` charges five per call plus eight per terminal test. `x1` to `x16`
are the coordinates returned. The reduction computes means, sample standard
errors of the query means and the separate MYULA projection. Error bars are
1.96 standard errors, not bounds on the output distribution.
