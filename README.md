# TR-BPS experiments

Reproduction code for Section 6 of Qixuan Sun's *High-Accuracy Sampling by
Smoothing and Terminal Rejection*.
Run on CPU with Python 3.12. All inputs for the default run are included.

| Experiment | What you can reproduce | Paper |
| --- | --- | --- |
| A. Gaussian clocks | Simulate both clocks, select window widths and check query counts | Figure 4A, Tables 2 and 5 |
| B. Terminal rejection | Simulate restarts and direct smoothing, certify parameter rows | Figure 4B, Tables 2 and 5 |
| C. Matched endpoints | Simulate shared paths and recompute paired jackknife intervals | Figure 5C, Table 6 |
| D. Truncated Gaussian ball | Integrate the radial densities and solve for feasible smoothing scales | Figure 5D |
| E1, E3. Logistic regression | Redraw from [archived summaries](records/logistic.json) | Figure 6, Tables 3 and 8 |
| E2. Logistic regression | Tune and simulate four BPS variants, verify TV bounds and recompute query costs | Figure 6, Table 7 |

The windowed BPS baseline in [trials.py](scripts/trials.py) implements
[Algorithm 1 of Lu and Luo](https://arxiv.org/pdf/2607.28413v2#page=8).

The revised [E2 experiment](E2.md) replaces the nominal inputs in v0.1.0.
The old warm-start value of 4 was not an upper bound. The new experiment
uses a common TV error budget and gives both samplers access to both clocks.
With the uniform clock, TR-BPS costs less at the four tightest tolerances.
With the crossing clock the two mean query counts differ by less than 1%
at every tolerance. These comparisons count block queries, not elapsed time.
E1 and E3 still have no trajectory generator in this repository.

## Rebuild the figures and check the tables

From the repository root, create an isolated environment:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

On Windows PowerShell, activation is optional:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce.py
```

The default run reads [records/](records), checks the 20 A/B and 24 E2
parameter sets, recomputes query costs and paired intervals, runs the D quadrature and
generates three PDFs under `output/replay/`:

- `comparison.pdf` (Figure 4), `ablations.pdf` (Figure 5), `double_l1_logreg.pdf` (Figure 6).
- `costs.csv`, `table2.csv`, `bounds.csv`, `terminal.csv`, `reference.csv` and `ball.csv`.
- `e2.csv` (one row per output), `e2_design.csv` (parameters and TV bounds)
  and `logistic.json` (the E2 summary is rebuilt from the individual records).

[check.py](scripts/check.py) compares the five statistical CSVs to
[reference/](reference), all 28 printed numbers of Table 2 to
[costs.tex](reference/costs.tex), and the recomputed E2 summaries to
the archived data. See the [record guide](DATA.md) for the
columns, seeds and methods. Keep Python assertions enabled.

## Run new simulations

```sh
python reproduce.py --simulate ab
python reproduce.py --simulate c --threads 4
python reproduce.py --simulate e2 --threads 4
python reproduce.py --simulate all
```

Choose one command. Each writes to its own `output/simulate-*/` directory.
Unselected panels use the recorded inputs. The last command regenerates A–C
and E2 and reruns the D quadrature. E2 simulates 3,072 outputs; C uses
192 batches of 4,096 paths. Set the thread count no higher
than Numba's available workers. Random seeds are fixed, but numerical
libraries and processor differences can change trajectories. The simulation
modes check count identities and numerical bounds without requiring new
samples to match the original records exactly.

The paper used CPython 3.12.14 and the versions in
[requirements.txt](requirements.txt). The interval checks concern the
parameters of the ideal continuous-time processes. They do not certify
floating-point error in simulated trajectories.

## Citation and license

See [CITATION.cff](CITATION.cff) for citation metadata and
[LICENSE](LICENSE) for the Apache License 2.0.
