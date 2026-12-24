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
| E. Double-L1 logistic regression | Redraw the three panels from [archived summaries](records/logistic.json) | Figure 6 |

The windowed BPS baseline in [trials.py](scripts/trials.py) implements
[Algorithm 1 of Lu and Luo](https://arxiv.org/pdf/2607.28413v2#page=8).

The original trajectory generator and individual runs for E are not included.
Redrawing Figure 6 does not rerun the logistic regression experiment.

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

The default run reads [records/](records), checks the 20 A/B parameter sets,
recomputes query costs and paired intervals, runs the D quadrature and
generates three PDFs under `output/replay/`:

- `comparison.pdf` (Figure 4), `ablations.pdf` (Figure 5), `double_l1_logreg.pdf` (Figure 6).
- `costs.csv`, `table2.csv`, `bounds.csv`, `terminal.csv`, `reference.csv` and `ball.csv`.

[check.py](scripts/check.py) compares the five statistical CSVs to
[reference/](reference) and all 28 printed numbers of Table 2 to
[costs.tex](reference/costs.tex). See the [record guide](DATA.md) for the
columns, seeds and methods. Keep Python assertions enabled.

## Run new simulations

```sh
python reproduce.py --simulate ab
python reproduce.py --simulate c --threads 4
python reproduce.py --simulate all
```

Choose one command. Each writes to its own `output/simulate-*/` directory.
Unselected panels use the recorded inputs. The last command regenerates A–C
and reruns the D quadrature; E always uses the saved summary. C is the
longest run: 192 batches of 4,096 paths. Set the thread count no higher
than Numba's available workers. Random seeds are fixed, but numerical
libraries and processor differences can change trajectories. The simulation
modes check count identities and numerical bounds without requiring new
samples to match the original records exactly.

The paper used CPython 3.12.14 and the versions in
[requirements.txt](requirements.txt). The interval checks concern the
parameters of the ideal continuous-time process. They do not certify
floating-point error in simulated trajectories.

## Citation and license

See [CITATION.cff](CITATION.cff) for citation metadata and
[LICENSE](LICENSE) for the Apache License 2.0.
