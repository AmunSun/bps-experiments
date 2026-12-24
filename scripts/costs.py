"""Figure 4 and Table 2: count all calls through the first accepted output."""

import math

import numpy as np
import pandas as pd
from paths import ROOT
from scipy.stats import t


def summarize():
    runs = pd.read_csv(ROOT / "trials.csv")
    design = pd.read_csv(ROOT / "design.csv")
    pilot = pd.read_csv(ROOT / "window_pilot.csv")
    points, table = [], []
    assert len(runs) == 5120 and len(design) == 20
    assert (runs.bounces <= runs.proposals).all()
    assert (runs.attempts >= 1).all()
    for method in ("window", "anchors", "smooth", "corrected"):
        axis = "d" if method in ("window", "anchors") else "eps"
        for x, group in runs[runs.method == method].groupby(axis):
            assert sorted(group.rep) == list(range(256))
            cfg = design[(design.method == method) & (design[axis] == x)].squeeze()
            assert (group.d == cfg.d).all() and (group.eps == cfg.eps).all()
            other = group.refresh + group.attempts
            if method == "window":
                trial = pilot[pilot.d == x]
                best = trial.loc[trial.calls.idxmin(), "scale"] / math.sqrt(x)
                assert np.isclose(best, cfg.width)
                other = pd.Series(math.ceil(cfg["T"] / cfg.width), index=group.index)
            unit = 1 if axis == "d" else 2
            terminal = 3 * group.attempts if method == "corrected" else 0 * group.attempts
            assert (group.calls == other + group.proposals).all()
            assert (group.queries == unit * group.calls + terminal).all()
            cost = group.queries.mean()
            half = t.ppf(0.975, len(group) - 1) * group.queries.sem()
            points.append((method, axis, x, cost, cost - half, cost + half))
            if (axis == "d" and x == 256) or (axis == "eps" and x == 1e-6):
                table.append(
                    dict(
                        method=method,
                        bounces=unit * group.bounces.mean(),
                        rejected=unit * (group.proposals - group.bounces).mean(),
                        other=unit * other.mean(),
                        tests=terminal.mean(),
                        per_trial=group.queries.sum() / group.attempts.sum(),
                        attempts=group.attempts.mean(),
                        per_output=cost,
                    )
                )
    assert len(points) == 20 and len(table) == 4
    pd.DataFrame(points, columns="method axis x estimate lower upper".split()).to_csv(
        ROOT / "costs.csv", index=False
    )
    detail = pd.DataFrame(table).set_index("method")
    detail.to_csv(ROOT / "table2.csv")
    print(detail.round(3))


if __name__ == "__main__":
    summarize()
