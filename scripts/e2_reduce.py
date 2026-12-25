"""Recompute the E2 design, certify ideal-law bounds and reduce raw costs."""

import json
from math import ceil, exp, log, sqrt

import numpy as np
import pandas as pd

from e2_design import ARMS, BIAS, D, EPS, GAP, REPS, SEED, WARM, select
from intervals import I, PI, SCALE
from paths import ROOT
from warm import warm_bound


def verify(p, eps):
    # 2*cos(pi/32) by half-angle identities.
    nd = (2 + (2 + (2 + I(2).root()).root()).root()).root()
    a = I(1) / 1200
    t = I(15).root() * nd
    theta = t / (t + 4)
    s = I(p["scale"])
    ef, eg = 2 * s * theta / 15, 2 * s * (1 - theta) / 16
    assert s.l > 0 and s.u <= SCALE
    # The simulated gamma is taken as given; use a slightly smaller r
    # for this certificate to avoid relying on equality after rounding.
    r = I(p["r"]) - I("1e-9")
    y = I(p["gamma"]) / a.root() - r
    assert r.l > 0 and y.l > (2 * r).u and (2 * r**2).u < SCALE
    assert (r * (y + 5 * (8 / PI).root() + 50 / y)).u < SCALE
    A = ((1 + 2 * r**2) / (1 - 2 * r**2)).root()
    bias = I(0) if p["terminal"] else I(11) / 15 * (15 * ef**2 + 16 * eg**2)
    M = s.exp() * WARM - 1
    budget = I(str(eps)) - bias
    assert budget.l > 0
    C = s.exp() if p["terminal"] else I(1)
    variance = C / 4 + (C - 1) * budget**2
    bound = bias + A * (M * variance).root() * (-r * a.root() * p["horizon"]).exp()
    assert bound.u <= I(str(eps)).l
    return bound.upper(16)


def projected_cost(part1, eps):
    # MYULA remains an extrapolation, never a certified BPS cost.
    c = np.mean(
        [
            (
                part1["methods"][f"MYULA (h={h})"][-1]["edge_abs_err"]
                - part1["smooth_edge_bias"]
            )
            / h
            for h in [0.02, 0.005]
        ]
    )

    def cost(s):
        beta = 0.49 + (part1["beta_unif"] - 0.49) / s
        h = min(1 / beta, eps / (3 * c))
        T = log(1.5 * sqrt(WARM * exp(s) - 1) / eps) / GAP
        return 5 * ceil(T / h)

    grid = np.geomspace(2**-12, min(1, sqrt(eps / (3 * BIAS))), 65)
    s = float(min(grid, key=cost))
    return cost(s), s


def reduce():
    assert warm_bound() < WARM
    data = json.loads((ROOT / "logistic.json").read_text(encoding="utf-8"))
    data.pop("elapsed_sec", None)  # old combined run, not a timing for this E2
    runs = pd.read_csv(ROOT / "e2.csv", float_precision="round_trip")
    assert len(runs) == len(EPS) * len(ARMS) * REPS
    assert np.isfinite(runs.filter(regex="^x").to_numpy()).all()
    counts = runs[["attempts", "refresh", "bounces", "rejected", "calls", "queries"]]
    assert (counts >= 0).all().all() and (counts % 1 == 0).all().all()
    assert (runs.attempts >= 1).all()
    assert (
        runs.calls == runs.attempts + runs.refresh + runs.bounces + runs.rejected
    ).all()
    rows, checks = [], []
    for i, eps in enumerate(EPS):
        q, s = projected_cost(data["part1_highprec"], eps)
        row = dict(eps=eps, myula_Q=q, myula_scale=s)
        for j, arm in enumerate(ARMS):
            p = select(eps, arm)
            limit = verify(p, eps)
            z = runs[(runs.arm == arm) & (runs.eps == eps)]
            start = SEED + (i * len(ARMS) + j) * REPS
            assert np.array_equal(z.seed.to_numpy(), np.arange(start, start + REPS))
            if not p["terminal"]:
                assert (z.attempts == 1).all()
            assert (
                z.queries == 5 * z.calls + 8 * int(p["terminal"]) * z.attempts
            ).all()
            row[arm + "_Q"] = float(z.queries.mean())
            row[arm + "_Q_se"] = float(z.queries.sem())
            row[arm + "_trials"] = float(z.attempts.mean())
            row[arm + "_rejected"] = float(z.rejected.mean())
            row[arm + "_scale"] = p["scale"]
            row[arm + "_T"] = p["horizon"]
            checks.append(dict(eps=eps, arm=arm, **p, tv_bound=limit))
        rows.append(row)
    data["part2_highacc"] = dict(d=D, M=REPS, gap=GAP, warm_plus_one=WARM, rows=rows)
    (ROOT / "logistic.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8"
    )
    pd.DataFrame(checks).to_csv(ROOT / "e2_design.csv", index=False)
    print(
        f"E2: {len(checks)} ideal-law checks passed, {len(runs)} output costs recomputed"
    )


if __name__ == "__main__":
    reduce()
