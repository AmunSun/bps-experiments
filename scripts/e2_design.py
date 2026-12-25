"""E2: tune BPS over analytic cost proxies before generating any paths."""

from math import ceil, cos, exp, gamma as gamma_fn, log, pi, sqrt

import numpy as np

D = 16
GAP = 1 / 1200
WARM = 26_000_000  # upper bound on 1+chi^2, verified in warm.py
EPS = (0.05, 0.01, 0.001, 0.0001, 0.00001, 0.000001)
REPS = 128
SEED = 25122500
ARMS = ("direct", "unif", "plain", "cross")
NORM_D = 2 * cos(pi / (2 * D))
THETA = sqrt(D - 1) * NORM_D / (sqrt(D - 1) * NORM_D + sqrt(D))
ETA_F = 2 * THETA / (D - 1)
ETA_G = 2 * (1 - THETA) / D
# If pi_s is the reweighting by exp(-R), TV <= E_pi[1-exp(-R)].
BIAS = (2.2 / 3) * ((D - 1) * ETA_F**2 + D * ETA_G**2)
# Three moments of the standard normal needed for the mixing and cost bounds.
M3 = sqrt(8 / pi)
SPEED = sqrt(2) * gamma_fn(8.5) / gamma_fn(8)
BIG_D = 1 + sqrt(D)


def parameters(scale, y, eps, terminal, crossing):
    beta = 0.49 + (NORM_D**2 / ETA_F + 1 / ETA_G) / scale
    r = 1 / (y + M3 * BIG_D + 2 * BIG_D**2 / y)
    gamma = (y + r) * sqrt(GAP)
    prefactor = sqrt((1 + 2 * r**2) / (1 - 2 * r**2))
    chi = exp(scale) * WARM - 1
    bias = 0.0 if terminal else BIAS * scale**2
    mass = exp(scale) if terminal else 1.0
    budget = eps - bias
    variance = mass / 4 + (mass - 1) * budget**2
    horizon = ceil(log(prefactor * sqrt(chi * variance) / budget) / (r * sqrt(GAP)))
    assert r > 0 and 2 * r <= y and 2 * r**2 < 1 and 0 < budget <= eps
    assert (
        0 < scale <= 1
        and prefactor * sqrt(chi * variance) * exp(-r * horizon * sqrt(GAP)) <= budget
    )
    # ||gradient|| <= 4.4 sqrt(d) for every smoothed target.
    rho = 0.49 if crossing else beta
    rate = 4.4 * sqrt(D / (2 * pi)) + sqrt(2 * rho / pi) * SPEED
    proxy = mass * (5 * (1 + horizon * (gamma + rate)) + 8 * terminal)
    return dict(
        scale=scale,
        y=y,
        beta=beta,
        r=r,
        gamma=gamma,
        horizon=horizon,
        bias=bias,
        proxy=proxy,
        terminal=terminal,
        crossing=crossing,
    )


def select(eps, arm):
    terminal = arm in ("unif", "cross")
    crossing = arm in ("plain", "cross")
    # Same 65 x 33 grid in log space; trim the upper endpoint for direct smoothing.
    hi = 1.0 if terminal else min(1.0, sqrt(0.99 * eps / BIAS))
    grid = np.geomspace(2.0**-12, hi, 65)
    ys = np.geomspace(3, 10, 33)
    options = (
        parameters(float(s), float(y), eps, terminal, crossing)
        for s in grid
        for y in ys
    )
    return min(options, key=lambda p: p["proxy"])
