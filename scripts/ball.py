"""Experiment D: radial integrals, not empirical BPS acceptance frequencies."""

import csv
from math import exp, isclose, log, log1p, sqrt

from paths import ROOT
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import gammainc, gammaln

DIMS = [2, 4, 8, 16, 32, 64, 128, 200, 256, 512]
ETA = 0.5


def relative_masses(d, eta):
    """All masses are relative to (2*pi)^(d/2); keep exterior terms separate."""
    R = sqrt(2 * d)
    a = 1 + eta
    # Radius density has prefactor 2^(1-d/2) / Gamma(d/2).
    c = (1 - d / 2) * log(2) - gammaln(d / 2)
    target = gammainc(d / 2, d)
    # Full envelope is quadratic up to a*R. Outside, set r=a*R+sqrt(eta)*z.
    bulk = exp((d / 2) * log1p(eta)) * gammainc(d / 2, a * d)

    def extra(b, lin, curvature):
        # In the collar r=b+t, the potential is V(b)+lin*t+curvature*t^2/2.
        # V(b)=b*R/2 in both cases. Scale by the local width.
        scale = 1 / sqrt(curvature)

        def f(z):
            t = scale * z
            return exp((d - 1) * log1p(t / b) - lin * t - curvature * t * t / 2)

        return (
            exp(c + (d - 1) * log(b) - b * R / 2)
            * scale
            * quad(f, 0.0, float("inf"), epsabs=1e-13, epsrel=1e-13)[0]
        )

    exterior_full = extra(a * R, R, 1 / eta)
    exterior_peeled = extra(R, R, 1 + 1 / eta)
    return target, bulk + exterior_full, exterior_peeled


def check(d, eta, full, spill):
    """Independent integration with the chi-squared variable s=r^2/2."""

    def radial(s, peeled):
        if s == 0:
            return 0.0
        wall = (sqrt(s) - sqrt(d)) ** 2 / eta
        if peeled:
            u = s + wall
        else:
            u = s / (1 + eta) if s <= d * (1 + eta) ** 2 else d + wall
        return exp((d / 2 - 1) * log(s) - gammaln(d / 2) - u)

    cutoff = d * (1 + eta) ** 2
    # Break the interior at its mode to handle concentration in high dimensions.
    main = quad(
        radial, 0, cutoff, args=(False,), points=[(1 + eta) * d / 2], epsabs=1e-12, epsrel=1e-11
    )[0]
    tail = quad(radial, cutoff, float("inf"), args=(False,), epsabs=1e-13)[0]
    alt = quad(radial, d, float("inf"), args=(True,), epsabs=1e-14)[0]
    assert isclose(main + tail, full, rel_tol=2e-10)
    assert isclose(alt, spill, rel_tol=1e-8, abs_tol=1e-13)


def row(d):
    target, full, spill = relative_masses(d, ETA)
    check(d, ETA, full, spill)

    def diff(eta):
        return relative_masses(d, eta)[1] / target - 2

    best = min(ETA, brentq(diff, 1.0e-9, ETA, xtol=1.0e-14)) if diff(ETA) > 0 else ETA
    _, opt, _ = relative_masses(d, best)
    # Same eta cap and acceptance floor; condition number is 1+1/eta for both.
    assert target / opt >= 0.5 - 1e-11 and target / (target + spill) >= 0.5
    assert target / full <= (1 + ETA) ** (-d / 2) * (1 + 1e-11)
    return (
        d,
        target / full,
        target / (target + spill),
        spill / (target + spill),
        best,
        ETA,
        target / opt,
        1 + 1 / best,
        1 + 1 / ETA,
    )


if __name__ == "__main__":
    with (ROOT / "ball.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            "d accept_full accept_peel reject_peel eta_full eta_peel tuned_accept_full kappa_full kappa_peel".split()
        )
        for d in DIMS:
            values = row(d)
            print(*[f"{z:.8g}" for z in values])
            w.writerow(values)
