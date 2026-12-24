"""Experiments A and B. Independent outputs at fixed tolerances and an implementation of Lu & Luo Alg. 1."""

from math import ceil, exp, expm1, log, pi, sqrt

import numpy as np
import pandas as pd
from bps_parameters import calibration
from numba import njit
from paths import ROOT
from scipy.optimize import minimize_scalar
from scipy.special import gammaincinv, ndtr

REPS = 256


@njit(cache=True)
def delay(s, b, e):
    if s < 0.0:
        return -s / b + sqrt(2 * e / b)
    return 2 * e / (s + sqrt(s * s + 2 * b * e)) if e > 0 else 0.0


@njit(cache=True)
def trial(seed, d, median, eta, gamma, T, correct, width):
    np.random.seed(seed)
    lam = 1 / sqrt(d) if eta > 0 else 0.0
    beta = 1 + 1 / eta if eta > 0 else 1.0
    calls = props = bounces = refs = attempts = 0
    while True:
        attempts += 1
        x = np.random.randn(d)
        if not eta:
            while x @ x > median:
                x = np.random.randn(d)
        v = np.random.randn(d)
        g = np.empty(d)
        t = distance = end = 0.0
        cached = False
        while t < T:
            if width and t >= end:
                g[:] = x
                end = min(t + width, T)
                calls += 1
                distance = 0.0
            if not width and not cached:
                for i in range(d):
                    g[i] = x[i] + max(-lam, min(lam, x[i] / eta)) if eta else x[i]
                calls += 1
            cached = False
            q = v @ v
            s = v @ g
            if width:
                s = max(0.0, s) + sqrt(q) * distance
            prop = delay(s, beta * q, np.random.exponential())
            ref = np.random.exponential() / gamma
            limit = (end if width else T) - t
            h = min(limit, prop, ref)
            x += h * v
            if h == limit:
                t = end if width else T
                continue
            t += h
            distance += h * sqrt(q)
            if h == ref:
                refs += 1
                v = np.random.randn(d)
                continue
            calls += 1
            props += 1
            if width:
                normal = x
            else:
                for i in range(d):
                    g[i] = x[i] + max(-lam, min(lam, x[i] / eta)) if eta else x[i]
                normal = g
                cached = True
            a = normal @ v
            upper = max(0.0, s + beta * q * h)
            assert a <= upper + 1.0e-8 * (1 + abs(a))
            if np.random.random() * upper < max(0.0, a):
                bounces += 1
                v -= 2 * a / (normal @ normal) * normal
        if correct:
            gap = 0.0
            for i in range(d):
                u = abs(x[i])
                z = max(0.0, u - eta * lam)
                gap += lam * (u - z) - 0.5 * (u - z) ** 2 / eta
            if np.random.random() > exp(-gap):
                continue
        if not width:
            assert calls == attempts + props + refs
        return calls, props, bounces, refs, attempts, x


def params(d, eta, C, B0, eps):
    beta = 1 + 1 / eta if eta else 1.0
    p = calibration(d, 1.0, beta, True)
    r = p["r_query_opt"] - 1.0e-9
    A = sqrt((1 + 2 * r * r) / (1 - 2 * r * r))
    D = C * (0.25 + eps**2) - eps**2
    T = ceil(1.0e6 * log(A * sqrt(B0 * D) / eps) / r) / 1.0e6
    assert T > 0 and A * sqrt(B0 * D) * exp(-r * T) <= eps
    return dict(eta=eta, beta=beta, r=r, gamma=p["gamma_query_opt"], T=T, F=p["F"], C=C, B0=B0)


def gauss(d):
    p = params(d, 0.0, 1.0, 1.0, 0.05)
    median = 2 * gammaincinv(d / 2, 0.5)

    def run(width, seed):
        return trial(seed, d, median, 0.0, p["gamma"], p["T"], False, width)

    pilots = []
    for h in (0.5, 0.75, 1.0, sqrt(2), 2.0, 3.0, 4.0):
        avg = np.mean([run(h / sqrt(d), 1100 + j)[0] for j in range(32)])
        pilots.append((d, h, avg))
    width = min(pilots, key=lambda t: t[2])[1] / sqrt(d)
    return p, run, pilots, width


d = 64
lam = 1 / sqrt(d)
Z = 2 * exp(0.5 * lam**2) * ndtr(-lam)
nodes, weights = np.polynomial.legendre.leggauss(96)
P = (nodes + 1) / 2
W = weights / 2
coef = sqrt(2 / pi)


def info(eta):
    end = eta * lam
    x = P * end
    w = (end - x) ** 2 / (2 * eta)
    mass = W * end * coef / Z * np.exp(-x * x / 2 - lam * x)
    lq = np.log1p(np.dot(mass, np.expm1(-w)))
    lhalf = np.log1p(np.dot(mass, np.expm1(-w / 2)))
    cutoff = end - sqrt(-2 * eta * lq)
    t = P * cutoff
    tv1 = (
        coef
        / Z
        * cutoff
        * np.dot(W, np.exp(-t * t / 2 - lam * t) * (-np.expm1(-((end - t) ** 2) / (2 * eta) - lq)))
    )
    overlap = -expm1(d * np.log1p(-tv1))
    hell = sqrt(max(0.0, -expm1(d * (2 * lhalf - lq))))
    bias = min(overlap, hell) + 1.0e-10
    plus = coef * end * np.dot(W, np.exp((1 / eta - 1) * x * x / 2)) + 2 * exp(
        (1 - eta) * lam**2 / 2
    ) * ndtr((1 - eta) * lam)
    logmass = log(Z) + eta * lam**2 / 2 + lq
    B0 = expm1(d * (logmass + log(plus))) + 1.0e-9
    C = exp(d * (logmass - log(Z))) + 1.0e-9
    return bias, B0, C


def l1(eps, correct):
    if correct:
        _, B, C = info(1.0)
        return dict(**params(d, 1.0, C, B, eps), bias=0.0)

    def obj(z, ret=False):
        eta = exp(z)
        bias, B0, _ = info(eta)
        if bias >= eps:
            return np.inf
        p = params(d, eta, 1.0, B0, eps - bias)
        if ret:
            return dict(**p, bias=bias)
        return 1 + (p["gamma"] + p["F"]) * p["T"]

    zz = np.linspace(log(1.0e-6), log(8), 81)
    i = int(np.argmin([obj(z) for z in zz]))
    assert 0 < i < len(zz) - 1
    res = minimize_scalar(obj, bounds=(zz[i - 1], zz[i + 1]), method="bounded")
    z = min((res.x, zz[i]), key=obj)
    return obj(z, True)


def run():
    rows = []
    configs = []
    pilot = []

    def save(model, dim, eps, method, j, result):
        calls, props, bounces, refs, attempts, x = result
        cost = calls if model == "Gaussian" else 2 * calls + 3 * attempts * (method == "corrected")
        rows.append(
            [model, dim, eps, method, j, cost, calls, props, bounces, refs, attempts, x[0], x @ x]
        )

    for dim in (4, 16, 64, 256):
        p, run1, studies, width = gauss(dim)
        pilot += studies
        for method, w in [("anchors", 0.0), ("window", width)]:
            configs.append(dict(d=dim, eps=0.05, method=method, width=w, **p))
            for j in range(REPS):
                save("Gaussian", dim, 0.05, method, j, run1(w, 200000 + 1000 * dim + j))
    for n, eps in enumerate((0.05, 0.01, 0.001, 0.0001, 0.00001, 0.000001)):
        for correct in [False, True]:
            p = l1(eps, correct)
            method = "corrected" if correct else "smooth"
            configs.append(dict(d=d, eps=eps, method=method, **p))
            for j in range(REPS):
                result = trial(
                    600000 + 1000 * n + j, d, 0.0, p["eta"], p["gamma"], p["T"], correct, 0.0
                )
                save("Absolute", d, eps, method, j, result)
    data = pd.DataFrame(
        rows,
        columns="model d eps method rep queries calls proposals bounces refresh attempts first radius2".split(),
    )
    data.to_csv(ROOT / "trials.csv", index=False)
    pd.DataFrame(configs).to_csv(ROOT / "design.csv", index=False)
    pd.DataFrame(pilot, columns="d scale calls".split()).to_csv(
        ROOT / "window_pilot.csv", index=False
    )
    print(data.groupby(["model", "d", "eps", "method"]).queries.agg(["mean", "sem"]).round(2))


if __name__ == "__main__":
    run()
