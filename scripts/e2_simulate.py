"""Simulate all four E2 arms, with seed-level costs and accepted outputs."""

import csv
from math import exp, sqrt

import numpy as np
from numba import njit, prange

from e2_design import ARMS, D, EPS, ETA_F, ETA_G, REPS, SEED, select
from paths import ROOT


@njit(cache=True)
def gradient(x, g, ef, eg):
    for i in range(D):
        g[i] = max(-1.0, min(1.0, x[i] / eg))
    for i in range(D - 1):
        h = max(-1.0, min(1.0, (x[i + 1] - x[i]) / ef))
        y = -1.0 if i < D // 2 - 1 else 1.0
        z = y * (0.8 * x[i] + 0.6 * x[i + 1])
        p = -y / (1.0 + exp(z))
        g[i] += 0.8 * p - h
        g[i + 1] += 0.6 * p + h


@njit(cache=True)
def gap(x, ef, eg):
    delta = 0.0
    for i in range(D):
        z = min(abs(x[i]), eg)
        delta += z - z * z / (2 * eg)
        if i:
            z = min(abs(x[i] - x[i - 1]), ef)
            delta += z - z * z / (2 * ef)
    return delta


@njit(cache=True)
def delay(s, b, e):
    if s < 0.0:
        return -s / b + sqrt(2 * e / b)
    return 2 * e / (s + sqrt(s * s + 2 * b * e)) if e else 0.0


@njit(cache=True)
def add_break(times, jumps, n, u, change):
    # Insertion sort as we encounter a crossing; only crossings before
    # the refresh, horizon or an upper bound on the arrival are needed.
    k = n
    while k and times[k - 1] > u:
        times[k] = times[k - 1]
        jumps[k] = jumps[k - 1]
        k -= 1
    times[k] = u
    jumps[k] = change
    return n + 1


@njit(cache=True)
def crossing_clock(x, v, s, q, ef, eg, e, limit, times, jumps):
    # The Huber derivative is nondecreasing. Ignoring its increase gives
    # a later arrival for the same exponential threshold.
    residual = 0.49 * q
    end = min(limit, delay(s, residual, e))
    n = 0
    slope = residual
    for i in range(2 * D - 1):
        if i < D:
            a, b, eta = x[i], v[i], eg
        else:
            j = i - D
            a, b, eta = x[j + 1] - x[j], v[j + 1] - v[j], ef
        if b == 0.0:
            continue
        u1, u2 = (-eta - a) / b, (eta - a) / b
        left, right = min(u1, u2), max(u1, u2)
        if left >= end or right <= 0.0:
            continue
        change = b * b / eta
        if left <= 0.0:
            slope += change
        else:
            n = add_break(times, jumps, n, left, change)
        if right < end:
            n = add_break(times, jumps, n, right, -change)
    t = 0.0
    for i in range(n):
        dt = times[i] - t
        s1 = s + slope * dt
        if s1 > 0.0:
            # Trapezoid for a positive segment, triangle after a zero crossing.
            mass = (s + s1) * dt / 2 if s >= 0.0 else s1 * s1 / (2 * slope)
            if mass >= e:
                u = delay(s, slope, e)
                return t + u, s + slope * u
            e -= mass
        s = s1
        slope = max(residual, slope + jumps[i])
        t = times[i]
    u = delay(s, slope, e)
    return t + u, s + slope * u


@njit(cache=True)
def output(seed, horizon, gamma, scale, beta, terminal, crossing):
    np.random.seed(seed)
    ef, eg = ETA_F * scale, ETA_G * scale
    g = np.empty(D)
    times, jumps = np.empty(4 * D), np.empty(4 * D)
    attempts = refresh = bounces = rejected = calls = 0
    while True:
        attempts += 1
        x = 0.75 * np.random.randn(D)
        v = np.random.randn(D)
        t = 0.0
        gradient(x, g, ef, eg)
        calls += 1
        while t < horizon:
            q, s = 0.0, 0.0
            for i in range(D):
                q += v[i] * v[i]
                s += v[i] * g[i]
            ref = np.random.exponential() / gamma
            limit = min(ref, horizon - t)
            e = np.random.exponential()
            if crossing:
                u, upper = crossing_clock(x, v, s, q, ef, eg, e, limit, times, jumps)
            else:
                u = delay(s, beta * q, e)
                upper = s + beta * q * u
            step = min(u, limit)
            for i in range(D):
                x[i] += step * v[i]
            if step == horizon - t:
                break
            t += step
            gradient(x, g, ef, eg)
            calls += 1
            if step == ref:
                refresh += 1
                for i in range(D):
                    v[i] = np.random.randn()
            else:
                actual, norm = 0.0, 0.0
                for i in range(D):
                    actual += g[i] * v[i]
                    norm += g[i] * g[i]
                if upper <= 0.0 or actual > upper + 1.0e-7 * (1 + abs(actual)):
                    raise ArithmeticError("invalid thinning bound")
                if np.random.random() * upper < actual:
                    bounces += 1
                    for i in range(D):
                        v[i] -= (2 * actual / norm) * g[i]
                else:
                    rejected += 1
        if not terminal or np.random.random() <= exp(-gap(x, ef, eg)):
            return attempts, refresh, bounces, rejected, calls, x


@njit(parallel=True, cache=True)
def batch(seed0, reps, horizon, gamma, scale, beta, terminal, crossing):
    counts = np.empty((reps, 5), np.int64)
    endpoints = np.empty((reps, D))
    for j in prange(reps):
        a, f, b, r, c, x = output(
            seed0 + j, horizon, gamma, scale, beta, terminal, crossing
        )
        counts[j, 0], counts[j, 1], counts[j, 2] = a, f, b
        counts[j, 3], counts[j, 4] = r, c
        endpoints[j] = x
    return counts, endpoints


def simulate():
    with (ROOT / "e2.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(
            [
                "eps",
                "arm",
                "seed",
                "attempts",
                "refresh",
                "bounces",
                "rejected",
                "calls",
                "queries",
            ]
            + [f"x{i + 1}" for i in range(D)]
        )
        for i, eps in enumerate(EPS):
            for j, arm in enumerate(ARMS):
                p = select(eps, arm)
                seed = SEED + (i * len(ARMS) + j) * REPS
                counts, endpoints = batch(
                    seed,
                    REPS,
                    p["horizon"],
                    p["gamma"],
                    p["scale"],
                    p["beta"],
                    p["terminal"],
                    p["crossing"],
                )
                assert np.all(counts[:, :4].sum(axis=1) == counts[:, 4])
                queries = 5 * counts[:, 4] + 8 * p["terminal"] * counts[:, 0]
                for k in range(REPS):
                    w.writerow(
                        [eps, arm, seed + k, *counts[k], queries[k], *endpoints[k]]
                    )
                stream.flush()
                print(
                    f"{eps:g} {arm}: {queries.mean():,.1f} +/- {queries.std(ddof=1) / sqrt(REPS):,.1f} SE",
                    flush=True,
                )


if __name__ == "__main__":
    simulate()
