"""Experiment C: share full BPS paths at the parameters of experiment B.

Rows are independent batch summaries, with common paths across horizons.
The final test is sampled, not replaced by its conditional expectation.
"""

import argparse
import math

import numpy as np
from numba import config, njit, prange, set_num_threads
from paths import ROOT
from scipy.integrate import quad

D, GAMMA = 64, 9.163375260754462
L = 1 / math.sqrt(D)
TIMES = np.array(
    [
        0.5,
        1.0,
        2.0,
        4.0,
        6.0,
        8.0,
        12.0,
        16.0,
        24.0,
        32.0,
        47.842970,
        64.0,
        83.919374,
        108.0,
        135.590146,
        160.0,
    ]
)
BATCH_SIZE, N_BATCH, SEED = 4096, 192, 2854101


def masses():
    """Positive half-line integrals; both distributions are symmetric."""
    target = lambda x: math.exp(-x * x / 2 - L * x)
    proposal = lambda x: math.exp(-x * x)
    tail = quad(target, L, np.inf, epsabs=1e-14, epsrel=1e-13)[0]
    z_v = quad(target, 0, L)[0] + tail
    z_u = quad(proposal, 0, L)[0] + math.exp(L**2 / 2) * tail
    # The two normalized marginal densities cross once on (0,L).
    r = L - math.sqrt(L**2 - 2 * math.log(z_u / z_v))
    pv = quad(target, 0, r)[0] / z_v
    pu = quad(proposal, 0, r)[0] / z_u
    return r, pv, pu, (z_v / z_u) ** D


@njit
def rate_data(x, v, g):
    s, q = 0.0, 0.0
    for i in range(D):
        g[i] = x[i] + max(-L, min(L, x[i]))
        s += v[i] * g[i]
        q += v[i] * v[i]
    return s, q


@njit
def batch(seed, paths, times, r):
    np.random.seed(seed)
    # Event counts and paired diagnostics before and after the terminal test.
    out = np.zeros((len(times), 8), dtype=np.int64)
    g = np.empty(D)
    for _ in range(paths):
        x, v = np.random.randn(D), np.random.randn(D)
        s, q = rate_data(x, v, g)
        t, j = 0.0, 0
        proposals, bounces, refreshes = 0, 0, 0
        # The terminal coins do not alter the underlying trajectory.
        coins = np.random.rand(len(times))
        while j < len(times):
            e = np.random.exponential()
            # Invert integral of [s + 2*q*u]_+, exactly as in trials.py.
            prop = (
                -s / (2 * q) + math.sqrt(e / q)
                if s < 0
                else 2 * e / (s + math.sqrt(s * s + 4 * q * e))
            )
            ref = np.random.exponential() / GAMMA
            dt = min(prop, ref)
            while j < len(times) and times[j] <= t + dt:
                age = times[j] - t
                hits, near, gap = 0, 0, 0.0
                for i in range(D):
                    z = abs(x[i] + age * v[i])
                    hits += z <= r
                    near += z <= L
                    u = min(z, L)
                    gap += L * u - u * u / 2
                keep = coins[j] <= math.exp(-gap)
                out[j, 0] += proposals
                out[j, 1] += bounces
                out[j, 2] += refreshes
                out[j, 3] += keep
                out[j, 4] += hits
                out[j, 5] += hits * keep
                out[j, 6] += near >= 7
                out[j, 7] += (near >= 7) * keep
                j += 1
            if j == len(times):
                break
            for i in range(D):
                x[i] += dt * v[i]
            t += dt
            if dt == ref:
                refreshes += 1
                v = np.random.randn(D)
                s, q = rate_data(x, v, g)
            else:
                proposals += 1
                upper = max(0.0, s + 2 * q * dt)
                s, q = rate_data(x, v, g)
                if s > upper + 1.0e-8 * (1 + abs(s)):
                    raise ArithmeticError("invalid rate bound")
                if np.random.rand() * upper < max(0.0, s):
                    bounces += 1
                    gg = 0.0
                    for i in range(D):
                        gg += g[i] ** 2
                    for i in range(D):
                        v[i] -= (2 * s / gg) * g[i]
                    s = -s  # reflection preserves q and reverses the signed rate
    return out


@njit(parallel=True)
def block(first, size, paths, times, r):
    data = np.empty((size, len(times), 8), dtype=np.int64)
    for i in prange(size):
        data[i] = batch(first + i, paths, times, r)
    return data


if __name__ == "__main__":
    import time

    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=min(10, config.NUMBA_NUM_THREADS))
    args = parser.parse_args()
    set_num_threads(args.threads)
    r, pv, pu, acc = masses()
    print("r, target, proposal, acceptance:", r, pv, pu, acc, flush=True)
    start = time.perf_counter()
    out = ROOT / "paths.csv"
    with out.open("w", encoding="ascii") as f:
        f.write(
            "seed,paths,T,proposals,bounces,refreshes,accepted,hits,kept_hits,seven,kept_seven\n"
        )
        for i in range(0, N_BATCH, 32):
            data = block(SEED + i, min(32, N_BATCH - i), BATCH_SIZE, TIMES, r)
            for k, rows in enumerate(data):
                for t, row in zip(TIMES, rows):
                    f.write(f"{SEED + i + k},{BATCH_SIZE},{t}," + ",".join(map(str, row)) + "\n")
            f.flush()
            print(f"{i + len(data)} batches; {time.perf_counter() - start:.1f}s", flush=True)
