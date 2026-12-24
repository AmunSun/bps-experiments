"""Report endpoint event probabilities and independent-batch uncertainty."""

import csv
import math

import numpy as np
from scipy.integrate import quad
from scipy.stats import binom
from scipy.stats import t as student
from terminal import BATCH_SIZE, N_BATCH, ROOT, SEED, TIMES, D, L, masses

r, target, smooth, acc = masses()
p = math.exp(L**2 / 2) * quad(lambda x: math.exp(-x * x / 2), L, np.inf)[0]
q = quad(lambda x: math.exp(-x * x), 0, L)[0]
target_near = 1 - quad(lambda x: math.exp(-x * x / 2), 2 * L, np.inf)[0] * math.exp(L**2 / 2) / p
smooth_near = q / (q + math.exp(L**2 / 2) * p * (1 - target_near))
v7, u7 = binom.sf(6, D, target_near), binom.sf(6, D, smooth_near)
assert abs(target_near - quad(lambda x: math.exp(-x * x / 2 - L * x), 0, L)[0] / p) < 1e-12
assert abs((p / (q + math.exp(L**2 / 2) * p * (1 - target_near))) ** D * 1.61900291045 - 1) < 1e-10
assert abs((math.log(1 / acc) / D) - (L * r - r**2 / 2)) < 1e-13
print("r, target, smooth, direct floor, acceptance", r, target, smooth, target - smooth, acc)
print("Seven: target, smooth, direct floor", v7, u7, v7 - u7)


def estimates(counts):
    paths, props, bounces, refreshes, kept, hits, kept_hits, seven, kept_seven = counts.T
    gradients = paths + props + refreshes
    return np.stack(
        [
            kept / paths,
            2 * gradients / paths,
            (2 * gradients + 3 * paths) / kept,
            target - hits / (D * paths),
            target - kept_hits / (D * kept),
            kept_hits / (D * kept) - hits / (D * paths),
            v7 - seven / paths,
            v7 - kept_seven / kept,
            kept_seven / kept - seven / paths,
        ],
        axis=-1,
    )


def main():
    data = np.loadtxt(ROOT / "paths.csv", skiprows=1, delimiter=",")
    assert data.shape == (N_BATCH * len(TIMES), 11)
    names = "keep cost_off cost_on err_off err_on gain err7_off err7_on gain7".split()
    with (ROOT / "terminal.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["T", "proposed", "accepted"] + [key for n in names for key in (n, n + "_halfwidth")]
        )
        for t in TIMES:
            x = data[data[:, 2] == t]
            assert np.array_equal(x[:, 0], np.arange(SEED, SEED + N_BATCH))
            assert np.all(x[:, 1] == BATCH_SIZE) and np.all(x[:, 4] <= x[:, 3])
            assert np.all((x[:, 6] > 0) & (x[:, 6] <= x[:, 1]))
            assert np.all(x[:, 8] <= x[:, 7]) and np.all(x[:, 10] <= x[:, 9])
            batch = x[:, [1, 3, 4, 5, 6, 7, 8, 9, 10]]
            total = batch.sum(axis=0)
            # Delete a whole batch at once: coordinates and both arms stay paired.
            estimate = estimates(total)
            jack = estimates(total - batch)
            halfwidth = student.ppf(0.975, N_BATCH - 1) * jack.std(axis=0) * math.sqrt(N_BATCH - 1)
            w.writerow(
                [t, int(total[0]), int(total[4]), *np.column_stack((estimate, halfwidth)).ravel()]
            )
            print(
                f"{t:9.5f}",
                int(total[4]),
                " ".join(f"{v:.7g} +/-{h:.2g}" for v, h in zip(estimate, halfwidth)),
            )
            # Refresh clock is independent of the state.
            from terminal import GAMMA

            mu = t * GAMMA * total[0]
            assert abs(total[3] - mu) < 6 * math.sqrt(mu)
    with (ROOT / "reference.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "cutoff",
                "target",
                "proposal",
                "gap",
                "target_seven",
                "proposal_seven",
                "gap_seven",
                "acceptance",
            ]
        )
        w.writerow([r, target, smooth, target - smooth, v7, u7, v7 - u7, acc])


if __name__ == "__main__":
    main()
