"""Independent numerical checks of the E2 oracle and integrated crossing clock."""

import numpy as np
from scipy.special import expit

from e2_design import D, ETA_F, ETA_G
from e2_simulate import crossing_clock, gradient, gap


def check_clock():
    rng = np.random.default_rng(5551225)
    # Build the full design explicitly, without using the difference stencil.
    A = np.eye(D)[:-1] * 0.8 + np.eye(D)[1:] * 0.6
    A[: D // 2 - 1] *= -1.0
    K = np.vstack([np.eye(D), np.diff(np.eye(D), axis=0)])
    for s in (2**-12, 0.0028, 0.4, 1.0):
        ef, eg = s * ETA_F, s * ETA_G
        eta = np.r_[np.full(D, eg), np.full(D - 1, ef)]
        for i in range(128):
            x, v = rng.standard_normal((2, D))
            if i % 4 == 0:
                x *= eg
            a, b = K @ x, K @ v
            sm = -A.T @ expit(-A @ x)
            h = np.clip(a / eta, -1, 1)
            g = np.empty(D)
            gradient(x, g, ef, eg)
            np.testing.assert_allclose(g, sm + K.T @ h, rtol=1e-10, atol=1e-10)
            # Moreau value from the soft-thresholded proximal point.
            prox = np.sign(a) * np.maximum(abs(a) - eta, 0)
            diff = np.sum(abs(a) - abs(prox) - (a - prox) ** 2 / (2 * eta))
            assert abs(gap(x, ef, eg) - diff) < 1e-11
            e = rng.exponential()
            u, rate = crossing_clock(
                x, v, g @ v, v @ v, ef, eg, e, 1e4, np.empty(4 * D), np.empty(4 * D)
            )
            assert 0 < u < 1e4
            bp = np.r_[(-eta - a) / b, (eta - a) / b]
            ts = np.r_[0, np.sort(bp[(bp > 0) & (bp < u)]), u]
            raw = (
                np.clip((a + ts[:, None] * b) / eta, -1, 1) @ b
                + v @ sm
                + 0.49 * (v @ v) * ts
            )
            # Insert the positive-part zero before trapezoidal integration.
            val = np.maximum(raw, 0)
            integ = 0.0
            for t0, t1, r0, r1, p0, p1 in zip(ts, ts[1:], raw, raw[1:], val, val[1:]):
                positive = r1 / (r1 - r0) if r0 < 0 < r1 else 1
                integ += (p0 + p1) * 0.5 * (t1 - t0) * positive
            np.testing.assert_allclose(
                [integ, rate], [e, val[-1]], rtol=1e-7, atol=1e-8
            )
    print("E2: gradient, terminal gap, and integrated rate checked on 512 flights")


if __name__ == "__main__":
    check_clock()
