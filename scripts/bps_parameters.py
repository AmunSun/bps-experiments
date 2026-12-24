"""Refresh and time parameters for experiments A and B (Appendix E.2)."""

from math import exp, lgamma, pi, sqrt


def calibration(d, a, beta, strong, *, rho=None, trace_bound=None):
    """Optimize the leading bound for gradient calls, including refreshes.

    Set strong=True only when a is also a strong convexity lower bound.
    For a specialized proposal rate, supply its certified excess coefficient
    rho and, if known, an upper bound on the mean Laplacian.
    """
    assert d >= 1 and beta >= a > 0
    if rho is None:
        rho = beta - a if strong else beta
    if trace_bound is None:
        trace_bound = beta * d
    assert rho >= 0 and trace_bound > 0
    speed = sqrt(2) * exp(lgamma((d + 1) / 2) - lgamma(d / 2))
    F = (sqrt(trace_bound / (2 * pi)) + sqrt(2 * rho / pi) * speed) / sqrt(a)
    return _optimize(d, a, beta, strong, F)


def increasing_zero(f, lo, hi):
    assert f(lo) <= 0 <= f(hi)
    for _ in range(90):
        mid = (lo + hi) / 2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _optimize(d, a, beta, strong, F):
    assert d >= 1 and beta >= a > 0
    b = sqrt(d)
    D = 1 + b
    m = sqrt(8 / pi)
    K = 2 * sqrt(2) + m
    z = (sqrt(1 + 8 * d) - 1) / (4 * b)
    xstar = 1 - z * z if strong else 1.0

    def B(x):
        return 1 + b * sqrt(1 - x) if strong else D

    def maximum(y):
        # In the gap case, the two bounds in the scalar estimate use W <= D_0.
        if not strong:
            return m * D + y + 2 * D * D / y, 1.0

        def derivative(x):
            if x <= 0:
                return float("inf")
            if x >= 1:
                return -float("inf")
            dB = -b / (2 * sqrt(1 - x))
            return y + m * (dB * sqrt(x) + B(x) / (2 * sqrt(x))) + 4 * B(x) * dB / y

        x = increasing_zero(lambda x: -derivative(x), 0.0, 1.0)
        return y * x + m * B(x) * sqrt(x) + 2 * B(x) ** 2 / y, x

    Dstar = sqrt(xstar) * B(xstar)
    r = 1 / (K * Dstar)
    y = sqrt(2) * Dstar / xstar
    assert abs(maximum(y)[0] * r - 1) < 1.0e-12
    assert abs(maximum(y)[1] - xstar) < 1.0e-10
    original = 4 * (b + 2)
    fixed = increasing_zero(lambda u: u * maximum(original - u)[0] - 1, 0.0, r)

    def objective_derivative(v):
        x = maximum(v)[1]
        return 2 * x * v + F * x + m * B(x) * sqrt(x) - 2 * F * (B(x) / v) ** 2

    yq = increasing_zero(objective_derivative, 1.0e-8, 4 * D)
    rq = 1 / maximum(yq)[0]
    assert abs(objective_derivative(yq)) < 1.0e-9 * F
    assert (F + yq) / rq <= (F + y) / r * (1 + 1.0e-12)
    return dict(
        K=K,
        Dstar=Dstar,
        rate=r * sqrt(a),
        gamma=(y + r) * sqrt(a),
        time_coefficient=1 / (r * sqrt(a)),
        rate_ratio=48 * (b + 2) * r,
        fixed_gamma_rate=fixed * sqrt(a),
        fixed_gamma_ratio=48 * (b + 2) * fixed,
        F=F,
        r_query_opt=rq,
        gamma_query_opt=(yq + rq) * sqrt(a),
        grad_leading_over_C=1 + (F + yq) / rq,
    )
