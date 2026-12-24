"""Outward checks of timing and TV bounds for experiments A and B."""

import math
from fractions import Fraction
from functools import lru_cache
from math import factorial, isqrt

import pandas as pd
from paths import ROOT
from scipy.optimize import brentq
from scipy.special import gammaincinv

SCALE = 10**72


def up(x, y):
    return -((-x) // y)


class I:
    def __init__(self, x, y=None):
        if y is None:
            q = Fraction(x) * SCALE
            self.l = q.numerator // q.denominator
            self.u = up(q.numerator, q.denominator)
        else:
            self.l, self.u = x, y
        assert type(self.l) is int and type(self.u) is int and self.l <= self.u

    def __add__(self, b):
        b = iv(b)
        return I(self.l + b.l, self.u + b.u)

    __radd__ = __add__

    def __neg__(self):
        return I(-self.u, -self.l)

    def __sub__(self, b):
        return self + (-iv(b))

    def __rsub__(self, b):
        return iv(b) + (-self)

    def __mul__(self, b):
        b = iv(b)
        z = (self.l * b.l, self.l * b.u, self.u * b.l, self.u * b.u)
        return I(min(z) // SCALE, up(max(z), SCALE))

    __rmul__ = __mul__

    def __truediv__(self, b):
        if type(b) is int and b > 0:
            return I(self.l // b, up(self.u, b))
        b = iv(b)
        assert b.l > 0
        return self * I(SCALE**2 // b.u, up(SCALE**2, b.l))

    def __rtruediv__(self, b):
        return iv(b) / self

    def __pow__(self, n):
        assert type(n) is int and n >= 0
        if not n:
            return I(1)
        if n == 1:
            return self
        a = self ** (n // 2)
        return a * a * self if n % 2 else a * a

    def root(self):
        assert self.l >= 0
        return I(isqrt(self.l * SCALE), isqrt(self.u * SCALE) + 1)

    def mag(self):
        return max(abs(self.l), abs(self.u))

    def exp(self):
        assert self.mag() <= 128 * SCALE
        z = self / 128
        a = I(1)
        for k in range(60, 0, -1):
            a = 1 + z * a / k
        err = up(3 * SCALE, factorial(61))
        return (a + I(-err, err)) ** 128

    def upper(self, n=13):
        v = up(self.u, 10 ** (72 - n))
        return f"{v // 10**n}.{v % 10**n:0{n}d}"

    def lower(self, n=13):
        v = self.l // 10 ** (72 - n)
        return f"{v // 10**n}.{v % 10**n:0{n}d}"


def iv(b):
    return b if isinstance(b, I) else I(b)


def atan_inv(k):
    z = I(1) / k
    a = sum((-1) ** i * z ** (2 * i + 1) / (2 * i + 1) for i in range(56))
    # The next term is positive in this alternating series.
    return a + I(0, (z**113 / 113).u)


PI = 16 * atan_inv(5) - 4 * atan_inv(239)


def integrate(f, l, r):
    # f(l+(r-l)t)=a*t^2+b*t+c. Use the entire power series for its exponential.
    c = f(l)
    a = 2 * (f(r) + c - 2 * f((l + r) / 2))
    b = f(r) - c - a
    assert 4 * a.mag() + 2 * b.mag() <= 40 * SCALE
    # On |t|=2, |exp(a*t^2+b*t)| <= exp(40) < 3^40.
    # Cauchy's coefficient estimate bounds the sum after degree 200.
    err = up(3**40 * SCALE, 2**200)
    prev, cur, total = I(0), I(1), I(1)
    for j in range(1, 201):
        prev, cur = cur, (b * cur + 2 * a * prev) / j
        total += cur / (j + 1)
    return (r - l) * c.exp() * (total + I(-err, err))


def rate_check(p):
    d = int(p["d"])
    g = I(float(p["gamma"]))
    r = I(float(p["r"]))
    y = g - r
    m = (8 / PI).root()

    def slope(z):
        x = I(float(z))
        B = 1 + (d * (1 - x)).root()
        Bp = -d / (2 * (B - 1))
        return (
            y * x + m * B * x.root() + 2 * B * B / y,
            y + m * (Bp * x.root() + B / (2 * x.root())) + 4 * B * Bp / y,
        )

    z = brentq(lambda t: slope(t)[1].l / SCALE, 0.001, 0.999)
    a, b = slope(z)
    assert 0 < 2 * r.l and 2 * r.u < min(y.l, SCALE)
    assert (r * (a + I(0, b.mag()))).u < SCALE
    return r


def intmom(d, eta):
    assert math.isqrt(d) ** 2 == d and 0 < eta < 2
    lam = I(1) / math.isqrt(d)
    eta = I(float(eta))
    end = eta * lam
    assert end.u < SCALE

    def V(x):
        return x * x / 2 + lam * x

    def left(x):
        return x * x / 2 + x * x / (2 * eta)

    def right(x):
        return V(x) - eta * lam * lam / 2

    def entire(f):
        # eta lambda < 1 in these checks. The largest tail exponent is
        # bounded by -x^2/2+x/2, with slope at most -11.5 beyond 12.
        s = integrate(lambda t: f(t, left(t)), I(0), end)
        outer = lambda t: f(t, right(t))
        s += integrate(outer, end, I(1))
        s += sum(integrate(outer, I(i), I(i + 1)) for i in range(1, 12))
        return s + I(0, (I(-66).exp() / 11).u)

    Z = entire(lambda x, u: -V(x))
    Zu = entire(lambda x, u: -u)
    B0 = (Zu * entire(lambda x, u: u - x * x) / (PI / 2)) ** d - 1
    C = (Zu / Z) ** d
    affinity = entire(lambda x, u: -(V(x) + u) / 2)
    hell = (1 - (affinity**2 / (Z * Zu)) ** d).root()

    # Bracket the exact crossing of the two univariate densities.
    def sign(t):
        return Zu * ((-V(t)).exp()) - Z * ((-left(t)).exp())

    low, high = I(0), end
    assert sign(low).l > 0 and sign(high).u < 0
    for j in range(80):
        mid = (low + high) / 2
        z = sign(mid)
        if z.l > 0:
            low = mid
        elif z.u < 0:
            high = mid
        else:
            break
    assert high.u - low.l < 10**54
    a = integrate(lambda t: -V(t), I(0), high) / Z
    b = integrate(lambda t: -left(t), I(0), low) / Zu
    product = 1 - (1 - a + b) ** d
    # A lower bound from counting coordinates inside [ -low, low ].
    a0 = integrate(lambda t: -V(t), I(0), low) / Z
    u = v = I(0)
    gap = 0
    for k in range(d):
        u += math.comb(d, k) * a0**k * (1 - a0) ** (d - k)
        v += math.comb(d, k) * b**k * (1 - b) ** (d - k)
        gap = max(gap, (v - u).l)
    return B0, C, min(hell.u, product.u), gap


@lru_cache(None)
def entries(model, d, eta, median):
    if model == "l1":
        return intmom(d, eta)
    # Even d. Include the rounded chi-square median actually used in the run.
    t = I(float(median)) / 2
    s = I(1)
    a = I(1)
    for j in range(1, d // 2):
        a = a * t / j
        s += a
    prob = 1 - (-t).exp() * s
    assert (prob - I(0.5)).mag() < 10**58
    return 1 / prob - 1, I(1), 0, 0


def check():
    out = []
    for p in pd.read_csv(ROOT / "design.csv", float_precision="round_trip").to_dict("records"):
        d = p["d"]
        r = rate_check(p)
        key = "l1" if p["eta"] else "gauss"
        B, C, bias, low = entries(key, d, p["eta"], 2 * gammaincinv(d / 2, 0.5))
        assert (B - I(p["B0"])).mag() < 2 * 10**63
        assert 0 <= low <= bias
        eps = I(str(p["eps"]))
        D = I(0.25)
        if p["method"] == "corrected":
            D = C * (D + eps**2) - eps**2
        scale = ((1 + 2 * r * r) / (1 - 2 * r * r)).root()
        total = scale * (B * D).root() * (-r * I(p["T"])).exp()
        if p["method"] == "smooth":
            assert bias < I(p["bias"]).l
            total += I(0, bias)
        assert total.u < eps.l, (p, total.upper(16))
        out.append(
            dict(
                method=p["method"],
                d=d,
                eps=p["eps"],
                surrogate_bias_upper=I(0, bias).upper(16),
                error_upper=total.upper(17),
            )
        )
    pd.DataFrame(out).to_csv(ROOT / "bounds.csv", index=False)
    print(len(out), "checks passed")


if __name__ == "__main__":
    check()
