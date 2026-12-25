"""Outward upper sums for the Gaussian warm start of logistic E2 (d=16).

Bound both factors of 1+chi^2 without assuming the normalizing constant.
Each site or pair factor is separately bounded on a cell. The message
products, sums and normalization use integers; no quadrature error estimate
or floating-point special function is used to select the warm bound.
"""

from decimal import Decimal, localcontext
from functools import lru_cache
from fractions import Fraction

D = 16
# One tick is 1/10. All logistic logits are multiples of 1/50 and
# the Gaussian exponent is a multiple of 4/225.
RADIUS = 32
UNIT = 10**70


@lru_cache(maxsize=None)
def exp_bounds(num, den):
    """Enclose exp(num/den) scaled by UNIT, using correctly rounded Decimal.exp."""
    with localcontext() as ctx:
        ctx.prec = 95
        x = Decimal(num) / den
        lo = x.next_minus().exp().next_minus()
        hi = x.next_plus().exp().next_plus()
        return max(0, int((lo * UNIT).next_minus())), int((hi * UNIT).next_plus()) + 1


def ceildiv(x, y):
    return (x + y - 1) // y


def upper_sum(inverse):
    # I = integral rho_0^2 exp(F); Z = integral exp(-F).
    cells = range(-10 * RADIUS, 10 * RADIUS)
    n = len(cells)
    site = []
    for i in cells:
        low, high = max(i, -i - 1), max(i + 1, -i)
        if inverse:
            site.append(exp_bounds(45 * high - 8 * low**2, 450)[1])
        else:
            site.append(exp_bounds(-low, 10)[1])
    edges = []
    for i in cells:
        row = []
        for j in cells:
            # First seven edges have y=-1, so -y*(.8*x_i+.6*x_j) increases.
            t = 4 * i + 3 * j
            if inverse:
                u = exp_bounds(abs(i - j) + 1, 10)[1]
                row.append(ceildiv(u * (UNIT + exp_bounds(t + 7, 50)[1]), UNIT))
            else:
                u = exp_bounds(-max(0, abs(i - j) - 1), 10)[1]
                row.append(ceildiv(u * UNIT, UNIT + exp_bounds(t, 50)[0]))
        edges.append(row)
    msg = site
    for k in range(1, D):
        if k == D // 2:
            # The second sign block is the reflection of the first.
            msg = msg[::-1]
        nxt = [0] * n
        for weight, row in zip(msg, edges):
            if weight:
                for j, entry in enumerate(row):
                    nxt[j] += weight * entry
        msg = [ceildiv(v * s, UNIT**2) for v, s in zip(nxt, site)]
    bound = Fraction(sum(msg), UNIT * 10**D)
    if inverse:
        # 1/(2*pi*sigma^2) per coordinate, pi > 3.14.
        bound *= Fraction(100 * 16, 2 * 314 * 9) ** D
    return bound


def warm_bound():
    z = upper_sum(False) + Fraction(2**D * D * exp_bounds(-RADIUS, 1)[1], UNIT)
    # F <= 4.4*||x||_1 + 15 log 2. Completing a square gives
    # 4.4|x| - 16*x^2/9 <= 5.445 - 8*x^2/9. On the complement
    # of the cube keep exp(-4*32^2/9) and integrate the rest:
    # 2^15 exp(16*5.445 - 4*32^2/9) * 3^16 < 10^-100.
    inv = upper_sum(True) + Fraction(1, 10**100)
    print("Upper sums for Z and I:", float(z), float(inv))
    return z * inv


if __name__ == "__main__":
    print("Upper bound for 1+chi^2:", float(warm_bound()))
