"""Bernoulli KL divergence and KL-UCB indices.

The index of an arm with ``s`` successes in ``n`` observations at threshold ``f`` is

    U = sup{ u in [s/n, 1] : n * kl(s/n, u) <= f },

and ``U = 1`` when ``n = 0`` (equation (3) of the paper). The root solver below
performs exactly the floating-point operations of ``kl_index`` in the C++ engines,
so that both implementations take identical decisions.
"""

from __future__ import annotations

import math


def kl_bernoulli(p: float, u: float) -> float:
    """kl(p, u) = p log(p/u) + (1-p) log((1-p)/(1-u)), with the usual conventions."""
    if p == 0:
        return -math.log1p(-u)
    if p == 1:
        return -math.log(u)
    if u >= 1:
        return math.inf
    return p * math.log(p / u) + (1 - p) * math.log((1 - p) / (1 - u))


def exploration(t: int, c: float = 6.0) -> float:
    """Exploration function f(t) = log(t+1) + c log log(e(t+1)) used by ECR-KL and KL-greedy."""
    x = math.log(float(t) + 1)
    return x + c * math.log(1 + x)


def exploration_osm(t: int) -> float:
    """Threshold of KL-OSM: log t + 3 log log t for t >= 3, and zero before."""
    if t < 3:
        return 0.0
    return math.log(float(t)) + 3 * math.log(math.log(float(t)))


def kl_ucb(s: int, n: int, f: float) -> float:
    """KL-UCB index for ``s`` successes in ``n`` observations at threshold ``f``.

    Uses safeguarded Newton steps when ``n >= 128`` (as the engines do) and
    bisection otherwise. Both solve the same scalar inequality.
    """
    if n == 0 or s == n:
        return 1.0
    p = s / n
    target = f / n
    if n >= 128 and p > 0 and target < 0.2:
        lo, hi = p, 1.0
        u = min(1.0 - 1e-12, p + math.sqrt(2 * p * (1 - p) * target))
        for _ in range(24):
            value = kl_bernoulli(p, u) - target
            if abs(value) <= 1e-15 + 2e-13 * target:
                return u
            if value > 0:
                hi = u
            else:
                lo = u
            deriv = (u - p) / (u * (1 - u))
            nxt = u - value / deriv
            if not (lo < nxt < hi) or not math.isfinite(nxt):
                nxt = (lo + hi) * 0.5
            if abs(nxt - u) < 2e-15:
                return nxt
            u = nxt
        for _ in range(48):
            mid = (lo + hi) * 0.5
            if kl_bernoulli(p, mid) <= target:
                lo = mid
            else:
                hi = mid
        return hi
    lo, hi = p, 1.0
    for _ in range(48):
        mid = (lo + hi) * 0.5
        if kl_bernoulli(p, mid) <= target:
            lo = mid
        else:
            hi = mid
    return hi
