"""Planted-error fixtures at d=32, r=16 for three matroid families.

Labels 0..r-1 form the label-order greedy basis B. Basis means decrease from
.80 to .50 in label order, so every chain inequality holds. Each outside arm i
sits .15 below its stored partner j(i) (the last element of its fundamental
circuit in label order), except one planted arm, which sits Delta ABOVE its
partner. So the initial certificate violates exactly one inequality, of size
Delta. The independence tests mirror the C++ evaluator (types 1, 2, 3).
"""

import random

D, R = 32, 16


def indep(f, S):
    S = list(S)
    if len(S) > f["r"]:
        return False
    if f["type"] == 1:
        g = [f["groups"][i] for i in S]
        return len(g) == len(set(g))
    if f["type"] == 3:
        piv = {}
        for i in S:
            x = f["edges"][i][0]
            while x:
                k = x.bit_length() - 1
                if k in piv:
                    x ^= piv[k]
                else:
                    piv[k] = x
                    break
            if not x:
                return False
        return True
    par = list(range(f["vertices"] + 1))

    def find(a):
        while par[a] != a:
            a = par[a]
        return a

    for i in S:
        a, b = find(f["edges"][i][0]), find(f["edges"][i][1])
        if a == b:
            return False
        par[a] = b
    return True


def certificate(f):
    B = []
    for i in range(f["d"]):
        if len(B) < f["r"] and indep(f, B + [i]):
            B.append(i)
    partner = {}
    for i in range(f["d"]):
        if i in B:
            continue
        k = next(k for k in range(1, f["r"] + 1) if not indep(f, B[:k] + [i]))
        partner[i] = B[k - 1]
    return B, partner


def build(family, delta, fid):
    rng = random.Random(20261110 + fid)
    f = dict(name=f"{family}_d{D}_delta{delta}", id=fid, d=D, r=R, delta=delta)
    if family == "partition":
        f.update(type=1, groups=list(range(R)) * 2)
    elif family == "graphic":
        # random spanning tree on R+1 vertices (edges 0..R-1), then R distinct chords
        f.update(type=2, vertices=R + 1)
        order = list(range(R + 1))
        rng.shuffle(order)
        edges = [(order[k + 1], order[rng.randrange(k + 1)]) for k in range(R)]
        seen = {tuple(sorted(e)) for e in edges}
        while len(edges) < D:
            a, b = rng.sample(range(R + 1), 2)
            if tuple(sorted((a, b))) not in seen:
                seen.add(tuple(sorted((a, b))))
                edges.append((a, b))
        f["edges"] = [list(e) for e in edges]
    else:
        # standard basis e_0..e_{R-1}, then R random nonzero vectors in F_2^R
        vec = [1 << k for k in range(R)] + [rng.randrange(1, 1 << R) for _ in range(R)]
        f.update(type=3, edges=[[v, 0] for v in vec])
    B, partner = certificate(f)
    assert B == list(range(R)), B
    base = {b: 0.80 - 0.30 * k / (R - 1) for k, b in enumerate(B)}
    # plant the error at the first outside arm whose partner mean is at most .70
    star = next(i for i in sorted(partner) if base[partner[i]] <= 0.70 + 1e-12)
    mu = [0.0] * D
    for b in B:
        mu[b] = base[b]
    for i, j in partner.items():
        mu[i] = base[j] + (delta if i == star else -0.15)
    f.update(mu=mu, planted=star, planted_partner=partner[star])
    viol = [(i, j) for i, j in partner.items() if mu[i] > mu[j] + 1e-14] + [
        (B[k + 1], B[k]) for k in range(R - 1) if mu[B[k + 1]] > mu[B[k]] + 1e-14
    ]
    assert viol == [(star, partner[star])], viol
    return f


FAMILIES = ["partition", "graphic", "binary"]
if __name__ == "__main__":
    for k, fam in enumerate(FAMILIES):
        f = build(fam, 0.1, k)
        B, p = certificate(f)
        from collections import Counter

        print(
            fam,
            "planted",
            f["planted"],
            "->",
            f["planted_partner"],
            "max group",
            1 + max(Counter(p.values()).values()),
            "mu range",
            min(f["mu"]),
            max(f["mu"]),
        )
