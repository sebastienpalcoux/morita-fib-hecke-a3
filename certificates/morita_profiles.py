"""Exact necessary central restriction and fusion tests for nine canonical algebra objects.

Run beside modular_datum.py and modular_datum.json. Requires SymPy.
An accepted restriction matrix only records necessary arithmetic conditions.
"""
from collections import deque, Counter
from functools import lru_cache, reduce
from itertools import combinations_with_replacement
from math import gcd
from pathlib import Path
import json, itertools, math
from sympy import Matrix
from modular_datum import add, constant, entry, inverse_weight, mul, root, scale
N = 29
data = json.loads((Path(__file__).resolve().parent / 'modular_datum.json').read_text())

def key(i, j):
    return data['entry_key'][data['lower_triangle'][max(i, j)][min(i, j)]]
s = [[entry(key(i, j)) for j in range(N)] for i in range(N)]
weights = [inverse_weight(key(0, j)) for j in range(N)]
tw = data['twist_exponents']
dual = data['dual']
twistone = [j for j in range(N) if tw[j] == 0]

def central(a, c):
    m = [0] * N
    for i, b in zip(twistone, [1, 1, a, c, 2 - a, 3 - a - c, 3 - a - c]):
        m[i] = b

    def gram_entry(i, j):
        trace = add(*(scale(n, mul(mul(s[i][k], s[dual[j]][k]), weights[k])) for k, n in enumerate(m) if n))
        assert trace == constant(trace[0]) and trace[0] % 3600 == 0
        return trace[0] // 3600 - m[i] * m[j]
    H = Matrix(N, N, gram_entry)
    piv = []
    for j in sorted(range(N), key=lambda i: H[i, i]):
        if H.extract(piv + [j], piv + [j]).det():
            piv.append(j)
    G = H.extract(piv, piv)
    V = H[:, piv] * G.inv()
    q = [key(0, i)[:2] for i in range(N)]
    I = [mul(s[0][i], root(2 * tw[i])) for i in range(N)]
    D = Matrix(q).T * V / 60
    nu = Matrix(I).T * V / 60
    assert nu[1:, :].is_zero_matrix
    assert H == V * G * V.T and all((V[i, :] == V[dual[i], :] for i in range(N)))
    return (m, G, V, D, list(nu[0, :]))

def gram_factors(a, c, data):
    m, G, V, D, nu = data
    gdim = G.rows
    Nv = [int(i) for i in nu]
    assert all((i == j for i, j in zip(nu, Nv)))
    Gi = G.inv()
    den = math.lcm(*[int(x.q) for x in Gi])
    inv = [[int(v * den) for v in row] for row in Gi.tolist()]
    rows = [tuple((int(v) for v in row)) for row in V.tolist()]
    dims = [tuple((int(v) for v in row)) for row in D.tolist()]
    assert V == Matrix(rows) and D == Matrix(dims)
    G = [[int(v) for v in row] for row in G.tolist()]
    r = sum((x * x for x in m)) - 1

    def dot(v, w):
        return sum((x * y for x, y in zip(v, w)))
    rng = [range(math.isqrt(G[i][i]) + 1) for i in range(gdim)]
    opts = [[] for j in rng]
    indices = [(i, j) for i in range(gdim) for j in range(i, gdim)]
    for v in itertools.product(*rng):
        if not any(v):
            continue
        f = dot(Nv, v)
        if abs(f) > 1:
            continue
        w = 1 if f else 2
        if w * dot([dot(row, v) for row in inv], v) > den:
            continue
        if any((dot(row, v) < 0 for row in rows)):
            continue
        da, db = [dot(row, v) for row in dims]
        assert min(da, db) >= 0, (a, c, v, da, db)
        if not da and (not db):
            continue
        stat = tuple((w * v[i] * v[j] for i, j in indices)) + (w,)
        opts[next((i for i, t in enumerate(v) if t))].append((v, f, w, da, db, stat))
    target = tuple((G[i][j] for i, j in indices)) + (r,)

    def rec(i, run, target, s):
        if i == gdim:
            if not any(target):
                yield s.copy()
            return
        pos = indices.index((i, i))
        if target[pos] == 0:
            if all((target[k] == 0 for k, (j, l) in enumerate(indices) if j == i)):
                yield from rec(i + 1, 0, target, s)
            return
        for j in range(run, len(opts[i])):
            v, f, w, da, db, stat = opts[i][j]
            maxn = min((x // y for x, y in zip(target, stat) if y))
            for n in range(1, maxn + 1):
                s.append((v, w * n, da, db, f))
                yield from rec(i, j + 1, tuple((x - y * n for x, y in zip(target, stat))), s)
                s.pop()
    yield from rec(0, 0, target, [])

def test_integral(A, b, nvar):
    by = [[] for i in range(nvar)]
    rows = [tuple(((int(i), int(v)) for i, v in d.items())) for d in A]
    b = list(map(int, b))
    for h, row in enumerate(rows):
        for j, v in row:
            by[j].append(h)

    def rec(lo, hi, check):
        q = deque(check)
        pending = set(check)
        while q:
            k = q.popleft()
            pending.remove(k)
            row = rows[k]
            loSum = sum((v * (lo[i] if v > 0 else hi[i]) for i, v in row))
            hiSum = sum((v * (hi[i] if v > 0 else lo[i]) for i, v in row))
            if not loSum <= b[k] <= hiSum:
                return False
            for i, v in row:
                if v > 0:
                    low = hi[i] + (b[k] - hiSum + v - 1) // v
                    high = lo[i] + (b[k] - loSum) // v
                else:
                    av = -v
                    low = hi[i] + (loSum - b[k] + av - 1) // av
                    high = lo[i] + (hiSum - b[k]) // av
                if low > lo[i] or high < hi[i]:
                    lo[i] = max(low, lo[i])
                    hi[i] = min(high, hi[i])
                    if lo[i] > hi[i]:
                        return False
                    todo = [z for z in by[i] if z not in pending]
                    q.extend(todo)
                    pending.update(todo)
        free = [i for i in range(nvar) if hi[i] > lo[i]]
        if not free:
            return True
        i = min(free, key=lambda i: (hi[i] - lo[i], -len(by[i])))
        for v in range(lo[i], hi[i] + 1):
            l, u = (lo[:], hi[:])
            l[i] = u[i] = v
            if rec(l, u, by[i]):
                return True
        return False
    return rec([0] * nvar, [2048] * nvar, range(len(A)))

def augment(A, b, nvar):
    piv = {}
    extra = []
    for row, target in zip(A, b):
        x = dict(((int(i), int(k)) for i, k in row.items()))
        t = int(target)
        while x:
            i = min(x)
            if i not in piv:
                piv[i] = (x, t)
                break
            u, z = piv[i]
            r = x[i]
            s = u[i]
            fac = gcd(r, s)
            r //= fac
            s //= fac
            x = {j: k for j in x.keys() | u.keys() if (k := (s * x.get(j, 0) - r * u.get(j, 0)))}
            t = s * t - r * z
            norm = reduce(gcd, x.values(), abs(t))
            if norm > 1:
                x = {j: k // norm for j, k in x.items()}
                t //= norm
        else:
            if t:
                return False
    for i in sorted(piv, reverse=True):
        x, t = piv[i]
        for j in sorted(x.keys() - {i}):
            if j not in piv or j not in x:
                continue
            u, z = piv[j]
            r = x[j]
            s = u[j]
            fac = gcd(r, s)
            r //= fac
            s //= fac
            x = {h: k for h in x.keys() | u.keys() if (k := (s * x.get(h, 0) - r * u.get(h, 0)))}
            t = s * t - r * z
            norm = reduce(gcd, x.values(), abs(t))
            if norm > 1:
                x = {j: k // norm for j, k in x.items()}
                t //= norm
        if t % reduce(gcd, x.values(), 0):
            return False
        if len(x) <= 15:
            extra.append((x, t))
        piv[i] = (x, t)
    for d, t in extra:
        A.append(d)
        b.append(t)
    return True

def dimprod(x, y):
    a, b = x
    c, d = y
    return (a * c + b * d, a * d + b * c + b * d)

@lru_cache()
def tables():
    mats = [[[0] * N for i in range(N)] for j in range(N)]
    for i, j in combinations_with_replacement(range(N), 2):
        pf = [mul(mul(v, w), q) for v, w, q in zip(s[i], s[j], weights)]
        for k in range(j, N):
            z = add(*(mul(y, v) for y, v in zip(pf, s[k])))
            assert z == constant(z[0]) and z[0] % 60 ** 3 == 0
            for a, b, c in itertools.permutations((i, j, k)):
                mats[a][b][dual[c]] = z[0] // 60 ** 3
    return mats

def modular(A, b, p):
    rows = {}
    for a, target in zip(A, b):
        v = Counter({i: k % p for i, k in a.items() if k % p})
        b = target % p
        while v:
            j = min(v)
            if j not in rows:
                k = pow(int(v[j]), -1, p)
                rows[j] = ({i: w * k % p for i, w in v.items()}, b * k % p)
                break
            w, c = rows[j]
            k = v[j]
            b = (b - k * c) % p
            for i, h in w.items():
                v[i] = (v[i] - k * h) % p
                if not v[i]:
                    del v[i]
        else:
            if b:
                return False
    return True

def fusion_test(p, centraldata):
    m, G, V, D, nu = centraldata
    dims = [(1, 0)]
    star = [0]
    cols = [m]
    for vv, num, x, y, f in p:
        k = len(dims)
        dims.extend([(x, y)] * num)
        if f:
            star.extend(range(k, k + num))
        else:
            star.extend([k + (v ^ 1) for v in range(num)])
        cols.extend([list(map(int, V * Matrix(vv)))] * num)
    r = len(dims)
    L = list(map(list, zip(*cols)))
    T = tables()
    cache = {}
    next_variable = 0
    for ijk in itertools.product(range(r), repeat=3):
        i, j, k = ijk
        if 0 in ijk:
            continue
        if ijk in cache:
            continue
        l = next_variable
        next_variable += 1
        for u, v, w in ((i, j, k), (star[k], star[j], star[i])):
            for seq in ((u, v, w), (v, w, u), (w, u, v)):
                cache[seq] = l
    nvar = max(cache.values()) + 1
    A = []
    b = []

    def add_eq(terms, targ):
        d = Counter()
        for fac, (i, j, k) in terms:
            if not fac:
                continue
            if 0 in (i, j, k):
                other = [i, j, k]
                other.remove(0)
                targ -= fac * (other[0] == star[other[1]])
            else:
                d[cache[i, j, k]] += fac
        d = {v: w for v, w in d.items() if w}
        if not d:
            if targ:
                raise ValueError('infeasible equality')
            return
        A.append(d)
        b.append(targ)

    def circ():
        for i in range(1, r):
            for j in range(1, r):
                for h, t in enumerate(dimprod(dims[i], dims[j])):
                    add_eq([(dims[k][h], (i, j, star[k])) for k in range(r)], t)
        js = list(Matrix(L).T.rref()[1])
        for t in js:
            for i in range(1, r):
                for k in range(1, r):
                    add_eq([(coeff, (x, i, k)) for x, coeff in enumerate(L[t])] + [(-coeff, (i, x, k)) for x, coeff in enumerate(L[t])], 0)
        for i, j in combinations_with_replacement(js, 2):
            target = [sum((T[i][j][t] * L[t][q] for t in range(N))) for q in range(r)]
            for k in range(1, r):
                add_eq([(va * vb, (x, y, star[k])) for x, va in enumerate(L[i]) for y, vb in enumerate(L[j]) if va and vb], target[k])
    try:
        circ()
    except ValueError:
        return False
    for prime in [2, 3]:
        if not modular(A, b, prime):
            return False
    if not augment(A, b, nvar):
        return False
    return test_integral(A, b, nvar)

def positive(phi_data):
    return Counter(((a, b) for v, k, a, b, f in phi_data for _ in range(k)))

def fib_tests(profile):
    dims = positive(profile)
    assert (1, 0) not in dims

    @lru_cache(None)
    def sum_of_simples(x, y):
        if min(x, y) < 0:
            return False
        if x == y == 0:
            return True
        return any((sum_of_simples(x - a, y - b) for a, b in dims))
    for x, y in dims:
        a, b = dimprod((x, y), (x, y))
        if not sum_of_simples(a - 1, b):
            return False
    if (0, 1) not in dims:
        return True
    assert any((f == 1 and (a, b) == (0, 1) for v, k, a, b, f in profile))
    rem = dims.copy()
    rem[1, 0] = 1
    for a, b in sorted(rem, key=lambda t: 2 * t[0] + 3 * t[1]):
        rem[b, a + b] -= rem[a, b]
        if rem[b, a + b] < 0:
            return False
    return dims[0, 1] < 2 or dims[1, 1] >= 1
expected = {(0, 0): 19, (0, 1): 4, (0, 2): 9, (0, 3): 0, (1, 0): 28, (1, 1): 1, (1, 2): 5, (2, 0): 1, (2, 1): 1}
prediction = {(0, 2): Counter({(0, 1): 2, (1, 1): 1, (1, 3): 1, (2, 3): 1, (3, 4): 2, (3, 5): 2, (4, 7): 1, (5, 8): 1}), (1, 0): Counter({(1, 0): 1, (1, 2): 2, (2, 4): 4, (4, 6): 4}), (1, 2): Counter({(1, 0): 1, (3, 6): 2, (4, 6): 4})}

def verify():
    for (a, c), number in expected.items():
        data = central(a, c)
        profiles = list(gram_factors(a, c, data))
        assert len(profiles) == number
        print(f'({a},{c}): {number} Gram factorizations.', flush=True)
        if (a, c) == (0, 1):
            assert all((any((f == 1 and (x, y) == (0, 1) for v, k, x, y, f in p)) for p in profiles))
            assert all(((1, 0) not in positive(p) for p in profiles))
            continue
        if (a, c) == (0, 2):
            profiles = [p for p in profiles if fib_tests(p)]
        if (a, c) in [(1, 0), (1, 2)]:
            profiles = [p for p in profiles if positive(p) == prediction[a, c] or fusion_test(p, data)]
        if (a, c) in prediction:
            assert profiles and all((positive(p) == prediction[a, c] for p in profiles))
        if len(profiles) == 1:
            print('  Non-unit (multiplicity, dimension coefficients, second indicator):', sorted(((k, x, y, f) for v, k, x, y, f in profiles[0])))
if __name__ == '__main__':
    verify()
