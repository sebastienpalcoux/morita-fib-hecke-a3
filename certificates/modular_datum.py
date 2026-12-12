"""Verify the exceptional center's S, T, Verlinde products and forgetful map.

Use integer arithmetic in Z[x]/Phi_60.  The JSON contains the lower triangle
of 60*S. Its key (a,b,w) denotes a+b*phi plus the w-th imaginary term from
the construction below, negated for a negative w.
"""
from functools import lru_cache
from itertools import combinations_with_replacement, permutations
from math import gcd
from pathlib import Path
import json
import sys


def constant(n):
    return (n,) + (0,) * 15


def scale(n, a):
    return tuple(n * x for x in a)


def add(*summands):
    return tuple(map(sum, zip(*summands))) if summands else constant(0)


def reduce_polynomial(raw):
    raw = list(raw)
    for i in range(len(raw) - 1, 15, -1):
        coefficient = raw[i]
        for power, value in ((14,1),(10,-1),(8,-1),(6,-1),(2,1),(0,1)):
            raw[i-16+power] -= value * coefficient
    return tuple(raw[:16])


@lru_cache(None)
def mul(a, b):
    raw = [0]*31
    for i, c in enumerate(a):
        if c:
            for j, d in enumerate(b):
                if d:
                    raw[i+j] += c*d
    return reduce_polynomial(raw)


def root(k):
    return reduce_polynomial([0]*(k % 60)+[1]+[0]*15)


ONE = constant(1)
PHI = add(ONE, root(12), root(-12))
SQRT5 = add(scale(2, PHI), constant(-1))
IMAGINARY = [
    constant(0), scale(30, root(15)),
    scale(6, mul(SQRT5, add(root(12), scale(-1, root(-12))))),
    scale(6, mul(SQRT5, add(root(24), scale(-1, root(-24)))))]


def entry(key):
    a, b, w = key
    return add(constant(a), scale(b, PHI),
               scale(-1 if w < 0 else 1, IMAGINARY[abs(w)]))


def inverse_weight(key):
    """Return the algebraic integer 1/q from its row key, 60*q=a+b*phi."""
    a, b, w = key
    assert w == 0
    norm = a*a + a*b - b*b
    conjugate = add(constant(a+b), scale(-b, PHI))
    value = scale(60, conjugate)
    assert all(x % norm == 0 for x in value)
    return tuple(x // norm for x in value)


def verify_galois_action(matrix, twists):
    """Recover the signed label permutations from the exact cyclotomic rows."""
    signed_rows = {tuple(scale(sign, x) for x in row): (i, sign)
                   for i, row in enumerate(matrix) for sign in (1, -1)}
    assert len(signed_rows) == 2 * len(matrix)
    values = {x for row in matrix for x in row}
    for n in range(1, 60):
        if gcd(n, 60) != 1:
            continue
        powers = [root(n*k) for k in range(16)]
        conjugate = {x: add(*(scale(a, b) for a, b in zip(x, powers) if a))
                     for x in values}
        image = [signed_rows[tuple(conjugate[x] for x in row)] for row in matrix]
        assert sorted(j for j, _ in image) == list(range(len(matrix)))
        assert all(twists[j] == n*n*twists[i] % 60 for i, (j, _) in enumerate(image))

        # G_n acts on columns by the inverse of the signed permutation on rows.
        signed_preimages = {j: (i, sign) for i, (j, sign) in enumerate(image)}
        chi = 1 if n % 5 in (1, 4) else -1
        for j in (0, 1, 2, 3, 4, 19, 20):
            expected = 1-j if j in (0, 1) and chi < 0 else j
            assert signed_preimages[j] == (expected, chi if j in (19, 20) else 1)

        # Check ST^n S = T^-a S G_n T^-a on every basis vector (matrix = 60*S).
        a = pow(n, -1, 60)
        phases = [root(n*k) for k in twists]
        for j, row in enumerate(matrix):
            preimage, sign = signed_preimages[j]
            column = [mul(v, phase) for v, phase in zip(row, phases)]
            for i, left in enumerate(matrix):
                lhs = add(*(mul(v, w) for v, w in zip(left, column)))
                rhs = mul(root(-a*(twists[i]+twists[j])), left[preimage])
                assert lhs == scale(60*sign, rhs)


def verify_dimension_recognition(vacuum, twists, matrix):
    """Reconstruct the rational B column from the dimensions and twists alone."""
    b, = [j for j, ((a, b, w), t) in enumerate(zip(vacuum, twists))
          if [a, b, w] == [15, 0, 0] and t == 0]
    assert b == 2
    odd_norms = {}
    for j, (a, linear, imaginary) in enumerate(vacuum):
        assert imaginary == 0
        norm = a*a + a*linear - linear*linear
        assert 3600 % norm == 0
        if (3600 // norm) % 2:
            odd_norms[j] = 3600 // norm
    assert odd_norms == {3: 25, **dict.fromkeys(range(9, 15), 225),
                          **dict.fromkeys(range(15, 19), -25),
                          **dict.fromkeys(range(19, 29), -45)}
    # The two fourth-root pair sums equal -2. Their four squares use at
    # least four units. The known entries at 0,Q use two of the sixteen.
    solutions = [(t, 14-5*t) for t in range(-3, 4) if t*t + (14-5*t)**2 <= 10]
    assert solutions == [(3, -1)]
    coefficients = [0] * len(vacuum)
    coefficients[0] = coefficients[1] = 1
    coefficients[b], coefficients[4] = solutions[0]
    for j, exponent in enumerate(twists):
        if exponent in (15, 45):
            coefficients[j] = -1
    assert sum(x*x for x in coefficients) == 16
    assert matrix[b] == [constant(15*x) for x in coefficients]
    # Unitarity and the 3-by-3 principal submatrix show S fixes h.
    terms = [(3, -1), (9, 1), (10, 1)]
    assert add(*(scale(a*b, matrix[i][j]) for i, a in terms for j, b in terms)) == constant(180)


def verify_forced_sectors(matrix, source):
    """Match the distinguished columns and the two forced charge-odd blocks."""
    dual = source['dual']
    # The two integral fusion-character rows, before multiplying by the vacuum entry.
    w_plus = [1,-1,0,0,0,0,0,0,0,-1,1,2,-2,2,-2,0,0,0,0,-1,2,-1,-1,-1,-1,2,2,2,2]
    w_minus = w_plus[:19] + [2,-1,2,2,2,2,-1,-1,-1,-1]
    for j, (p, h, v, z) in enumerate(source['restriction']):
        b = 15 * (p + v - z)
        c = 12 * (p - h + v + 3*z)
        y = b - c + 60*(int(j in (3, 4)) - int(j == 2))
        assert matrix[2][j] == constant(b)
        assert matrix[3][j] == constant(c)
        assert matrix[4][j] == constant(y)
        assert add(matrix[0][j], matrix[1][j]) == constant(60*p - 2*b - c)
        assert matrix[19][j] == scale(4*w_plus[j], SQRT5)
        assert matrix[20][j] == scale(4*w_minus[j], SQRT5)

    # Matrix on the six charge-odd difference vectors, in the displayed gauge.
    representatives = (5, 7, 21, 23, 25, 27)
    expected = [[constant(0) for _ in representatives] for _ in representatives]
    expected[0][0] = scale(2, IMAGINARY[1])
    expected[1][1] = scale(-2, IMAGINARY[1])
    fifth_difference = add(root(12), scale(-1, root(-12)))
    # The source pair order is fifth parts zeta^-1, zeta. In the proof's
    # zeta plane, the diagonal entry d of 60*S satisfies d*(zeta-zeta^-1)=60.
    assert mul(scale(-2, IMAGINARY[3]), fifth_difference) == constant(60)
    for j in (2,4):
        expected[j][j] = scale(2, IMAGINARY[3])
        expected[j+1][j+1] = scale(-2, IMAGINARY[3])
        expected[j][j+1] = expected[j+1][j] = scale(2, IMAGINARY[2])
    for a,i in enumerate(representatives):
        for b,j in enumerate(representatives):
            assert add(matrix[i][j], scale(-1, matrix[i][dual[j]])) == expected[a][b]


def verify(path):
    source = json.loads((path / 'modular_datum.json').read_text())
    key, lower = source['entry_key'], source['lower_triangle']
    twists, dual = source['twist_exponents'], source['dual']
    n = len(dual)
    assert n == 29 and all(dual[dual[i]] == i for i in range(n))
    keys = [[key[lower[max(i,j)][min(i,j)]] for j in range(n)] for i in range(n)]
    S = [[entry(k) for k in row] for row in keys]
    inv_q = [inverse_weight(k) for k in keys[0]]
    assert inv_q[0] == add(constant(540), scale(240, SQRT5))
    verify_galois_action(S, twists)
    verify_forced_sectors(S, source)
    verify_dimension_recognition(keys[0], twists, S)

    for i, j in combinations_with_replacement(range(n),2):
        assert keys[dual[i]][j] == keys[i][j][:2] + [-keys[i][j][2]]
        products = [mul(a,b) for a,b in zip(S[i],S[j])]
        assert add(*products) == constant(3600 * (dual[i] == j))
        moment = add(*(mul(p, root(k)) for p,k in zip(products,twists)))
        assert moment == scale(60, mul(S[i][j], root(-twists[i]-twists[j])))

    # Compute all symmetric three-point dimensions, reducing to 4,495 triples.
    tables = [[[0]*n for _ in range(n)] for _ in range(n)]
    for i, j in combinations_with_replacement(range(n), 2):
        prefactor = [mul(mul(a,b),q) for a,b,q in zip(S[i],S[j],inv_q)]
        for k in range(j,n):
            total = add(*(mul(h,v) for h,v in zip(prefactor, S[k])))
            assert total == constant(total[0]) and total[0] % 60**3 == 0
            value = total[0] // 60**3
            assert value >= 0
            for a,b,c in permutations((i,j,k)):
                tables[a][b][dual[c]] = value
    assert all(tables[0][i][j] == (i==j) for i in range(n) for j in range(n))

    # Balancing fixes the orientation convention for the non-real entries of S.
    twisted_vacuum = [mul(q, root(t)) for q, t in zip(S[0], twists)]
    for i, j in combinations_with_replacement(range(n), 2):
        trace = add(*(scale(coefficient, value) for coefficient, value
                      in zip(tables[dual[i]][j], twisted_vacuum) if coefficient))
        assert trace == mul(S[i][j], root(twists[i] + twists[j]))

    # The modular second-indicator formula has denominator 60^2 for this scaling.
    indicators = [constant(0) for _ in range(n)]
    for i in range(n):
        for j in range(n):
            moment = mul(mul(S[0][i], S[0][j]), root(2*(twists[i]-twists[j])))
            for k, multiplicity in enumerate(tables[i][j]):
                if multiplicity:
                    indicators[k] = add(indicators[k], scale(multiplicity, moment))
    assert sum(i == dual[i] for i in range(n)) == 17
    assert indicators == [constant(3600 * (i == dual[i])) for i in range(n)]

    # The four restriction coordinates expand to the seven basis coefficients.
    restrict = [[p, v, v, z, z, v+z, h] for p, h, v, z in source['restriction']]
    dims = [(1,0), (1,3), (1,3), (2,3), (2,3), (3,6), (8,12)]
    for i, row in enumerate(restrict):
        dim = add(*(scale(m,add(constant(a),scale(b,PHI))) for m,(a,b) in zip(row,dims)))
        assert mul(dim,S[0][0]) == S[0][i]
    base = json.loads((path / 'candidate.json').read_text())
    for i,j in combinations_with_replacement(range(n),2):
        for a in range(7):
            lhs = sum(m*k*base[x][y][a] for x,m in enumerate(restrict[i])
                      for y,k in enumerate(restrict[j]) if m and k)
            rhs = sum(m*z[a] for m,z in zip(tables[i][j],restrict))
            # Check both orders, since the target is noncommutative.
            reverse = sum(m*k*base[y][x][a] for x,m in enumerate(restrict[i])
                          for y,k in enumerate(restrict[j]) if m and k)
            assert lhs == rhs == reverse

    # Vafa's determinant identity for the symmetric four-point multiplicity.
    # Fourth outgoing label s corresponds to the incoming dual(s).
    for a,b,c,s in combinations_with_replacement(range(n),4):
        total = moment = 0
        for x,phase in enumerate(twists):
            v1 = tables[a][b][x]*tables[c][s][dual[x]]
            v2 = tables[a][c][x]*tables[b][s][dual[x]]
            v3 = tables[a][s][x]*tables[b][c][dual[x]]
            total += v1
            moment += phase*(v1+v2+v3)
        assert (moment - total*(twists[a]+twists[b]+twists[c]+twists[s])) % 60 == 0

    print("Rank-29 charge sectors, Galois transports, modular relations, nonnegative "
          "integral Verlinde products, balancing, all second indicators, Vafa identities, and forgetful map verified.")


if __name__ == '__main__':
    verify(Path(__file__).resolve().parent if len(sys.argv)==1 else Path(sys.argv[1]))
