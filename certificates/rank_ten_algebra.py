"""Classify the separable multiplications on 1 + Y_2132 + Y_12321.

Paths use the He--Liu regular bimodule model and its identity-root bases.
Requires Python 3 and SymPy. All tests are exact. Run with assertions enabled.
"""
from functools import lru_cache
from itertools import permutations, product

import sympy as sp
from sympy.polys.matrices import DomainMatrix


# Positive letters act on the left, and negative letters on the right.
# Words record execution order. The two nontrivial words label involutions.
PERMS = list(permutations(range(4)))
LENGTH = [sum(x > y for j, x in enumerate(w) for y in w[j + 1:]) for w in PERMS]
WORDS = ((), (2, 1, 3, 2), (1, 2, 3, 2, 1))


@lru_cache(None)
def step(vertex, letter):
    p = PERMS[vertex]
    s = abs(letter) - 1
    if letter > 0:
        q = tuple(s + 1 if x == s else s if x == s + 1 else x for x in p)
    else:
        q = p[:s] + (p[s + 1], p[s]) + p[s + 2:]
    other = PERMS.index(q)
    return (other,) if LENGTH[other] > LENGTH[vertex] else (other, vertex)


@lru_cache(None)
def paths(word):
    basis = [(0,)]
    for letter in word:
        basis = [p + (y,) for p in basis for y in step(p[-1], letter)]
    return basis


ENDS = tuple(paths(word)[0][-1] for word in WORDS)
assert all(len(paths(word)) == 1 for word in WORDS)

# Each integer pair represents a + b*alpha with alpha^2 = 1 - alpha.
ONE = (1, 0)
U = (((0, 1), ONE), ((0, 1), (0, -1)))


def times(u, v):
    a, b = u
    c, d = v
    return a*c + b*d, a*d + b*c - b*d


def accumulate(block, key, coefficient):
    a, b = block.get(key, (0, 0))
    c, d = coefficient
    block[key] = a + c, b + d


@lru_cache(None)
def swap_path(word, path, pos):
    """Interchange adjacent opposite-sided operations at fixed endpoints."""
    g, h = word[pos:pos + 2]
    start, source_mid, end = path[pos:pos + 3]
    before = [y for y in step(start, g) if end in step(y, h)]
    after = [y for y in step(start, h) if end in step(y, g)]
    assert len(before) == len(after) in (1, 2)
    col = before.index(source_mid)
    return [(path[:pos + 1] + (y,) + path[pos + 2:],
             U[row][col] if len(after) == 2 else ONE) for row, y in enumerate(after)]


@lru_cache(None)
def move(word, path, forward):
    """Move all right operations to the end (forward) or the beginning."""
    vector = {path: ONE}
    while True:
        pos = next((i for i in range(len(word) - 1)
                    if (word[i] < 0) == forward and word[i] * word[i + 1] < 0), None)
        if pos is None:
            return [(p, c) for p, c in vector.items() if any(c)]
        transformed = {}
        for p, c in vector.items():
            if any(c):
                for q, b in swap_path(word, p, pos):
                    accumulate(transformed, q, times(c, b))
        word = word[:pos] + (word[pos + 1], word[pos]) + word[pos + 2:]
        vector = transformed


def channel_labels():
    labels = ['unit']
    channel = {}
    for i, j in product(range(3), repeat=2):
        count = [0, 0, 0]
        for p in paths(WORDS[j] + WORDS[i]):
            if p[-1] not in ENDS:
                continue
            u = ENDS.index(p[-1])
            if i and j:
                channel[i, j, p] = len(labels)
                labels.append(f'{i}{j}{u}.{count[u]}')
                count[u] += 1
            else:
                channel[i, j, p] = 0
    return labels, channel


def associativity(channel):
    equations = []
    for i, j, k in product((1, 2), repeat=3):
        I, J, K = WORDS[i], WORDS[j], WORDS[k]
        right_k = tuple(-s for s in reversed(K))
        pk, pr = paths(K)[0], paths(right_k)[0]
        assert pk[-1] == pr[-1]
        for p in paths(K + J + I):
            if p[-1] not in ENDS:
                continue
            terms = {}
            # First contract j,k at the identity, leaving the i-tail of p.
            first = p[:len(K + J) + 1]
            if (j, k, first) in channel:
                u = ENDS.index(first[-1])
                second = paths(WORDS[u])[0] + p[len(K + J) + 1:]
                key = tuple(sorted((channel[j, k, first], channel[i, u, second])))
                accumulate(terms, key, (-1, 0))
            # To contract i,j at k, apply naturality across its right path.
            for q, b in move(right_k + J + I, pr + p[len(K) + 1:], True):
                first = q[:len(J + I) + 1]
                if (i, j, first) not in channel:
                    continue
                u = ENDS.index(first[-1])
                contracted = paths(WORDS[u])[0] + q[len(J + I) + 1:]
                for r, c in move(WORDS[u] + right_k, contracted, False):
                    assert r[:len(K) + 1] == pr
                    second = pk + r[len(K) + 1:]
                    key = tuple(sorted((channel[i, j, first], channel[u, k, second])))
                    accumulate(terms, key, times(b, c))
            terms = {key: c for key, c in terms.items() if any(c)}
            if terms:
                equations.append(terms)
    return equations


def verify_path_conventions():
    # Test at every vertex that each elementary interchange has the cited block
    # and that changing the path gauge leaves all 1-by-1 blocks equal to one.
    for vertex, g, r in product(range(24), (1, 2, 3), (-1, -2, -3)):
        for z in range(24):
            before = [y for y in step(vertex, r) if z in step(y, g)]
            after = [y for y in step(vertex, g) if z in step(y, r)]
            assert len(before) == len(after)
            shorter = step(vertex, r)[0]
            exceptional = (shorter == step(vertex, g)[0] and
                           LENGTH[shorter] < LENGTH[vertex] and z == vertex)
            assert (len(before) == 2) == exceptional
            if exceptional:
                assert before == after == [shorter, vertex]
            if len(before) == 1:
                def descents(y):
                    return int(LENGTH[y] < LENGTH[vertex]) + int(LENGTH[z] < LENGTH[y])
                assert descents(before[0]) == descents(after[0])


def verify_module_rank():
    # Gram(Y_v B,Y_w B) counts paths to a summand of B in Y_v^* Y_w.
    chosen = [(), (1,), (2,), (3,), (1, 2), (1, 3), (2, 1), (2, 3),
              (1, 2, 1), (1, 2, 3)]
    representatives = {0: ()}
    for length in range(1, 7):
        for word in product((1, 2, 3), repeat=length):
            vertex = paths(word[::-1])[0][-1]
            if LENGTH[vertex] == length:
                representatives.setdefault(vertex, word)
    assert len(representatives) == 24
    ordered = chosen + [w for v, w in representatives.items()
                        if v not in {paths(u[::-1])[0][-1] for u in chosen}]
    gram = sp.Matrix([[sum(p[-1] in ENDS for p in paths(w[::-1] + v))
                       for w in ordered] for v in ordered])
    corner = sp.eye(10)
    corner[7, 9] = corner[9, 7] = 1
    corner[9, 9] = 2
    assert gram[:10, :10] == corner and gram.rank() == 10


def verify():
    verify_path_conventions()
    verify_module_rank()
    labels, channels = channel_labels()
    equations = associativity(channels)
    assert len(equations) == 126
    alpha, t = sp.symbols('alpha t')
    c, d, e, f, g, h, j, k, l, m = unknowns = sp.symbols('c d e f g h j k l m')
    variables = {'unit': 1, '110.0': 1, '220.0': 1, '111.0': c, '112.0': d,
                 '121.0': e, '122.0': f, '211.0': g, '212.0': h, '221.0': l,
                 '222.0': j, '222.1': k, '222.2': m}
    assert set(labels) == set(variables)
    coords = [variables[z] for z in labels]
    polys = [sp.expand(sum((a + b*alpha) * coords[i] * coords[q]
                           for (i, q), (a, b) in row.items())) for row in equations]
    # The positive solution lives in Q(t), t^2 = phi, t^4 = t^2 + 1.
    sample = dict(zip(unknowns, (1, t, t, t**2, t, t**2, t**3 - 2*t,
                                 t, t**2, -t)))
    # -alpha/t = -(t^2-1)/t = t^3-2*t, since 1/t=t^3-t.
    sample[alpha] = t**2 - 1
    modulus = t**4 - t**2 - 1
    assert all(sp.rem(sp.expand(row.subs(sample)), modulus, t) == 0 for row in polys)

    # The following consequences already isolate the solution up to both signs.
    consequences = [c*c-1, d-g, e-g, e*e-alpha-1, c*f-alpha-1, c*h-alpha-1,
                    c*l-alpha-1, d*j+alpha, d*k-alpha-1, d*m+alpha+1]
    expressions = [sp.Poly(row, *unknowns) for row in polys + consequences]
    monomials = sorted({mon for row in expressions for mon in row.monoms()})
    field = sp.QQ.alg_field_from_poly(sp.Poly(alpha**2 + alpha - 1, alpha), 'A')
    rows = []
    for polynomial in expressions:
        row = []
        for mon in monomials:
            coeff = polynomial.coeff_monomial(mon)
            row.append(field(coeff.coeff(alpha, 0)) + field.unit * field(coeff.coeff(alpha, 1)))
        rows.append(row)
    length = len(polys)
    original = DomainMatrix(rows[:length], (length, len(monomials)), field)
    extended = DomainMatrix(rows, (len(rows), len(monomials)), field)
    assert len(monomials) == 57 and original.rank() == extended.rank() == 51
    print('126 associativity equations. The displayed solution satisfies all equations.')
    print('All ten uniqueness relations lie in their exact 51-dimensional row span.')


if __name__ == '__main__':
    verify()
