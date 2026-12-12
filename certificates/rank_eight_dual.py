"""Check the central restriction calculation for the rank-eight Morita dual.

Place this script with modular_datum.py and modular_datum.json.
"""
from itertools import product
from pathlib import Path
import json

from modular_datum import add, constant, entry, inverse_weight, mul, root, scale


def verify():
    directory = Path(__file__).resolve().parent
    datum = json.loads((directory / "modular_datum.json").read_text())
    lower = datum["lower_triangle"]
    def key(i, j):
        return datum["entry_key"][lower[max(i, j)][min(i, j)]]
    S = [[entry(key(i, j)) for j in range(29)] for i in range(29)]
    weights = [inverse_weight(key(0, j)) for j in range(29)]
    m = [0] * 29
    for j, count in ((0, 1), (1, 1), (2, 2), (9, 1), (10, 1)):
        m[j] = count

    pivots = (11, 9, 15, 19)
    gram = ((1, 0, 3, 4), (0, 4, 6, 3), (3, 6, 21, 18), (4, 3, 18, 25))
    rows = [
        (0,0,0,0), (1,0,1,1), (0,-1,1,1), (2,0,0,1), (1,1,0,0),
        *((3,1,0,1),)*4, (0,1,0,0), (1,1,1,0),
        (1,0,0,0), (1,0,0,1), (1,0,0,0), (1,0,0,1),
        (0,0,1,0), (2,0,1,1), (0,0,1,0), (2,0,1,1),
        *((0,0,0,1),)*10,
    ]
    assert [rows[i] for i in pivots] == [tuple(int(i == j) for j in range(4)) for i in range(4)]
    assert all(rows[i] == rows[datum["dual"][i]] for i in range(29))
    for i, j in product(range(29), repeat=2):
        components = (scale(n, mul(weights[k], mul(S[i][k], S[datum["dual"][j]][k])))
                      for k, n in enumerate(m) if n)
        predicted = m[i]*m[j] + sum(rows[i][a]*gram[a][b]*rows[j][b]
                                   for a, b in product(range(4), repeat=2))
        assert add(*components) == constant(3600*predicted)

    dimensions = ((4,1), (1,0), (0,1), (1,2))
    indicators = (-2,-1,1,0)
    for a in range(4):
        d = add(*(scale(rows[i][a], S[0][i]) for i in range(29)))
        nu = add(*(scale(rows[i][a], mul(S[0][i], root(2*datum["twist_exponents"][i])))
                   for i in range(29)))
        assert d == scale(60, entry((*dimensions[a], 0)))
        assert nu == constant(60*indicators[a])

    print("All 841 rank-eight Gram matrix entries, dimensions and second indicators verified.")


if __name__ == "__main__":
    verify()
