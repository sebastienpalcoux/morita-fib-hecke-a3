"""Verify the trivalent braiding and rotation in the principal even center."""
import json
import sys
from pathlib import Path


def verify(directory):
    sys.path.insert(0, str(directory))
    from modular_datum import add, constant, entry, inverse_weight, mul, root, scale

    data = json.loads((directory / "modular_datum.json").read_text())
    labels = range(29)
    unit, u = 0, 9
    twist = data["twist_exponents"]
    dual = data["dual"]
    keys = data["entry_key"]
    triangle = data["lower_triangle"]
    key = lambda i, j: keys[triangle[max(i, j)][min(i, j)]]
    matrix = [[entry(key(i, j)) for j in labels] for i in labels]  # 60*S
    inverse = [inverse_weight(key(unit, t)) for t in labels]  # 1/S[0,t]
    assert twist[u] == 0 and dual[u] == u
    kernel = [mul(matrix[u][t], inverse[t]) for t in labels]
    fusion = {}
    for r in labels:
        for s in labels:
            value = add(*(mul(mul(matrix[r][t], matrix[s][t]), kernel[t]) for t in labels))
            n, rem = divmod(value[0], 60**3)
            assert rem == 0 and value == constant(n * 60**3) and n >= 0
            if n:
                fusion[r, s] = n
    square = {k: fusion.get((dual[k], u), 0) for k in labels}
    assert {k: n for k, n in square.items() if n} == {0: 1, 4: 1, 9: 2, 10: 2, 15: 1, 17: 1}

    def trace(k, power):
        return add(*(scale(n, mul(mul(matrix[r][k], matrix[s][0]), root(power * (twist[s] - twist[r]))))
                     for (r, s), n in fusion.items()))

    assert trace(unit, 2) == constant(60**2)       # self-braiding in the unit channel
    assert trace(u, 2) == constant(2 * 60**2)      # self-braiding in the U channel
    assert trace(unit, -3) == constant(2 * 60**2)   # third indicator
    print("The unit and U channels have self-braiding traces 1 and 2. The third indicator of U is 2.")


if __name__ == "__main__":
    verify((Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent).resolve())
