"""Recover the connection for the other minimum odd object and compare shadings."""
import json
from pathlib import Path
from flat_transport import Transport
from phi_matrix import Matrix

DATA = Path(__file__).resolve().parent
SHADING_MAP = (7, 9, 13, 8, 10, 11, 12, 0, 3, 1, 4, 5, 6, 2,
               24, 22, 23, 21, 25, 26, 27, 17, 15, 16, 14, 18, 19, 20)


def transpose(cells):
    """Exchange horizontal and vertical paths, using the inverse crossing."""
    return [(x, v, z, y, b, a) for x, y, z, v, a, b in cells]


def replace_horizontal(cells, paths, forward_sources):
    graph = Transport(cells)
    forward = graph.elementary(forward_sources)
    backward = graph.elementary(sorted(set(range(28)) - set(forward_sources)))
    result = []
    for path, edges in zip(paths, ((forward, backward), (backward, forward))):
        simple = edges[0]
        assert graph.left[path[0]] == [path[1]]
        for index, target in enumerate(path[2:]):
            product = graph.append(simple, edges[(index + 1) % 2])
            projection = graph.propagate(product, path[0], {target: 1})
            simple = graph.restrict(product, projection)
        assert {y: n for (x, y), n in simple.dim.items() if x == path[0]} == {path[-1]: 1}
        assert max(simple.dim.values()) == 1
        for (x, z), direct in simple.direct.items():
            rows, columns, _ = graph.parts(simple.dim, x, z)
            for y, row in rows.items():
                for v, col in columns.items():
                    a = direct[row, col].scalar_tuple()
                    b = simple.inverse[x, z][col, row].scalar_tuple()
                    result.append((x, y, z, v, a, b))
    assert len(result) == 228
    return result


def power(scalar, exponent):
    if exponent < 0:
        return power(scalar.invscalar(), -exponent)
    value = Matrix.eye(1)
    while exponent:
        if exponent % 2:
            value = value * scalar
        exponent //= 2
        if exponent:
            scalar = scalar * scalar
    return value


def solve_edge_gauge(equations):
    """Eliminate a unit exponent and back-substitute for the edge scales."""
    one = Matrix.eye(1)
    remaining = equations.copy()
    pivots = []
    while remaining:
        for row, value in remaining:
            if not row:
                assert value == one
        remaining = [(r, v) for r, v in remaining if r]
        if not remaining:
            break
        choices = [i for i, (r, _) in enumerate(remaining) if any(abs(a) == 1 for a in r.values())]
        index = min(choices, key=lambda i: len(remaining[i][0]))
        row, value = remaining.pop(index)
        pivot = next(k for k in row if abs(row[k]) == 1)
        pivots.append((row, value, pivot))
        for i, (other, target) in enumerate(remaining):
            multiple = other.get(pivot, 0) * row[pivot]
            if multiple:
                result = {j: other.get(j, 0) - multiple * row.get(j, 0)
                          for j in other.keys() | row.keys()}
                remaining[i] = ({j: a for j, a in result.items() if a},
                                target * power(value, -multiple))
    scales = {}
    for row, target, pivot in reversed(pivots):
        value = target
        for edge, exponent in row.items():
            if edge != pivot:
                value = value * power(scales.setdefault(edge, one), -exponent)
        scales[pivot] = power(value, row[pivot])
    for row, target in equations:
        value = one
        for edge, exponent in row.items():
            value = value * power(scales.setdefault(edge, one), exponent)
        assert value == target
    assert len(pivots) == 83


def verify():
    old = json.loads((DATA / "connection57.json").read_text())["cells"]
    mixed = replace_horizontal(old, ((0, 14, 2, 15, 1, 16, 6, 17),
                                     (7, 21, 8, 22, 9, 26, 11, 24)),
                               [*range(7), *range(21, 28)])
    swapped = replace_horizontal(transpose(mixed),
                                 ((0, 21, 2, 22, 1, 23, 5, 24),
                                  (7, 14, 8, 15, 9, 19, 12, 17)),
                                 [*range(7), *range(14, 21)])
    new = {(x, y, z, v): (Matrix.scalar(d), Matrix.scalar(e))
           for x, y, z, v, d, e in transpose(swapped)}
    equations = []
    for x, y, z, v, a, b in old:
        u, w = new[tuple(SHADING_MAP[i] for i in (x, y, z, v))]
        d, e = Matrix.scalar(a), Matrix.scalar(b)
        assert u*w == d*e
        row = {(x, y): 1, (y, z): 1, (x, v): -1, (v, z): -1}
        equations.append((row, u*d.invscalar()))
    solve_edge_gauge(equations)
    print("The rooted shadings are exchanged after changing the odd generator.")
    print("All 228 direct and inverse entries agree after the directed edge change.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    verify()
