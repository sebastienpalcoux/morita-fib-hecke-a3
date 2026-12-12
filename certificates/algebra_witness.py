"""Check an associative algebra on 1 + X6 in the rank-seven principal even part.

Run with Python 3 and NumPy. All matrix coefficients are exact. The two rows
of a trivalent map are its constant and sqrt(3) parts over Q(phi,i).
"""
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from flat_transport import Transport
from phi_matrix import Matrix

DATA = Path(__file__).resolve().parent


def simple_crossing():
    """Take the successive flat summands of the unique length-four root path."""
    records = json.loads((DATA / "connection57.json").read_text())
    graph = Transport(records["cells"])
    forward = graph.elementary([*range(7), *range(21, 28)])
    backward = graph.elementary([*range(7, 21)])
    simple = forward
    for edge, endpoint in ((backward, 2), (forward, 15), (backward, 1)):
        extended = graph.append(simple, edge)
        projection = graph.propagate(extended, 0, {endpoint: 1})
        simple = graph.restrict(extended, projection)
    assert {y: n for (x, y), n in simple.dim.items() if x == 0} == {1: 1}
    return graph, simple


def kronecker(left, right):
    if (1, 1) in (left.shape, right.shape):
        return left * right

    def real_product(x, y, a, b):
        p = np.kron(x, a)
        q = np.kron(y, b)
        return p + q, np.kron(x + y, a + b) - p

    x, y, z, w = left.v
    a, b, c, d = right.v
    real1, real2 = real_product(x, y, a, b)
    real3, real4 = real_product(z, w, c, d)
    combined1, combined2 = real_product(x + z, y + w, a + c, b + d)
    return Matrix((real1 - real3, real2 - real4,
                   combined1 - real1 - real3, combined2 - real2 - real4),
                  left.den * right.den)


class DoubleCrossing:
    """Blocks for sliding one vertical edge across two side-by-side X6's."""

    def __init__(self, graph, simple):
        self.graph = graph
        self.simple = simple
        self.parts = {key: graph.parts(simple.dim, *key)[:2] for key in simple.direct}

    def slices(self, x, z):
        dim = self.simple.dim
        intermediate = sorted(j for a, j in dim if a == x and (j, z) in dim)
        start = 0
        for j in intermediate:
            end = start + dim[x, j] * dim[j, z]
            yield j, slice(start, end)
            start = end

    def width(self, x, z):
        return sum(part.stop - part.start for _, part in self.slices(x, z))

    def cell(self, x, j, k, v):
        rows, cols = self.parts[x, k]
        return self.simple.direct[x, k][rows[j], cols[v]]

    def blocks(self, x, y, v, z):
        for j, row in self.slices(x, y):
            for k, col in self.slices(v, z):
                if k in self.graph.right[j]:
                    yield row, col, kronecker(self.cell(x, j, k, v), self.cell(j, y, z, k))

    def transport(self, x, v, trivalent, cap):
        """Transport XX -> X and XX -> 1 along the edge x -> v."""
        new_trivalent = {}
        for (source, z), dim in self.simple.dim.items():
            if source != v or (v == 1 and z not in (0, 1)):
                continue
            result = [Matrix.zeros(dim, self.width(v, z)) for _ in range(2)]
            for y, rows in trivalent.items():
                if y not in self.graph.right[z]:
                    continue
                outgoing, incoming = self.parts[x, z]
                inverse = self.simple.inverse[x, z][incoming[v], outgoing[y]]
                if inverse.iszero():
                    continue
                mapped = [inverse @ row for row in rows]
                for first, second, block in self.blocks(x, y, v, z):
                    for row, previous in zip(result, mapped):
                        contribution = previous[:, first] @ block
                        if not contribution.iszero():
                            row[:, second] = row[:, second] + contribution
            new_trivalent[z] = result

        new_cap = Matrix.zeros(1, self.width(v, v))
        for first, second, block in self.blocks(x, x, v, v):
            new_cap[:, second] = new_cap[:, second] + cap[:, first] @ block
        return new_trivalent, new_cap


def verify():
    if not __debug__:
        raise RuntimeError("Run without -O so that every equality is checked.")
    coefficients = json.loads((DATA / "algebra_coefficients.json").read_text())
    assert len(coefficients["denominator_and_numerators"]) == 19
    root_rows = [Matrix.zeros(1, 19) for _ in range(2)]
    for index, (denominator, *numerators) in enumerate(coefficients["denominator_and_numerators"]):
        assert len(numerators) == 8 and denominator > 0
        for n, row in enumerate(root_rows):
            row[0, index] = Matrix.scalar([Fraction(a, denominator)
                                          for a in numerators[4*n:4*n+4]])
    b, a = root_rows
    lam = Matrix.scalar(coefficients["cap"])
    assert lam == Matrix.scalar([0, 3, 0, 0])
    graph, simple = simple_crossing()
    square = DoubleCrossing(graph, simple)
    cap = Matrix.eye(1)
    transported = {1: root_rows}
    path = (0, 21, 2, 22, 1)
    for x, v in zip(path, path[1:]):
        assert v in graph.right[x]
        transported, cap = square.transport(x, v, transported, cap)

    assert square.width(1, 0) == 19 and square.width(1, 1) == 525
    for root_row, remote in zip(root_rows, transported[0]):
        assert (root_row - remote).iszero(), "Triple product, unit output"

    unit_then_x = Matrix.zeros(1, 525)
    parts = dict(square.slices(1, 1))
    unit_then_x[:, parts[0]] = 1

    def difference(outer, inner, inner_remote):
        # Left bracketing puts the first two factors in the X6 intermediate.
        left = Matrix.zeros(1, 525)
        left[:, parts[1]] = kronecker(inner, outer)
        return left - outer @ inner_remote

    remote_b, remote_a = transported[1]
    rational = (difference(b, b, remote_b) + 3 * difference(a, a, remote_a)
                + lam * (unit_then_x - cap))
    radical = difference(a, b, remote_b) + difference(b, a, remote_a)
    assert rational.iszero() and radical.iszero(), "Triple product, X6 output"
    print("Exact associativity on all 19 unit-output and 525 X6-output coordinates.")
    print("The unit component is 3*phi times a nonzero cap.")


if __name__ == "__main__":
    verify()
