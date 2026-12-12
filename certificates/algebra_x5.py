"""Associativity and uniqueness for 1 + X5 in the principal shading.

Use this next to algebra_witness.py, flat_transport.py and connection57.json.
All coordinates are exact in Q(phi,i); the row order is (1, phi, i, phi*i).
"""
from fractions import Fraction
import json
from pathlib import Path

from algebra_witness import DoubleCrossing, kronecker
from flat_transport import Transport
from phi_matrix import Matrix


def transport(square, start, stop, maps, cap, endpoint):
    """Transport both basis trivalents and the cap one vertical edge."""
    result = {}
    for (source, target), dimension in square.simple.dim.items():
        if source != stop or (stop == endpoint and target not in (0, endpoint)):
            continue
        rows = [Matrix.zeros(dimension, square.width(stop, target)) for _ in range(2)]
        for previous, previous_rows in maps.items():
            if previous not in square.graph.right[target]:
                continue
            outgoing, incoming = square.parts[start, target]
            inverse = square.simple.inverse[start, target][incoming[stop], outgoing[previous]]
            if inverse.iszero():
                continue
            mapped = [inverse @ row for row in previous_rows]
            for left, right, block in square.blocks(start, previous, stop, target):
                for row, old in zip(rows, mapped):
                    row[:, right] = row[:, right] + old[:, left] @ block
        result[target] = rows
    new_cap = Matrix.zeros(1, square.width(stop, stop))
    for left, right, block in square.blocks(start, start, stop, stop):
        new_cap[:, right] = new_cap[:, right] + cap[:, left] @ block
    return result, new_cap


def quadrics(square, endpoint, vertical):
    start = Matrix.eye(2)
    roots = [start[i, :] for i in range(2)]
    maps = {endpoint: roots}
    cap = Matrix.eye(1)
    for a, b in zip(vertical, vertical[1:]):
        assert b in square.graph.right[a]
        maps, cap = transport(square, a, b, maps, cap, endpoint)
    assert all(row == last for row, last in zip(roots, maps[0]))
    width = square.width(endpoint, endpoint)
    assert width == 25
    blocks = dict(square.slices(endpoint, endpoint))
    first_cap = Matrix.zeros(1, width)
    first_cap[:, blocks[0]] = 1
    columns = [first_cap - cap]
    for pairs in (((0, 0),), ((0, 1), (1, 0)), ((1, 1),)):
        total = Matrix.zeros(1, width)
        for i, j in pairs:
            left = Matrix.zeros(1, width)
            left[:, blocks[endpoint]] = kronecker(roots[j], roots[i])
            total = total + left - roots[i] @ maps[endpoint][j]
        columns.append(total)
    return columns


def independent_columns(columns):
    """Exact row echelon reduction over Q(phi,i)."""
    echelon = []
    for i in range(columns[0].shape[1]):
        row = [column[0, i] for column in columns]
        for pivot, basis in echelon:
            coefficient = row[pivot]
            if not coefficient.iszero():
                row = [v - coefficient * w for v, w in zip(row, basis)]
        pivot = next((j for j, value in enumerate(row) if not value.iszero()), None)
        if pivot is not None:
            inverse = row[pivot].invscalar()
            echelon.append((pivot, [v * inverse for v in row]))
    return [index for index, _ in echelon]


def verify(directory):
    cells = json.loads((directory / "connection57.json").read_text())["cells"]
    graph = Transport(cells)
    forward = graph.elementary([*range(7), *range(21, 28)])
    backward = graph.elementary(range(7, 21))
    horizontal = (0, 14, 2, 15, 1, 18, 4)
    vertical = (0, 21, 2, 22, 1, 25, 4)
    endpoint = horizontal[-1]
    simple = forward
    for i, vertex in enumerate(horizontal[2:]):
        extension = graph.append(simple, backward if i % 2 == 0 else forward)
        simple = graph.restrict(extension, graph.propagate(extension, 0, {vertex: 1}))
    assert {j: t for (i, j), t in simple.dim.items() if i == 0} == {endpoint: 1}
    assert simple.dim[endpoint, endpoint] == 2
    columns = quadrics(DoubleCrossing(graph, simple), endpoint, vertical)
    assert independent_columns(columns) == [0, 1, 2]
    def scalar(coefficients, denominator):
        return Matrix.scalar([Fraction(x, denominator) for x in coefficients])
    lam = scalar((-1017230700760651, -1673974894904853,
                  -1199101828642268, -1935006977262554), 9580820184100)
    u = scalar((-15859892, -66430836, 179424609, 145181572), 15476450)
    assert not lam.iszero()
    assert sum(coef * col for coef, col in zip((lam, u*u, u, 1), columns)).iszero()
    print("1 + X5: both cap equations vanish and all 25 associativity equations hold.")
    print("The coefficient matrix on (lambda, u^2, uv, v^2) has rank 3.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    verify(Path(__file__).resolve().parent)
