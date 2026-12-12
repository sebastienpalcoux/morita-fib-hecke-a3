"""Classify the possible Fun_H(M,N) dimension profiles for two rank-two modules.

Inputs: the exceptional fusion table candidate.json in the same directory.
All calculations are over integers. NumPy is used for small matrix products.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path
import json

import numpy as np


def multiply(x, y):
    a, b = x
    c, d = y
    return a*c+b*d, a*d+b*c+b*d


NONUNIT = ((1, 3), (2, 3), (3, 6), (8, 12))


@lru_cache(None)
def possible_sum(a, b, i=0):
    if a < 0 or b < 0:
        return False
    if i == len(NONUNIT):
        return (a, b) == (0, 0)
    x, y = NONUNIT[i]
    return any(possible_sum(a-k*x, b-k*y, i+1)
               for k in range(min(a//x, b//y)+1))


def dimension_profiles():
    candidates = []
    for a in range(10):  # a^2 <= 84
        for b in range(15):  # b^2 <= 216
            x, y = multiply((a, b), (a, b))
            if possible_sum(x-1, y):
                candidates.append((a, b))
    candidates.sort(key=lambda d: -(d[0]**2+d[1]**2))

    def complete(prefix, allowed, g00, g01, g11, remaining):
        if min(g00, g01, g11) < 0 or g00*g11 < g01**2:
            return
        if remaining == 0:
            if g00 == g01 == g11 == 0:
                yield tuple(sorted(prefix, reverse=True))
            return
        for i, pair in enumerate(allowed):
            a, b = pair
            if remaining*(a*a+b*b) < g00+g11:
                break
            tail = [other for other in allowed[i:]
                    if possible_sum(*multiply(pair, other))]
            yield from complete(prefix+[pair], tail, g00-a*a, g01-a*b,
                                g11-b*b, remaining-1)

    return sorted(complete([], candidates, 84, 132, 216, 7))


def single_generator(profile):
    """Generate symmetric nonnegative matrices with eigenvector profile."""
    def row_decompositions(target, i=0, row=()):
        if i == 7:
            if target == (0, 0):
                yield row
            return
        a, b = profile[i]
        for z in range(6):  # every entry <= spectral radius 1+3phi < 6
            u, v = target[0]-z*a, target[1]-z*b
            if min(u, v) < 0:
                break
            yield from row_decompositions((u, v), i+1, row+(z,))

    rows = [list(row_decompositions(multiply((1, 3), d))) for d in profile]

    def complete(remaining, prefix, trace, norm):
        if trace > 7 or norm > 41:
            return
        i = len(prefix)
        if i == 7:
            if trace == 7 and norm == 41:
                yield np.array(prefix, dtype=int)
            return
        for row in remaining[0]:
            tail = [[other for other in choices if other[i] == row[j]]
                    for j, choices in enumerate(remaining[1:], i+1)]
            if all(tail):
                yield from complete(tail, prefix+[row], trace+row[i],
                                    norm+sum(x*x for x in row))

    yield from complete(rows, [], 0, 0)


def representations(profile, fusion):
    by_largest = defaultdict(list)
    identity = np.eye(7, dtype=int)
    for matrix in single_generator(profile):
        largest = matrix@matrix-matrix-identity
        if np.min(largest) >= 0:
            by_largest[largest.tobytes()].append(matrix)
    for key, generators in by_largest.items():
        largest = np.frombuffer(key, dtype=int).reshape(7, 7)
        for a, b in product(generators, repeat=2):
            fourth = a@b-largest
            third = b@a-largest
            fifth = b@fourth-largest
            tables = np.array([identity, a, b, third, fourth, fifth, largest])
            if tables.min() < 0:
                continue
            if not np.array_equal(tables.trace(axis1=1, axis2=2),
                                  fusion.trace(axis1=1, axis2=2)):
                continue
            if np.array_equal(np.einsum('aik,bkj->abij', tables, tables),
                              np.einsum('abc,cij->abij', fusion, tables)):
                yield tables


def main():
    fusion = np.array(json.loads(Path(__file__).with_name('candidate.json').read_text()))
    assert all(fusion[i].trace() == 7 and (fusion[i]**2).sum() == 41 for i in (1, 2))
    regular = tuple(sorted([(1, 0), (1, 3), (1, 3), (2, 3), (2, 3),
                            (3, 6), (8, 12)], reverse=True))
    odd = tuple(sorted([(1, 1), (1, 1), (3, 6), (4, 4), (4, 7),
                        (4, 7), (5, 8)], reverse=True))
    profiles = dimension_profiles()
    assert len(profiles) == 12
    counts = {}
    for profile in profiles:
        for matrices in representations(profile, fusion):
            counts[profile] = counts.get(profile, 0)+1
            if profile == odd:
                end_columns = [tuple(matrices[:, i, i]) for i, d in enumerate(profile)
                               if d == (1, 1)]
                assert sorted(end_columns) == [(1, 0, 1, 0, 0, 0, 0),
                                               (1, 1, 0, 0, 0, 0, 0)]
    assert counts == {regular: 4, odd: 4}
    print("12 Gram profiles; 2 surviving profiles, 4 labelings each.")
    print("The two minimum objects in the odd profile have internal ends 1+X1, 1+X2.")


if __name__ == '__main__':
    main()
