"""Check the four-row inequality for both diagram extensions.

h4_rank_bound.json records the columns and rows used from CHEVIE's family HS4.
All coordinates are integer pairs in the basis (1,sqrt(5)) for 120S.
"""
import json
import re
import sys
from pathlib import Path


def compare_tang_source(data, path):
    """Decode Tang's character table and annular twist exponents from TeX."""
    source = Path(path).read_text()
    alphabet = {token.lstrip(chr(92)): [int(a), int(b)] for token, a, b in
                re.findall(r"\\texttt\{(\\?[0-9A-Za-z@#$])\}&(-?\d+)&(-?\d+)", source)}
    encoded = re.findall(r"(?m)^(\d{2})\s+([0-9A-Za-z@#$]{74})\s*$", source)
    assert len(encoded) == 74
    matrix = {int(i): [alphabet[k] for k in row] for i, row in encoded}
    twist_block = source.split(r"(t_1,\ldots,t_{74})={}&(", 1)[1].split(").", 1)[0]
    twists = [int(x) for x in re.findall(r"\d+", twist_block)]
    assert twists == data['twist_exponents']
    for i, row in data['vacuum_and_sign_120S'].items():
        assert matrix[int(i)] == row
    for i, row in data['rational_120S'].items():
        assert [matrix[int(i)][j-1][0] for j in data['twist_one_columns']] == row
    print("Input agrees with Tang's encoded matrix and 74 annular twists.")


def main():
    data = json.loads(Path(__file__).with_name('h4_rank_bound.json').read_text())
    if len(sys.argv) == 2:
        compare_tang_source(data, sys.argv[1])
    twists = data['twist_exponents']
    vacuum = data['vacuum_and_sign_120S']['9']
    sign = data['vacuum_and_sign_120S']['29']
    columns = data['twist_one_columns']
    rows = data['rational_120S']
    assert len(twists) == len(vacuum) == len(sign) == 74
    odd = []
    for i, (v, g) in enumerate(zip(vacuum, sign), 1):
        assert v != [0, 0]
        if v != g:
            assert v == [-g[0], -g[1]]
            odd.append(i)
    assert all(twists[j-1] not in (15, 45) for j in odd)
    assert columns == [i for i, e in enumerate(twists, 1) if e == 0]

    # These are 120 times one-half the five old normalized vacuum entries,
    # i.e. 60S_{0j} for j=0,1,4,9,10 in the rank-29 center.
    old_weights = [(9, -4), (9, 4), (3, 0), (6, -2), (6, 2)]
    h = [0]*75
    for weight, degree in zip(old_weights, (1, 1, 2, 3, 3)):
        labels = [j for j in columns if tuple(vacuum[j-1]) == weight]
        assert len(labels) == 2 and all(j not in odd for j in labels)
        for j in labels:
            h[j] = degree
    assert {j:h[j] for j in columns if h[j]} == {
         4:3, 5:3, 9:1, 10:1, 13:3, 14:3, 15:2, 29:1, 30:1, 33:2}

    for k, j in enumerate(columns):
        def row(i):
            return rows[str(i)][k] - 120*int(i == j)
        # row(i) is twice the rational component of 60(S-I).
        remainder = 120*(h[j]-4*int(j == 9))-2*(row(9)-row(10))+3*(row(45)+row(47))
        # The combination above is scaled by 120 but the rows by 120 as well.
        assert remainder == 120*{4:4, 5:4, 13:2, 14:2, 15:2, 33:2}.get(j,0)
    print('Both diagram extensions have module rank at least four.')


if __name__ == '__main__':
    main()
