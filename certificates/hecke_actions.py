"""Verify the table of integral actions and minimum internal ends for type A3.

Pure Python 3. A color stores (neighbor, sign) at each vertex. A positive
sign means the neighbor is higher. The action has a loop at each upper end.
Indices in code start at zero; digits in reduced words start at one.
"""
from collections import Counter, deque
from itertools import combinations, product


def first_color(pairs):
    return tuple((v ^ 1, 1 - 2 * (v % 2)) for v in range(2 * pairs))


def matchings(vertices):
    if not vertices:
        yield ()
        return
    first = vertices[0]
    for i, partner in enumerate(vertices[1:], start=1):
        rest = vertices[1:i] + vertices[i + 1:]
        for tail in matchings(rest):
            yield ((first, partner),) + tail


def components(colors):
    """Return the height maps of all components, or None for a conflict."""
    unseen = set(range(len(colors[0])))
    result = []
    while unseen:
        root = unseen.pop()
        heights = {root: 0}
        order = [root]
        for vertex in order:
            for color in colors:
                entry = color[vertex]
                if entry is None:
                    continue
                neighbor, sign = entry
                h = heights[vertex] + sign
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    heights[neighbor] = h
                    order.append(neighbor)
                elif heights[neighbor] != h:
                    return None
        result.append(heights)
    return result


def act(colors, vertex):
    """The product column, recorded as a multiset of paths with loops."""
    paths = [vertex]
    for color in colors:
        successors = []
        for x in paths:
            neighbor, sign = color[x]
            successors.append(neighbor)
            if sign < 0:
                successors.append(x)
        paths = successors
    return Counter(paths)


def braid_holds(left, right, orbit):
    return all(act((left, right, left), x) == act((right, left, right), x)
               for x in orbit)


def braid_patterns(pairs):
    first = first_color(pairs)
    for matching in matchings(tuple(range(2 * pairs))):
        for orientation in product((1, -1), repeat=pairs):
            other = [None] * (2 * pairs)
            for (x, y), sign in zip(matching, orientation):
                other[x] = (y, sign)
                other[y] = (x, -sign)
            orbits = components((first, other))
            if orbits and len(orbits) == 1 and braid_holds(first, other, orbits[0]):
                yield tuple(other)


PATTERNS = {k: tuple(braid_patterns(k)) for k in (1, 2, 3)}


def canonical_code(colors):
    """A complete isomorphism invariant for a connected colored action."""
    records = []
    for root in range(len(colors[0])):
        order = [root]
        labels = {root: 1}
        record = []
        for vertex in order:
            for color in colors:
                neighbor, sign = color[vertex]
                if neighbor not in labels:
                    labels[neighbor] = len(labels) + 1
                    order.append(neighbor)
                record.append(sign * labels[neighbor])
        records.append(tuple(record))
    return min(records)


def possible_completion(first, middle, last):
    orbits = components((middle, last))
    if orbits is None:
        return False
    for orbit in orbits:
        if len(orbit) > 6:
            return False
        if all(middle[x] is not None for x in orbit):
            if not braid_holds(middle, last, orbit):
                return False
    return components((first, middle, last)) is not None


def action_graphs(rank, squares):
    """Enumerate actions with a prescribed number of (1,3) squares."""
    double_edges = (rank - 4 * squares) // 2
    first = first_color(rank // 2)
    middle = [None] * rank
    last = []
    # blocks[i] is the endpoint-color component containing color-1 edge i.
    blocks = []
    for block in range(squares + double_edges):
        v = len(last)
        if block < squares:
            last.extend(((v+2, 1), (v+3, 1), (v, -1), (v+1, -1)))
            blocks.extend((block, block))
        else:
            last.extend(((v+1, 1), (v, -1)))
            blocks.append(block)
    solutions = {}

    def used_in_order(touched, new):
        # Untouched blocks of a fixed type may be freely permuted.
        for block_type in (range(squares), range(squares, squares + double_edges)):
            unused = [b for b in block_type if b not in touched]
            chosen = [b for b in unused if b in new]
            if chosen != unused[:len(chosen)]:
                return False
        return True

    def visit(remaining, touched):
        if not remaining:
            colors = (first, tuple(middle), tuple(last))
            if len(components(colors)) == 1:
                solutions[canonical_code(colors)] = colors
            return
        frontier = [edge for edge in remaining if blocks[edge] in touched]
        if touched and not frontier:
            return  # A component is already closed off from all unused blocks.
        seed = min(frontier or remaining)
        touched = touched | {blocks[seed]}
        other_edges = sorted(remaining - {seed})
        for k in range(1, min(3, len(remaining)) + 1):
            for others in combinations(other_edges, k - 1):
                group = (seed,) + others
                new = {blocks[x] for x in group} - touched
                if not used_in_order(touched, new):
                    continue
                vertices = [2 * edge + end for edge in group for end in (0, 1)]
                for pattern in PATTERNS[k]:
                    for v, (target, sign) in zip(vertices, pattern):
                        middle[v] = (vertices[target], sign)
                    if possible_completion(first, middle, last):
                        visit(remaining.difference(group), touched | new)
                for v in vertices:
                    middle[v] = None

    visit(set(range(rank // 2)), set())
    return solutions


def reduced_words():
    identity = (0, 1, 2, 3)
    words = {identity: ''}
    queue = deque([identity])
    while queue:
        w = queue.popleft()
        for i in range(3):
            v = list(w)
            v[i], v[i+1] = v[i+1], v[i]
            v = tuple(v)
            if v not in words:
                words[v] = words[w] + str(i+1)
                queue.append(v)
    assert len(words) == 24
    return list(words.values())


WORDS = reduced_words()


def internal_end(colors, vertex):
    return {word: count for word in WORDS
            if (count := act([colors[int(i)-1] for i in word], vertex)[vertex])}


def minimum_ends(colors):
    heights, = components(colors)
    ends = []
    for x, h in heights.items():
        if h == min(heights.values()):
            ends.append(internal_end(colors, x))
    assert all(end == ends[0] for end in ends)
    return ends[0]


def main():
    assert [len(v) for v in PATTERNS.values()] == [1, 1, 6]
    # Expected number of graphs at each square count. Unlisted counts must vanish.
    expected = {2: {0: 1}, 4: {0: 1}, 6: {0: 1}, 8: {2: 2}, 10: {2: 1},
                12: {2: 1}, 16: {4: 2}, 18: {}, 24: {6: 1}}
    ends = {4: Counter('13 121 123 232 321 1213 1232 1321 2132 2132 2321 12132 12321 21321 121321 121321 121321'.split()),
            6: Counter('13 2132 121321'.split()), 8: Counter('12 21 121'.split()),
            10: Counter('2132 12321'.split()), 12: Counter(['13']),
            16: Counter(['121']), 24: Counter()}
    length_values = (1, 0, 1, 1, 2, 3, 5)
    ends[2] = Counter({w: length_values[len(w)] for w in WORDS if w and length_values[len(w)]})
    for rank, counts in expected.items():
        for squares in range(rank // 4 + 1):
            graphs = action_graphs(rank, squares)
            assert len(graphs) == counts.get(squares, 0)
            for key, colors in graphs.items():
                rev = colors[::-1]
                reversed_key = canonical_code(rev)
                assert reversed_key in graphs
                assert (reversed_key != key) == (len(graphs) == 2)
                expected_end = dict(ends[rank])
                expected_end[''] = 1
                assert expected_end in (minimum_ends(colors), minimum_ends(rev))
                ten_end = {'': 1, '2132': 1, '12321': 1}
                matches = [x for x in range(rank) if internal_end(colors, x) == ten_end]
                assert len(matches) == int(rank == 10)
                if matches:
                    heights, = components(colors)
                    assert heights[matches[0]] == min(heights.values())
        print(f'Module rank {rank:2}: {sum(counts.values())} labeled-color graph(s)')
    print('All graph counts, endpoint orbits and minimum internal ends verified.')


if __name__ == '__main__':
    main()
