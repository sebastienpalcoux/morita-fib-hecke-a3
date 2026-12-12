"""Rectangular Gram enumeration between the rank-four and rank-two Hecke modules."""
from functools import lru_cache
from math import isqrt

@lru_cache(None)
def in_nonunit_cone(a, b):
    if min(a, b) < 0:
        return False
    if a == b == 0:
        return True
    return any(in_nonunit_cone(a-x, b-y) for x, y in ((1,3), (2,3), (3,6), (8,12)))

def compatible(x, y, diagonal):
    a, b = x
    c, d = y
    return in_nonunit_cone(2*(a*c+b*d) - int(diagonal), 2*(a*d+b*c+b*d))

def profiles():
    pairs = [(a,b) for a in range(isqrt(42)+1)
             for b in range(isqrt(108)+1) if (a,b)!=(0,0)]
    def search(position, length, xx, xy, yy, found):
        if length == 0:
            if (xx,xy,yy)==(0,0,0):
                yield tuple(found)
            return
        for i in range(position,len(pairs)):
            a,b = pairs[i]
            x,y,z = xx-a*a, xy-a*b, yy-b*b
            if min(x,y,z) >= 0 and x*z >= y*y:
                yield from search(i, length-1, x, y, z, found+[(a,b)])
    return search(0, 6, 42, 66, 108, [])

def gram_from_actions():
    # action columns give the lists of output vertices from a single input
    endpoint = ((1,), (0,1), (3,), (2,3))
    middle = ((3,), (1,2), (1,), (0,3))
    words = {tuple(range(4)): ()}
    queue = list(words)
    for permutation in queue:
        for i in range(3):
            neighbor = list(permutation)
            neighbor[i:i+2] = reversed(neighbor[i:i+2])
            neighbor = tuple(neighbor)
            if neighbor not in words:
                words[neighbor] = words[permutation] + (i,)
                queue.append(neighbor)
    ans = [[0,0], [0,0]]
    for word in words.values():
        a,b = 1,0
        for _ in word:
            a,b = b,a+b
        for i in range(2):
            values = [i]
            for k in word:
                graph = middle if k==1 else endpoint
                values = [y for x in values for y in graph[x]]
            for j in range(2):
                ans[i][j] += a * values.count(j)
    return ans

def verify():
    assert gram_from_actions() == [[42,66],[66,108]]
    factorizations = list(profiles())
    assert len(factorizations) == 15
    valid = [p for p in factorizations if all(compatible(x,y,i==j)
             for i,x in enumerate(p) for j,y in enumerate(p))]
    assert set(valid)=={
        ((1,1),(1,1),(2,2),(2,2),(4,7),(4,7)),
        ((1,3),(1,3),(2,3),(2,3),(4,6),(4,6))}
    print("15 rank-four/rank-two Gram profiles; exactly two pass the composition test.")

if __name__=='__main__':
    verify()
