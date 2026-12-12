"""Verify the rank-two Morita criteria from the modular and fusion data in certificates/."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations_with_replacement, product
from pathlib import Path
import sys

PIVOTS = (11, 9, 19, 15)
GRAM = ((3, 0, 4, 1), (0, 6, 1, 10), (4, 1, 27, 14), (1, 10, 14, 31))
T = (
    (0,0,0,0),(1,0,1,1),(0,-1,1,1),(2,0,1,0),(1,1,0,0),
    *((0,-1,1,1),)*4,(0,1,0,0),(1,1,0,1),(1,0,0,0),(1,0,1,0),
    (1,0,0,0),(1,0,1,0),(0,0,0,1),(2,0,1,1),(0,0,0,1),(2,0,1,1),
    *((0,0,1,0),)*10
)


def verify_center(directory):
    import json
    sys.path.insert(0, str(directory))
    from modular_datum import add, constant, entry, inverse_weight, mul, root, scale
    source = json.loads((directory / "modular_datum.json").read_text())
    table, keys = source["lower_triangle"], source["entry_key"]
    S = [[entry(keys[table[max(i,j)][min(i,j)]]) for j in range(29)] for i in range(29)]
    weights = [inverse_weight(keys[table[i][0]]) for i in range(29)]
    m = [0]*29
    for i, n in ((0,1),(1,1),(4,2),(9,3),(10,3)):
        m[i] = n
    assert [T[i] for i in PIVOTS] == [tuple(int(i==j) for j in range(4)) for i in range(4)]
    assert all(T[i]==T[source["dual"][i]] for i in range(29))
    for i,j in product(range(29), repeat=2):
        value = add(*(scale(n, mul(mul(S[i][k],S[source["dual"][j]][k]),weights[k]))
                      for k,n in enumerate(m) if n))
        expected = m[i]*m[j]+sum(T[i][a]*GRAM[a][b]*T[j][b]
                                  for a,b in product(range(4),repeat=2))
        assert value == constant(3600*expected)
    assert source["restriction"][9] == [0, 1, 0, 0] and source["dual"][9] == 9
    terms = [mul(mul(mul(value, value), value), weight)
             for value, weight in zip(S[9], weights)]
    assert add(*terms) == constant(2 * 60**3)
    normal = [(1,1),(-1,0),(1,2),(1,1)]
    for j in range(4):
        dim = add(*(scale(T[i][j],S[0][i]) for i in range(29)))
        assert dim == scale(60,entry((*normal[j],0)))
        nu2 = add(*(scale(T[i][j],mul(S[0][i],root(2*source['twist_exponents'][i])))
                    for i in range(29)))
        assert nu2 == constant(60*int(j<2))


def verify_algebra_objects(directory):
    """Check the free-module Gram matrices for the two proposed algebra objects."""
    import json

    fusion = json.loads((directory / "candidate.json").read_text())
    a = (1, 1, 1, 2, 2, 3, 8)
    h = (0, 1, 1, 1, 1, 2, 4)
    for i, j in product(range(7), repeat=2):
        gram = sum(a[k] * fusion[j][k][i] for k in range(7))
        assert gram == a[i] * a[j] + 9 * h[i] * h[j]
        assert fusion[j][6][i] == fusion[6][i][j]
    # Square norms and overlap with the four known pairs determine rows 5 and 6.
    # Coordinate order is 1, w, a, b, c, d, e; e is used only if needed.
    def rows_with_norm_and_overlaps(unit, overlaps, norm):
        for w in range(min(overlaps) + 1):
            prefix = (unit, w, *(overlap - w for overlap in overlaps))
            remainder = norm - sum(c*c for c in prefix)
            if remainder in (0, 1):
                yield (*prefix, remainder)
    possibilities = []
    for row5 in rows_with_norm_and_overlaps(0, (2, 2, 2, 2), 5):
        for row6 in rows_with_norm_and_overlaps(1, (4, 4, 5, 5), 20):
            if sum(c*d for c, d in zip(row5, row6)) == 9:
                possibilities.append((row5, row6))
    assert possibilities == [
        ((0,1,1,1,1,1,0), (1,3,1,1,2,2,0)),
        ((0,2,0,0,0,0,1), (1,4,0,0,1,1,1))]
    print("Both exceptional free-module Gram calculations verified.")


def dim(v):
    r,s,t,u=v
    return r-s+t+u, r+2*t+u


def lower_gram(columns):
    return tuple(sum(x[i]*x[j] for x in columns) for i,j in ((2,2),(2,3),(3,3)))


def factorizations():
    options = [v for v in product(range(2),range(2),range(6),range(6))
               if any(v) and sum(v[:2])<=1 and v[1]<=v[2]+v[3]]
    r_options = [x for x in options if x[0] and x[2]<=4 and x[3]<=1]
    s_options = [x for x in options if x[1] and x[2]<=1]
    paired = [x for x in options if x[:2]==(0,0) and 2*x[2]**2<=27 and 2*x[3]**2<=31]
    r_blocks = [b for b in combinations_with_replacement(r_options,3)
                if sum(x[2] for x in b)==4 and sum(x[3] for x in b)==1]
    s_blocks = [b for b in combinations_with_replacement(s_options,6)
                if sum(x[2] for x in b)==1 and sum(x[3] for x in b)==10]
    pair_blocks = defaultdict(list)
    target = (27,14,31)
    for block in combinations_with_replacement(paired,7):
        contribution = tuple(2*k for k in lower_gram(block))
        if all(a<=b for a,b in zip(contribution,target)):
            pair_blocks[contribution].append(block)
    for rb,sb in product(r_blocks,s_blocks):
        remainder = tuple(a-b for a,b in zip(target,lower_gram(rb+sb)))
        for pb in pair_blocks.get(remainder,()):
            yield rb+sb+pb+pb


def can_pair(dimensions):
    # Along x -> phi*x, the integer key 2a+3b increases strictly.
    remaining=dimensions.copy()
    for a,b in sorted(dimensions,key=lambda d:2*d[0]+3*d[1]):
        count=remaining[a,b]
        if count:
            remaining[b,a+b]-=count
            if remaining[b,a+b]<0:
                return False
    return True


def dimension_profiles():
    counts=Counter()
    survivors=[]
    for columns in factorizations():
        dims=Counter(map(dim,columns))
        n=dims[0,1]
        counts[n]+=1
        if not n:
            assert set(dims)=={(0,2),(1,2),(2,3),(3,5),(4,6)}
            # (2phi)^2-1 = 3+4phi must be a sum of nonunit dimensions.
            assert not any(sum(x[0] for x in w)==3 and sum(x[1] for x in w)==4
                           for length in range(3) for w in combinations_with_replacement(dims,length))
            continue
        dims[1,0]=1
        if can_pair(dims) and (n==1 or dims[1,1]):
            survivors.append(dims)
    assert counts=={0:1,1:3,2:7,3:6,4:2}
    assert len(survivors)==4
    def norm(d):
        a,b=d
        return a*a+a*b-b*b
    unit_counts=Counter(sum(v for d,v in spectrum.items() if abs(norm(d))==1)
                        for spectrum in survivors)
    assert unit_counts=={22:3,24:1}
    unique,=[d for d in survivors if all(abs(norm(x))==1 for x in d)]
    assert unique=={(1,0):1,(0,1):3,(1,1):5,(1,2):6,(2,3):5,(3,5):3,(5,8):1}
    assert all(d[0,1]>=2 for d in survivors)
    print('Gram factors per number of phi-dimensional simples:',dict(sorted(counts.items())))
    print('Dimension profiles after fusion tests:',len(survivors))
    print('Counts of profiles by number of algebraic-unit dimensions:',dict(unit_counts))


def cycle_profiles(m):
    profiles=set()
    for n in range(2,2*m+1,2):
        edges=[tuple((i+(1 if (i+c)%2==0 else -1))%n for i in range(n)) for c in range(2)]
        for steps in product((-1,1),repeat=n):
            heights=tuple(sum(steps[:j]) for j in range(n))
            if sum(steps) or min(heights)<0:
                continue
            def image(start,colour):
                result=[int(i==start) for i in range(n)]
                for k in range(m):
                    neighbours=edges[(colour+k)%2]
                    result=[result[neighbours[i]]+int(heights[neighbours[i]]<heights[i])*result[i]
                            for i in range(n)]
                return result
            if all(image(i,0)==image(i,1) for i in range(n)):
                profiles.add(tuple(sorted(heights)))
    return profiles


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path,nargs="?",default=Path(__file__).resolve().parent)
    directory = parser.parse_args().directory.resolve()
    verify_center(directory)
    verify_algebra_objects(directory)
    dimension_profiles()
    assert cycle_profiles(2)=={(0,1),(0,1,1,2)}
    assert cycle_profiles(3)=={(0,1),(0,0,1,1),(0,1,1,2,2,3)}
    print('Two-generator component profiles verified for braid lengths 2 and 3.')
