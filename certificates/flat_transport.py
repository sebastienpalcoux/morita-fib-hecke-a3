"""Exact branch flatness and even fusion matrices from connection57.json.

The fibers of a horizontal functor are indexed by (initial, final) vertices.
For fixed x,z its crossing has rows F(x,y), y adjacent vertically to z,
and columns F(v,z), v adjacent vertically to x. All neighborhoods are sorted.
The matrices and their inverses are stored simultaneously in a path basis.
"""
from collections import defaultdict, deque
from dataclasses import dataclass
import json
from pathlib import Path
import sys

from phi_matrix import Matrix


@dataclass
class Cross:
    dim: dict
    direct: dict
    inverse: dict


def offsets(parts):
    result = {}
    index = 0
    for vertex, dimension in parts:
        result[vertex] = slice(index, index + dimension)
        index += dimension
    return result


class Transport:
    def __init__(self, records):
        self.cells = {(x,y,z,v): (Matrix.scalar(a), Matrix.scalar(b))
                      for x,y,z,v,a,b in records}
        self.right = {x: sorted({v for a,y,z,v in self.cells if x == a})
                      for x in range(28)}
        self.left = {x: sorted({y for a,y,z,v in self.cells if x == a})
                     for x in range(28)}
        for x in self.right:
            assert all(x in self.right[v] for v in self.right[x])
            assert all(x in self.left[v] for v in self.left[x])

    def parts(self, dim, x, z):
        row = [(y,dim[x,y]) for y in self.right[z] if (x,y) in dim]
        col = [(v,dim[v,z]) for v in self.right[x] if (v,z) in dim]
        assert sum(d for _,d in row) == sum(d for _,d in col)
        return offsets(row), offsets(col), sum(d for _,d in row)

    def elementary(self, sources):
        dim = {(x,y): 1 for x in sources for y in self.left[x]}
        direct, inverse = {}, {}
        for x in sources:
            for z in range(28):
                rows, cols, size = self.parts(dim,x,z)
                if not size:
                    continue
                D = Matrix.zeros(size,size)
                E = Matrix.zeros(size,size)
                for y, i in rows.items():
                    for v, j in cols.items():
                        D[i,j], E[j,i] = self.cells[x,y,z,v]
                assert (D@E - Matrix.eye(size)).iszero()
                direct[x,z], inverse[x,z] = D,E
        return Cross(dim, direct, inverse)

    def append(self, F, H):
        """Compose an arbitrary F with a multiplicity-free elementary H."""
        inter = defaultdict(list)
        for x,j in F.dim:
            for y in self.left[j]:
                assert (j,y) in H.dim
                inter[x,y].append(j)
        dim = {key: sum(F.dim[key[0],j] for j in js) for key,js in inter.items()}
        inter = {key: offsets((j,F.dim[key[0],j]) for j in sorted(js))
                 for key,js in inter.items()}
        fparts = {key:self.parts(F.dim,*key) for key in F.direct}
        hparts = {key:self.parts(H.dim,*key) for key in H.direct}
        direct, inverse = {}, {}
        def shift(interval, start):
            return slice(interval.start+start, interval.stop+start)
        for x in {a for a,b in dim}:
            for z in range(28):
                rows, cols, size = self.parts(dim,x,z)
                if not size:
                    continue
                D = Matrix.zeros(size,size)
                E = Matrix.zeros(size,size)
                for y, iy in rows.items():
                    for j, ij in inter[x,y].items():
                        src = shift(ij,iy.start)
                        for v,iv in cols.items():
                            for k,ik in inter[v,z].items():
                                if k not in self.right[j]:
                                    continue
                                dest = shift(ik,iv.start)
                                fr,fc,_ = fparts[x,k]
                                hr,hc,_ = hparts[j,z]
                                D[src,dest] = F.direct[x,k][fr[j],fc[v]] * H.direct[j,z][hr[y],hc[k]]
                                E[dest,src] = F.inverse[x,k][fc[v],fr[j]] * H.inverse[j,z][hc[k],hr[y]]
                direct[x,z], inverse[x,z] = D,E
        return Cross(dim,direct,inverse)

    def propagate(self, F, root, seed):
        """Conjugate along every edge, checking diagonality and loop equality."""
        assert all(F.dim[root,y] == 1 for y in seed)
        endo = {(root,y):Matrix.scalar([s,0,0,0]) for y,s in seed.items()}
        seen = {root}
        queue = deque([root])
        while queue:
            x = queue.popleft()
            for z in range(28):
                if (x,z) not in F.direct:
                    continue
                rows, cols, size = self.parts(F.dim,x,z)
                D,E = F.direct[x,z], F.inverse[x,z]
                B = Matrix.zeros(size,size)
                for y,i in rows.items():
                    if (x,y) in endo and not endo[x,y].iszero():
                        B = B + (E[:,i] @ endo[x,y] @ D[i,:])
                for v,i in cols.items():
                    assert B[i,:i.start].iszero() and B[i,i.stop:].iszero(), (x,z,v)
                    T = B[i,i]
                    if v in seen:
                        old = endo.get((v,z))
                        assert (T.iszero() if old is None else (T-old).iszero()), (v,z)
                    else:
                        endo[v,z] = T
            for v in self.right[x]:
                if v not in seen:
                    seen.add(v)
                    queue.append(v)
        assert seen == {x for x,y in F.dim}
        return endo

    @staticmethod
    def split(P):
        """Exact rank-one elimination produces P=JI and IJ=1 on its image."""
        n = P.shape[0]
        residual = P
        cols, rows = [], []
        while not residual.iszero():
            i,j = next((i,j) for i in range(n) for j in range(n)
                       if residual.entry_nonzero(i,j))
            col = residual[:,j]
            row = residual[i,:] * residual[i,j].invscalar()
            cols.append(col)
            rows.append(row)
            residual = residual - col@row
        r = len(rows)
        J, I = Matrix.zeros(n,r), Matrix.zeros(r,n)
        for t,(col,row) in enumerate(zip(cols,rows)):
            J[:,t], I[t,:] = col,row
        if r:
            assert (I@J - Matrix.eye(r)).iszero()
            assert (J@I - P).iszero()
        return r,I,J

    def restrict(self, F, endo):
        dim, I, J = {}, {}, {}
        for key,P in endo.items():
            if not P.iszero():
                dim[key], I[key], J[key] = self.split(P)
        direct, inverse = {}, {}
        for x,z in F.direct:
            rows, cols, size = self.parts(F.dim,x,z)
            smallrows, smallcols, r = self.parts(dim,x,z)
            if not r:
                continue
            D,E = Matrix.zeros(r,r), Matrix.zeros(r,r)
            for y,i in smallrows.items():
                for v,j in smallcols.items():
                    D[i,j] = I[x,y] @ F.direct[x,z][rows[y],cols[v]] @ J[v,z]
                    E[j,i] = I[v,z] @ F.inverse[x,z][cols[v],rows[y]] @ J[x,y]
            direct[x,z], inverse[x,z] = D,E
        return Cross(dim,direct,inverse)

    def right_actions(self, root, L, Lbar):
        """Recover every right fusion matrix, using only the oriented cells."""
        even = range(root, root + 7)
        depth = {root: 0}
        queue = deque([root])
        while queue:
            v = queue.popleft()
            for w in self.left[v]:
                if w not in depth:
                    depth[w] = depth[v] + 1
                    queue.append(w)
        assert all(v in depth for v in even)
        last = max(depth[v] for v in even)
        matrices = {root: [[int(i == k) for k in even] for i in even]}
        paths_checked = defaultdict(int)

        def visit(v, F):
            # F represents a single root path to v. Its image at the root
            # has multiplicity one even if another shortest path also ends at v.
            assert {t: n for (s,t),n in F.dim.items() if s == root} == {v: 1}
            if v in even:
                ranks = [[F.dim.get((i,k), 0) for k in even] for i in even]
                if v in matrices:
                    assert ranks == matrices[v], ('parallel shortest paths', root, v)
                matrices[v] = ranks
                paths_checked[v] += 1
            successors = [w for w in self.left[v] if depth[w] == depth[v] + 1]
            if depth[v] == last or not successors:
                return
            extension = self.append(F, Lbar if depth[v] % 2 else L)
            if depth[v] == 4:
                ends = sorted(t for s,t in extension.dim if s == root)
                assert ends == ([15,16,18,19,20] if root == 0 else [22,23,25,26,27])
                self.propagate(extension, root, dict(zip(ends, range(1, len(ends)+1))))
                print('Shading', root, 'depth 5: all five spectral projections flat,'
                      ' fiber max', max(extension.dim.values()), flush=True)
            for w in successors:
                projection = self.propagate(extension, root, {w: 1})
                visit(w, self.restrict(extension, projection))

        first, = self.left[root]
        visit(first, L)
        assert sorted(matrices) == list(even)
        assert sorted(paths_checked.values()) == [1, 1, 1, 1, 1, 2]
        return matrices

    def verify(self):
        A = self.elementary([*range(7),*range(21,28)])
        B = self.elementary([*range(7,21)])
        actions = (self.right_actions(0,A,B), self.right_actions(7,B,A))
        # Only after recovering both tensors do we relabel and compare them.
        # Rank7, Section 7.1: horizontal graphs P and Q*, so the second
        # identification composes the printed dual-even labels with duality.
        labels = (0, 6, 1, 2, 5, 4, 3)
        dual_labels = (0, 1, 6, 5, 3, 4, 2)
        tensor = json.loads(Path(__file__).with_name('candidate.json').read_text())
        for root, matrices, order in zip((0,7), actions, (labels,dual_labels)):
            for j, generator in enumerate(order):
                ranks = matrices[root+j]
                for i, left in enumerate(order):
                    for k, target in enumerate(order):
                        assert ranks[i][k] == tensor[left][generator][target], (root,i,j,k)
            print('Shading', root, 'all 343 fusion coefficients agree;',
                  'both shortest paths to the repeated depth-six endpoint agree.', flush=True)


if __name__ == '__main__':
    data = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('connection57.json')
    Transport(json.loads(data.read_text())['cells']).verify()
