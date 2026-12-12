"""Exact matrices over Q(phi,i), phi^2=phi+1; four integer arrays/one denominator."""
from fractions import Fraction
from math import gcd,lcm
from numbers import Integral
import numpy as np


class Matrix:
    __slots__ = ('v','den')

    def __init__(self, channels, den=1, normalize=True):
        self.v = channels
        self.den = int(den)
        if normalize:
            self.reduce()

    @property
    def shape(self):
        return self.v[0].shape

    @classmethod
    def zeros(cls, m,n):
        return cls(tuple(np.zeros((m,n),dtype=object) for _ in range(4)), normalize=False)

    @classmethod
    def eye(cls,n):
        ans = cls.zeros(n,n)
        np.fill_diagonal(ans.v[0],1)
        return ans

    @classmethod
    def scalar(cls, coefficients):
        if isinstance(coefficients,(str,Integral,Fraction)):
            coefficients = (coefficients,0,0,0)
        a = tuple(Fraction(x) for x in coefficients)
        assert len(a)==4
        den = lcm(*(t.denominator for t in a))
        return cls(tuple(np.array([[int(t*den)]],dtype=object) for t in a),den,False)

    def copy(self):
        return Matrix(tuple(v.copy() for v in self.v),self.den,False)

    def reduce(self):
        assert self.den
        if self.den==1:
            return self
        if self.den<0:
            self.den=-self.den
            self.v=tuple(-v for v in self.v)
        g=self.den
        for v in self.v:
            for x in v.flat:
                if x:
                    g=gcd(g,x)
                    if g==1:
                        return self
        if g>1:
            self.v=tuple(v//g for v in self.v)
            self.den//=g
        return self

    def iszero(self):
        return not any(np.any(v) for v in self.v)

    def entry_nonzero(self,i,j):
        return any(v[i,j] for v in self.v)

    @staticmethod
    def _indices(key,shape):
        r,c=key
        if isinstance(r,Integral):
            r=int(r);r=r+shape[0] if r<0 else r;r=slice(r,r+1)
        if isinstance(c,Integral):
            c=int(c);c=c+shape[1] if c<0 else c;c=slice(c,c+1)
        return r,c

    def __getitem__(self,key):
        ind=self._indices(key,self.shape)
        return Matrix(tuple(v[ind].copy() for v in self.v),self.den)

    def __setitem__(self,key,value):
        if not isinstance(value,Matrix):
            value=Matrix.scalar(value)
        den=lcm(self.den,value.den)
        if den!=self.den:
            self.v=tuple(v*(den//self.den) for v in self.v)
            self.den=den
        ind=self._indices(key,self.shape)
        k=den//value.den
        for a,b in zip(self.v,value.v):
            a[ind]=b if k==1 else b*k

    def __neg__(self):
        return Matrix(tuple(-v for v in self.v), self.den,False)

    def __add__(self,other):
        if not isinstance(other,Matrix):
            if other==0:return self.copy()
            return NotImplemented
        assert self.shape==other.shape
        g=gcd(self.den,other.den)
        a,b=self.den//g,other.den//g
        return Matrix(tuple(x*b+y*a for x,y in zip(self.v,other.v)),self.den*b)

    __radd__=__add__

    def __sub__(self,other):
        return self+(-other)

    def __eq__(self,other):
        if not isinstance(other,Matrix) or self.shape!=other.shape:
            return False
        return all(np.array_equal(x*other.den,y*self.den) for x,y in zip(self.v,other.v))

    def invscalar(self):
        assert self.shape==(1,1)
        a,b,c,d=(v[0,0] for v in self.v)
        u=a*a+b*b+c*c+d*d
        v=b*(2*a+b)+d*(2*c+d)
        nr=u*u+u*v-v*v
        if not nr:raise ZeroDivisionError('zero field scalar')
        def real_pair(x,y):
            return x*(u+v)-y*v, y*u-x*v
        coeff=real_pair(a,b)+real_pair(-c,-d)
        return Matrix(tuple(np.array([[int(t*self.den)]],dtype=object) for t in coeff),nr)

    def __mul__(self,other):
        if not isinstance(other,Matrix):
            other=Matrix.scalar(other)
        if self.shape==(1,1) and other.shape!=(1,1):
            return other*self
        if other.shape!=(1,1):
            raise ValueError('elementwise product expects a field scalar')
        a,b,c,d=(v[0,0] for v in other.v)
        if not (b or c or d):
            if not a:return Matrix.zeros(*self.shape)
            if a==other.den:return self.copy()
            return Matrix(tuple(x*a for x in self.v),self.den*other.den)
        x,y,z,w=self.v
        return Matrix((x*a+y*b-z*c-w*d,
                       x*b+y*(a+b)-z*d-w*(c+d),
                       x*c+y*d+z*a+w*b,
                       x*d+y*(c+d)+z*b+w*(a+b)),self.den*other.den)

    __rmul__=__mul__

    def __matmul__(self,other):
        assert self.shape[1]==other.shape[0]
        if self.shape==(1,1) or other.shape==(1,1):
            return self*other
        x,y,z,w=self.v
        a,b,c,d=other.v
        def real_product(x,y,a,b):
            p=x@a
            q=y@b
            return p+q,(x+y)@(a+b)-p
        A,B=real_product(x,y,a,b)
        if not (np.any(z) or np.any(w) or np.any(c) or np.any(d)):
            zero=np.zeros(A.shape,dtype=object)
            return Matrix((A,B,zero,zero.copy()),self.den*other.den)
        C,D=real_product(z,w,c,d)
        E,F=real_product(x+z,y+w,a+c,b+d)
        return Matrix((A-C,B-D,E-A-C,F-B-D),self.den*other.den)

    def scalar_tuple(self):
        assert self.shape==(1,1)
        return tuple(Fraction(v[0,0],self.den) for v in self.v)
