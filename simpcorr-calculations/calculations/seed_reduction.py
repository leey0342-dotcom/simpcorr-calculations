"""Normalized boundary reduction of ordered integrals with nonnegative shifts."""
from functools import cache
import json

import mpmath as mp
import sympy as sp

from paths import DATA

Seed = sp.Function('F')


def merge(values, j):
    return (*values[:j], values[j] + values[j+1], *values[j+2:])


@cache
def reduce_seed(p, s, a):
    """Return J(p,s;a) in the zero-index basis. F takes tuples of twists and rates."""
    if not p or len(p) != len(s) or len(p) != len(a):
        raise ValueError('Supply one index, twist and rate per vertex.')
    if any(not isinstance(k, int) or k < 0 for k in p):
        raise ValueError('This recurrence lowers nonnegative integer shifts.')
    if not any(p):
        return Seed(sp.Tuple(*s), sp.Tuple(*a))
    j = next(i for i, value in enumerate(p) if value)
    lower = (*p[:j], p[j]-1, *p[j+1:])
    result = (lower[j] + s[j]) * reduce_seed(lower,s,a)
    for edge, sign in ((j-1,1),(j,-1)):
        if 0 <= edge < len(p)-1:
            result += sign * reduce_seed(merge(lower,edge),merge(s,edge),merge(a,edge))
    return result/a[j]


def main():
    s,t,u,a,b,c = sp.symbols('s t u a b c', positive=True)
    two = sp.collect(sp.expand(reduce_seed((1,1),(s,t),(a,b))),
                     Seed(sp.Tuple(s+t),sp.Tuple(a+b)), sp.factor)
    def F(twists,rates):
        return Seed(sp.Tuple(*twists),sp.Tuple(*rates))
    expected = s*t/(a*b)*F((s,t),(a,b))+(a*s-b*t)/(a*b*(a+b))*F((s+t,),(a+b,))
    assert sp.simplify(two-expected)==0
    middle = reduce_seed((0,1,0),(s,t,u),(a,b,c))
    assert sp.simplify(b*middle-t*F((s,t,u),(a,b,c))+F((s,t+u),(a,b+c))-F((s+t,u),(a+b,c)))==0
    cayley = sp.Matrix([[1,1,1,0,0],[0,0,0,1,1],[0,1,0,0,0],[0,0,1,0,1]])
    toric = sp.Matrix([1,0,-1,-1,1])
    assert cayley.rank()==4 and cayley*toric==sp.zeros(4,1)
    mp.mp.dps=60
    s0,t0,a0,b0=map(mp.mpf,('0.7','0.6','1.3','2.1'))
    def integral(i,j):
        v,w=s0+i,t0+j
        return mp.gamma(v+w)*mp.quad(lambda z:z**(v-1)/(b0+a0*z)**(v+w),[0,1])
    S=s0+t0
    rhs=s0*t0*integral(0,0)/(a0*b0)+(a0*s0-b0*t0)*mp.gamma(S)/(a0*b0*(a0+b0)**(S+1))
    error=abs(integral(1,1)-rhs)
    assert error < mp.mpf('1e-38')
    out=dict(two_time=str(expected),three_time_middle=str(middle),cayley=cayley.tolist(),
             toric_relation=list(toric),quadrature_absolute_error=mp.nstr(error,6))
    (DATA/'seed-reduction.json').write_text(json.dumps(out,indent=2,default=int)+'\n')
    print('Normalized two- and three-time recurrences verified.')


if __name__=='__main__':
    main()
