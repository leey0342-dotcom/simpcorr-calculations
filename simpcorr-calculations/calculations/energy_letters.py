"""Primitive integer representatives of the energy letters."""
from math import gcd

def canonical(a):
    divisor=0
    for q in a: divisor=gcd(divisor,q)
    assert divisor
    divisor*=1 if next(q for q in a if q)>0 else -1
    return tuple(q//divisor for q in a)

def text(a,names):
    terms=[]
    for c,v in zip(a,names):
        if c:terms.append(('+' if c>0 else '-')+(str(abs(c))+'*' if abs(c)!=1 else '')+v)
    return ''.join(terms).lstrip('+') or '0'
