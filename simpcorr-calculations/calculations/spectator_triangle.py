"""Profile expansion of the spectator triangle at fixed spatial loop momentum."""
from pathlib import Path
from itertools import permutations,product
from collections import defaultdict
from math import factorial
from fractions import Fraction
import gzip
import hashlib
import json
import math

import mpmath as mp
import numpy as np
import sympy as sp

import seed_words as seed
from ordered_rates import rates,mapword
from energy_letters import canonical,text

from paths import DATA as E
names=('k1','k2','k3','g12','g23','g31')
edges=((0,1),(1,2),(2,0))


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    E.mkdir(parents=True,exist_ok=True);checks=[]
    def check(name,value,kind='symbolically verified',**more):
        checks.append(dict(name=name,passed=bool(value),kind=kind,**more))
        if not value:raise AssertionError(name)
    iPi=sp.Symbol('iPi');Z2=seed.zeta[2];Z4=seed.zeta[4]
    def simplify(c):
        pp=sp.Poly(sp.expand(c),iPi);v=0
        for (n,),co in pp.terms():v+=co*(-6*Z2)**(n//2)*iPi**(n%2)
        return sp.expand(v).subs(Z2**2,sp.Rational(5,2)*Z4)
    def phase(colors,power):
        D=sum(colors)
        return sp.I**D*(-iPi*D/2)**power/sp.factorial(power)
    W={j:defaultdict(lambda:sp.S.Zero) for j in range(-3,3)}
    C={j:defaultdict(lambda:sp.S.Zero) for j in range(-3,3)}
    raw=set();source=[]
    for mask in range(8):
        I=frozenset(j for j in range(3) if mask>>j&1)
        for order in permutations(range(3)):
            rr=rates(3,edges,I,order)
            for deg in range(-3,3):
                for word,co in seed.full_symbol((1,1,1),deg).items():
                    W[deg][mapword(word,rr)]+=(-1)**len(I)*co
            source.append(dict(image=sorted(I),order=order,rates=rr))
    # Ket W phase i^3 exp(-3 i pi alpha/2); negative poles must cancel.
    W={j:{w:simplify(c) for w,c in bank.items() if simplify(c)!=0} for j,bank in W.items()}
    for j in (-3,-2,-1):check(f'W-endpoint-pole-cancellation-{j}',not W[j])
    fullW={}
    for j in range(3):
        dd=defaultdict(lambda:sp.S.Zero)
        for p in range(j+1):
            for w,c in W[j-p].items():dd[w]+=sp.I**3*(-3*iPi/2)**p/sp.factorial(p)*c
        fullW[j]={w:simplify(c) for w,c in dd.items() if simplify(c)!=0}

    for colors in product((-1,1),repeat=3):
        I=frozenset(j for j,(a,b) in enumerate(edges) if colors[a]!=colors[b])
        for order in permutations(range(3)):
            rr=rates(3,edges,I,order)
            # Raw permitted sources BEFORE collecting the phase coefficients.
            # Connected contiguous blocks suffice for the full word allowance.
            for a in range(3):
                for b in range(a+1,4):
                    subset=set(order[a:b]);front={next(iter(subset))}
                    while True:
                        nxt=front|{v for u,v in edges if u in front and v in subset and edges.index((u,v)) not in I}|{u for u,v in edges if v in front and u in subset and edges.index((u,v)) not in I}
                        if nxt==front:break
                        front=nxt
                    if front==subset:
                        form=tuple(sum(rr[j][k] for j in range(a,b)) for k in range(6))
                        if any(form):raw.add(canonical(form))
            for target in range(-3,3):
                for p in range(target+4):
                    pp=phase(colors,p)
                    if not pp:continue
                    for word,co in seed.full_symbol((1,1,1),target-p).items():C[target][mapword(word,rr)]+=pp*co
    C={j:{w:simplify(c) for w,c in bank.items() if simplify(c)!=0} for j,bank in C.items()}
    for j in (-3,-2,-1):check(f'C-endpoint-pole-cancellation-{j}',not C[j])
    target=canonical((1,0,0,-1,0,-1))
    summary={}
    def encode(d):return [dict(vectors=w,word=[text(L,names) for L in w],coefficient=str(c)) for w,c in sorted(d.items())]
    for side,bank in [('W',fullW),('C',C)]:
        summary[side]=[]
        for j in range(3):
            dd=bank[j];alphabet={L for w in dd for L in w}
            summary[side].append(dict(order=j,word_terms=len(dd),letters=len(alphabet),
                                     alphabet=[text(L,names) for L in sorted(alphabet)],
                                     target_words=sum(target in w for w in dd)))
    check('target-raw-CISF-allowed',target in raw)
    check('MPL-target-W-birth0',summary['W'][0]['target_words']>0)
    check('MPL-target-C-absent0',summary['C'][0]['target_words']==0)
    check('MPL-target-C-return1',summary['C'][1]['target_words']>0)
    data=dict(scope='Complete S <pi^3> at muplus^3, one chosen conserved loop routing, physical site energieski; all48 W sectors and48 direct-color/order C sectors rebuilt.',
              convention='Collision-boundary coefficients at shorter lengths; alphabet counts can be read from maximal-length words alone; iPi=i*pi, rational external coupling/power-spectrum factors stripped.',
              names=names,edges=edges,source=source,raw_C=[text(L,names) for L in sorted(raw)],
              W={str(j):encode(fullW[j]) for j in range(3)},C={str(j):encode(C[j]) for j in range(3)},summary=summary)
    (E/'triangle-words.json.gz').write_bytes(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0))

    for side, expected in [('W', [28, 28, 28]), ('C', [12, 19, 19])]:
        check(f'alphabet-{side}', [row['letters'] for row in summary[side]] == expected)
    print({side: [row['letters'] for row in rows] for side, rows in summary.items()})

if __name__ == '__main__':
    main()
