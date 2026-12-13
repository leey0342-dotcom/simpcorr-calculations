"""Exact full-cycle source systems and a certified full-C singularity exclusion.

The K3/CY primitive-class independence is intentionally NOT certified here.
The source decomposition and physical noncoincidence certificates do not
substitute for that missing geometric proof.
"""
from pathlib import Path
from itertools import permutations,product
from fractions import Fraction as Q
from collections import defaultdict
import hashlib,json,math
import sympy as sp

from paths import DATA as E


def cyc(n):
    return [(0,)+p for p in permutations(range(1,n)) if p[0]<p[-1]]


def rootq(r):
    r=sp.Rational(r);num,den=map(int,r.as_numer_denom())
    # sqrt(num/den)=sqrt(num*den)/den; extract rational squares exactly.
    factors=sp.factorint(num*den);coeff=sp.Rational(1,den);squarefree=1
    for p,k in factors.items():coeff*=p**(k//2);squarefree*=p**(k%2)
    return int(squarefree),coeff


def main():
    E.mkdir(parents=True,exist_ok=True);checks=[];models=[]
    def check(n,v,**more):
        checks.append(dict(name=n,passed=bool(v),kind='symbolically verified',**more))
        if not v:raise AssertionError(n)
    ell=sp.Matrix([2,3,6]);q0=sp.Integer(7)
    # Actual integer-length momentum shapes; the algebraic scaling below
    # puts the target L=0 while keeping ell fixed.
    shapes={4:[(-1,-2,-2),(1,0,0),(0,2,0),(0,0,2)],
            5:[(0,0,-4),(1,0,0),(0,2,0),(0,0,2),(-1,-2,2)]}
    for n,s in [(4,sp.Rational(1,4)),(5,sp.Rational(2,5))]:
        loops=cyc(n);check(f'all-cycle-assignments-{n}',len(loops)==math.factorial(n-1)//2)
        subsets=[0]+[b for b in range(1,1<<n) if b&1 and b!=(1<<n)-1]
        idx={b:n+j for j,b in enumerate(subsets)};dim=n+len(subsets)
        target=[int(0<i<n) for i in range(n)]+[0]*len(subsets);target[idx[0]]=-1;target[idx[1]]=-1
        allpoles=set();components_catalogue=set();colour_rows=[]
        source_sizes=[]
        for path in loops:
            prefix=0;edges=[]
            for j,u in enumerate(path):
                prefix|=1<<u;mask=0 if prefix==(1<<n)-1 else prefix
                edges.append((u,path[(j+1)%n],idx[mask]))
            for tail in product((-1,1),repeat=n-1):
                colours=(1,)+tail;phase=sp.simplify(2*sp.cos(sp.pi*(1-s)*sum(colours)/2))
                cut=[j for j,(u,v,_) in enumerate(edges) if colours[u]!=colours[v]]
                if not cut:
                    check(f'empty-character-{n}-'+''.join(map(str,path)),phase==0)
                    continue
                if phase==0:continue
                remaining=set(range(n));comps=[]
                while remaining:
                    S={next(iter(remaining))}
                    while True:
                        U=S|{v for j,(u,v,_) in enumerate(edges) if j not in cut and u in S}|{u for j,(u,v,_) in enumerate(edges) if j not in cut and v in S}
                        if U==S:break
                        S=U
                    remaining-=S;comps.append(tuple(sorted(S)));components_catalogue.add(tuple(sorted(S)))
                    for order in permutations(sorted(S)):
                        pos={v:j for j,v in enumerate(order)}
                        rates=[[int(i==v) for i in range(n)]+[0]*len(subsets) for v in order]
                        for ei,(u,v,key) in enumerate(edges):
                            for a,b in ((u,v),(v,u)):
                                if a not in S:continue
                                rates[pos[a]][key]+=1 if ei in cut or pos[a]>pos[b] else -1
                        for a in range(len(S)):
                            for b in range(a+1,len(S)+1):allpoles.add(tuple(sum(rates[j][k] for j in range(a,b)) for k in range(dim)))
                colour_rows.append(dict(cycle=path,cut_edges=cut,phase=str(phase),proper_components=comps))
            source_sizes.append(dict(cycle=path,edges=[list(e) for e in edges],W_terminal_sectors=2**n*math.factorial(n)))
        check(f'complete-C-supplied-frame-avoids-L{n}',tuple(target) not in allpoles and tuple(-x for x in target) not in allpoles)
        # Terminal incidence chain: no covered parent and det1 at every order.
        B=sp.Matrix([[int(i>=j) for i in range(n)] for j in range(n)])
        check(f'terminal-chain-incidence-{n}',B.det()==1 and B.rank()==n)
        # An exact actual momentum-conserving point on L=0, with no C pole0.
        pv=[sp.Matrix(p) for p in shapes[n]];check(f'momentum-conservation-shape-{n}',sum(pv,sp.zeros(3,1))==sp.zeros(3,1))
        kval=[sp.sqrt(p.dot(p)) for p in pv];K=sum(kval[1:])
        scale=sp.factor(2*(q0*K+ell.dot(pv[0]))/(K*K-kval[0]**2))
        qout=sp.factor(scale*K-q0)
        check(f'fixed-loop-target-root-relation-{n}',sp.simplify((ell+scale*pv[0]).dot(ell+scale*pv[0])-qout*qout)==0 and scale>0 and qout>0)
        values=[{1:sp.factor(scale*k)} for k in kval]
        for mask in subsets:
            vec=ell+scale*sum((pv[i] for i in range(n) if mask>>i&1),sp.zeros(3,1))
            d,c=rootq(vec.dot(vec));values.append({d:c})
        def radical_sum(form):
            out=defaultdict(lambda:sp.S.Zero)
            for a,value in zip(form,values):
                for d,c in value.items():out[d]+=a*c
            return {str(d):str(sp.factor(c)) for d,c in out.items() if c!=0}
        check(f'exact-physical-L-zero-{n}',not radical_sum(target))
        zero=[p for p in allpoles if not radical_sum(p)]
        # Zero unrelated supplied-frame poles invalidate this particular
        # witness, so do not quietly use a point on another singularity.
        check(f'exact-physical-no-C-pole-zero-{n}',not zero,zero_count=len(zero))
        # The proper component can carry the SAME abstract Fermat geometry.
        # Therefore its mere factorization does not finish geometric exclusion.
        check(f'proper-component-size-{n}',any(len(c)==n-1 for c in components_catalogue))
        models.append(dict(vertices=n,alpha=str(s),cycles=len(loops),q_subsets=subsets,
                           W_sources=source_sizes,C_sources=colour_rows,
                           all_C_interval_poles=[list(p) for p in sorted(allpoles)],
                           target_L=list(target),target_description='sum external energies except vertex0 minus |ell| minus |ell+p0|',
                           physical_L0_witness=dict(loop=list(ell),shape=shapes[n],scale=str(scale),external_energies=[str(scale*k) for k in kval],
                                internal_radicals=[{str(d):str(c) for d,c in val.items()} for val in values[n:]],all_C_poles_nonzero=True),
                           representation='W=i^V exp(-i*pi*V*alpha/2)*sum_cycles,sum_images(-1)^I,sum_orders F_{alpha,...,alpha}(rates). C=sum_colour_character*product_direct_component_periods.',
                           ordinary_C_certificate=True))
    result=dict(all_pass=True,total_checks=len(checks),checks=checks,models=models,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                scope='Cycle sources, ordered rates, contour phases and the selected physical divisor at fixed loop momentum.')
    (E/'higher-cycle-checks.json').write_text(json.dumps(result,indent=2,default=str)+'\n')
    print(json.dumps(dict(checks=len(checks),all_pass=True,models=[dict(V=m['vertices'],cycles=m['cycles'],C_poles=len(m['all_C_interval_poles'])) for m in models])))


if __name__=='__main__':main()
