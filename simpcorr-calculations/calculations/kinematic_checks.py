from pathlib import Path
from itertools import permutations,product,combinations
import sympy as s
import mpmath as mp
import json
from math import gcd

mp.mp.dps=70

from paths import DATA as HERE
results=[]
def check(name,ok,**details):
    results.append({'name':name,'passed':bool(ok),**details})
    assert ok,name

kappa,p,r,mu=s.symbols('kappa p r mu',real=True)
mu_expr=s.sqrt((1+kappa)**2+4*p*kappa)-1
r_expr=(kappa-mu_expr)/2
check('rolling_rescaling_removes_inverse_square_potential',s.simplify((r*(r-1)-kappa*r-p*kappa).subs(r,r_expr))==0)
check('rolling_rescaling_friction',s.simplify((2*r_expr-kappa)+mu_expr)==0)
check('rolling_first_derivatives',s.diff(mu_expr,kappa).subs({kappa:0,p:1})==3 and s.diff(r_expr,kappa).subs({kappa:0,p:1})==-1 and s.diff(1-p+kappa-mu_expr,kappa).subs({kappa:0,p:1})==-2)
# From Z'/Z=-kappa/eta and a'/a=-p/eta, integrating the conformal
# action by parts adds Z'(a'/a) u^2/2. Euler--Lagrange yields the shown sign.
check('rolling_effective_potential_sign',s.expand(-(-kappa)*(-p))==-kappa*p)

# Direct continuation of the normalized Lorentzian Hankel modes, rather
# than the manuscript's already recombined Euclidean propagator formula.
for tt,ss,yy in [(mp.mpf(2)/3,mp.mpf(5)/4,mp.mpf(7)/5),
                 (mp.mpf(8)/5,mp.mpf(3)/7,mp.mpf(9)/8)]:
    Z=mp.mpf(3)/2;tstar=mp.mpf(7)/6
    def hankel_propagator(kk,c):
        pp=(1+mp.sqrt(1+2*kk**2))/2  # b=1 trajectory, p'=0.
        muu=mp.sqrt((1+kk)**2+4*pp*kk)-1
        rr=(kk-muu)/2;nn=(1+muu)/2
        normalization=2**(1-nn)/mp.gamma(nn)
        PP=2**(muu-1)*mp.gamma(nn)**2/(mp.pi*Z*tstar**muu*yy**(1+muu))
        positive=lambda v:mp.sqrt(PP)*1j*mp.pi*normalization/2*(yy*v)**nn*mp.hankel1(nn,yy*v)
        negative=lambda v:-mp.sqrt(PP)*1j*mp.pi*normalization/2*(yy*v)**nn*mp.hankel2(nn,yy*v)
        early=-1j*c*max(tt,ss);late=-1j*c*min(tt,ss)
        product=positive(late)*negative(early) if c==1 else positive(early)*negative(late)
        return (early/tstar)**rr*(late/tstar)**rr*product
    actual=mp.diff(lambda kk:(hankel_propagator(kk,1)-hankel_propagator(kk,-1))/(2/(2*Z*yy)),0)
    expected=1j*mp.pi/2*(-mp.exp(-yy*abs(tt-ss))+3*mp.exp(-yy*(tt+ss)))
    check('rolling_direct_Hankel_branch_odd_'+str(tt),abs(actual-expected)<mp.mpf('1e-60'),kind='70-digit direct mode-continuation check',error=str(abs(actual-expected)))

# Sum all eight branch assignments directly. At the reference point the
# three vertex signs give -i prod(c); a same-branch propagator contributes
# i*c*pi*(-D+3F)/2 at first order. Strip pi and common powers of y.
bulk={mask:s.S.Zero for mask in range(8)}
for colors in product((-1,1),repeat=3):
    edges=((0,1),(1,2),(2,0))
    base=sum(1<<e for e,(u,v) in enumerate(edges) if colors[u]!=colors[v])
    for e,(u,v) in enumerate(edges):
        if colors[u]!=colors[v]:continue
        coefficient=s.Rational(1,2)*s.prod(colors)*colors[u]
        bulk[base]-=coefficient
        bulk[base|(1<<e)]+=3*coefficient
check('rolling_bulk_branch_sum',bulk=={0:-3,1:3,2:3,3:1,4:3,5:1,6:1,7:-9},coefficients={str(k):str(v) for k,v in bulk.items()})

h=s.symbols('h',real=True);nu=(3+h)/2
disc=(s.exp(2*s.pi*s.I*h)-1)/(2*s.sin(s.pi*nu))
check('Goldstone_Bessel_discontinuity',s.simplify(s.limit(disc/h,h,0))==-s.I*s.pi)
alpha,beta=s.symbols('alpha beta')
power=5*(1+h/2)+(2+h)+4+alpha+beta
check('Goldstone_common_time_exponent',s.expand(power)==11+alpha+beta+s.Rational(7,2)*h)
for R in (1,2):
    u=s.symbols('u')
    for name,betaM,factor in [('B',-alpha,s.Rational(7,2)),('U',0,s.Rational(5,2))]:
        actual=(h**R*(alpha+betaM+s.Rational(7,2)*h)).subs({h:-u,alpha:u})
        check(f'restricted_path_{name}_{R}',s.expand(actual-(-1)**(R+1)*factor*u**(R+1))==0)

# Independent coefficient extraction from the complete local slot sum.
# Setting off-diagonal Gram variables to zero preserves the requested
# g11^3*g22*g33 coefficient; a,b,c,x,y,z remain symbolic.
aa,bb,cc,x,y,z=s.symbols('a b c x y z')
Gram=s.diag(aa,bb,cc)
vectors=[s.eye(3)[:,i] for i in range(3)]+[s.Matrix([x,y,z]),s.Matrix([-1-x,-1-y,-1-z])]
norms=[(v.T*Gram*v)[0] for v in vectors]
poly=0
for pair in combinations(range(5),2):
    Aset=[i for i in range(5) if i not in pair]
    pv={i:vectors[i] for i in Aset};pv[5]=vectors[pair[0]]+vectors[pair[1]]
    for a,b,c,d in permutations(Aset+[5]):
        if 5 not in (a,c):continue
        other=c if a==5 else a
        Q=norms[pair[0]]*norms[pair[1]]*norms[other]*norms[d]*(pv[b].T*Gram*pv[c])[0]*s.Matrix.hstack(pv[b],pv[c],pv[d]).det()
        coefficient=s.Rational(1,5)+int(b in (3,4))+int(d in (3,4))+11*int({b,d}=={3,4})
        poly+=Q*coefficient
local_coefficient=s.expand(poly).coeff(aa,3).coeff(bb,1).coeff(cc,1)
check('complete_local_polynomial_independent_extraction',s.expand(local_coefficient-24*x*(x+1)*(2*x+1)*(y-z))==0,value=str(s.factor(local_coefficient)))

ii=s.I;v=s.symbols('v');s0=1+ii/s.sqrt(2)
pv=[s.Matrix([1,ii,0]),s.Matrix([1,-ii,0]),s.Matrix([-3,5*ii,4]),s.Matrix([1-s0**2,ii*(1+s0**2),2*s0])]
pv.append(-sum(pv,s.zeros(3,1)))
norms=[s.simplify(v.dot(v)) for v in pv]
channels={(a,b):s.simplify((pv[a]+pv[b]).dot(pv[a]+pv[b])) for a,b in combinations(range(5),2)}
T=s.simplify(channels[3,4]*s.Matrix.hstack(pv[0],pv[1],pv[2]).det()*(pv[2].dot(pv[0])-pv[2].dot(pv[1])))
check('finite_Goldstone_soft_threshold',norms==[0,0,0,0,-8] and channels[3,4]==-8 and all(q not in (0,-8) for edge,q in channels.items() if edge!=(3,4)) and T==-640*s.I,tensor=str(T),channels={str(k):str(v) for k,v in channels.items()})

z=s.symbols('z');theta=lambda f:z*s.diff(f,z)
L=lambda f:theta(theta(f))+9*theta(f)+s.Rational(81,4)*f-z*(theta(theta(f))+12*theta(f)+36*f)
A,B=s.symbols('A B')
res=s.Poly(s.factor(L(A/(1-z)**2+B/(1-z))-s.Rational(81,4))*(z-1)**3,z)
check('inhomogeneous_rational_ansatz_inconsistent',s.solve(res.all_coeffs(),[A,B])==[],equations=[str(c) for c in res.all_coeffs()])
for n in range(1,8):
    a=lambda j:s.rf(6,j)**2/s.rf(s.Rational(11,2),j)**2
    check(f'3F2_recurrence_{n}',s.simplify((n+s.Rational(9,2))**2*a(n)-(n+5)**2*a(n-1))==0)

for m in (2,3,4):
    periods=s.symbols('A1:'+str(m));mat=[]
    for j in range(m-1):
        M=s.eye(m);M[j,j+1]=-periods[j]
        for gap in range(2,m):
            for row in range(m-gap):M[row,row+gap]=s.Symbol(f'u{j}_{row}_{row+gap}')
        mat.append(M)
    comm=lambda X,Y:X*Y*X.inv()*Y.inv()
    K=mat[0]
    for M in mat[1:]:K=comm(K,M)
    target=s.eye(m);target[0,m-1]=(-1)**(m-1)*s.prod(periods)
    check(f'cycle_nested_commutator_m{m}',s.simplify(K-target)==s.zeros(m))

mp.mp.dps=70
for N in (3,4,5):
    m=N-1
    for numerator in range(1,N):
        if gcd(numerator,N)!=1:continue
        a=mp.mpf(numerator)/N
        actual=mp.fprod(mp.beta(j*a,1-(j+1)*a) for j in range(1,m))
        expected=mp.sin(mp.pi*a)**(m-2)/mp.fprod(mp.sin(mp.pi*j*a) for j in range(2,m))*mp.gamma(a)**(m-1)*mp.gamma(1-m*a)/mp.gamma(1-a)
        check(f'cycle_beta_product_N{N}_r{numerator}',abs(actual-expected)<mp.mpf('1e-60'),kind='70-digit numerical identity check')

def canon(v):
    first=next(x for x in v if x)
    return tuple(x if first>0 else -x for x in v)

for N,scale in [(3,s.Rational(21,2)),(4,s.Rational(28,11)),(5,s.Rational(5,8))]:
    m=N-1;ell=s.Matrix([0,0,7]);v=[s.Matrix(t) for t in [(1,0,0),(0,2,0),(0,3,4),(2,-3,6)][:m]]
    pv=[scale*x for x in v];pv=[-sum(pv,s.zeros(3,1))]+pv
    subsets=[0]+[b for b in range(1,1<<N) if b&1 and b!=(1<<N)-1]
    idx={mask:N+j for j,mask in enumerate(subsets)}
    squares=[a.dot(a) for a in pv]
    squares += [(ell+sum((pv[j] for j in range(N) if mask>>j&1),s.zeros(3,1))).dot(ell+sum((pv[j] for j in range(N) if mask>>j&1),s.zeros(3,1))) for mask in subsets]
    energies=[s.sqrt(x) for x in squares]
    target=sum(energies[1:N])-energies[idx[0]]-energies[idx[1]]
    check(f'physical_negative_divisor_N{N}',s.simplify(target)==0)
    rates=set()
    cycles=[(0,)+q for q in permutations(range(1,N)) if q[0]<q[-1]]
    for cycle in cycles:
        prefix=0;edges=[]
        for j,u in enumerate(cycle):
            prefix|=1<<u;mask=0 if prefix==(1<<N)-1 else prefix
            edges.append((u,cycle[(j+1)%N],idx[mask]))
        for tail in product((-1,1),repeat=N-1):
            colors=(1,)+tail
            cut={e for e,(u,v,k) in enumerate(edges) if colors[u]!=colors[v]}
            if not cut:continue
            unseen=set(range(N))
            while unseen:
                comp={next(iter(unseen))}
                while True:
                    expanded=comp|{v for e,(u,v,k) in enumerate(edges) if e not in cut and u in comp}|{u for e,(u,v,k) in enumerate(edges) if e not in cut and v in comp}
                    if expanded==comp:break
                    comp=expanded
                unseen-=comp
                for order in permutations(comp):
                    pos={v:j for j,v in enumerate(order)}
                    rr={v:[int(k==v) for k in range(len(energies))] for v in order}
                    for e,(u,v,k) in enumerate(edges):
                        for a,b in [(u,v),(v,u)]:
                            if a not in comp:continue
                            rr[a][k]+=1 if e in cut or pos[a]>pos[b] else -1
                    for first in range(len(order)):
                        for last in range(first+1,len(order)+1):
                            rates.add(canon(tuple(sum(rr[v][k] for v in order[first:last]) for k in range(len(energies)))))
    mp.iv.dps=60
    es=[mp.iv.sqrt(mp.iv.mpf(int(x.p))/int(x.q)) for x in squares]
    def positive_bound(row):
        value=sum((coef*e for coef,e in zip(row,es)),mp.iv.mpf(0))
        return value.a>mp.iv.mpf('0.01') or value.b<mp.iv.mpf('-0.01')
    expected={3:12,4:82,5:729}[N]
    check(f'full_cut_rates_N{N}',len(rates)==expected and all(positive_bound(row) for row in rates),number_of_rates=len(rates),interval_precision=60)

(HERE/'kinematic-checks.json').write_text(json.dumps({'all_pass':True,'checks':results},indent=2)+'\n')
print(json.dumps({'all_pass':True,'checks':len(results)}))
