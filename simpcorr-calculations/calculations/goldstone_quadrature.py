"""Full original B/U exchanges at exact h=-1, not a kinetic-parameter jet.

All ten physical external partitions and all24 odd slots are rebuilt.
The existing exact contour identity supplies C from the completed positive
Euclidean Green exchange and its factorized boundary replacement.
This script does NOT assert a new geometric exclusion from factorization.
"""
from pathlib import Path
from itertools import combinations,permutations
import hashlib
import json
import math

import numpy as np
import mpmath as mp
import sympy as sp
import torch

from paths import DATA as E
torch.set_num_threads(1)


def Bessel(which,x):
    t=torch.from_numpy(np.ascontiguousarray(x,dtype=np.float64))
    functions={'K0':torch.special.modified_bessel_k0,'K1':torch.special.modified_bessel_k1,
               'I0':torch.special.i0,'I1':torch.special.i1}
    return functions[which](t).numpy()


def modes(k,t):
    return k*t*Bessel('K1',k*t),-k*k*t*Bessel('K0',k*t)


def slot_coefficients(vectors):
    out={D:0 for D in combinations(range(4),2)}
    for order in permutations(range(4)):
        p1,p2,p3=[vectors[order[j]] for j in (1,2,3)]
        val=-int(np.dot(p1,p2))*int(round(np.linalg.det(np.array([p1,p2,p3]))))*int(np.dot(p3,p3))
        out[tuple(sorted((order[0],order[2])))]+=val
    return out


def root_functions(ks,t,coeff):
    vals=[modes(k,t) for k in ks];out=[np.zeros_like(t),np.zeros_like(t)]
    for D,c in coeff.items():
        val=np.ones_like(t)*c
        for j in range(3):val*=vals[j][int(j in D)]
        out[int(3 in D)]+=val
    return out


def compute(nodes,alpha,beta):
    vectors=np.array([(1,0,0),(0,2,0),(-1,-2,-3),(1,1,1),(-1,-1,2)],dtype=int)
    ks=np.linalg.norm(vectors,axis=1)
    gx,gw=np.polynomial.legendre.leggauss(nodes)
    xx=(gx+1)/2;wx=gw/2;T=20*xx**2;wT=40*xx*wx
    ratio=xx**2;wratio=2*xx*wx
    later=T[:,None];earlier=T[:,None]*ratio[None,:];weights=wT[:,None]*wratio[None,:]*T[:,None]
    TC=20*xx**4;wC=80*xx**3*wx
    rows=[]
    for root in combinations(range(5),3):
        leaf=tuple(i for i in range(5) if i not in root);qvec=-np.sum(vectors[list(root)],axis=0)
        q=float(np.linalg.norm(qvec));coeff=slot_coefficients(np.vstack([vectors[list(root)],qvec]))
        W=0.
        for early_root in (True,False):
            t,u=(earlier,later) if early_root else (later,earlier)
            rr=root_functions(ks[list(root)],t,coeff)
            leaf_product=modes(ks[leaf[0]],u)[1]*modes(ks[leaf[1]],u)[1]
            if early_root:
                d0=-q/2*t*u*Bessel('I1',q*t)*Bessel('K0',q*u)
                d1=-q*q/2*t*u*Bessel('I0',q*t)*Bessel('K0',q*u)
            else:
                d0=q/2*t*u*Bessel('K1',q*t)*Bessel('I0',q*u)
                d1=-q*q/2*t*u*Bessel('K0',q*t)*Bessel('I0',q*u)
            W+=-8*float(np.sum(weights*t**(5+alpha)*u**(-1+beta)*leaf_product*(rr[0]*d0+rr[1]*d1)))
        rr=root_functions(ks[list(root)],TC,coeff);fq,dfq=modes(q,TC)
        root_contact=float(np.sum(wC*TC**(5+alpha)*(rr[0]*fq+rr[1]*dfq)))
        leaf_contact=float(np.sum(wC*TC**(-1+beta)*modes(ks[leaf[0]],TC)[1]*modes(ks[leaf[1]],TC)[1]*dfq))
        # Exact h=-1 Gaussian spectrum: P(q)=1/(2*pi*q^2), H=A*=1.
        Q=-8/(2*math.pi*q*q)*root_contact*leaf_contact
        rows.append(dict(root=[i+1 for i in root],q=q,W_positive_Green=W,boundary_product=Q,
                         derivative_slot_coefficients={','.join(map(str,D)):v for D,v in coeff.items()}))
    W=sum(r['W_positive_Green'] for r in rows);Q=sum(r['boundary_product'] for r in rows)
    h=-1;P=2/math.pi*math.sin(math.pi*(alpha+beta+h)/2)
    cut=4/math.pi*math.sin(math.pi*alpha/2)*math.cos(math.pi*beta/2)
    C=-P*W+cut*Q
    return dict(nodes=nodes,alpha=alpha,beta=beta,h=h,W_positive_Green=W,Q=Q,
                uncut_factor=P,cut_factor=cut,C_normalized=C,partitions=rows)


def main():
    E.mkdir(parents=True,exist_ok=True);checks=[]
    def check(n,p,kind='symbolically verified',**d):
        checks.append(dict(name=n,passed=bool(p),kind=kind,**d))
        if not p:raise AssertionError(n)
    a,b,h=sp.symbols('alpha beta h',real=True);th=sp.pi*h/2
    P=2/sp.pi*sp.sin(sp.pi*(a+b+h)/2)
    old_image=2/sp.pi*(sp.sin(sp.pi*(a-b)/2)-sp.sin(th)*sp.cos(sp.pi*(a+b+h)/2))
    completed=sp.trigsimp(sp.cos(th)*P+old_image)
    target=4/sp.pi*sp.sin(sp.pi*a/2)*sp.cos(sp.pi*b/2)
    check('exact-C-Green-plus-boundary-phase-identity',sp.trigsimp(completed-target)==0)
    check('original-U-protected-locus',sp.simplify(P.subs({b:0,a:-h}))==0)
    check('original-B-same-point-cut-zero',sp.simplify(target.subs({a:1,b:-1,h:-1}))==0)
    check('original-B-same-point-connected-nonzero',sp.simplify(P.subs({a:1,b:-1,h:-1}))+2/sp.pi==0)
    check('original-U-same-point-cut-nonzero',sp.simplify(target.subs({a:1,b:0,h:-1}))==4/sp.pi)
    # H3/H4 local term: the smooth Green derivative excludes its
    # -1/(2a^2A) delta; the Legendre cross contact has the opposite coefficient.
    kinetic=sp.symbols('a2A',nonzero=True)
    kap,lam,odd,p=sp.symbols('kappa lambda odd p')
    v0=p/(2*kinetic)
    v=v0-3*kap*v0**2/(2*kinetic)-lam*odd*v0/kinetic
    legendre=sp.expand(p*v-kinetic*v*v-kap*v**3-lam*odd*v*v)
    cross=sp.expand(legendre).coeff(kap,1).coeff(lam,1)
    delta_cross=(3*v0**2)*(2*odd*v0)/(2*kinetic)
    check('exact-Legendre-cross-derived',sp.factor(cross-3*odd*v0**3/kinetic)==0)
    check('exact-Legendre-and-Green-delta-cancel',sp.factor(cross-delta_cross)==0)
    mp.mp.dps=45
    for name in ('K0','K1','I0','I1'):
        values=np.array([1e-6,.01,.3,1.,4.,10.,40.]);computed=Bessel(name,values)
        expected=np.array([float(mp.besselk(int(name[1]),v) if name[0]=='K' else mp.besseli(int(name[1]),v)) for v in values])
        error=float(np.max(abs(computed-expected)/abs(expected)))
        check('native-Bessel-vs-mpmath-'+name,error<2e-14,'numerically observed',maximum_relative_error=error)
    data={}
    for model,beta in [('U',0),('B',-1)]:
        conv=[compute(n,1,beta) for n in (28,44,64,88)]
        Werr=abs(conv[-1]['W_positive_Green']-conv[-2]['W_positive_Green'])/max(abs(conv[-1]['W_positive_Green']),1e-30)
        Qerr=abs(conv[-1]['Q']-conv[-2]['Q'])/max(abs(conv[-1]['Q']),1e-30)
        check('complete-exchange-convergence-'+model,Werr<3e-6 and Qerr<3e-6,'numerically observed',W_relative_change=Werr,Q_relative_change=Qerr)
        check('complete-exchange-nonzero-'+model,abs(conv[-1]['W_positive_Green'])>1e-8 and abs(conv[-1]['C_normalized'])>1e-8,'numerically observed')
        check('ten-partitions-and24-slots-'+model,len(conv[-1]['partitions'])==10 and all(len(r['derivative_slot_coefficients'])==6 for r in conv[-1]['partitions']))
        data[model]=conv
    result=dict(all_pass=True,total_checks=len(checks),checks=checks,
                exact_source_identity='C_normalized=-[2/pi*sin(pi*(alpha+beta+h)/2)]W_positive_Green+[4/pi*sin(pi*alpha/2)*cos(pi*beta/2)]Q.',
                exact_U='At h=-1,alpha=1,beta=0, C_normalized=4Q/pi, with the full completed Green sector absent.',
                exact_B='At h=-1,alpha=1,beta=-1, C_normalized=2W_positive_Green/pi. Thus no W geometric sector is selectively absent in this matched control.',
                geometry_scope='No independent geometric W-class or full geometric independence from the proper product is certified by this numeric/source calculation.',
                numerical=data,torch_version=torch.__version__,precision='float64 quadratures,45-digit special-function reference',
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                limitations=['The exact contour identity inherits the declared physical conventions of083.','All10 external partitions and24 odd slots are newly assembled numerically.','These comparisons are not interval error bounds.','Full finite-h geometric classification and target independence remain open.'])
    (E/'goldstone-checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(checks=len(checks),all_pass=True,summary={m:{k:v for k,v in seq[-1].items() if k!='partitions'} for m,seq in data.items()})))


if __name__=='__main__':main()
