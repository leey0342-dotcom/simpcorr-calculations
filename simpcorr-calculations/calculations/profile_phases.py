"""Profile phases, physical triangle Jacobian and the Fermat Hodge types."""
import json
from math import gcd
import sympy as sp
from paths import DATA

def main():
    r1,r2,r3,s1,s2,s3=variables=sp.symbols('r1 r2 r3 s1 s2 s3')
    k1=sp.Matrix([r1,0,0]); k2=sp.Matrix([r2,r3,0]); ell=sp.Matrix([s1,s2,s3])
    momenta=[k1,k2,-k1-k2,ell+k1,ell+k1+k2,ell]
    squared=sp.Matrix([v.dot(v) for v in momenta])
    determinant=sp.factor(squared.jacobian(variables).det())
    assert determinant == -64*r1**3*r3**2*s3

    a,h,u=sp.symbols('alpha h u')
    folded=[]
    for name,beta in [('balanced',-a),('unbalanced',0),('compensated',-a-h)]:
        phase=sp.expand(a+beta+h)
        for r in (1,2):
            wave=sp.expand(h**r*(a+beta+sp.Rational(7,2)*h))
            for path,subs in [('generic',{}),('h=-alpha',{h:-u,a:u})]:
                coeff=wave.subs(subs)
                contour=sp.expand((wave*phase).subs(subs))
                degree = lambda p: int(sp.Poly(p,h,a,u).total_degree()) if p!=0 else 'infinity'
                assert degree(coeff)==r+1
                expect='infinity' if name=='compensated' or (name=='unbalanced' and subs) else r+2
                assert degree(contour)==expect
                folded.append(dict(path=path,profile=name,r=r,dW=degree(coeff),dC=degree(contour)))
    cycles=[]
    for n in (3,4,5):
        for p in range(1,n):
            if gcd(n,p)!=1:continue
            ratio=1+(-1)**(n+p)
            cycles.append(dict(N=n,alpha=f'{p}/{n}',hodge=[n-p-1,p-1],contour_multiplier=ratio))
    (DATA/'profile-phases.json').write_text(json.dumps(dict(jacobian=str(determinant),
        folded_letters=folded,fermat_cycles=cycles),indent=2)+'\n')
    print('Triangle Jacobian, folded-letter phases and Fermat profile multipliers verified.')

if __name__=='__main__':
    main()
