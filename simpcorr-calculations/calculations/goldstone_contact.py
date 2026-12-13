import sympy as s
from itertools import combinations,permutations
from paths import DATA
x,y,z=s.symbols('x y z')
a,b,c,d,e,f=s.symbols('a b c d e f')
G=s.Matrix([[a,d,e],[d,b,f],[e,f,c]])
p=[s.eye(3)[:,i] for i in range(3)]+[s.Matrix([x,y,z]),s.Matrix([-1-x,-1-y,-1-z])]
D=[(v.T*G*v)[0] for v in p]
C0=0;C1=[0]*5;C2={ij:0 for ij in combinations(range(5),2)}
for B in combinations(range(5),2):
 A=tuple(i for i in range(5) if i not in B);pv={i:p[i] for i in A};pv[5]=sum((p[i] for i in B),s.zeros(3,1))
 leaf=D[B[0]]*D[B[1]]
 for aa,bb,cc,dd in permutations(A+(5,)):
  if 5 not in (aa,cc):continue
  other=cc if aa==5 else aa
  Q=leaf*D[other]*D[dd]*(pv[bb].T*G*pv[cc])[0]*s.Matrix.hstack(pv[bb],pv[cc],pv[dd]).det()
  C0+=Q
  sg1=-1 if bb==0 else 1;sg2=-1 if dd==0 else 1
  C1[bb]+=sg1*Q;C1[dd]+=sg2*Q
  C2[tuple(sorted((bb,dd)))]+=sg1*sg2*Q
print('expanding C0',flush=True)
C0=s.expand(C0);print('C0 == 0:',C0==0,flush=True)
assert C0==0
# Coefficient of k4*k5 in 9! C0 L^2+10! C1 L+11! C2, divided by10!.
N=s.expand(s.Rational(1,5)*C0+C1[3]+C1[4]+11*C2[3,4])
print('terms',len(s.Poly(N,a,b,c,d,e,f,x,y,z).terms()),flush=True)
Q=s.Poly(N,a,b,c,d,e,f)
monomial,co=Q.terms()[0]
assert monomial==(3,1,1,0,0,0)
assert s.expand(co-24*x*(x+1)*(2*x+1)*(y-z))==0
print('Gram monomial',monomial,'coefficient',s.factor(co),flush=True)
print('first full monomial',s.Poly(N,a,b,c,d,e,f,x,y,z).terms()[0],flush=True)
(DATA/'local_proof_result.txt').write_text('C0='+str(C0)+'\nGram monomial='+str(monomial)+'\ncoefficient='+str(s.factor(co))+'\npolynomial='+str(N)+'\n')
assert N!=0
