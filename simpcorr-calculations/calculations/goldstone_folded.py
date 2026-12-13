"""Exact polynomial and special-function algebra for the symbolic Goldstone proof.
No momentum evaluations, modular arithmetic or floating-point checks.
"""
import sympy as s
from itertools import permutations
import json
from paths import DATA
h,alpha,beta=s.symbols('h alpha beta', real=True)
nu=(3+h)/2
d=(s.exp(2*s.pi*s.I*h)-1)/(2*s.sin(s.pi*nu))
assert s.simplify(s.limit(d/h,h,0)+s.pi*s.I)==0
assert s.expand(5*(1+h/2)+(2+h)+4+alpha+beta)==11+alpha+beta+s.Rational(7,2)*h
assert s.expand((alpha+beta+s.Rational(7,2)*h).subs(beta,-alpha))==s.Rational(7,2)*h
assert s.expand((alpha+beta+s.Rational(7,2)*h).subs({alpha:-h,beta:0}))==s.Rational(5,2)*h
w1,w2,w3,w4,g12,g13=s.symbols('w1 w2 w3 w4 g12 g13')
g23=(w4*w4-w1*w1-w2*w2-w3*w3)/2-g12-g13
G=s.Matrix([[w1*w1,g12,g13],[g12,w2*w2,g23],[g13,g23,w3*w3]])
p=[s.eye(3)[:,j] for j in range(3)]+[s.Matrix([-1,-1,-1])]
w=[w1,w2,w3,w4];V=0
for a,b,c,j in permutations(range(4)):
 V+=w[a]*w[c]*w[j]**2*(p[b].T*G*p[c])[0]*s.Matrix.hstack(p[b],p[c],p[j]).det()
V=s.Poly(s.expand(V.subs(w4,-w1-w2-w3)),g12,g13,w1,w2,w3)
assert V.coeff_monomial(g12*w1**3*w2)==-3
A,B,L=s.symbols('A B L', nonzero=True)
I00=s.log((A+B)/A)/(A*B)
# log(A+B) coefficient: derivatives hitting the log give rational terms only.
for m,n in [(0,0),(1,0),(0,1),(9,2)]:
 c=s.diff(1/(A*B),A,m,B,n)*(-1)**(m+n)
 assert s.simplify(c-s.factorial(m)*s.factorial(n)/(A**(m+1)*B**(n+1)))==0
assert s.simplify((s.factorial(9)*s.factorial(2)/(A**10*B**3)).subs(A,-B)*B**13)==s.factorial(9)*s.factorial(2)
E,Y=s.symbols('E Y',nonzero=True)
assert s.factor(sum(sig/(E-sig*Y) for sig in (-1,1))-2*Y/(E**2-Y**2))==0
assert s.factor(sum(sig*(sig*Y)/(E-sig*Y) for sig in (-1,1))-2*Y*E/(E**2-Y**2))==0
assert s.factor(Y**2/(E**2-Y**2)+1-E**2/(E**2-Y**2))==0
# Principal-pole factors of the two restricted profiles, for both selected words.
u=s.symbols('u')
for r in (1,2):
    for beta_profile,wanted in [(-alpha,s.Rational(7,2)),(s.Integer(0),s.Rational(5,2))]:
        expr=(h**r*(alpha+beta_profile+s.Rational(7,2)*h)).subs({h:-u,alpha:u})
        assert s.expand(expr-(-1)**(r+1)*wanted*u**(r+1))==0
result={'kind':'symbolic identities only','Bessel_growing_monodromy_linear_coefficient':str(-s.pi*s.I),
 'large_common_time_power':str(11+alpha+beta+s.Rational(7,2)*h),
 'quartic_vertex_nonzero_polynomial_coefficient':{'monomial':'g12*w1**3*w2','value':-3},
 'balanced_profile_log_kernel':'m!n!/(A^(m+1)*B^(n+1))',
 'restricted_path_exponents':{'balanced':'7*h/2','unbalanced':'5*h/2'},'all_pass':True}
(DATA/'symbolic_verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
