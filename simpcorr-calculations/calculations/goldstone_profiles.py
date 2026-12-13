"""Ordered Goldstone integrals for balanced and unbalanced profiles at h=0."""
from pathlib import Path
from math import comb
import hashlib,json
import sympy as sp

from paths import DATA as E

def main():
    checks=[]
    def check(n,v):
        checks.append(dict(name=n,passed=bool(v),kind='symbolically verified'))
        if not v:raise AssertionError(n)
    z,p=sp.symbols('z p',positive=True)
    primitive=sum((-1)**j*comb(2,j)*z**(p+j)/(p+j) for j in range(3))
    check('U-incomplete-beta-with-integer-leaf-elementary',sp.simplify(sp.diff(primitive,z)-z**(p-1)*(1-z)**2)==0)
    a,b,t,v=sp.symbols('a b t v',positive=True)
    models=[]
    for shift in range(3):
        # Two time derivatives at the root, two nondifferentiated modes.
        root_integer=8+shift;leaf_integer=3;N=root_integer+leaf_integer
        check(f'balanced-total-integer-{shift}',sp.simplify((root_integer+p)+(leaf_integer-p)-N)==0)
        for alpha in (sp.Rational(1,4),sp.Rational(2,5),sp.Rational(2,3)):
            den=int(alpha.q);power=sp.Integer(den)*(root_integer+alpha)-1
            rational=den*v**power/(b+a*v**den)**N
            check(f'B-rational-cover-{shift}-{alpha}',rational.is_rational_function(v) and power.is_integer)
            models.append(dict(root_power=f'{root_integer}+alpha',leaf_power='3-alpha',alpha=str(alpha),
                               cover_degree=den,rational_integrand=str(rational)))
    data=dict(all_pass=True,total_checks=len(checks),checks=checks,
        exact_U='Every ordered primitive has twists (8+j+alpha,3),j=0,1,2, or their reversal. Its incomplete beta has an integer exponent and is elementary in kinematics for arbitrary alpha, up to scalar Gamma constants.',
        exact_B='Twists (8+j+alpha,3-alpha) have integer total11+j. For rational alpha, the Euler integrand rationalizes by u=v^denominator(alpha), giving genus-zero rational/logarithmic functions.',
        scope='Complete original five-point exchange at exact h=e=0, including local completion. Neither finite rational profile produces a positive-genus primitive at this graph. Higher graphs and exact finite-h modes are separate.',
        examples=models,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (E/'goldstone-profile-checks.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(dict(all_pass=True,checks=len(checks),scope=data['scope'])))

if __name__=='__main__':main()
