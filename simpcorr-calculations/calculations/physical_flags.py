"""Algebraic fixed-loop witnesses for every isolating flag divisor.

Target zero is checked exactly. All other distinct supplied-source poles
are excluded by outward-rounded rational/square-root intervals at80 digits.
This is a bounded algebraic noncoincidence certificate, not a floating probe.
"""
from pathlib import Path
from itertools import permutations,product
import hashlib,json,random
import mpmath as mp
import sympy as sp
from fermat_periods import geometry
from cycle_sources import cyc

from paths import DATA as E

def canon(v):
    from math import gcd
    g=0
    for a in v:g=gcd(g,int(a))
    sign=1 if next(a for a in v if a)>0 else -1
    return tuple(sign*int(a)//g for a in v)

def ivrat(x):
    x=sp.Rational(x);return mp.iv.mpf(int(x.p))/int(x.q)

def ivroot(z):
    re,im=map(sp.Rational,sp.expand(z).as_real_imag());a=ivrat(re);b=ivrat(im)
    if im==0:
        return (mp.iv.sqrt(a),mp.iv.mpf(0)) if re>=0 else (mp.iv.mpf(0),mp.iv.sqrt(-a))
    modulus=mp.iv.sqrt(a*a+b*b)
    return mp.iv.sqrt((modulus+a)/2),(1 if im>0 else -1)*mp.iv.sqrt((modulus-a)/2)

def separated(form,vals):
    re=mp.iv.mpf(0);im=mp.iv.mpf(0)
    for a,(x,y) in zip(form,vals):re+=a*x;im+=a*y
    lower=[]
    for x in (re,im):
        lower.append(float(x.a) if x.a>0 else -float(x.b) if x.b<0 else 0.)
    return max(lower)>0,max(lower)

def main():
    E.mkdir(parents=True,exist_ok=True);checks=[];banks=[];mp.iv.dps=80
    def check(n,p,**extra):
        checks.append(dict(name=n,passed=bool(p),kind='symbolically verified',**extra))
        if not p:raise AssertionError(n)
    rng=random.Random(122);ell=sp.Matrix([0,0,7]);base=[(1,0,0),(0,2,0),(0,3,4),(2,-3,6)]
    inherited=json.loads((E/'higher-cycle-checks.json').read_text())
    for n in (4,5):
        m=n-1;subsets,source=geometry(n);target=source(tuple(range(n)),tuple(range(1,n)))
        coord=sp.symbols(f'coord0:{3*m}')
        uv=[ell]+[sp.Matrix(coord[3*h:3*h+3]) for h in range(m)]
        sq=[(uv[(h+1)%n]-uv[h]).dot(uv[(h+1)%n]-uv[h]) for h in range(n)]+[v.dot(v) for v in uv[1:]]
        atlas=sp.Matrix(sq).jacobian(coord)
        flags=[canon(tuple(map(sum,zip(*target[j:])))) for j in range(m-1,-1,-1)]
        positive_source=source(tuple(range(n)),tuple(range(1,n)),(1,1),0)
        positive_flags=[canon(tuple(map(sum,zip(*positive_source[j:])))) for j in range(m-1,-1,-1)]
        old=next(row for row in inherited['models'] if row['vertices']==n)
        C_poles={canon(tuple(p)) for p in old['all_C_interval_poles']}
        poles=set()
        for path in cyc(n):
            for order in permutations(range(1,n)):
                for signs in product((-1,1),repeat=2):
                    for image in range(1<<(m-1)):
                        rr=source(path,order,signs,image)
                        poles.update(canon(tuple(map(sum,zip(*rr[a:b])))) for a in range(m) for b in range(a+1,m+1))
        for j,flag in enumerate(flags):
            r=m-j;record=None
            for trial in range(40):
                if r==m:
                    core=[sp.Matrix([rng.randint(-5,5) for _ in range(3)]) for _ in range(m-1)]
                    g=sp.Rational(2+trial%3);core.append(ell-sp.Matrix([1,sp.I,g]))
                    overrides={('k',m):7-g,('q',(1<<m)-1):g}
                else:
                    count=m-r+1;tail=[]
                    for p in base[:count]:
                        perm=list(p)
                        if trial:rng.shuffle(perm);perm=[a*rng.choice((-1,1)) for a in perm]
                        tail.append(sp.Matrix(perm))
                    K=sum(sp.sqrt(p.dot(p)) for p in tail);P=sum(tail,sp.zeros(3,1))
                    scale=sp.factor(2*(7*K-ell.dot(P))/(K*K-P.dot(P)))
                    if scale==0:continue
                    core=[sp.Matrix([rng.randint(-5,5) for _ in range(3)]) for _ in range(r-1)]+[scale*p for p in tail]
                    qtarget=scale*K-7 if r==1 else 7-scale*K
                    if qtarget==0:continue
                    overrides={('k',r+h):scale*sp.sqrt(p.dot(p)) for h,p in enumerate(tail)}
                    overrides['q',(1<<r)-1]=qtarget
                pv=[-sum(core,sp.zeros(3,1))]+core;vals=[];exact=[];radicands=[]
                physical_uv=[ell+sum(pv[:h],sp.zeros(3,1)) for h in range(1,n)]
                atlasrank=atlas.subs(dict(zip(coord,[x for v in physical_uv for x in v]))).rank()
                if atlasrank!=2*n-1:continue
                ok=True
                for i,p in enumerate(pv):
                    rad=sp.expand(p.dot(p));radicands.append(str(rad))
                    if ('k',i) in overrides:
                        x=overrides['k',i];ok=ok and sp.expand(x*x-rad)==0
                        vals.append((ivrat(x),mp.iv.mpf(0)));exact.append(x)
                    else:vals.append(ivroot(rad));exact.append(None)
                for mask in subsets:
                    p=ell+sum((pv[i] for i in range(n) if mask>>i&1),sp.zeros(3,1));rad=sp.expand(p.dot(p));radicands.append(str(rad))
                    if mask==0:x=sp.Integer(7)
                    else:x=overrides.get(('q',mask))
                    if x is not None:
                        ok=ok and sp.expand(x*x-rad)==0;vals.append((ivrat(x),mp.iv.mpf(0)));exact.append(x)
                    else:vals.append(ivroot(rad));exact.append(None)
                if not ok:continue
                if any(sp.sympify(v)==0 for v in radicands):continue
                if any(exact[k] is None for k,a in enumerate(flag) if a):continue
                target_value=sp.expand(sum(a*exact[k] for k,a in enumerate(flag) if a))
                if target_value!=0:continue
                other=poles-{flag};bounds=[separated(p,vals) for p in other]
                if not all(ok for ok,_ in bounds):continue
                # Positive C pullback: q_empty remains+7, so loop momentum
                # is fixed on its original sheet. Only other algebraic
                # external/internal energy roots are sign-continued.
                signs=[1]+[-1]*m+[1 if mask in (0,1) else -1 for mask in subsets]
                positive_vals=[(sg*x,sg*y) for sg,(x,y) in zip(signs,vals)]
                positive_exact=[sg*x if x is not None else None for sg,x in zip(signs,exact)]
                pflag=positive_flags[j]
                if any(positive_exact[k] is None for k,a in enumerate(pflag) if a):continue
                if sp.expand(sum(a*positive_exact[k] for k,a in enumerate(pflag) if a))!=0:continue
                cbounds=[separated(p,positive_vals) for p in C_poles-{pflag}]
                if not all(ok for ok,_ in cbounds):continue
                record=dict(V=n,flag_index=j,tail_start_vertex=r,trial=trial,loop=list(ell),
                    external_momenta=[[str(a) for a in p] for p in pv],q_subsets=subsets,
                    norm_radicands=radicands,
                    selected_signed_roots={str(key):str(v) for key,v in overrides.items()},target_flag=flag,target_value='0',
                    other_poles_checked=len(other),minimum_nonzero_coordinate_lower_bound=min(x for _,x in bounds),
                    selected_energy_atlas_rank=atlasrank,
                    target_squares_exact=True,all_other_poles_excluded=True,
                    interval_method='80-digit outward-rounded real intervals. Principal complex roots formed from positive real square roots of (|z|+-Re(z))/2; only declared rational target roots use their stated sign.')
                positive_record=dict(record,kind='positive_C_survival_flag',target_flag=pflag,
                    other_poles_checked=len(C_poles-{pflag}),minimum_nonzero_coordinate_lower_bound=min(x for _,x in cbounds),
                    energy_sign_transform=signs,
                    scope='Actual same fixed-loop momenta; sign-continued external/internal norms as listed, with q_empty=+7 unchanged. Every other full-C supplied-frame pole is nonzero.')
                break
            check(f'physical-single-flag-{n}-{j}',record is not None)
            banks.append(record)
            check(f'physical-positive-C-flag-{n}-{j}',positive_record is not None)
            banks.append(positive_record)
        banks.append(dict(V=n,all_source_poles=[list(p) for p in sorted(poles)],source_pole_count=len(poles)))
    data=dict(all_pass=True,total_checks=len(checks),checks=checks,witnesses=banks,
              source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              scope='Every flag divisor has an actual fixed-loop, momentum-conserving algebraic point away from every other distinct expanded-source pole. Combined with the full-rank selected-energy atlas, the formal meridians are valid physical analytic continuations.')
    (E/'physical-flag-checks.json').write_text(json.dumps(data,indent=2,default=str)+'\n')
    print(json.dumps(dict(all_pass=True,checks=len(checks),witnesses=[{k:r[k] for k in ('V','flag_index','other_poles_checked','minimum_nonzero_coordinate_lower_bound')} for r in banks if 'flag_index' in r])))

if __name__=='__main__':main()
