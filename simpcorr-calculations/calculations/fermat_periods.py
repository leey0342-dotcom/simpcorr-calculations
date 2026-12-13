"""Fermat residue classes, physical energy flags and selected relative periods."""
from pathlib import Path
from itertools import permutations
import hashlib,json,math
import mpmath as mp
import numpy as np
import sympy as sp
from cycle_sources import cyc

from paths import DATA as E

def geometry(n):
    subsets=[0]+[b for b in range(1,1<<n) if b&1 and b!=(1<<n)-1]
    ix={v:n+j for j,v in enumerate(subsets)};dim=n+len(subsets)
    def source(path,order,signs=(-1,-1),image=0):
        pref=0;edges=[]
        for j,u in enumerate(path):
            pref|=1<<u;mask=0 if pref==(1<<n)-1 else pref
            edges.append((u,path[(j+1)%n],ix[mask]))
        pos={v:j for j,v in enumerate(order)}
        rr=[[int(k==v) for k in range(n)]+[0]*len(subsets) for v in order]
        internal=0
        for u,v,key in edges:
            if u==0 or v==0:
                w=v if u==0 else u
                rr[pos[w]][key]+=signs[0] if u==0 else signs[1]
            else:
                shifted=image>>internal&1;internal+=1
                rr[pos[u]][key]+=1 if shifted or pos[u]>pos[v] else -1
                rr[pos[v]][key]+=1 if shifted or pos[v]>pos[u] else -1
        return tuple(map(tuple,rr))
    return subsets,source

def comm(A,B):return A*B*A.inv()*B.inv()

def numeric_meridians(m,s,nodes):
    """RK4 transport of the rational collision chain, base c=1, gaps1."""
    j=np.arange(m);base=1.+0j
    def mat(c):
        x=c+j;M=np.diag(-(j+1)*s/x).astype(complex)
        M[np.arange(m-1),np.arange(1,m)]=-1/x[:-1]
        return M
    def piece(U,path,derivative):
        dt=1/nodes
        for r in range(nodes):
            t=r*dt
            A=derivative(t)*mat(path(t));k1=A@U
            A=derivative(t+dt/2)*mat(path(t+dt/2));k2=A@(U+dt*k1/2);k3=A@(U+dt*k2/2)
            A=derivative(t+dt)*mat(path(t+dt));k4=A@(U+dt*k3)
            U+=dt*(k1+2*k2+2*k3+k4)/6
        return U
    out=[]
    for pole in range(m):
        center=-pole;radius=.19;height=.71
        vertices=[base,base+1j*height,center+radius+1j*height,center+radius]
        U=np.eye(m,dtype=complex)
        for a,b in zip(vertices,vertices[1:]):
            U=piece(U,lambda t,a=a,b=b:a+(b-a)*t,lambda t,a=a,b=b:b-a)
        U=piece(U,lambda t:center+radius*np.exp(2j*np.pi*t),lambda t:radius*2j*np.pi*np.exp(2j*np.pi*t))
        for a,b in zip(vertices[:0:-1],vertices[-2::-1]):
            U=piece(U,lambda t,a=a,b=b:a+(b-a)*t,lambda t,a=a,b=b:b-a)
        out.append(U)
    return out

def main():
    E.mkdir(parents=True,exist_ok=True);checks=[];models=[]
    def check(name,value,kind='symbolically verified',**more):
        checks.append(dict(name=name,passed=bool(value),kind=kind,**more))
        if not value:raise AssertionError(name)
    old=json.loads((E/'higher-cycle-checks.json').read_text())
    mp.mp.dps=65;controls=[]
    for degree in (4,5):
        for r in range(1,degree):
            if math.gcd(r,degree)!=1:continue
            x=sp.Rational(r,degree)
            character=sp.simplify(2*sp.cos(sp.pi*(degree-r)/2))
            ratio=1+(-1)**(degree+r)
            check(f'exact-contour-Hodge-response-{degree}-{r}',(character==0)==(ratio==0))
            residue=sp.prod(r-j*degree for j in range(1,r))/(degree**r*sp.factorial(r-1))
            check(f'exact-nonzero-Fermat-residue-{degree}-{r}',residue!=0)
            controls.append(dict(V=degree,alpha=str(x),Hodge_type=[degree-r-1,r-1],
                                 physical_response_ratio=ratio,empty_character=str(character),
                                 local_residue_coefficient=str(residue),
                                 interpretation='selected relative pullback absent' if ratio==0 else 'selected relative pullback survives'))
    for n,s,d in ((4,sp.Rational(1,4),4),(5,sp.Rational(2,5),5)):
        m=n-1;subsets,source=geometry(n);target=source(tuple(range(n)),tuple(range(1,n)))
        flags=[tuple(map(sum,zip(*target[j:]))) for j in range(m-1,-1,-1)]
        suppliers=[];raw=0
        for path in cyc(n):
            for order in permutations(range(1,n)):
                for signs in ((-1,-1),(-1,1),(1,-1),(1,1)):
                    for im in range(1<<(m-1)):
                        rr=source(path,order,signs,im);raw+=1
                        poles={tuple(map(sum,zip(*rr[a:b]))) for a in range(m) for b in range(a+1,m+1)}
                        if all(L in poles for L in flags):suppliers.append(dict(cycle=path,order=order,leaf_signs=signs,image=im,rates=rr))
        check(f'unique-complete-wavefunction-flag-{n}',len(suppliers)==1 and suppliers[0]['cycle']==tuple(range(n)) and suppliers[0]['order']==tuple(range(1,n)) and suppliers[0]['leaf_signs']==(-1,-1) and suppliers[0]['image']==0,
              sectors_audited=raw)
        previous=next(p for p in old['models'] if p['vertices']==n)
        check(f'entire-C-frame-ordinary-at-last-flag-{n}',flags[-1] not in map(tuple,previous['all_C_interval_poles']) and tuple(-v for v in flags[-1]) not in map(tuple,previous['all_C_interval_poles']))
        check(f'flag-matches-old-physical-L-{n}',tuple(previous['target_L'])==flags[-1])
        # Exact survival control at the SAME profile: isolate vertex0 in
        # C, giving positive boundary shifts on the proper core path.
        positive_target=source(tuple(range(n)),tuple(range(1,n)),(1,1),0)
        positive_flags=[tuple(map(sum,zip(*positive_target[j:]))) for j in range(m-1,-1,-1)]
        positive_suppliers=[]
        for path in cyc(n):
            for order in permutations(range(1,n)):
                rr=source(path,order,(1,1),0)
                poles={tuple(map(sum,zip(*rr[a:b]))) for a in range(m) for b in range(a+1,m+1)}
                if all(L in poles for L in positive_flags):positive_suppliers.append((path,order))
        check(f'unique-complete-C-positive-flag-{n}',positive_suppliers==[(tuple(range(n)),tuple(range(1,n)))])
        ciso=sp.simplify(2*sp.cos(sp.pi*(1-s)*(n-2)/2))
        check(f'nonzero-isolated-vertex-C-character-{n}',ciso!=0)
        proper=[row for row in previous['C_sources'] if tuple(range(1,n)) in map(tuple,row['proper_components'])]
        check(f'full-C-positive-core-suppliers-audited-{n}',len(proper)==len(cyc(n)) and all(sp.simplify(sp.sympify(row['phase'])-ciso)==0 for row in proper))
        # Smooth diagonal Fermat hypersurface and nonzero primitive residue.
        variables=sp.symbols(f'Z0:{d}');poly=sum(z**d for z in variables)
        jac=sp.groebner([sp.diff(poly,z) for z in variables],*variables)
        monomial=sp.Integer(1) if d==4 else sp.prod(variables)
        check(f'primitive-Jacobian-monomial-nonzero-{n}',jac.reduce(monomial)[1]==monomial)
        check(f'CY-degree-and-dimension-{n}',d==m+1 and (m-1 in (2,3)))
        y=sp.symbols('y',positive=True)
        if d==4:
            check('K3-local-residue',sp.simplify(1/sp.diff(y**4,y)-1/(4*y**3))==0)
        else:
            residue=sp.diff(y/sp.diff(y**5,y),y)/sp.diff(y**5,y)
            check('CY-second-kind-local-residue',sp.simplify(residue+sp.Rational(3,25)/y**8)==0)
        # Arbitrary-source exact UT commutator; higher transport entries
        # are kept, rather than assumed zero in each Pochhammer matrix.
        A=sp.symbols(f'A1:{m}');U=[]
        for j in range(m-1):
            M=sp.eye(m);M[j,j+1]=-A[j]
            for gap in range(2,m):
                for row in range(m-gap):M[row,row+gap]=sp.Symbol(f'u{j}_{row}_{row+gap}')
            U.append(M)
        K=comm(U[0],U[1])
        if m==4:K=comm(K,U[2])
        expected=sp.eye(m);expected[0,m-1]=(-1)**(m-1)*sp.prod(A)
        check(f'exact-deep-commutator-{n}',sp.simplify(K-expected)==sp.zeros(m))
        # Product of beta periods equals an algebraic multiple of the
        # selected compact Fermat period. Check Gamma reflection reduction.
        ss=mp.mpf(int(s.p))/int(s.q)
        beta_product=mp.fprod(mp.beta(j*ss,1-(j+1)*ss) for j in range(1,m))
        fermat=mp.gamma(ss)**(m-1)*mp.gamma(1-m*ss)/mp.gamma(1-ss)
        algebraic_ratio=mp.sin(mp.pi*ss)**(m-2)/mp.fprod(mp.sin(mp.pi*j*ss) for j in range(2,m))
        check(f'compact-Fermat-period-reflection-{n}',abs(beta_product/fermat-algebraic_ratio)<mp.mpf('1e-58'),'numerically observed',
              beta_product=str(beta_product),Fermat_period_without_d_power=str(fermat),algebraic_ratio=str(algebraic_ratio))
        check(f'nonzero-period-factors-{n}',all(not (j*s).is_integer and not ((j+1)*s).is_integer for j in range(1,m)))
        # Exact physical-coordinate dominance of the selected-cycle energies.
        coords=sp.symbols(f'x0:{3*m}');vv=[sp.Matrix([0,0,7])]+[sp.Matrix(coords[3*j:3*j+3]) for j in range(m)]
        squared=[(vv[(j+1)%n]-vv[j]).dot(vv[(j+1)%n]-vv[j]) for j in range(n)]+[v.dot(v) for v in vv[1:]]
        point={x:val for x,val in zip(coords,[1,2,3,4,-2,1,-3,1,5,2,4,-1])}
        rank=sp.Matrix(squared).jacobian(coords).subs(point).rank()
        check(f'actual-fixed-loop-energy-atlas-rank-{n}',rank==2*n-1)
        # Independent monodromy transport of the rational differential system.
        numeric=[]
        for N in (350,700):
            T=numeric_meridians(m,float(s),N)
            D=np.diag([(1+j)**((j+1)*float(s)) for j in range(m)]);Di=np.linalg.inv(D)
            gammas=[D@(T[j]@T[j+1]@np.linalg.inv(T[j])@np.linalg.inv(T[j+1]))@Di for j in range(m-1)]
            vals=[-G[j,j+1] for j,G in enumerate(gammas)]
            KK=gammas[0]@gammas[1]@np.linalg.inv(gammas[0])@np.linalg.inv(gammas[1])
            if m==4:KK=KK@gammas[2]@np.linalg.inv(KK)@np.linalg.inv(gammas[2])
            ex=np.eye(m,dtype=complex);ex[0,m-1]=(-1)**(m-1)*np.prod(vals)
            error=float(np.max(abs(KK-ex)))
            leakage=max(abs(G[row,row+1]) for j,G in enumerate(gammas) for row in range(m-1) if row!=j)
            ratios=[]
            for j,v in enumerate(vals,1):
                predicted=abs((1-mp.e**(2j*mp.pi*j*ss))*(1-mp.e**(-2j*mp.pi*(j+1)*ss))*mp.beta(j*ss,1-(j+1)*ss))
                ratios.append(float(abs(v)/predicted))
            numeric.append(dict(nodes_per_piece=N,central_error=error,first_superdiagonal_leakage=float(leakage),
                                periods=[dict(real=float(v.real),imag=float(v.imag)) for v in vals],absolute_beta_period_ratios=ratios))
        check(f'independent-rational-connection-monodromy-{n}',numeric[-1]['central_error']<2e-6 and numeric[-1]['first_superdiagonal_leakage']<2e-7 and max(abs(r-1) for r in numeric[-1]['absolute_beta_period_ratios'])<2e-6,
              'numerically observed',convergence=numeric)
        models.append(dict(V=n,alpha=str(s),core_vertices=m,degree=d,dimension=m-1,
            geometry='isotrivial diagonal quartic K3; selected H20 residue' if n==4 else 'isotrivial diagonal quintic CY3; selected H21 residue, not H30 at this profile',
            primitive_monomial=str(monomial),Jacobian_ideal=[str(sp.diff(poly,z)) for z in variables],
            q_subsets=subsets,energy_flag=flags,unique_supplier=suppliers[0],source_sectors_audited=raw,
            positive_C_flag=positive_flags,positive_C_character=str(ciso),
            positive_C_certificate='(K_m^+-1)Delta_lambda C=c_iso*(chi^-1-1)*(-1)^(m-1)*Gamma(s)*Gamma(m*s)*lambda^-s*(c^+)^-s*product A_j^+ !=0. Hence the same abstract Fermat geometry remains in complete C at a different energy pullback.',
            physical_energy_atlas_rank=rank,
            exact_certificate='(K_m-1) Delta_lambda W=(chi^-1-1)(-1)^(m-1) Gamma(s) Gamma(m*s) lambda^-s c^-s product_j A_j !=0; (K_m-1) Delta_lambda C=0. A_j=integral_Pochhammer_j x_(j-1)^(j*s-1) x_j^(-(j+1)*s) dc.',
            compact_period_product='product B(j*s,1-(j+1)*s) = [sin(pi*s)^(m-2)/product_(j=2..m-1)sin(pi*j*s)] Gamma(s)^(m-1)Gamma(1-m*s)/Gamma(1-s)',
            numerical_monodromy=numeric,
            scope='A specified relative primitive and energy pullback is outside the full C period field up to finite algebraic extension. Other K3/CY pullbacks in proper components are not excluded. No varying-modulus or irreducible-rank claim.'))
    data=dict(all_pass=True,total_checks=len(checks),checks=checks,models=models,profile_Hodge_controls=controls,
              source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              inherited_input_sha256=hashlib.sha256((E/'higher-cycle-checks.json').read_bytes()).hexdigest(),
              limitations=['Physical flag noncoincidence beyond the energy-atlas rank requires the separate algebraic witness bank.','No canonical scalar alphabet is claimed.'])
    (E/'fermat-cycle-checks.json').write_text(json.dumps(data,indent=2,default=str)+'\n')
    print(json.dumps(dict(all_pass=True,checks=len(checks),models=[dict(V=d['V'],geometry=d['geometry'],sectors=d['source_sectors_audited']) for d in models])))

if __name__=='__main__':main()
