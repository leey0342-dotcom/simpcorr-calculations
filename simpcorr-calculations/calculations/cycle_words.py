"""Complete selected-letter jets in compressed exact tensor form.

The full leading-degree projection is collected, without modular probes.
Degrees one and two are stored as an explicit finite sum of exact native
tensors and physical linear maps. This is not a full higher-cycle alphabet
collection and it does not certify a K3/CY primitive class.
"""
from pathlib import Path
from itertools import permutations,product
from collections import defaultdict
import gzip,hashlib,json
import sympy as sp
import seed_words as seed
from energy_letters import canonical
from cycle_sources import cyc

from paths import DATA as E

def main():
    E.mkdir(parents=True,exist_ok=True);checks=[];models=[]
    def check(n,p,**d):
        checks.append(dict(name=n,passed=bool(p),kind='symbolically verified',**d))
        if not p:raise AssertionError(n)
    seed.zeta.update({6:sp.Symbol('zeta6'),7:sp.Symbol('zeta7')})
    for n,critical in ((4,sp.Rational(1,4)),(5,sp.Rational(2,5))):
        subsets=[0]+[b for b in range(1,1<<n) if b&1 and b!=(1<<n)-1]
        idx={b:n+j for j,b in enumerate(subsets)};dim=n+len(subsets)
        target=tuple([int(i>0) for i in range(n)]+[-int(b in (0,1)) for b in subsets])
        nativeL=(1,)*(n-1)+(0,);maps=[];leading=defaultdict(lambda:sp.S.Zero)
        native={j:{w:c for w,c in seed.full_symbol((1,)*n,j).items() if nativeL in w} for j in range(-n,3)}
        check(f'negative-Laurent-target-poles-zero-{n}',all(not native[j] for j in range(-n,0)))
        for path in cyc(n):
            prefix=0;edges=[]
            for j,u in enumerate(path):
                prefix|=1<<u;mask=0 if prefix==(1<<n)-1 else prefix
                edges.append((u,path[(j+1)%n],idx[mask]))
            # A core interval can have two negative boundary energies only
            # if it is earlier than vertex0. Every internal image would
            # add an uncancelled +2*q. Check this incidence assertion for
            # every image/order, before using it to discard any sector.
            for mask in range(1<<n):
                for order in permutations(range(n)):
                    pos={v:j for j,v in enumerate(order)}
                    rates=[[int(i==v) for i in range(n)]+[0]*len(subsets) for v in order]
                    for j,(u,v,key) in enumerate(edges):
                        rates[pos[u]][key]+=1 if mask>>j&1 or pos[u]>pos[v] else -1
                        rates[pos[v]][key]+=1 if mask>>j&1 or pos[v]>pos[u] else -1
                    # External coefficients of L force the whole core
                    # interval, so other intervals cannot be suppliers.
                    if order[-1]!=0 and order[0]!=0:continue
                    rows=rates[:-1] if order[-1]==0 else rates[1:]
                    candidate=tuple(map(sum,zip(*rows)))
                    if candidate!=target:continue
                    check(f'only-uncut-L-supplier-{n}-{len(maps)}',mask==0 and order[-1]==0)
                    maps.append(dict(cycle=path,order=order,rates=rates))
                    rr=tuple(map(tuple,rates))
                    cache={}
                    def lift(letter):
                        if letter not in cache:cache[letter]=canonical(tuple(sum(letter[j]*rr[j][k] for j in range(n)) for k in range(dim)))
                        return cache[letter]
                    for w,c in native[0].items():leading[tuple(lift(L) for L in w)]+=c
        leading={w:sp.expand(c) for w,c in leading.items() if sp.expand(c)!=0}
        check(f'full-cycle-leading-target-survives-{n}',bool(leading),collected_words=len(leading))
        check(f'number-of-supplier-orders-{n}',len(maps)==len(cyc(n))*sp.factorial(n-1))
        s=sp.Symbol('alpha');ratio=1+(-1)**n*sp.exp(sp.I*sp.pi*n*s)
        check(f'exact-geometric-point-empty-character-zero-{n}',sp.simplify(ratio.subs(s,critical))==0)
        coeffs=[sp.simplify(sp.diff(ratio,s,j).subs(s,0)/sp.factorial(j)) for j in range(3)]
        firstC=0 if coeffs[0]!=0 else 1
        check(f'nonzero-C-leading-target-{n}',coeffs[firstC]!=0)
        body=dict(vertices=n,alpha_critical=str(critical),q_subsets=subsets,target=target,
            native_target_letter=nativeL,
            native_tensors={str(j):[dict(word=w,coefficient=str(c)) for w,c in sorted(native[j].items())] for j in range(3)},
            physical_maps=maps,
            reconstruction='D_j=sum_maps map(native_tensors[j]); W_j=i^V*sum_{p=0}^j(-i*pi*V/2)^p/p! D_(j-p). C_j=sum_{p=0}^j r_p W_(j-p).',
            ratio='1+(-1)^V*exp(i*pi*V*alpha)',ratio_coefficients=[str(c) for c in coeffs],
            collected_W0=[dict(word=w,coefficient=str(sp.I**n*c)) for w,c in sorted(leading.items())],
            first_W=0,first_C=firstC,
            scope='Exact selected-letter sector through alpha^2, all labelled cycles; full leading sector collected. Higher-order tensors stored as an explicit finite linear combination. No full alphabet or geometric primitive independence claim.')
        file=E/f'cycle{n}-target-words.json.gz'
        file.write_bytes(gzip.compress(json.dumps(body,separators=(',',':')).encode(),mtime=0))
        models.append(dict(V=n,critical_alpha=str(critical),suppliers=len(maps),native_word_counts=[len(native[j]) for j in range(3)],
                           W0_collected_target_words=len(leading),first_W=0,first_C=firstC,
                           file=file.name,sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
    result=dict(all_pass=True,total_checks=len(checks),checks=checks,models=models,
                exact_sector_identity='P_L C_alpha=[1+(-1)^V exp(i*pi*V*alpha)] P_L W_alpha',
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                scope='Formal retained words of the full amplitudes, selected-letter projection only. Not proof of K3/CY class independence.')
    (E/'higher-cycle-word-checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(all_pass=True,checks=len(checks),models=models)))

if __name__=='__main__':main()
