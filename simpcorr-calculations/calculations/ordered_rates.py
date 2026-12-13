"""Map ordered seed letters to vertex and internal energies."""
import energy_letters as sup

def rates(n,edges,image,order):
    pos={v:i for i,v in enumerate(order)};rr=[[int(i==v) for i in range(n)]+[0]*len(edges) for v in order]
    for e,(u,v) in enumerate(edges):
        a,b=pos[u],pos[v]
        rr[a][n+e]+=1 if e in image or a>b else -1
        rr[b][n+e]+=1 if e in image or b>a else -1
    return tuple(map(tuple,rr))

def mapword(w,rr):
    return tuple(sup.canonical(tuple(sum(L[i]*rr[i][j] for i in range(len(rr))) for j in range(len(rr[0])))) for L in w)
