
"""freebars.bloch -- Floquet-Bloch spectrum of travelling bars (dealiased scheme).
Perturbation w(X,y) exp(i nu X + lambda t); hydrodynamics quasi-steady, so the
hydrodynamic block is eliminated (Schur complement) and lambda are the
eigenvalues of the reduced bed operator."""
import numpy as np, jax, jax.numpy as jnp
from .core import stage1

def build_L(G, P, k, z, nu, chunk=600):
    U,V,D,E = G.unpack(jnp.array(z[:-2])); beta, c = float(z[-2]), float(z[-1])
    der = [U,V,D,E,G.dX(U),G.dy_e(U),G.dX(V),G.dy_o(V),G.dX(D),G.dy_e(D),G.dX(E),G.dy_e(E)]
    par = ['e','o','e','e','e','o','o','e','e','o','e','o']
    base = [G.up(f,p).astype(jnp.complex128) for f,p in zip(der,par)]
    f1 = lambda *a: stage1(P,k,beta,c,*a)
    n = G.Nx*G.M
    def lin(w):
        Uw,Vw,Dw,Ew = G.unpack(w)
        dw = [Uw,Vw,Dw,Ew,G.dX(Uw,nu),G.dy_e(Uw),G.dX(Vw,nu),G.dy_o(Vw),G.dX(Dw,nu),G.dy_e(Dw),G.dX(Ew,nu),G.dy_e(Ew)]
        dwf = [G.up(f,p) for f,p in zip(dw,par)]
        _, t = jax.jvp(f1, tuple(base), tuple(dwf))
        momx,momy,UD,VD,qsx,qsy,expt,_ = t
        momx, momy = G.down(momx,'e'), G.down(momy,'o')
        UD,VD,qsx,qsy,expt = G.down(UD,'e'),G.down(VD,'o'),G.down(qsx,'e'),G.down(qsy,'o'),G.down(expt,'e')
        cont = k*G.dX(UD,nu) + G.dy_o(VD)
        exner = expt + P.q0*(k*G.dX(qsx,nu) + G.dy_o(qsy))
        return jnp.concatenate([momx.ravel(),momy.ravel(),cont.ravel(),exner.ravel()])
    linv = jax.jit(jax.vmap(lin))
    cols=[]
    for i in range(0,4*n,chunk):
        idx=np.arange(i,min(i+chunk,4*n)); Vb=np.zeros((len(idx),4*n),complex); Vb[np.arange(len(idx)),idx]=1
        cols.append(np.array(linv(jnp.array(Vb))).T)
    return np.concatenate(cols,axis=1)

def reduced(G, P, k, z, nu):
    L = build_L(G,P,k,z,nu); n = G.Nx*G.M; h = 3*n
    S = L[h:,h:] - L[h:,:h] @ np.linalg.solve(L[:h,:h], L[:h,h:])
    return -S          # E_t = lambda E = -S E

def spectrum(G, P, k, z, nu):
    lam, vec = np.linalg.eig(reduced(G,P,k,z,nu))
    return lam, vec

def phase_eig(G, P, k, z, nu):
    """eigenvalue continuing the translational mode: maximal overlap with d_X E_b"""
    lam, vec = spectrum(G,P,k,z,nu)
    U,V,D,E = G.unpack(jnp.array(z[:-2])); t = np.array(G.dX(E)).ravel()
    ov = np.abs(vec.conj().T @ t)/np.linalg.norm(vec,axis=0)/np.linalg.norm(t)
    j = np.argmax(ov); return lam[j], ov[j], lam
