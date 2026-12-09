
import numpy as np, jax.numpy as jnp
from .core import stage1, fields_and_derivs

def spectral_eval(G, f, parity, Xf, sf):
    """Evaluate grid field f (wall-even/odd) at fine points Xf (Nx'), sf (M')."""
    coef = np.array(G.coef_even(f) if parity=='e' else G.coef_odd(f))
    N, M = G.N, G.M
    n = np.arange(1,N+1)
    BX = np.concatenate([np.ones((len(Xf),1)), np.cos(np.outer(Xf,n)), np.sin(np.outer(Xf,n))],axis=1)
    if parity=='e': By = np.cos(np.pi*np.outer(sf,np.arange(M)))
    else:           By = np.sin(np.pi*np.outer(sf,np.arange(1,M+1)))
    return BX @ coef @ By.T

def fine_excess(G, P, k, z, nf=4):
    U,V,D,E = [np.array(a) for a in G.unpack(z[:-2])]; beta, c = z[-2], z[-1]
    Xf = 2*np.pi*np.arange(nf*G.Nx)/(nf*G.Nx); sf = np.linspace(0,1,nf*G.M+1)
    ev = lambda f,p: spectral_eval(G,f,p,Xf,sf)
    UX,Uy = np.array(G.dX(U)),np.array(G.dy_e(U)); VX,Vy=np.array(G.dX(V)),np.array(G.dy_o(V))
    DX_,Dy_=np.array(G.dX(D)),np.array(G.dy_e(D)); EX,Ey=np.array(G.dX(E)),np.array(G.dy_e(E))
    vals = [ev(U,'e'),ev(V,'o'),ev(D,'e'),ev(E,'e'),ev(UX,'e'),ev(Uy,'o'),ev(VX,'o'),ev(Vy,'e'),
            ev(DX_,'e'),ev(Dy_,'o'),ev(EX,'e'),ev(Ey,'o')]
    out = stage1(P,k,beta,c,*[jnp.array(v) for v in vals])
    return float(np.min(np.array(out[-1]))), float(np.min(vals[2]))

def diagnostics(G, P, k, z):
    U,V,D,E = [np.array(a) for a in G.unpack(z[:-2])]; beta, c = z[-2], z[-1]
    out = stage1(P,k,beta,c,*fields_and_derivs(G,*[jnp.array(a) for a in (U,V,D,E)]))
    qsx, qsy = np.array(out[4]), np.array(out[5])
    EX = np.array(G.dX(E)); EXX = np.array(G.dX(G.dX(E))); EXy = np.array(G.dy_e(G.dX(E)))
    # cell averages: arithmetic mean is exact for even fields on this grid
    num_x = np.mean(EXX*qsx); num_y = np.mean(EXy*qsy); den = np.mean(EX**2)
    cx = -P.q0*num_x/den; cy = -P.q0/k*num_y/den
    # second identity  <grad E . q_s> = <k E_X q_sx + E_y q_sy>
    Ey = np.array(G.dy_e(E))
    ident2 = np.mean(k*EX*qsx + Ey*qsy); scale2 = np.mean(np.abs(k*EX*qsx)) 
    Ec = np.array(G.coef_even(E)); N = G.N
    # complex coefficients E_n,m (n>=1): (a - i b)/2
    En = (Ec[1:N+1] - 1j*Ec[N+1:])/2
    E11 = En[0,1]
    H  = (np.sum(np.abs(En)**2) - abs(E11)**2)/abs(E11)**2
    Hx = np.sum(np.abs(En[1:])**2)/abs(E11)**2
    Hy = (np.sum(np.abs(En)**2) - np.sum(np.abs(En[:,1])**2))/abs(E11)**2
    thmin, Dmin = fine_excess(G,P,k,z)
    return dict(beta=beta, c=c, cx=cx, cy=cy, c_exner=cx+cy, Dmin=Dmin, Theta_min=thmin,
                H=H, Hx=Hx, Hy=Hy, ident2_rel=ident2/scale2)
