
"""freebars.linear -- linear dispersion relation (B2)-(B5),(G7) for any Params; frozen=True drops
C_D in both momentum and Shields stress but keeps the mean-slope term (1 - r1 S0)."""
import numpy as np
from scipy.optimize import brentq, minimize_scalar
def sigma(P, k, beta, frozen=False):
    Pp=np.pi/2
    from .core import Gdrag
    G=0.0 if frozen else Gdrag(P)
    ex=P.th0-P.thc0+P.mu*P.S0; Phi0=8*ex**1.5; Phim=1.5/ex; r1=P.r/np.sqrt(P.th0)
    cU=2*Phim*P.th0*Phi0*P.q0; cD=G*Phim*P.th0*Phi0*P.q0; cV=-Pp*Phi0*P.q0*(1-r1*P.S0)
    ck=P.mu*Phim*Phi0*P.q0; cs=Phi0*P.q0*r1*Pp**2
    f=1/P.Fr2; x=P.C0*beta
    M=np.array([[1j*k+2*x,0,1j*k*f+x*(G-1)],[0,1j*k+x,Pp*f],[1j*k,-Pp,1j*k]],complex)
    u,v,d=np.linalg.solve(M,-np.array([1j*k*f,Pp*f,0],complex))
    return -(ck*k**2+cs)/beta-1j*cU*k*u-1j*cD*k*d-cV*v
def beta0(P,k,frozen=False):
    g=lambda b: sigma(P,k,b,frozen).real
    bs=np.geomspace(0.5,2000,600); v=np.array([g(b) for b in bs])
    idx=np.where((v[:-1]<0)&(v[1:]>0))[0]
    return brentq(g,bs[idx[0]],bs[idx[0]+1],xtol=1e-12) if len(idx) else np.nan
def critical(P,frozen=False):
    ks=np.linspace(0.05,2.0,80); b=np.array([beta0(P,k,frozen) for k in ks])
    i=np.nanargmin(b); lo,hi=ks[max(i-1,0)],ks[min(i+1,len(ks)-1)]
    r=minimize_scalar(lambda k: beta0(P,k,frozen),bounds=(lo,hi),method='bounded',options={'xatol':1e-10})
    k=r.x; bc=beta0(P,k,frozen); cc=-sigma(P,k,bc,frozen).imag/k
    return bc,k,cc
