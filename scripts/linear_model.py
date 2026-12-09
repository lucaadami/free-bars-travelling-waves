
import numpy as np
from scipy.optimize import brentq, minimize_scalar
# Linear full-C(D) model of the paper (appendices B and J)
p,thc0,Dl,ds0,r,mu,th0=0.4,0.047,1.65,0.03,0.4,0.1,0.20
C0=(6+2.5*np.log(1/(2.5*ds0)))**-2
GC=-5*np.sqrt(C0)
Fr2=th0*Dl*ds0/C0; S0=th0*Dl*ds0
q0=np.sqrt(Dl*ds0**3)/((1-p)*np.sqrt(Fr2))
P=np.pi/2
ex=th0-thc0+mu*S0; Phi0=8*ex**1.5; Phim=1.5/ex; r1=r/np.sqrt(th0)
def coeffs(Gh=GC,Gs=GC,slope=True):
    sl=(1-r1*S0) if slope else 1.0
    return Gh,2*Phim*th0*Phi0*q0,Gs*Phim*th0*Phi0*q0,-P*Phi0*q0*sl,mu*Phim*Phi0*q0,Phi0*q0*r1*P**2
def sigma(k,beta,**kw):
    G,cU,cD,cV,ck,cs=coeffs(**kw)
    f=1/Fr2; x=C0*beta
    M=np.array([[1j*k+2*x,0,1j*k*f+x*(G-1)],[0,1j*k+x,P*f],[1j*k,-P,1j*k]],complex)
    u,v,d=np.linalg.solve(M,-np.array([1j*k*f,P*f,0],complex))
    return -(ck*k**2+cs)/beta-1j*cU*k*u-1j*cD*k*d-cV*v
def beta0(k,**kw):
    g=lambda b: sigma(k,b,**kw).real
    bs=np.linspace(2,200,2000); v=[g(b) for b in bs]
    for i in range(len(bs)-1):
        if v[i]<0<v[i+1]: return brentq(g,bs[i],bs[i+1],xtol=1e-13)
    return np.nan
