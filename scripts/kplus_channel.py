"""Short-wave edge k_+ (zero of D_phi) at given theta0, d_s0, beta by regula falsi on fixed-beta travelling waves (N=16, M=12).
Usage: python scripts/kplus_channel.py name theta0 ds0 beta k_low k_high    Paper: table 13."""
import sys, os, numpy as np
sys.path.insert(0,'.')
import jax; jax.config.update("jax_enable_x64", True)
import freebars.core as fc, freebars.dealiased as fda, freebars.diag as fd, freebars.tools as ft, freebars.linear as fl
name,th0,ds0,bt,ka,kb=sys.argv[1],*map(float,sys.argv[2:7])
G=fda.GridDA(16,12); P=fc.Params(th0=th0,ds0=ds0)
def wave(k):
    fn=ft.FastNewton(G,P,k); b0=fl.beta0(P,k); c0=float(-np.imag(fl.sigma(P,k,b0))/k); A=0.02; z,_,_=fn.solve(fc.initial_guess(G,P,k,b0,c0,A),A); dA=0.02
    while True:
        try: zn,_,_=fn.solve(z,A+dA)
        except Exception:
            dA/=2
            if dA<1e-3: raise
            continue
        if zn[-2]>=bt: break
        A,z=A+dA,zn
    Aa,za,Ab,zb=A,z,A+dA,zn
    for _ in range(40):
        Am=Aa+(bt-za[-2])*(Ab-Aa)/(zb[-2]-za[-2]); zm,_,_=fn.solve(za,Am)
        if abs(zm[-2]-bt)<1e-8: break
        if zm[-2]<bt: Aa,za=Am,zm
        else: Ab,zb=Am,zm
    return zm,Am,fd.fine_excess(G,P,k,zm)[0]
def D(k): z,A,th=wave(k); d=float(ft.Dphi(G,P,k,z)[0]); print(name,f'k={k:.5f} A={A:.4f} D={d:+.3e} Thmin={th:.4f}',flush=True); return d
fa,fb=D(ka),D(kb)
for _ in range(6):
    k=ka-fa*(kb-ka)/(fb-fa); f=D(k)
    if f*fa>0: ka,fa=k,f
    else: kb,fb=k,f
    if abs(f)<3e-6: break
print(name,'KPLUS',f'{k:.4f}',flush=True)
