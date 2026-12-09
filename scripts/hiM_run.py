"""Transverse-resolution check at N=32: Theta_min(A=0.5) and A_NT for M = 26, 32 (M=20 already in hiN/)."""
import sys, time, numpy as np, pandas as pd, jax
jax.config.update("jax_enable_x64", True); sys.path.insert(0,'.')
import freebars.core as fc, freebars.dealiased as fda, freebars.diag as fd, freebars.tools as ft
P=fc.Params(); kc=0.3603796364381947
G0=fda.GridDA(32,20); z0=np.load('data/hiN/sol_N32_M20_A0.500.npy'); rows=[]
for M in [26,32]:
    t0=time.time(); G=fda.GridDA(32,M); fn=ft.FastNewton(G,P,kc)
    z,_,_=fn.solve(ft.interp_solution(G0,z0,G),0.5); T5=fd.fine_excess(G,P,kc,z,nf=8)[0]; b5=z[-2]
    za,_,_=fn.solve(z,0.49); Ta=fd.fine_excess(G,P,kc,za,nf=8)[0]
    Aa,Ab,Tb,zb=0.49,0.5,T5,z
    for it in range(8):
        An=min(Ab-Tb*(Ab-Aa)/(Tb-Ta),Ab+0.03); zn,_,_=fn.solve(zb,An); Tn=fd.fine_excess(G,P,kc,zn,nf=8)[0]
        Aa,Ta,Ab,Tb,zb=Ab,Tb,An,Tn,zn
        if abs(Tn)<1e-6: break
    rows.append(dict(N=32,M=M,beta_05=b5,Thmin_05=T5,A_NT=Ab,secs=time.time()-t0))
    pd.DataFrame(rows).to_csv('data/hiN/transverse_check_N32.csv',index=False); print(rows[-1],flush=True)
