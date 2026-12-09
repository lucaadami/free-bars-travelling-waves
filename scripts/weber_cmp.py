"""Travelling-wave states at the (theta0, beta, k_dom) of Weber et al. (2026, Table 3) and celerity decomposition."""
import sys, time, numpy as np, pandas as pd, jax
jax.config.update("jax_enable_x64", True); sys.path.insert(0,'.')
import freebars.core as fc, freebars.dealiased as fda, freebars.diag as fd, freebars.tools as ft, freebars.linear as fl
W=[(0.10,12,0.343,1.70e-4,0.837),(0.12,14,0.364,2.55e-4,1.011),(0.14,14,0.371,3.44e-4,0.947),(0.16,14,0.371,4.27e-4,0.925),
   (0.18,14,0.371,5.08e-4,0.864),(0.20,12.43,0.371,6.14e-4,0.624),(0.20,13,0.371,6.06e-4,0.742),(0.20,14,0.371,5.93e-4,0.871),(0.20,18,0.392,5.31e-4,1.113)]
G=fda.GridDA(20,16); Xf=2*np.pi*np.arange(4*G.Nx)/(4*G.Nx); sf=np.linspace(0,1,4*G.M+1)
def amax(z):
    E=np.array(G.unpack(z[:-2])[3]); e=fd.spectral_eval(G,E,'e',Xf,sf); return e.max()-e.min()
def branch_to_beta(P,k,btarget,dA=0.02,Amax_=0.7):
    """march A at fixed k; return state with beta=btarget (secant) or the last fully transporting state"""
    fn=ft.FastNewton(G,P,k); b0=fl.beta0(P,k); c0=-fl.sigma(P,k,b0).imag/k
    A=0.02; z,_,_=fn.solve(fc.initial_guess(G,P,k,b0,c0,A),A); hist=[(A,z)]
    while True:
        An=A+dA; 
        try: zn,_,_=fn.solve(z,An)
        except Exception: return None,hist,fn,'newton fail'
        th=fd.fine_excess(G,P,k,zn)[0]
        if zn[-2]>=btarget or th<0 or An>Amax_: break
        A,z=An,zn; hist.append((A,z))
    if th<0 and zn[-2]<btarget: return None,hist,fn,'partial transport before beta target'
    # secant on beta(A)
    Aa,ba,za=A,z[-2],z; Ab,bb,zb=An,zn[-2],zn
    for it in range(30):
        Am=Aa+(btarget-ba)*(Ab-Aa)/(bb-ba); zm,_,_=fn.solve(za,Am)
        if abs(zm[-2]-btarget)<1e-7: return (Am,zm),hist,fn,'ok'
        if zm[-2]<btarget: Aa,ba,za=Am,zm[-2],zm
        else: Ab,bb,zb=Am,zm[-2],zm
    return (Am,zm),hist,fn,'ok~'
if __name__=='__main__':
    rows=[]
    for th0,bt,kd,cW,AW in W:
        t0=time.time(); P=fc.Params(th0=th0); bc,kc,cc=fl.critical(P); bcf,kcf,ccf=fl.critical(P,frozen=True)
        b0k=fl.beta0(P,kd); c0k=-fl.sigma(P,kd,b0k).imag/kd          # neutral celerity at k_dom
        clin=-fl.sigma(P,kd,bt).imag/kd                                  # linear celerity at (beta,k_dom)
        res,hist,fn,msg=branch_to_beta(P,kd,bt)
        r=dict(theta0=th0,beta=bt,k_dom=kd,c_Weber=cW,Amax_Weber=AW,beta_c=bc,k_c=kc,c_c=cc,k_c_frozen=kcf,c0_kdom=c0k,c_lin_kdom=clin,status=msg)
        if res:
            A,z=res; d=fd.diagnostics(G,P,kd,z)
            # same amplitude on the critical-wavenumber branch
            fk=ft.FastNewton(G,P,kc); b0c=fl.beta0(P,kc); zk,_,_=fk.solve(fc.initial_guess(G,P,kc,b0c,cc,0.02),0.02)
            for Ai in np.arange(0.04,A,0.02): zk,_,_=fk.solve(zk,Ai)
            zk,_,_=fk.solve(zk,A); dk=fd.diagnostics(G,P,kc,zk)
            r.update(A=A,c_FN=d['c'],cx=d['cx'],cy=d['cy'],Thmin=d['Theta_min'],Dmin=d['Dmin'],Amax_TW=amax(z),
                     beta_kc_sameA=dk['beta'],c_FN_kc_sameA=dk['c'],
                     dc_total=d['c']-cc, dc_NL=dk['c']-cc, dc_wave=c0k-cc, dc_int=(d['c']-c0k)-(dk['c']-cc))
        else:
            A,z=hist[-1]; d=fd.diagnostics(G,P,kd,z); r.update(A_last=A,beta_last=d['beta'],Thmin_last=d['Theta_min'])
        r['secs']=time.time()-t0; rows.append(r); pd.DataFrame(rows).to_csv('data/weber_comparison.csv',index=False)
        print({k:(round(v,6) if isinstance(v,float) else v) for k,v in r.items()},flush=True)
