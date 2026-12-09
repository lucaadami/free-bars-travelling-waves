"""Short-wave Floquet-Bloch boundary k+(A) at several theta0 (zeros of D_phi, N=16, M=12), to test the
selection rule against the Weber et al. (2026) states.  Usage: python band_theta.py theta0 beta_target"""
import sys, time, numpy as np, pandas as pd, jax
jax.config.update("jax_enable_x64", True); sys.path.insert(0, '.')
import freebars.core as fc, freebars.dealiased as fda, freebars.diag as fd, freebars.tools as ft, freebars.linear as fl

th0, btarget = float(sys.argv[1]), float(sys.argv[2]); A0 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
G = fda.GridDA(16, 12); P = fc.Params(th0=th0); bc, kc, cc = fl.critical(P)
out = f'data/band_theta/kplus_th{th0:.2f}.csv'
fn = ft.FastNewton(G, P, kc); b0 = fl.beta0(P, kc)
A = 0.02; z, _, _ = fn.solve(fc.initial_guess(G, P, kc, b0, cc, A), A)
rows = []; zprev_kp = None
for At in np.arange(A0, 0.501, 0.05):
    while A < At - 1e-12:
        A = min(A + 0.01, At); z, _, _ = fn.solve(z, A)
    t0 = time.time(); br = ft.KBranch(G, P, A, kc, z, dk=0.005)
    Dfun = lambda k: ft.Dphi(G, P, k, br.get(k))[0]
    # bracket the short-wave zero of D_phi above k_c
    k_lo = kc if zprev_kp is None else max(kc, zprev_kp - 0.02); D_lo = Dfun(k_lo)
    if D_lo <= 0: k_lo = kc; D_lo = Dfun(kc)
    k_hi = k_lo + 0.01; D_hi = Dfun(k_hi)
    while D_hi > 0 and k_hi < kc + 0.2:
        k_lo, D_lo = k_hi, D_hi; k_hi += 0.01; D_hi = Dfun(k_hi)
    for it in range(40):                      # Illinois false position
        km = k_hi - D_hi*(k_hi - k_lo)/(D_hi - D_lo); Dm = Dfun(km)
        if abs(k_hi - k_lo) < 2e-5 or abs(Dm) < 1e-12: break
        if Dm*D_hi < 0: k_lo, D_lo = k_hi, D_hi
        else: D_lo *= 0.5
        k_hi, D_hi = km, Dm
    zk = br.get(km); th = fd.fine_excess(G, P, km, zk)[0]; zprev_kp = km
    rows.append(dict(theta0=th0, A=A, k_plus=km, beta=float(zk[-2]), c=float(zk[-1]), Thmin=th, k_c=kc, beta_c=bc, secs=time.time()-t0))
    print(rows[-1], flush=True); pd.DataFrame(rows).to_csv(out, index=False)
    if zk[-2] > btarget + 1.0 or th < 0: break
