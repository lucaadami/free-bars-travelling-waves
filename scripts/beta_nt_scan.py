"""beta_nt_scan.py -- aspect ratio at which the fully transporting travelling-wave branch at k = k_c ends (partial
transport), compared with the critical and resonant aspect ratios, for a few (theta0, ds0). Output: beta_nt_scan.csv"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
import jax; jax.config.update("jax_enable_x64", True)
import freebars.core as fc, freebars.dealiased as fda, freebars.diag as fd, freebars.tools as ft, freebars.linear as fl
from scipy.optimize import fsolve
G = fda.GridDA(16, 12); rows = []
def resonant(P, bc):
    F = lambda x: [fl.sigma(P, x[0], x[1]).real*1e4, fl.sigma(P, x[0], x[1]).imag*1e4]
    for k0 in (0.1, 0.15, 0.05):
        for b0 in (1.5*bc, 2*bc, 3*bc):
            x, _, ier, _ = fsolve(F, [k0, b0], full_output=True)
            if ier == 1 and x[0] > 0.005 and x[1] > bc: return x
    return (np.nan, np.nan)
for th, ds in [(float(a), float(b)) for a, b in (x.split(':') for x in sys.argv[1:])]:
    P = fc.Params(th0=th, ds0=ds); bc, kc, cc = fl.critical(P); kR, bR = resonant(P, bc)
    fn = ft.FastNewton(G, P, kc); c0 = float(-np.imag(fl.sigma(P, kc, bc))/kc)
    A = 0.02; z, _, _ = fn.solve(fc.initial_guess(G, P, kc, bc, c0, A), A); dA = 0.02; last = (A, float(z[-2]))
    while dA >= 1e-3:
        try: zn, _, _ = fn.solve(z, A + dA)
        except Exception: dA /= 2; continue
        if fd.fine_excess(G, P, kc, zn)[0] < 0: dA /= 2; continue
        A, z = A + dA, zn; last = (A, float(z[-2]))
    rows.append(dict(theta0=th, ds0=ds, Fr=np.sqrt(P.Fr2), beta_c=bc, k_c=kc, beta_R=bR, k_R=kR, A_NT=last[0], beta_NT=last[1]))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv('beta_nt_scan.csv', index=False)
