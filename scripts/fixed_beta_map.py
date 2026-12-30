"""fixed_beta_map.py -- celerity of the travelling waves c_TW(A,k) against linear theory at the SAME aspect ratio.

For each k, the branch is continued in A (reference parameters) until partial transport (Theta_min < 0) or A = 0.5.
At each state: beta(A,k), c_TW(A,k), and the linear celerity c_lin(k, beta) = -Im sigma(k, beta)/k of the
linear mode with the same k and the same beta.  delta = c_TW/c_lin - 1 is the nonlinear correction at fixed beta and k.
Output: fig_data/fixed_beta_map.csv
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
import jax; jax.config.update("jax_enable_x64", True)
import freebars.core as fc, freebars.dealiased as fda, freebars.tools as ft, freebars.linear as fl, freebars.diag as fd

P = fc.Params(); bc, kc, cc = fl.critical(P); G = fda.GridDA(16, 16)
clin = lambda k, b: float(-np.imag(fl.sigma(P, k, b)) / k)
rows = []
for k in np.round(np.r_[np.arange(0.20, 0.445, 0.02), kc], 6):
    fn = ft.FastNewton(G, P, k); b0 = fl.beta0(P, k); c0 = clin(k, b0)
    rows.append(dict(k=k, A=0.0, beta=b0, c_TW=c0, c_lin=c0, Thmin=np.nan))
    A = 0.02; z, _, _ = fn.solve(fc.initial_guess(G, P, k, b0, c0, A), A); zp = None
    for A in np.round(np.arange(0.02, 0.5001, 0.02), 3):
        try:
            zn, nr, it = fn.solve(z if zp is None else 2*z - zp, A)
        except Exception:
            break
        th = fd.fine_excess(G, P, k, zn)[0]
        if th < 0: break
        zp, z = z, zn
        b, c = float(z[-2]), float(z[-1])
        rows.append(dict(k=k, A=A, beta=b, c_TW=c, c_lin=clin(k, b), Thmin=float(th)))
    print('k=%.3f  A_last=%.2f' % (k, rows[-1]['A']), flush=True)
d = pd.DataFrame(rows); d['delta'] = d.c_TW/d.c_lin - 1; d['c_over_cc'] = d.c_TW/cc
d.to_csv('data/fig_data/fixed_beta_map.csv', index=False)
print(d[d.A.isin([0.1, 0.2, 0.3, 0.4, 0.5])].pivot_table(index='A', columns='k', values='delta').round(4).to_string())
