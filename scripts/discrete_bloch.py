"""discrete_bloch.py -- Floquet-Bloch spectrum restricted to the perturbations admissible in a periodic domain.

A domain of length L = 2 pi / k_f holding n bars admits only Bloch wavenumbers nu = j/n (mod 1) relative to the
bar wavenumber k = n k_f.  For theta0 = 0.2, beta = 14, k_f = 0.053 the
travelling waves with n = 6, 7, 8 are computed (N = 16, M = 12, as for k_+ in table 5) and the maximum real part of
the finite eigenvalues is evaluated at each admissible nu, together with D_phi and a few non-admissible nu.
Usage: python scripts/discrete_bloch.py [theta0 beta kf n1 n2 ...]   Output: data/discrete_bloch.csv
Environment: NB, MB (resolution, default 16, 12); DS0 (relative roughness, default 0.03); DENSE=1 (25 extra nu
values, for a dense spectrum); OUT (output file). Travelling waves that reach partial transport before the target beta are
reported as such. Paper: section 7.6; the rows used there are
collected in stability_check/predictions.csv.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
import jax; jax.config.update("jax_enable_x64", True)
import freebars.core as fc, freebars.dealiased as fda, freebars.diag as fd, freebars.tools as ft, freebars.linear as fl, freebars.bloch as fb

a = sys.argv[1:]
th0, btarget, kf = (float(a[0]), float(a[1]), float(a[2])) if len(a) >= 3 else (0.2, 14.0, 0.053)
ns = [int(x) for x in a[3:]] if len(a) > 3 else [6, 7, 8]
G = fda.GridDA(int(__import__("os").environ.get("NB",16)), int(__import__("os").environ.get("MB",12))); P = fc.Params(th0=th0, ds0=float(__import__("os").environ.get("DS0", 0.03)))

def wave_at_beta(k):
    fn = ft.FastNewton(G, P, k); b0 = fl.beta0(P, k); c0 = float(-np.imag(fl.sigma(P, k, b0))/k)
    A = 0.02; z, _, _ = fn.solve(fc.initial_guess(G, P, k, b0, c0, A), A); dA = 0.02
    while True:
        try:
            zn, _, _ = fn.solve(z, A + dA)
        except Exception:
            dA /= 2
            if dA < 1e-3: return None, A, f'continuation failed at A={A:.3f}, beta={float(z[-2]):.3f}'
            continue
        th = fd.fine_excess(G, P, k, zn)[0]
        if th < 0: return None, A, f'partial transport before beta target (A={A:.3f}, beta={float(z[-2]):.3f})'
        if zn[-2] >= btarget: break
        A, z = A + dA, zn
    Aa, za, Ab, zb = A, z, A + dA, zn
    for _ in range(40):
        Am = Aa + (btarget - za[-2])*(Ab - Aa)/(zb[-2] - za[-2]); zm, _, _ = fn.solve(za, Am)
        if abs(zm[-2] - btarget) < 1e-8: break
        if zm[-2] < btarget: Aa, za = Am, zm
        else: Ab, zb = Am, zm
    return zm, Am, 'ok'

rows = []
for n in ns:
    k = n*kf; z, A, msg = wave_at_beta(k)
    if z is None:
        rows.append(dict(n=n, k=k, status=msg)); print(n, k, msg, flush=True); continue
    th = fd.fine_excess(G, P, k, z)[0]; Dp = ft.Dphi(G, P, k, z)[0]
    nus = sorted(set([j/n for j in range(1, n//2 + 1)] + [0.01, 0.05]
                     + (list(np.round(np.linspace(0.02, 0.5, 25), 4)) if __import__("os").environ.get("DENSE") else [])))
    for nu in nus:
        lam, _ = fb.spectrum(G, P, k, z, nu); lam = lam[np.isfinite(lam)]
        i = np.argmax(lam.real)
        rows.append(dict(n=n, k=k, status='ok', A=A, beta=float(z[-2]), c=float(z[-1]), Thmin=th, D_phi=Dp,
                         nu=nu, admissible=bool(abs(nu*n - round(nu*n)) < 1e-9), max_re_lambda=float(lam.real[i]),
                         im_lambda=float(lam.imag[i])))
        print(f'n={n} k={k:.3f} A={A:.3f} D_phi={Dp:+.3e} nu={nu:.4f} max Re lambda={lam.real[i]:+.3e}', flush=True)
pd.DataFrame(rows).to_csv(__import__('os').environ.get('OUT','data/discrete_bloch.csv'), index=False)
