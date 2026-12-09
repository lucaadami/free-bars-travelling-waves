"""(i) Two near-partial-transport Weber states at higher resolution; (ii) celerity at the short-domain wavenumbers of Weber Fig. 9b."""
import sys, time, numpy as np, pandas as pd, jax
jax.config.update("jax_enable_x64", True); sys.path.insert(0, '.')
import freebars.core as fc, freebars.dealiased as fda, freebars.diag as fd, freebars.tools as ft, freebars.linear as fl
import weber_cmp as wc   # reuses branch_to_beta / amax with a module-level grid

def run_case(th0, bt, kd, N, M, dA):
    wc.G = fda.GridDA(N, M)
    wc.Xf = 2*np.pi*np.arange(4*wc.G.Nx)/(4*wc.G.Nx); wc.sf = np.linspace(0, 1, 4*wc.G.M+1)
    P = fc.Params(th0=th0); bc, kc, cc = fl.critical(P)
    t0 = time.time(); res, hist, fn, msg = wc.branch_to_beta(P, kd, bt, dA=dA)
    r = dict(theta0=th0, beta=bt, k=kd, N=N, M=M, c_c=cc, status=msg)
    if res:
        A, z = res; d = fd.diagnostics(wc.G, P, kd, z)
        r.update(A=A, c_FN=d['c'], Thmin=d['Theta_min'], Dmin=d['Dmin'], Amax_TW=wc.amax(z), ident=d['ident2_rel'])
    else:
        A, z = hist[-1]; d = fd.diagnostics(wc.G, P, kd, z); r.update(A_last=A, beta_last=d['beta'], Thmin_last=d['Theta_min'])
    r['secs'] = time.time()-t0; print(r, flush=True); return r

if __name__ == '__main__':
    rows = []
    # (ii) Weber Fig 9b: theta0=0.2, beta=14, L=4Lc with frozen-drag kc -> k_n = n*kc_frozen/4
    P = fc.Params(th0=0.2); kcf = fl.critical(P, frozen=True)[1]
    for n in (3, 4, 5):
        r = run_case(0.2, 14.0, n*kcf/4, 20, 16, 0.02); r['case'] = f'fig9b_n{n}'
        if 'c_FN' in r: r['period'] = 2*np.pi/(r['k']*r['c_FN'])
        rows.append(r); pd.DataFrame(rows).to_csv('data/weber_hires.csv', index=False)
    # (i) near-partial-transport states
    for (th0, bt, kd) in [(0.10, 12.0, 0.343), (0.20, 18.0, 0.392)]:
        for (N, M) in [(20, 16), (32, 20), (40, 24)]:
            r = run_case(th0, bt, kd, N, M, 0.01); r['case'] = 'weber'
            rows.append(r); pd.DataFrame(rows).to_csv('data/weber_hires.csv', index=False)
