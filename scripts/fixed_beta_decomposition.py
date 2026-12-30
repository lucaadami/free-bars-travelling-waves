"""fixed_beta_decomposition.py (also with the fastest ADMISSIBLE mode n*k_f of the periodic domain as reference) -- slowdown of the developed states of Weber et al. (2026) relative to linear theory
at the SAME aspect ratio beta.

reference: the linearly fastest-growing mode at beta, k_max(beta), with celerity c_lin(k_max, beta)
total     = c - c_lin(k_max, beta)
elong     = c_lin(k_dom, beta) - c_lin(k_max, beta)      (linear dispersion at fixed beta: change of wavelength)
nonlinear = c - c_lin(k_dom, beta)                       (finite-amplitude correction at fixed k and beta)
c is the travelling-wave celerity (weber_comparison.csv, N=20; weber_hires.csv N=32 where available) and, as a
check, the celerity of the published time-dependent code in single-wavelength domains (weber_check, c_code/1.5).
Output: fixed_beta_decomposition.csv
"""
import sys, numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
sys.path.insert(0, '.')
import freebars.core as fc, freebars.linear as fl

w = pd.read_csv('data/weber_comparison.csv')
code = pd.read_csv('weber_check/results/analysis_A.csv')
rows = []
for _, r in w.iterrows():
    if not np.isfinite(r.c_FN): continue
    P = fc.Params(th0=r.theta0); b = r.beta; kd = r.k_dom
    clin = lambda k: float(-np.imag(fl.sigma(P, k, b))/k)
    kmax = minimize_scalar(lambda k: -float(np.real(fl.sigma(P, k, b))), bounds=(0.2, 0.7), method='bounded').x
    kf = 0.049 if (np.isclose(r.theta0, 0.10) or np.isclose(b, 18.0)) else 0.053
    nper = max(range(1, int(1/kf)), key=lambda m: float(np.real(fl.sigma(P, m*kf, b))))
    kper = nper*kf; cp = clin(kper)
    cm, cd = clin(kmax), clin(kd)
    m = code[(np.isclose(code.theta0, r.theta0)) & (np.isclose(code.beta, b))]
    cc_ = float(m.c_paper.iloc[0]) if len(m) else np.nan
    for src, c in [('TW', r.c_FN), ('code', cc_)]:
        rows.append(dict(theta0=r.theta0, beta=b, k_max=kmax, k_dom=kd, source=src, c=c, c_lin_kmax=cm, c_lin_kdom=cd,
                         total_pct=100*(c - cm)/cm, elong_pct=100*(cd - cm)/cm, nonlinear_pct=100*(c - cd)/cm,
                         elong_share=(cd - cm)/(c - cm), old_intrinsic_share=r.dc_NL/r.dc_total,
                         k_f=kf, n_per=nper, k_per=kper, c_lin_kper=cp, total_per_pct=100*(c - cp)/cp,
                         elong_per_pct=100*(cd - cp)/cp, nonlinear_per_pct=100*(c - cd)/cp, elong_share_per=(cd - cp)/(c - cp)))
d = pd.DataFrame(rows); d.to_csv('data/fixed_beta_decomposition.csv', index=False)
pd.set_option('display.width', 200)
print(d.round(4).to_string())
