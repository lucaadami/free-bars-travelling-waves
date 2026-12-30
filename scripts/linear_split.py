"""linear_split.py -- streamwise / transverse split of the LINEAR celerity (sections 6.3 and 7.3 of the paper).

The linear Exner balance (last row of eq. B.2) is split into its streamwise and transverse divergences, as the exact
identity (4.3) splits the nonlinear celerity:  c_lin = c_x^lin + c_y^lin.  c_x^lin = q0 Phi0 Phi_m theta0 Re T_theta,
with T_theta = 2 u + Gamma_C d the Shields-stress perturbation per unit bed amplitude (eq. 7.2).

Outputs
  data/cxcy_fixed_beta_branch.csv : nonlinear c_x, c_y along the k_c branch against the linear split at (k_c, beta(A))
                                    (figure 6, grey curves; section 6.3).
  data/linear_cx_cy_phase.csv     : linear split at k_max(beta) and k_dom for the eight states of Weber et al. (2026),
                                    with |T_theta|, its phase and the amplitude/phase attribution (section 7.3).
  data/shields_transfer_b14.csv   : T_theta(k) at theta0 = 0.2, beta = 14 (figure 9).
Run from the repository root:  python scripts/linear_split.py
"""
import sys, numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
sys.path.insert(0, '.')
import freebars.core as fc, freebars.linear as fl


def split(P, k, beta):
    """Linear c_x, c_y and T_theta for the bed mode exp(i k x) sin(pi y / 2)."""
    Pp = np.pi/2; G = fc.Gdrag(P)
    ex = P.th0 - P.thc0 + P.mu*P.S0; Phi0 = 8*ex**1.5; Phim = 1.5/ex; r1 = P.r/np.sqrt(P.th0)
    a = Phim*P.th0*Phi0*P.q0; cV = -Pp*Phi0*P.q0*(1 - r1*P.S0)
    f = 1/P.Fr2; x = P.C0*beta
    M = np.array([[1j*k + 2*x, 0, 1j*k*f + x*(G - 1)], [0, 1j*k + x, Pp*f], [1j*k, -Pp, 1j*k]], complex)
    u, v, d = np.linalg.solve(M, -np.array([1j*k*f, Pp*f, 0], complex))
    T = 2*u + G*d
    sx = -(P.mu*Phim*Phi0*P.q0*k**2)/beta - 1j*a*k*T          # streamwise divergence
    sy = -(Phi0*P.q0*r1*Pp**2)/beta - cV*v                     # transverse divergence
    return -sx.imag/k, -sy.imag/k, T


# 1. branch at k_c, theta0 = 0.2
P = fc.Params(th0=0.2); bc, kc, cc = fl.critical(P)
b = pd.read_csv('data/fig_data/branch_kc_N16.csv'); rows = []
for A0 in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5):
    r = b.iloc[(b.A - A0).abs().argmin()]; lx, ly, _ = split(P, kc, r.beta)
    rows.append(dict(A=r.A, beta=r.beta, cx=r.cx, cx_lin=lx, cy=r.cy, cy_lin=ly, c=r.c, c_lin=lx + ly,
                     dx_pct=100*(r.cx - lx)/(lx + ly), dy_pct=100*(r.cy - ly)/(lx + ly), dtot_pct=100*(r.c - lx - ly)/(lx + ly)))
pd.DataFrame(rows).to_csv('data/cxcy_fixed_beta_branch.csv', index=False)

# 2. elongation from k_max to k_dom for the states of Weber et al. (2026)
w = pd.read_csv('data/weber_comparison.csv'); rows = []
for _, r in w.iterrows():
    if not np.isfinite(r.c_FN): continue
    P = fc.Params(th0=r.theta0); be = r.beta
    km = minimize_scalar(lambda k: -fl.sigma(P, k, be).real, bounds=(0.2, 0.7), method='bounded').x
    cx1, cy1, T1 = split(P, km, be); cx2, cy2, T2 = split(P, r.k_dom, be)
    c1 = -fl.sigma(P, km, be).imag/km; c2 = -fl.sigma(P, r.k_dom, be).imag/r.k_dom
    R1, R2 = abs(T1), abs(T2); C1, C2 = np.cos(np.angle(T1)), np.cos(np.angle(T2)); dRC = R2*C2 - R1*C1
    rows.append(dict(theta0=r.theta0, beta=be, kmax=km, kdom=r.k_dom, check_sum=(cx1 + cy1)/c1 - 1,
                     cx_kmax=cx1, cy_kmax=cy1, cx_kdom=cx2, cy_kdom=cy2, dcx_pct=100*(cx2 - cx1)/c1, dcy_pct=100*(cy2 - cy1)/c1,
                     tot_pct=100*(c2 - c1)/c1, absT1=R1, absT2=R2, phi1=np.degrees(np.angle(T1)), phi2=np.degrees(np.angle(T2)),
                     amp_share=(C1 + C2)/2*(R2 - R1)/dRC, phase_share=(R1 + R2)/2*(C2 - C1)/dRC))
pd.DataFrame(rows).to_csv('data/linear_cx_cy_phase.csv', index=False)
# 3. T_theta(k) at theta0 = 0.2, beta = 14 (figure 9)
P = fc.Params(th0=0.2); ks = np.linspace(0.20, 0.55, 141); out = []
for k in ks:
    cx, cy, T = split(P, k, 14.0); out.append(dict(k=k, absT=abs(T), phi_deg=np.degrees(np.angle(T)), ReT=T.real, cx_lin=cx))
pd.DataFrame(out).to_csv('data/shields_transfer_b14.csv', index=False)
print(pd.DataFrame(rows)[['theta0', 'beta', 'dcx_pct', 'dcy_pct', 'phi1', 'phi2', 'phase_share']].round(3).to_string())
