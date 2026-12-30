"""chi2_split_survey.py -- split of the near-critical celerity coefficient chi2 into a linear and a nonlinear part.

Along the branch at k = k_c, beta = beta_c (1 + mu2 A^2 + ...), so the linear celerity of the mode with the same k and
the same beta changes as c_lin(k_c, beta) = c_c + (dc_lin/dbeta) beta_c mu2 A^2 + ...  Hence
    chi2 = chi2_lin + chi2_NL,   chi2_lin = (dc_lin/dbeta)|_(k_c,beta_c) * beta_c * mu2,
and chi2_NL is the nonlinear correction at fixed k and fixed beta.  Applied to every case of regime_map.csv
(75 parameter combinations x 2 drag closures) and to the reference case.
Output: chi2_split_survey.csv
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
import freebars.core as fc, freebars.linear as fl

def dclin_dbeta(P, k, b, frozen, h=1e-4):
    c = lambda bb: -np.imag(fl.sigma(P, k, bb, frozen=frozen))/k
    return (c(b + h) - c(b - h))/(2*h)

rm = pd.read_csv('data/regime_map.csv')
rows = []
for _, r in rm.iterrows():
    P = fc.Params(th0=r.theta0, ds0=r.ds0, r=r.r); fr = (r.model == 'frozen')
    g = dclin_dbeta(P, r.k_c, r.beta_c, fr)
    lin = g*r.beta_c*r.mu2
    rows.append(dict(theta0=r.theta0, ds0=r.ds0, r=r.r, model=r.model, Fr0=r.Fr0, chi2=r.chi2, chi2_lin=lin,
                     chi2_NL=r.chi2 - lin, frac_lin=lin/r.chi2, chi2_over_cc=r.chi2/r.c_c, chi2NL_over_cc=(r.chi2 - lin)/r.c_c))
P = fc.Params(); bc, kc, cc = fl.critical(P); mu2, chi2 = 1.86894, -4.21697e-3
lin = dclin_dbeta(P, kc, bc, False)*bc*mu2
rows.append(dict(theta0=P.th0, ds0=P.ds0, r=P.r, model='reference', Fr0=np.sqrt(P.Fr2), chi2=chi2, chi2_lin=lin,
                 chi2_NL=chi2 - lin, frac_lin=lin/chi2, chi2_over_cc=chi2/cc, chi2NL_over_cc=(chi2 - lin)/cc))
d = pd.DataFrame(rows); d.to_csv('data/chi2_split_survey.csv', index=False)
for m, g in d.groupby('model'):
    print(m, len(g), 'frac_lin %.2f-%.2f' % (g.frac_lin.min(), g.frac_lin.max()),
          'chi2_NL<0: %d/%d' % ((g.chi2_NL < 0).sum(), len(g)),
          'chi2_NL/cc %.3f..%.3f' % (g.chi2NL_over_cc.min(), g.chi2NL_over_cc.max()))
print(d[d.model == 'reference'].round(6).to_string())
