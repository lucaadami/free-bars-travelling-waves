"""sideband_rates.py -- growth and decay of the sidebands of saturated bar trains in long-domain runs of the published
code, against the Floquet-Bloch prediction (section 7.6 of the paper).   Run from the repository root:
    python stability_check/sideband_rates.py [threshold]        (default threshold 1/3)

Criterion, the same for all runs: a train of N bars is saturated while every other alternate-bar mode (n,1) stays below
`threshold` times the amplitude of mode N and that amplitude changes by less than 3e-5 per unit time in relative terms, for at
least 5000 time units.  For each train only the least stable perturbation admissible in the domain, nu = j/N, is compared.  Its
two sidebands are the modes N-j and N+j.
Rate: slope of ln[(a_{N-j}^2+a_{N+j}^2)^(1/2)] over the whole interval; lo/hi: the smaller and larger slope over its two halves.
Frequency: rate of phase of a_{N-j} relative to (N-j)/N times the phase of mode N.
Times are those of the code; its morphological rates are 1.5 times those of the present scaling (section 7.1), so the predictions
of predictions.csv are multiplied by 1.5."""
import sys, glob, os, numpy as np, pandas as pd
th = float(sys.argv[1]) if len(sys.argv) > 1 else 1/3
here = os.path.dirname(os.path.abspath(__file__)); P = pd.read_csv(here+'/predictions.csv')
slope = lambda t, y: np.polyfit(t, y, 1)[0]
rows = []
for f in sorted(glob.glob(here+'/runs/*/modes_m1.txt.gz')):
    run = f.split(os.sep)[-2]; ch = run.split('_')[0]
    d = pd.read_csv(f, sep=r'\s+', header=None, names=['t', 'n', 're', 'im']).drop_duplicates(['t', 'n'])
    z = d.pivot(index='t', columns='n', values='re').dropna(); w = d.pivot(index='t', columns='n', values='im').loc[z.index]
    T = z.index.values; a = np.hypot(z, w); B = a[list(range(1, 21))]; dom = B.idxmax(axis=1).values
    srt = np.sort(B.values, axis=1); ratio = srt[:, -2]/srt[:, -1]; ok = np.zeros(len(T), bool)
    for k in range(10, len(T)-10):
        x = a[dom[k]].values; ok[k] = ratio[k] <= th and abs(np.log(x[k+10]/x[k-10])/(T[k+10]-T[k-10])) < 3e-5
    ph = lambda m: np.unwrap(np.arctan2(w[m].values, z[m].values)); k = 0
    while k < len(T):
        if not ok[k]: k += 1; continue
        N, j = int(dom[k]), k
        while j+1 < len(T) and ok[j+1] and dom[j+1] == N: j += 1
        if T[j]-T[k] >= 5000:
            q = P[(P.channel == ch) & (P.n == N)]; q = q.loc[q.max_re_lambda.idxmax()]; J = int(round(q.nu*N))
            s = slice(k, j+1); m = (k+j)//2; y = np.log(np.hypot(a[N-J], a[N+J]).values)
            h = sorted([slope(T[k:m+1], y[k:m+1]), slope(T[m:j+1], y[m:j+1])])
            rows.append(dict(run=run, N=N, k=q.k, D_phi=q.D_phi, t0=T[k], t1=T[j], j=J, rate_pred=1.5*q.max_re_lambda, rate=slope(T[s], y[s]),
                rate_lo=h[0], rate_hi=h[1], rate_lower_sideband=slope(T[s], np.log(a[N-J].values[s])),
                rate_upper_sideband=slope(T[s], np.log(a[N+J].values[s])), freq_pred=1.5*abs(q.im_lambda),
                freq=slope(T[s], (ph(N-J)-(N-J)/N*ph(N))[s]), t_end=T[-1], N_end=int(dom[-1])))
        k = j+1
o = pd.DataFrame(rows)
if len(sys.argv) == 1: o.to_csv(here+'/sideband_rates.csv', index=False)
u = o.copy()
for c in u.columns:
    if c.startswith(('rate', 'freq')): u[c] *= 1e5
print(u.round(3).to_string())
