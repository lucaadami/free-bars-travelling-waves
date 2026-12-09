"""analyze_weber_runs.py -- analysis of the SpectralBars runs (package weber_check).
usage: python3 analyze_weber_runs.py <root containing cases/A and cases/B>
A: celerity of the (1,1) mode from its phase over the last 20 % of the run, converted to the paper's scaling
   (divided by 1.5, the factor (1-p)/p of the code's Exner coefficient), bed relief from the last map, compared with
   the travelling-wave values (weber_comparison.csv, weber_hires.csv).
B: amplitude history of the alternate-bar modes (n, m=1), dominant mode at the end, selected wavenumber n*k_f."""
import sys, os, glob, numpy as np, pandas as pd
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')

def read_spectra(d):
    """spectra from res_interm.txt; times taken from its '%time=' headers (res_interm_t.txt may be unflushed)"""
    t = []; rows = []; cur = []
    for l in open(os.path.join(d, 'res_interm.txt')):
        if '%time=' in l:
            if cur: rows.append(cur)
            t.append(float(l.split('=')[1])); cur = []
        elif l.strip():
            cur.append([float(x) for x in l.split()])
    if cur: rows.append(cur)
    per = max(len(r) for r in rows) if rows else 0
    keep = [k for k, r in enumerate(rows) if len(r) == per]          # drop a last block cut by buffering
    t = np.array(t)[keep]; a = np.array([rows[k] for k in keep])
    E = a[:, :, 0] + 1j*a[:, :, 1]; i = a[0, :, 2].astype(int); j = a[0, :, 3].astype(int)
    return t, E, i, j

def read_inputs(d):
    v = [l.strip() for l in open(os.path.join(d, 'input.txt')) if not l.startswith('%')]
    return dict(th=float(v[0]), ds=float(v[1]), beta=float(v[2]), rlx=float(v[3]), nx=int(v[5]), ny=int(v[6]), dt=float(v[7]))

def last_relief(d):
    f = os.path.join(d, 'res_map_e.txt')
    if not os.path.exists(f): return np.nan, np.nan
    blocks = open(f).read().split('%time=')
    last = blocks[-1].splitlines()
    tlast = float(last[0])
    z = np.array([l.split() for l in last[1:] if l.strip() and not l.lstrip().startswith('%')], float)
    return z[:, 2].max() - z[:, 2].min(), tlast

def analyze_A(root):
    rows = []
    tw = pd.read_csv(os.path.join(DATA, 'weber_comparison.csv'))
    hr = pd.read_csv(os.path.join(DATA, 'weber_hires.csv')); hr = hr[(hr.case == 'weber') & (hr.N == 32)]
    for d in sorted(glob.glob(os.path.join(root, 'cases/A/*/'))):
        if not os.path.exists(os.path.join(d, 'res_interm.txt')): continue
        p = read_inputs(d); t, E, i, j = read_spectra(d)
        if len(t) < 5: continue
        k = (i == 1) & (j == 1); e11 = E[:, k][:, 0]
        ph = np.unwrap(np.angle(e11)); w = t > t[0] + 0.8*(t[-1] - t[0])
        omega = np.polyfit(t[w], ph[w], 1)[0]
        c_code = -omega/p['rlx']; amp = np.abs(e11)
        relief, tmap = last_relief(d)
        r = tw[(np.isclose(tw.theta0, p['th'])) & (np.isclose(tw.beta, p['beta']))]
        c_tw = r.c_FN.iloc[0] if len(r) else np.nan; rel_tw = r.Amax_TW.iloc[0] if len(r) else np.nan
        h = hr[(np.isclose(hr.theta0, p['th'])) & (np.isclose(hr.beta, p['beta']))]
        if len(h): c_tw, rel_tw = h.c_FN.iloc[0], h.Amax_TW.iloc[0]
        rows.append(dict(theta0=p['th'], beta=p['beta'], k=p['rlx'], t_end=t[-1], amp_change_last20pct=amp[w][-1]/amp[w][0]-1,
                         c_code=c_code, c_paper=c_code/1.5, c_TW=c_tw, ratio=c_code/1.5/c_tw, relief=relief, relief_TW=rel_tw,
                         relief_ratio=relief/rel_tw))
    return pd.DataFrame(rows)

def analyze_B(root):
    rows = []; hist = {}
    for d in sorted(glob.glob(os.path.join(root, 'cases/B/*/'))):
        if not os.path.exists(os.path.join(d, 'res_interm.txt')): continue
        p = read_inputs(d); t, E, i, j = read_spectra(d)
        if len(t) < 2: continue
        m1 = (j == 1) & (i > 0); n = i[m1]; A = np.abs(E[:, m1])
        nd = n[np.argmax(A[-1])]
        hist[os.path.basename(d.rstrip('/'))] = (t, n, A)
        rows.append(dict(case=os.path.basename(d.rstrip('/')), theta0=p['th'], beta=p['beta'], k_f=p['rlx'], t_end=t[-1],
                         n_dom=int(nd), k_sel=nd*p['rlx'], amp_dom=A[-1].max()))
    return pd.DataFrame(rows), hist

if __name__ == '__main__':
    root = sys.argv[1]
    a = analyze_A(root); b, hist = analyze_B(root)
    pd.set_option('display.width', 220)
    print(a.round(5).to_string(index=False)); print(b.round(4).to_string(index=False))
    a.to_csv(os.path.join(root, 'analysis_A.csv'), index=False); b.to_csv(os.path.join(root, 'analysis_B.csv'), index=False)
