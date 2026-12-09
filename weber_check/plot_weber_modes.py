"""plot_weber_modes.py -- figure 10 of the paper (file fig11_weber_code_modes.pdf): amplitude history of the
alternate-bar modes (n,1) in two long-domain runs of the published code.
usage (from the repository root): python weber_check/plot_weber_modes.py [results root, default weber_check/results]"""
import sys, os, numpy as np, matplotlib as mpl, matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_weber_runs import read_spectra, read_inputs
mpl.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','Times New Roman','DejaVu Serif'],
    'mathtext.fontset':'stix','axes.formatter.use_mathtext':True,'font.size':9,'axes.labelsize':9,'xtick.labelsize':8,
    'ytick.labelsize':8,'legend.fontsize':8,'legend.frameon':False,'xtick.direction':'in','ytick.direction':'in',
    'xtick.top':True,'ytick.right':True,'axes.linewidth':0.6,'lines.linewidth':1.0,'pdf.fonttype':42,
    'savefig.bbox':'tight','savefig.pad_inches':0.02})
TW = 32/6.0225
root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
cases = [('th0.20_b14_kf0.053', 0.386), ('th0.20_b18_kf0.053', 0.395)]       # k_+ from table tab:selection
sty = {5:(':','0.55',0.9), 6:('--','0.35',0.9), 7:('-','0',1.5), 8:('-.','0.35',0.9),
       9:((0,(5,1.5,1,1.5,1,1.5)),'0.55',0.9), 10:((0,(1,1.2)),'0.2',0.9)}
fig, axs = plt.subplots(1, 2, figsize=(0.98*TW, 0.46*0.98*TW), sharey=True)
for a, (c, kp), L in zip(axs, cases, 'ab'):
    d = os.path.join(root, 'cases/B', c); p = read_inputs(d); t, E, i, j = read_spectra(d)
    m = (j == 1) & (i > 0); n = list(i[m]); A = np.abs(E[:, m])
    for k in range(5, 11):
        ls, col, lw = sty[k]
        a.plot(t/1e4, A[:, n.index(k)], linestyle=ls, color=col, lw=lw, label=f'$n={k}$ ($nk_f={k*p["rlx"]:.3f}$)')
    a.set_yscale('log'); a.set_ylim(1e-4, 0.3); a.set_xlim(-0.02*t[-1]/1e4, t[-1]/1e4); a.set_xlabel(r'$t/10^4$')
    a.set_title(f'({L}) $\\theta_0={p["th"]:g}$, $\\beta={p["beta"]:g}$, $k_+={kp}$', loc='left', fontsize=8, pad=3)
axs[0].set_ylabel(r'$|\hat{E}_{n,1}|$')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', bbox_to_anchor=(0.5, -0.02), ncol=3, handlelength=2.6, columnspacing=1.2, labelspacing=0.2)
fig.tight_layout(w_pad=0.8, rect=(0, 0.17, 1, 1))
out = os.path.join('figures', 'fig11_weber_code_modes.pdf'); os.makedirs('figures', exist_ok=True)
fig.savefig(out); plt.close(fig); print('saved', out)
