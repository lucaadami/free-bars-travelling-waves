
"""make_figures.py -- redraws the manuscript figures in JFM style from data/ (run from the repository root:
python figures/make_figures.py)."""
import sys; sys.path.insert(0, '.')
import os, pathlib, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
import freebars.core as fc, freebars.dealiased as fda, freebars.diag as fd
mpl.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','Times New Roman','DejaVu Serif'],
    'mathtext.fontset':'stix','axes.formatter.use_mathtext':True,'font.size':9,'axes.labelsize':9,
    'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'legend.frameon':False,
    'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,
    'xtick.minor.visible':True,'ytick.minor.visible':True,'axes.linewidth':0.6,'lines.linewidth':1.0,
    'legend.handlelength':2.4,'pdf.fonttype':42,'savefig.bbox':'tight','savefig.pad_inches':0.02})
TW=32/6.0225; W78,W92,W68=0.78*TW,0.92*TW,0.68*TW
out=pathlib.Path('figures'); out.mkdir(exist_ok=True)
P=fc.Params(); kc,bc,cc=0.3603796364381947,10.188682241736933,0.008051024842761214
G16=fda.GridDA(16,16)
br=pd.read_csv('data/fig_data/branch_kc_N16.csv'); br=br[br.Thmin>=0]
ep=pd.read_csv('data/fig_data/endpoint_N16.csv').iloc[0]
mc=pd.read_csv('data/fig_data/marginal_curves.csv'); cp=pd.read_csv('data/fig_data/critical_points.csv').set_index('model')
mu2,mu4,chi2,chi4=1.86894,4.7885,-4.21697e-3,-3.2e-4
Ad=np.linspace(0,0.56,300)
figs={}
def new(w,h): fig,ax=plt.subplots(figsize=(w,h*w)); return fig,ax

# 1 marginal curves
fig,ax=new(W78,0.62)
ax.plot(mc.k,mc.beta0_full,'k-',label='full $C(D)$ model')
ax.plot(mc.k,mc.beta0_frozen,'k--',label='frozen-drag benchmark')
ax.plot(cp.loc['full','k_c'],cp.loc['full','beta_c'],'ko',ms=4)
ax.plot(cp.loc['frozen','k_c'],cp.loc['frozen','beta_c'],'o',mfc='white',mec='k',ms=4)
ax.set_xlim(0.1,0.7); ax.set_ylim(9,30); ax.set_xlabel('$k$'); ax.set_ylabel(r'$\beta_0$'); ax.legend(loc='upper center')
figs['fig02_marginal_stability_certified.pdf']=(fig,W78)

# 2 branch
fig,ax=new(W78,0.62)
ax.plot(br.A,br.beta,'k-',label='fully nonlinear')
ax.plot(Ad,bc*(1+mu2*Ad**2),'k--',label=r'Lyapunov–Schmidt $O(A^2)$')
ax.plot(Ad,bc*(1+mu2*Ad**2+mu4*Ad**4),'k:',lw=1.3,label=r'Lyapunov–Schmidt $O(A^4)$')
ax.plot(ep.A_NT,ep.beta,'ks',ms=4,label='partial-transport endpoint')
ax.set_xlim(0,0.58); ax.set_xlabel('$A$'); ax.set_ylabel(r'$\beta$'); ax.legend(loc='upper left')
figs['fig03_nonlinear_branch_certified.pdf']=(fig,W78)

# 3 topographies
Xf=np.linspace(0,2*np.pi,201); yf=np.linspace(-1,1,101); sf=(yf+1)/2
sols=[('a',0.05,'data/fig_data/sol_A0.0500.npy'),('b',0.30,'data/fig_data/sol_A0.3000.npy'),('c',0.50,'data/fig_data/sol_A0.5000.npy'),('d',ep.A_NT,'data/fig_data/sol_ANT.npy')]
fields=[fd.spectral_eval(G16,np.array(G16.unpack(np.load(f)[:-2])[3]),'e',Xf,sf).T/Av for _,Av,f in sols]
vm=max(np.abs(f).max() for f in fields)
fig,axs=plt.subplots(2,2,figsize=(W92,0.66*W92),sharex=True,sharey=True)
for ax,(l,Av,_),f in zip(axs.flat,sols,fields):
    im=ax.pcolormesh(Xf/(2*np.pi),yf,f,cmap='RdBu_r',vmin=-vm,vmax=vm,shading='gouraud',rasterized=True)
    ax.contour(Xf/(2*np.pi),yf,f,levels=np.linspace(-1.5,1.5,13),colors='k',linewidths=0.5)
    ax.set_title(r'(%s) $A=%s$'%(l,('%.2f'%Av) if l!='d' else r'%.3f\;(N=16\ \mathrm{endpoint})'%Av),loc='left',fontsize=8)
    ax.minorticks_off(); ax.set_xticks([0.25,0.5,0.75]); ax.set_yticks([-0.5,0,0.5])
for ax in axs[1]: ax.set_xlabel(r'$X/2\pi$')
for ax in axs[:,0]: ax.set_ylabel('$y$')
fig.subplots_adjust(right=0.86,hspace=0.3,wspace=0.08)
cax=fig.add_axes([0.89,0.15,0.025,0.7]); cb=fig.colorbar(im,cax=cax); cb.set_label('$E/A$'); cax.minorticks_off()
figs['fig03_topography_normalized_common_scale.pdf']=(fig,W92)

# 4 harmonic indices (L2-normalised coefficients)
fig,ax=new(W78,0.62)
ax.plot(br.A,br.H_w2,'k-',label=r'$\mathcal{H}$'); ax.plot(br.A,br.Hx_w2,'k--',label=r'$\mathcal{H}_x$')
ax.plot(br.A,br.Hy_w2,'k:',lw=1.3,label=r'$\mathcal{H}_y$')
ax.set_xlim(0,0.57); ax.set_ylim(-0.01,0.36); ax.set_xticks([0.1,0.2,0.3,0.4,0.5])
ax.set_xlabel('$A$'); ax.set_ylabel('harmonic-distortion index'); ax.legend(loc='upper left')
figs['fig05_harmonic_distortion_certified_smooth.pdf']=(fig,W78)

# 5 celerity
fig,ax=new(W78,0.62)
ax.plot(br.A,br.c/cc,'k-',label='fully nonlinear')
ax.plot(Ad,1+chi2*Ad**2/cc,'k--',label=r'Lyapunov–Schmidt $O(A^2)$')
ax.plot(Ad,1+(chi2*Ad**2+chi4*Ad**4)/cc,'k:',lw=1.3,label=r'Lyapunov–Schmidt $O(A^4)$')
import freebars.linear as fl
clin_br=np.array([-np.imag(fl.sigma(P,kc,b))/kc for b in br.beta])
ax.plot(br.A,clin_br/cc,'k-.',lw=0.9,label=r'linear, same $k_c$ and $\beta(A)$')
ax.plot(ep.A_NT,ep.c/cc,'ks',ms=4,label='partial-transport endpoint')
ax.set_xlim(0,0.58); ax.set_xlabel('$A$'); ax.set_ylabel(r'$c/c_c$'); ax.legend(loc='lower left')
figs['fig04_nonlinear_celerity_certified.pdf']=(fig,W78)

# 6 celerity budget
fig,ax=new(W78,0.62)
def _lin_xy(k,b):
    Pp=np.pi/2; G=fc.Gdrag(P); ex=P.th0-P.thc0+P.mu*P.S0; Phi0=8*ex**1.5; Phim=1.5/ex; r1=P.r/np.sqrt(P.th0)
    a=Phim*P.th0*Phi0*P.q0; cV=-Pp*Phi0*P.q0*(1-r1*P.S0); f=1/P.Fr2; x=P.C0*b
    M=np.array([[1j*k+2*x,0,1j*k*f+x*(G-1)],[0,1j*k+x,Pp*f],[1j*k,-Pp,1j*k]],complex)
    u,v,d=np.linalg.solve(M,-np.array([1j*k*f,Pp*f,0],complex))
    sx=-(P.mu*Phim*Phi0*P.q0*k**2)/b-1j*a*k*(2*u+G*d); sy=-(Phi0*P.q0*r1*Pp**2)/b-cV*v
    return -sx.imag/k,-sy.imag/k
lxy=np.array([_lin_xy(kc,b) for b in br.beta])
ax.plot(br.A,br.c*1e3,'k-',label='$c$'); ax.plot(br.A,br.cx*1e3,'k--',label='$c_x$'); ax.plot(br.A,br.cy*1e3,'k:',lw=1.3,label='$c_y$')
ax.plot(br.A,lxy[:,0]*1e3,'--',color='0.55',lw=0.9,label=r'$c_x$, linear at $(k_c,\beta(A))$')
ax.plot(br.A,lxy[:,1]*1e3,':',color='0.55',lw=1.2,label=r'$c_y$, linear at $(k_c,\beta(A))$')
ax.set_xlim(0,0.57); ax.set_ylim(1.0,10.6); ax.set_xlabel('$A$'); ax.set_ylabel(r'celerity $\times 10^{3}$')
ax.legend(loc='upper center',ncol=2,columnspacing=1.2)
figs['fig06_celerity_budget_certified_smooth.pdf']=(fig,W78)

# 7-8 Bloch boundaries
bd=pd.read_csv('data/fig_data/bloch_boundaries_dense.csv'); Amax=0.45
m=bd[bd.side=='minus'].sort_values('A'); p=bd[bd.side=='plus'].sort_values('A')
def curve(d,amax):
    d=d[d.A<=amax+1e-9]; A=np.r_[0,d.A]; Af=np.linspace(0,A[-1],400)
    return Af,CubicSpline(A,np.r_[kc,d.k])(Af),CubicSpline(A,np.r_[bc,d.beta])(Af)
Am,km,bm=curve(m,Amax); Ap,kp,bp=curve(p,p.A.max())   # short-wave boundary: one spline over all computed states
i45=np.argmin(abs(Ap-Amax))
fig,ax=new(W78,0.62)
ax.axhline(kc,color='0.5',lw=0.7,ls='-.')
ax.plot(Am,km,'k-',label='long-wave boundary $k_-$'); ax.plot(Ap,kp,'k--',label='short-wave boundary $k_+$')
ax.axvspan(Amax,0.52,color='0.92',lw=0,zorder=0)
ax.text(0.505,kc+0.004,'$k_c$',color='0.35',ha='right')
ax.set_xlim(0,0.52); ax.set_ylim(0.17,0.43); ax.set_xlabel('$A$'); ax.set_ylabel('$k$'); ax.legend(loc='lower left')
figs['fig07_full_bloch_band_smooth.pdf']=(fig,W78)
fig,ax=new(W78,0.62)
ax.plot(km,bm,'k-',label='long-wave boundary'); ax.plot(kp,bp,'k--',label='short-wave boundary')
ax.plot(kp[i45],bp[i45],'o',mfc='white',mec='k',ms=3.5,zorder=3)
ax.plot(kc,bc,'k>',ms=5,mfc='0.6',label='critical point')
ax.set_xlim(0.17,0.43); ax.set_ylim(10,21); ax.set_xlabel('$k$'); ax.set_ylabel(r'$\beta$'); ax.legend(loc='upper center')
figs['fig08_physical_stability_beta_k_smooth.pdf']=(fig,W78)

# 9 endpoint convergence (appendix F): earlier N=14-16 values and dealiased Galerkin N=16-56 (hiN/)
e=pd.read_csv('data/hiN/endpoint_hiN.csv'); e=e[e.M==20]; bh=pd.read_csv('data/hiN/branch_hiN.csv'); bh=bh[bh.M==20]
fig,(a1,a2)=plt.subplots(1,2,figsize=(W92,0.40*W92))
a1.axhspan(0.500,0.520,color='0.88',lw=0)
a1.plot([14,15,16],[0.560183,0.558095,0.557358],'s',mfc='white',mec='k',ms=4,label='$N=14$–$16$ (earlier)')
a1.plot(np.r_[16,e.N],np.r_[ep.A_NT,e.A_NT],'ko-',ms=3.5,label='dealiased Galerkin, $M=20$')
ehm=pd.read_csv('data/hiN/endpoint_hiN.csv'); tc=pd.read_csv('data/hiN/transverse_check_N32.csv')
a1.plot(np.r_[tc.N,ehm[ehm.M==26].N],np.r_[tc.A_NT,ehm[ehm.M==26].A_NT],'^',mfc='0.6',mec='k',ms=4,label='$M=26$, $32$')
a1.set_xlabel('$N$'); a1.set_ylabel(r'$A_{\mathrm{NT}}$'); a1.set_xlim(10,60); a1.set_ylim(0.43,0.57); a1.legend(loc='lower left',fontsize=7,handlelength=1.8,labelspacing=0.2)
a1.set_title('(a)',loc='left',fontsize=9,pad=3)
for A_,col in {0.4:'0.75',0.425:'0.6',0.45:'0.4',0.475:'0.2',0.5:'0.0'}.items():
    s_=bh[bh.A==A_].sort_values('N'); a2.plot(s_.N,s_.DXmax,'o-',color=col,ms=3)
    a2.text(58,s_.DXmax.iloc[-1],'$A=%g$'%A_,fontsize=7.5,va='center')
a2.set_xlabel('$N$'); a2.set_ylabel(r'$\max|\partial_X D|$'); a2.set_xlim(20,72); a2.set_ylim(0,23.5); a2.set_xticks([20,30,40,50,60])
a2.set_title('(b)',loc='left',fontsize=9,pad=3)
fig.tight_layout(w_pad=1.0)
figs['figF1_endpoint_convergence_certified.pdf']=(fig,W92)

# 10 Bloch spot refinement (table 5 data)
t5={12:[-1.18e-5,-2.37e-5,-5.53e-5,-2.03e-4],14:[-1.22e-6,-5.14e-6,-4.17e-5,-2.62e-4],15:[-1.19e-5,-4.68e-5,-9.81e-5,-2.59e-4]}
fig,ax=new(W68,0.70)
for (N,v),mk,fcol in zip(t5.items(),['o','s','^'],['k','white','0.6']):
    ax.plot([0.05,0.10,0.25,0.50],np.array(v)*1e4,mk,mec='k',mfc=fcol,ms=4,label='$N_p=M_p=%d$'%N)
ax.axhline(0,color='0.5',lw=0.6)
ax.set_xlabel(r'$\nu$'); ax.set_ylabel(r'$\max_j\,\Re\lambda_j \times 10^{4}$'); ax.legend(loc='lower left')
figs['figF2_bloch_spot_refinement_A050.pdf']=(fig,W68)

# 11 regime map (regime_map.csv), r = 0.4
from scipy.interpolate import PchipInterpolator
from matplotlib.lines import Line2D
rm=pd.read_csv('data/regime_map.csv'); rm=rm[rm.r==0.4]
greys={0.01:'0.65',0.03:'0.35',0.08:'0.0'}; th=np.linspace(0.1,0.5,200); W98=0.98*TW
fig,axs=plt.subplots(1,3,figsize=(W98,0.37*W98))
def curve(ax,s_,y,col,ls,mk):
    s_=s_.sort_values('theta0'); f=PchipInterpolator(s_.theta0,s_[y])
    ax.plot(th,f(th),color=col,ls=ls); ax.plot(s_.theta0,s_[y],mk,color=col,ms=2.8,mfc=col if ls=='-' else 'white',mew=0.7)
for ds,col in greys.items():
    f=rm[(rm.ds0==ds)&(rm.model=='full')].copy(); z=rm[(rm.ds0==ds)&(rm.model=='frozen')].copy()
    for t in (f,z): t['chin']=t.chi2/t.c_c; t['chixn']=t.chi2x/t.c_c; t['chiyn']=t.chi2y/t.c_c
    curve(axs[0],f,'mu2',col,'-','o'); curve(axs[0],z,'mu2',col,'--','o')
    curve(axs[1],f,'chin',col,'-','o'); curve(axs[1],z,'chin',col,'--','o')
    curve(axs[2],f,'chixn',col,'-','o'); curve(axs[2],f,'chiyn',col,'-.','s')
axs[0].set_ylabel(r'$\mu_2$'); axs[1].set_ylabel(r'$\chi_2/c_c$'); axs[2].set_ylabel(r'$\chi_{2x}/c_c,\;\chi_{2y}/c_c$')
for ax,l in zip(axs,'abc'):
    ax.set_xlabel(r'$\theta_0$'); ax.set_xlim(0.08,0.52); ax.set_title('(%s)'%l,loc='left',fontsize=9,pad=3)
axs[2].axhline(0,color='0.5',lw=0.5)
l1=axs[0].legend(handles=[Line2D([],[],color=c,label=r'$d_{s0}=%.2f$'%ds) for ds,c in greys.items()],loc='upper left',handlelength=1.6,borderaxespad=0.3,labelspacing=0.25); axs[0].add_artist(l1)
fig.legend(handles=[Line2D([],[],color='k',ls='-',marker='o',ms=3.5,label='full $C(D)$'),Line2D([],[],color='k',ls='--',marker='o',mfc='white',ms=3.5,label='frozen drag')],loc='lower center',bbox_to_anchor=(0.5,0.99),ncol=2,handlelength=2.4,columnspacing=2.0)
axs[2].text(0.37,0.34,r'$\chi_{2y}$',fontsize=8); axs[2].text(0.11,-0.6,r'$\chi_{2x}$',fontsize=8)
axs[1].set_ylim(-1.2,0); axs[2].set_ylim(-1.05,0.45); axs[0].set_ylim(0,4.4)
fig.tight_layout(w_pad=0.6)
figs['fig09_regime_map.pdf']=(fig,W98)

# ---- fig10: travelling waves at the fully developed states of Weber et al. (2026)
d=pd.read_csv('data/weber_comparison.csv'); d=d[d.status.str.startswith('ok')].copy().sort_values(['theta0','beta']).reset_index(drop=True)
h=pd.read_csv('data/weber_hires.csv'); h=h[(h.case=='weber')&(h.N==32)]
for _,q in h.iterrows():   # states close to partial transport: use the N=32, M=20 values
    i=(d.theta0==q.theta0)&(d.beta==q.beta); d.loc[i,'c_FN']=q.c_FN; d.loc[i,'Amax_TW']=q.Amax_TW; d.loc[i,'Thmin']=q.Thmin
# Weber et al. c_dom = 1.5*k_f*c (code: phase rate divided by mode index only; Exner q0 with p instead of 1-p);
# k_f = k_dom/7 (L = 8 L_c, k_c = 0.424), k_f = k_dom/8 for beta = 18
d['kf']=d.k_dom/np.where(d.beta==18,8,7); d['cW']=d.c_Weber/(1.5*d.kf); near=(d.Thmin<0.02)
fig=plt.figure(figsize=(0.98*TW,0.74*0.98*TW)); gs=fig.add_gridspec(2,2,height_ratios=[1,1.05])
axs=[fig.add_subplot(gs[0,0]),fig.add_subplot(gs[0,1]),fig.add_subplot(gs[1,:])]
a=axs[0]; a.plot([1.8,8.4],[1.8,8.4],color='0.6',lw=0.6)
a.plot(d.cW[~near]*1e3,d.c_FN[~near]*1e3,'ko',ms=3.5); a.plot(d.cW[near]*1e3,d.c_FN[near]*1e3,'o',mfc='white',mec='k',ms=3.5)
a.set_xlim(1.8,8.4); a.set_ylim(1.8,8.4); a.set_xlabel(r'$10^3c_{\mathrm{dom}}/1.5k_f$, Weber et al.'); a.set_ylabel(r'$10^3c$, travelling wave')
a.set_title('(a)',loc='left',fontsize=9,pad=3)
a=axs[1]; lim=[0.5,1.25]; a.plot(lim,lim,color='0.6',lw=0.6)
a.plot(d.Amax_Weber[~near],d.Amax_TW[~near],'ko',ms=3.5); a.plot(d.Amax_Weber[near],d.Amax_TW[near],'o',mfc='white',mec='k',ms=3.5)
a.set_xlim(*lim); a.set_ylim(*lim); a.set_xlabel(r'$A_{\max}$, Weber et al.'); a.set_ylabel(r'$E_{\max}-E_{\min}$, travelling wave')
a.set_title('(b)',loc='left',fontsize=9,pad=3)
a=axs[2]; x=np.arange(len(d)); w=0.34
fb=pd.read_csv('data/fixed_beta_decomposition.csv'); fb=fb[fb.source=='TW']
fb=d[['theta0','beta']].merge(fb,on=['theta0','beta'],how='left')
for j,(col,lab,fc_) in enumerate([('elong_pct',r'$\Delta c_{\mathrm{el}}$','0.25'),('nonlinear_pct',r'$\Delta c_{\mathrm{NL}}$','white')]):
    a.bar(x+(j-0.5)*w,fb[col],w,color=fc_,edgecolor='k',lw=0.5,label=lab)
a.plot(x,fb.total_pct,'k_',ms=12,mew=1.4,label='total')
a.axhline(0,color='0.5',lw=0.5); a.set_ylabel(r'$\Delta c/c_{\mathrm{lin}}(k_{\max},\beta)$ (%)')
a.set_xticks(x); a.set_xticklabels([f'{t:g}\n{b:g}' for t,b in zip(d.theta0,d.beta)],fontsize=7.5); a.minorticks_off(); a.tick_params(axis='x',length=0)
a.annotate(r'$\theta_0$'+'\n'+r'$\beta$',xy=(0,0),xycoords='axes fraction',xytext=(-4,-3),textcoords='offset points',ha='right',va='top',fontsize=7.5)
a.set_ylim(-17,8); a.legend(loc='upper center',ncol=3,handlelength=1.0,columnspacing=0.8,handletextpad=0.3,labelspacing=0.25,borderaxespad=0.3,fontsize=7)
a.set_title('(c)',loc='left',fontsize=9,pad=3)
fig.tight_layout(w_pad=1.5,h_pad=1.0)
figs['fig10_weber_comparison.pdf']=(fig,0.98*TW)

# ---- figure 9: linear Shields-stress response T_theta(k) at theta0 = 0.2, beta = 14 (data from scripts/linear_split.py)
from matplotlib.lines import Line2D
st=pd.read_csv('data/shields_transfer_b14.csv'); st=st[(st.k>=0.25)&(st.k<=0.50)]
fig,axs=plt.subplots(1,3,figsize=(0.98*TW,0.31*TW),constrained_layout=True)
yl=[r'$|\mathcal{T}_\theta|$',r'$\varphi_\theta$ (deg)',r'$\Re\,\mathcal{T}_\theta=|\mathcal{T}_\theta|\cos\varphi_\theta$']
mk=[(0.371,'-'),(0.386,'--'),(0.42085,':')]
for ax,y,l,lab in zip(axs,[st.absT,st.phi_deg,st.ReT],yl,'abc'):
    ax.plot(st.k,y,'k-',lw=1.1)
    for kk,ls in mk: ax.axvline(kk,color='0.45',lw=0.7,ls=ls)
    ax.set_xlim(0.25,0.50); ax.set_xlabel('$k$'); ax.set_ylabel(l); ax.set_title(f'({lab})',loc='left',fontsize=9)
axs[1].legend([Line2D([],[],color='0.45',lw=0.7,ls=ls) for _,ls in mk],[r'$k_{\rm dom}$',r'$k_+$',r'$k_{\max}$'],
              loc='lower left',handlelength=1.3,handletextpad=0.4,borderaxespad=0.3)
figs['fig15_shields_phase_b14.pdf']=(fig,0.98*TW)

# ---- figure 11: growth and decay of sidebands in long-domain runs of the published code (data from stability_check/)
def _modes(run):
    d=pd.read_csv(f'stability_check/runs/{run}/modes_m1.txt.gz',sep=r'\s+',header=None,names=['t','n','re','im']).drop_duplicates(['t','n'])
    d['a']=np.hypot(d.re,d.im); return d.pivot(index='t',columns='n',values='a').dropna()
sr=pd.read_csv('stability_check/sideband_rates.csv')
fig,axs=plt.subplots(1,3,figsize=(0.98*TW,0.36*TW),constrained_layout=True)
for ax,run,N,sty,tm,yl,lab in ((axs[0],'C3_s1',10,((10,'-'),(8,'--'),(12,':')),7,(2e-4,0.2),'a'),(axs[1],'C3_s73',8,((8,'-'),(7,'--'),(9,':')),10,(2e-4,0.2),'b')):
    a=_modes(run); r=sr[(sr.run==run)&(sr.N==N)].iloc[0]; T=a.index.values
    for n,ls in sty: ax.semilogy(T/1e4,a[n],'k'+ls,lw=1.0 if ls!=':' else 1.2,label=f'$n={n}$')
    m=N-int(r.j); t=np.array([r.t0,r.t1]); y0=np.exp(np.mean(np.log(a[m].loc[r.t0:r.t1])))
    ax.semilogy(t/1e4,y0*np.exp(r.rate_pred*(t-t.mean())),'-',color='0.6',lw=3.2,zorder=0,label='predicted')
    ax.set_xlim(0,tm); ax.set_ylim(*yl); ax.set_xlabel(r'$10^{-4}t$'); ax.set_title(f'({lab})',loc='left',fontsize=9)
    ax.legend(loc='lower right',handlelength=1.7,fontsize=7,labelspacing=0.2,handletextpad=0.4,borderaxespad=0.3)
axs[0].set_ylabel('modal amplitude')
ax=axs[2]; ax.plot([-6,7],[-6,7],'-',color='0.6',lw=0.7); ax.axhline(0,color='0.6',lw=0.5,ls=':'); ax.axvline(0,color='0.6',lw=0.5,ls=':')
for st_,mfc,l in ((True,'k','stable'),(False,'white','unstable')):
    g=sr[(sr.rate_pred<0)==st_]; lo=np.minimum(g.rate_lo,g.rate); hi=np.maximum(g.rate_hi,g.rate)
    ax.errorbar(g.rate_pred*1e5,g.rate*1e5,yerr=[(g.rate-lo)*1e5,(hi-g.rate)*1e5],fmt='o',ms=3.6,mfc=mfc,mec='k',ecolor='k',elinewidth=0.6,capsize=0,label=l)
ax.set_xlim(-5.5,7); ax.set_ylim(-5.5,7); ax.set_xlabel(r'$10^5\sigma_{\rm pred}$'); ax.set_ylabel(r'$10^5\sigma_{\rm obs}$'); ax.set_title('(c)',loc='left',fontsize=9)
ax.legend(loc='upper left',handletextpad=0.1,borderaxespad=0.3,fontsize=7)
figs['fig16_sideband_rates.pdf']=(fig,0.98*TW)

if __name__=='__main__' or True:
    for name,(fig,w) in figs.items():
        fig.savefig(out/name); plt.close(fig)
