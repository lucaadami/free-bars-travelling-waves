"""High-resolution check of the branch near A=0.5: front gradient, local Froude, A_NT(N)."""
import sys, time, numpy as np, pandas as pd, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, '.')
import freebars.core as fc, freebars.dealiased as fda, freebars.diag as fd, freebars.tools as ft
P = fc.Params(); kc = 0.3603796364381947
def fine_fields(G, z, nf=4):
    U,V,D,E = [np.array(a) for a in G.unpack(z[:-2])]
    Xf = 2*np.pi*np.arange(nf*G.Nx)/(nf*G.Nx); sf = np.linspace(0,1,nf*G.M+1)
    ev = lambda f,p: fd.spectral_eval(G,f,p,Xf,sf)
    return Xf, sf, ev(U,'e'), ev(V,'o'), ev(D,'e'), ev(np.array(G.dX(D)),'e'), ev(np.array(G.dy_e(D)),'o')
def front(G, z):
    Xf, sf, U, V, D, DX, Dy = fine_fields(G, z)
    gx, gy = kc*DX, 2*Dy                     # physical gradient (x = X/k, y = 2s-1)
    g = np.hypot(gx, gy); i, j = np.unravel_index(np.argmax(g), g.shape)
    Fr = np.sqrt(P.Fr2)*np.hypot(U, V)/np.sqrt(D)
    nx, ny = gx[i,j]/g[i,j], gy[i,j]/g[i,j]
    Frn = np.sqrt(P.Fr2)*(U*nx + V*ny)/np.sqrt(D)
    # sample normal Froude number at +-0.1 (physical units) along the gradient direction
    def at(dl):
        Xp = (Xf[i] + kc*nx*dl) % (2*np.pi); sp = np.clip(sf[j] + ny*dl/2, 0, 1)
        f = lambda F,p: fd.spectral_eval(G,F,p,np.array([Xp]),np.array([sp]))[0,0]
        Ug,Vg,Dg = [np.array(a) for a in G.unpack(z[:-2])][:3]
        u,v,d = f(Ug,'e'), f(Vg,'o'), f(Dg,'e')
        return np.sqrt(P.Fr2)*(u*nx+v*ny)/np.sqrt(d)
    return dict(DXmax=np.abs(DX).max(), gradmax=g.max(), X_front=Xf[i]/(2*np.pi), y_front=2*sf[j]-1,
                Fr_min=Fr.min(), Fr_max=Fr.max(), Frn_up=at(-0.1), Frn_dn=at(0.1))
G16 = fda.GridDA(16, 16); zprev, Gprev = np.load('data/fig_data/sol_A0.5000.npy'), G16
rows, ends = [], []
for N, M in [(24,20),(32,20),(40,20),(48,20),(56,20),(48,26)]:
    t0 = time.time(); G = fda.GridDA(N, M); fn = ft.FastNewton(G, P, kc)
    z = ft.interp_solution(Gprev, zprev, G); z, nr, _ = fn.solve(z, 0.5)
    if M == 20: zprev, Gprev = z, G
    np.save(f'data/hiN/sol_N{N}_M{M}_A0.500.npy', z)
    sols = {0.5: z}
    for A in [0.475, 0.45, 0.425, 0.4]:
        z, nr, _ = fn.solve(sols[min(sols)], A); sols[A] = z
    for A, zz in sorted(sols.items()):
        dg = fd.diagnostics(G, P, kc, zz); fr = front(G, zz)
        rows.append(dict(N=N, M=M, A=A, beta=dg['beta'], c=dg['c'], cx=dg['cx'], cy=dg['cy'], Dmin=dg['Dmin'],
                         Thmin=dg['Theta_min'], **fr))
    # endpoint: secant on Theta_min(A) upward from 0.5
    Aa, Ta = 0.475, rows[-2]['Thmin']; Ab, Tb, zb = 0.5, rows[-1]['Thmin'], sols[0.5]
    for it in range(8):
        An = Ab - Tb*(Ab-Aa)/(Tb-Ta); An = min(An, Ab+0.03)
        zn, nr, _ = fn.solve(zb, An); Tn = fd.fine_excess(G, P, kc, zn, nf=8)[0]
        Aa, Ta, Ab, Tb, zb = Ab, Tb, An, Tn, zn
        if abs(Tn) < 1e-6: break
    dg = fd.diagnostics(G, P, kc, zb); fr = front(G, zb)
    ends.append(dict(N=N, M=M, A_NT=Ab, Thmin=Tb, beta=dg['beta'], c=dg['c'], Dmin=dg['Dmin'], DXmax=fr['DXmax'],
                     Frn_up=fr['Frn_up'], Frn_dn=fr['Frn_dn'], secs=time.time()-t0))
    pd.DataFrame(rows).to_csv('data/hiN/branch_hiN.csv', index=False); pd.DataFrame(ends).to_csv('data/hiN/endpoint_hiN.csv', index=False)
    print(N, M, 'done', ends[-1], flush=True)
