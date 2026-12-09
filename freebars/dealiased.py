
"""freebars.dealiased -- Galerkin-truncated version of the residual: fields are
band-limited (|n|<=N, m<M), all nonlinear terms are evaluated on a 3/2-finer
grid and projected back (3/2 rule).  Same unknowns as freebars.core."""
import numpy as np, jax.numpy as jnp
from .core import Grid, stage1

class GridDA(Grid):
    def __init__(self, N, M, fac=1.5):
        super().__init__(N, M)
        Nf = int(np.ceil(fac*N)); self.Nxf = 2*Nf+1
        self.Mf = int(np.ceil(fac*M))
        Xf = 2*np.pi*np.arange(self.Nxf)/self.Nxf; sf = (np.arange(self.Mf)+0.5)/self.Mf
        n = np.arange(1,N+1)
        BXf = np.concatenate([np.ones((self.Nxf,1)), np.cos(np.outer(Xf,n)), np.sin(np.outer(Xf,n))],axis=1)
        self.IX = BXf @ self.F                                  # base X values -> fine X values
        self.Iy_e = np.cos(np.pi*np.outer(sf,np.arange(M))) @ self.Cinv
        self.Iy_o = np.sin(np.pi*np.outer(sf,np.arange(1,M+1))) @ self.Sinv
        # fine analysis, truncated to base modes
        nf = np.arange(1,Nf+1)
        Ff = np.zeros((self.Nxf,self.Nxf)); Ff[0]=1/self.Nxf
        for j in range(1,Nf+1):
            Ff[j]=2/self.Nxf*np.cos(j*Xf); Ff[Nf+j]=2/self.Nxf*np.sin(j*Xf)
        keep = np.r_[0, 1:N+1, Nf+1:Nf+N+1]
        FfT = Ff[keep]                                          # (Nx, Nxf) truncated analysis
        # map truncated coefficients back to base-grid values: synthesis on base X grid
        BX = np.concatenate([np.ones((self.Nx,1)), np.cos(np.outer(self.X,n)), np.sin(np.outer(self.X,n))],axis=1)
        self.PX = BX @ FfT                                      # fine values -> base values (projected)
        Cf = np.cos(np.pi*np.outer(sf,np.arange(self.Mf))); Sf = np.sin(np.pi*np.outer(sf,np.arange(1,self.Mf+1)))
        self.Py_e = self.Cb @ np.linalg.inv(Cf)[:M]             # fine -> base values, cos truncated
        self.Py_o = self.Sb @ np.linalg.inv(Sf)[:M]
    def up(self, f, par):
        Iy = self.Iy_e if par=='e' else self.Iy_o
        return jnp.einsum('ab,bk,jk->aj', self.IX, f, Iy)
    def down(self, f, par):
        Py = self.Py_e if par=='e' else self.Py_o
        return jnp.einsum('ab,bk,jk->aj', self.PX, f, Py)

def residual_grid_da(G, P, k, beta, c, U, V, D, E, nu=0.0):
    d = [U,V,D,E, G.dX(U,nu),G.dy_e(U),G.dX(V,nu),G.dy_o(V),G.dX(D,nu),G.dy_e(D),G.dX(E,nu),G.dy_e(E)]
    par = ['e','o','e','e','e','o','o','e','e','o','e','o']
    df = [G.up(f,p) for f,p in zip(d,par)]
    momx, momy, UD, VD, qsx, qsy, ex_pt, exc = stage1(P, k, beta, c, *df)
    momx, momy = G.down(momx,'e'), G.down(momy,'o')
    UD, VD, qsx, qsy, ex_pt = G.down(UD,'e'), G.down(VD,'o'), G.down(qsx,'e'), G.down(qsy,'o'), G.down(ex_pt,'e')
    cont = k*G.dX(UD,nu) + G.dy_o(VD)
    exner = ex_pt + P.q0*(k*G.dX(qsx,nu) + G.dy_o(qsy))
    return momx, momy, cont, exner

def residual_da(z, G, P, k, A):
    U, V, D, E = G.unpack(z[:-2]); beta, c = z[-2], z[-1]
    momx, momy, cont, exner = residual_grid_da(G, P, k, beta, c, U, V, D, E)
    Rx = G.coef_even(momx); Ry = G.coef_odd(momy); Rc = G.coef_even(cont); Re = G.coef_even(exner)
    Ec = G.coef_even(E)
    Rc = Rc.at[0,0].set(jnp.mean(G.up(U,'e')*G.up(D,'e')) - 1.0)
    Re = Re.at[0,0].set(Ec[0,0])
    extra = jnp.array([Ec[1,1] + A, Ec[G.N+1,1]])
    return jnp.concatenate([Rx.ravel(), Ry.ravel(), Rc.ravel(), Re.ravel(), extra])
