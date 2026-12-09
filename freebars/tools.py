
"""freebars.tools -- Newton with chunked JAX Jacobians, spectral interpolation between grids,
continuation in k at fixed A, phase-diffusion estimate."""
import numpy as np, jax, jax.numpy as jnp
from . import core as fc, dealiased as fda, diag as fd, bloch as fb

def jac_chunked(fun, z, chunk=400):
    n = z.size; cols = []
    jvp_b = jax.jit(jax.vmap(lambda v: jax.jvp(fun, (z,), (v,))[1]))
    for i in range(0, n, chunk):
        idx = np.arange(i, min(i+chunk, n)); V = np.zeros((len(idx), n), dtype=np.asarray(z).dtype)
        V[np.arange(len(idx)), idx] = 1
        cols.append(np.array(jvp_b(jnp.array(V))).T)
    return np.concatenate(cols, axis=1)

def newton_da(z0, G, P, k, A, tol=1e-10, maxit=25):
    fun = jax.jit(lambda z: fda.residual_da(z, G, P, k, A))
    z = jnp.array(z0)
    for it in range(maxit):
        r = fun(z); nr = float(jnp.max(jnp.abs(r)))
        if not np.isfinite(nr): raise RuntimeError("non-finite residual")
        if nr < tol: return np.array(z), nr, it
        z = z + np.linalg.solve(jac_chunked(fun, z), -np.array(r))
    raise RuntimeError("no convergence %g" % nr)

def interp_solution(Gs, zs, Gt):
    U,V,D,E = [np.array(a) for a in Gs.unpack(zs[:-2])]
    out = [fd.spectral_eval(Gs, f, p, Gt.X, Gt.s).ravel() for f,p in [(U,'e'),(V,'o'),(D,'e'),(E,'e')]]
    return np.concatenate(out + [np.array(zs[-2:])])

class KBranch:
    def __init__(self, G, P, A, k0, z0, dk=0.01):
        self.G, self.P, self.A, self.dk = G, P, A, dk; self.cache = {k0: z0}
    def get(self, k):
        ks = np.array(sorted(self.cache)); k0 = ks[np.argmin(abs(ks-k))]
        z = self.cache[k0]; n = int(np.ceil(abs(k-k0)/self.dk))
        for kk in np.linspace(k0, k, n+1)[1:]:
            z,_,_ = newton_da(z, self.G, self.P, kk, self.A); self.cache[kk] = z
        return z

def Dphi(G, P, k, z, nu=0.01):
    l1,_,_ = fb.phase_eig(G, P, k, z, nu); l2,_,_ = fb.phase_eig(G, P, k, z, 2*nu)
    D = -(16*l1.real - l2.real)/(12*nu**2)
    vph = (8*l1.imag - l2.imag)/(6*nu)          # Im lambda = v nu + v3 nu^3  (Richardson)
    return D, vph


class FastNewton:
    """residual and chunked Jacobian compiled once for a grid/params/k; A is a call argument"""
    def __init__(self, G, P, k, chunk=500):
        self.G, self.P, self.k, self.chunk = G, P, k, chunk
        self.f = jax.jit(lambda z, A: fda.residual_da(z, G, P, k, A))
        self.jv = jax.jit(jax.vmap(lambda V, z, A: jax.jvp(lambda zz: fda.residual_da(zz, G, P, k, A), (z,), (V,))[1],
                                   in_axes=(0, None, None)))
    def jac(self, z, A):
        n = z.size; cols = []
        for i in range(0, n, self.chunk):
            idx = np.arange(i, min(i+self.chunk, n)); V = np.zeros((len(idx), n), dtype=z.dtype); V[np.arange(len(idx)), idx] = 1
            cols.append(np.array(self.jv(jnp.array(V), jnp.array(z), A)).T)
        return np.concatenate(cols, axis=1)
    def solve(self, z, A, tol=1e-11, maxit=20):
        z = np.array(z)
        for it in range(maxit):
            r = np.array(self.f(jnp.array(z), A)); nr = np.max(np.abs(r))
            if not np.isfinite(nr): raise RuntimeError('nan')
            if nr < tol: return z, nr, it
            z = z + np.linalg.solve(self.jac(z, A), -r)
        raise RuntimeError('no conv %g' % nr)
