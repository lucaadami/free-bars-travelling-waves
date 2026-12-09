
"""freebars.core -- travelling-wave solver for free alternate bars.

Quasi-steady depth-averaged shallow-water + Exner model of the paper (section 2 and appendix A).

Discretization: pseudospectral collocation on a
tensor grid X_i = 2*pi*i/Nx (Nx = 2N+1, Fourier) and s_j = (j+1/2)/M with
s = (y+1)/2.  U, D, E (and all wall-even quantities) are cosine series in s,
V (and all wall-odd quantities, e.g. VD, q_sy) are sine series, so that
V = 0 and q_sy = 0 at y = +-1 hold exactly.
"""
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

# ---------------- parameters (2.18) and derived (2.3), (2.10), (2.20)
class Params:
    def __init__(self, p=0.4, thc0=0.047, Delta=1.65, ds0=0.03, r=0.4, mu=0.1, th0=0.20):
        self.p, self.thc0, self.Delta, self.ds0, self.r, self.mu, self.th0 = p, thc0, Delta, ds0, r, mu, th0
        self.C0 = (6 + 2.5*np.log(1/(2.5*ds0)))**-2
        self.Fr2 = th0*Delta*ds0/self.C0
        self.S0 = th0*Delta*ds0
        self.q0 = np.sqrt(Delta*ds0**3)/((1-p)*np.sqrt(self.Fr2))

def Gdrag(P):
    """d ln C / d ln D at D = 1"""
    if getattr(P, 'frozen', False): return 0.0
    if getattr(P, 'drag', 'log') == 'strickler': return -1.0/3.0
    return -5*np.sqrt(P.C0)

def Cfun(D, P):
    if getattr(P, 'frozen', False):          # frozen drag: C(D) = C0 everywhere
        return P.C0 + 0*D
    if getattr(P, 'drag', 'log') == 'strickler':   # constant Strickler/Manning roughness: C ~ D^(-1/3)
        return P.C0*D**(-1.0/3.0)
    return (6 + 2.5*jnp.log(D/(2.5*P.ds0)))**-2

# ---------------- spectral operators
class Grid:
    def __init__(self, N, M):
        self.N, self.M = N, M
        Nx = 2*N+1; self.Nx = Nx
        self.X = 2*np.pi*np.arange(Nx)/Nx
        self.s = (np.arange(M)+0.5)/M
        # Fourier differentiation matrix (odd Nx)
        h = 2*np.pi/Nx; i = np.arange(Nx)
        Dm = np.zeros((Nx,Nx))
        for a in range(Nx):
            for b in range(Nx):
                if a!=b: Dm[a,b] = 0.5*(-1)**(a-b)/np.sin((a-b)*h/2)
        self.DX = Dm
        m_c = np.arange(M); m_s = np.arange(1,M+1)
        Cb = np.cos(np.pi*np.outer(self.s,m_c)); Sb = np.sin(np.pi*np.outer(self.s,m_s))
        self.Cb, self.Sb = Cb, Sb
        self.Cinv, self.Sinv = np.linalg.inv(Cb), np.linalg.inv(Sb)
        # d/dy = (1/2) d/ds
        self.Dy_even = 0.5*(-np.pi*m_c*np.sin(np.pi*np.outer(self.s,m_c))) @ self.Cinv   # even -> odd
        self.Dy_odd  = 0.5*( np.pi*m_s*np.cos(np.pi*np.outer(self.s,m_s))) @ self.Sinv   # odd -> even
        # real Fourier analysis matrix: rows [a0, a1..aN, b1..bN]
        F = np.zeros((Nx,Nx))
        F[0] = 1/Nx
        for n in range(1,N+1):
            F[n]   = 2/Nx*np.cos(n*self.X)
            F[N+n] = 2/Nx*np.sin(n*self.X)
        self.F = F
        self.size = 4*Nx*M

    # operators on (Nx, M) arrays
    def dX(self, f, nu=0.0):
        r = jnp.einsum('ab,bj->aj', self.DX, f)
        return r + 1j*nu*f if nu != 0.0 else r
    def dy_e(self, f): return jnp.einsum('jk,ak->aj', self.Dy_even, f)
    def dy_o(self, f): return jnp.einsum('jk,ak->aj', self.Dy_odd, f)
    def coef_even(self, f):  # -> (Nx, M) coefficients [Fourier rows] x [cos m]
        return jnp.einsum('ab,bk,jk->aj', self.F, f, self.Cinv)
    def coef_odd(self, f):
        return jnp.einsum('ab,bk,jk->aj', self.F, f, self.Sinv)
    def unpack(self, z):
        n = self.Nx*self.M
        U = z[0:n].reshape(self.Nx,self.M); V = z[n:2*n].reshape(self.Nx,self.M)
        D = z[2*n:3*n].reshape(self.Nx,self.M); E = z[3*n:4*n].reshape(self.Nx,self.M)
        return U, V, D, E

# ---------------- pointwise stage (no derivative operators inside)
def stage1(P, k, beta, c, U, V, D, E, UX, Uy, VX, Vy, DX_, Dy_, EX, Ey):
    Q = jnp.sqrt(U**2 + V**2)
    C = Cfun(D, P)
    taux, tauy = C*Q*U, C*Q*V
    momx = k*U*UX + V*Uy + k/P.Fr2*(EX + DX_) + beta*(taux/D - P.C0)
    momy = k*U*VX + V*Vy + 1/P.Fr2*(Ey + Dy_) + beta*tauy/D
    theta = P.th0*C*Q**2/P.C0
    etax = -beta*P.S0 + k*EX; etay = Ey
    eta_s = (U*etax + V*etay)/Q
    eta_n = (-V*etax + U*etay)/Q
    thc = P.thc0 + P.mu/beta*eta_s
    excess = theta - thc
    Phi = 8*excess**1.5
    delta = V/Q - P.r/(beta*jnp.sqrt(theta))*eta_n
    qsx, qsy = Phi*jnp.cos(delta), Phi*jnp.sin(delta)
    exner_pt = -k*c*EX
    return momx, momy, U*D, V*D, qsx, qsy, exner_pt, excess

def fields_and_derivs(G, U, V, D, E, nu=0.0):
    return (U, V, D, E, G.dX(U,nu), G.dy_e(U), G.dX(V,nu), G.dy_o(V),
            G.dX(D,nu), G.dy_e(D), G.dX(E,nu), G.dy_e(E))

def residual_grid(G, P, k, beta, c, U, V, D, E):
    momx, momy, UD, VD, qsx, qsy, ex_pt, exc = stage1(P, k, beta, c, *fields_and_derivs(G,U,V,D,E))
    cont = k*G.dX(UD) + G.dy_o(VD)
    exner = ex_pt + P.q0*(k*G.dX(qsx) + G.dy_o(qsy))
    return momx, momy, cont, exner

def residual(z, G, P, k, A):
    """Full square system: unknowns z = [U,V,D,E (grids), beta, c]."""
    U, V, D, E = G.unpack(z[:-2]); beta, c = z[-2], z[-1]
    momx, momy, cont, exner = residual_grid(G, P, k, beta, c, U, V, D, E)
    Rx = G.coef_even(momx); Ry = G.coef_odd(momy)
    Rc = G.coef_even(cont); Re = G.coef_even(exner)
    Ec = G.coef_even(E)
    Rc = Rc.at[0,0].set(jnp.mean(U*D) - 1.0)        # discharge  <UD> = 1
    Re = Re.at[0,0].set(Ec[0,0])                     # bed datum  <E> = 0
    N = G.N
    # amplitude/phase: E ~ A cos X sin(pi y/2) = -A cos X cos(pi s)
    extra = jnp.array([Ec[1,1] + A, Ec[N+1,1]])
    return jnp.concatenate([Rx.ravel(), Ry.ravel(), Rc.ravel(), Re.ravel(), extra])

def newton(z0, G, P, k, A, tol=1e-11, maxit=30, verbose=False):
    f = jax.jit(lambda z: residual(z, G, P, k, A))
    J = jax.jit(jax.jacfwd(lambda z: residual(z, G, P, k, A)))
    z = jnp.array(z0)
    for it in range(maxit):
        r = f(z); nr = float(jnp.max(jnp.abs(r)))
        if verbose: print(it, nr)
        if nr < tol: return np.array(z), nr, it
        dz = np.linalg.solve(np.array(J(z)), -np.array(r))
        z = z + dz
    raise RuntimeError("Newton did not converge, |r|=%g" % nr)

# ---------------- linear mode for initial guesses
def linear_mode(P, k, beta):
    G0 = Gdrag(P)
    ex = P.th0-P.thc0+P.mu*P.S0; Phi0 = 8*ex**1.5; Phim = 1.5/ex; r1 = P.r/np.sqrt(P.th0); Pp = np.pi/2
    f = 1/P.Fr2; x = P.C0*beta
    Mm = np.array([[1j*k+2*x,0,1j*k*f+x*(G0-1)],[0,1j*k+x,Pp*f],[1j*k,-Pp,1j*k]],complex)
    u,v,d = np.linalg.solve(Mm, -np.array([1j*k*f,Pp*f,0],complex))
    return u, v, d

def initial_guess(G, P, k, beta, c, A):
    u, v, d = linear_mode(P, k, beta)
    X = G.X[:,None]; s = G.s[None,:]
    ph = np.exp(1j*X)
    sinPy = -np.cos(np.pi*s); cosPy = np.sin(np.pi*s)
    U = 1 + A*np.real(u*ph)*sinPy
    V = A*np.real(v*ph)*cosPy
    D = 1 + A*np.real(d*ph)*sinPy
    E = A*np.real(ph)*sinPy
    return np.concatenate([U.ravel(), V.ravel(), D.ravel(), E.ravel(), [beta, c]])
