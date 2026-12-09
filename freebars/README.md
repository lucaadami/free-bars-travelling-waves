# freebars — travelling-wave solver for free alternate bars

Python 3 + JAX (exact derivatives) + NumPy/SciPy. Formulation: dimensionless depth-averaged shallow-water–Exner
equations with depth-dependent drag, quasi-steady flow, steady travelling waves in the frame moving with celerity c
(§2 and appendix A of the paper).

## Modules
- `core.py`: parameters, Fourier (X) × cosine/sine (y) grid, pseudospectral collocation residual, and Newton solver
  with imposed amplitude A. The unknowns are the fields U, V, D, E, β and c; the constraints are ⟨UD⟩ = 1,
  ⟨E⟩ = 0 and the phase. Cosines are used for U, D, E and sines for V, so that V = 0 and q_sy = 0 at the banks
  are satisfied exactly.
- `dealiased.py`: the same formulation in de-aliased Galerkin form (3/2 rule), used for A ≥ 0.4.
- `diag.py`: diagnostics.
  - D_min and Θ_min = min(θ − θ_c), on a 4× finer grid by spectral interpolation.
  - Celerity from the exact Exner identity and its split into c_x and c_y.
  - The identity ⟨∇E·q_s⟩ = 0 and the harmonic indices.
- `bloch.py`: Floquet–Bloch spectrum. The perturbation is w(X, y) e^{iνX+λt}; the quasi-steady hydrodynamic block is
  eliminated by a Schur complement, and the eigenvalues of the reduced bed problem are computed.
- `linear.py`: linear dispersion relation, neutral curve and critical point.
- `tools.py`: fast Newton and continuation helpers.

## Minimal use
```python
import jax; jax.config.update("jax_enable_x64", True)
import freebars.core as fc, freebars.dealiased as fda, freebars.tools as ft, freebars.linear as fl
P = fc.Params()                               # reference parameters of the paper
bc, kc, cc = fl.critical(P)                   # critical point of the full model
G = fda.GridDA(16, 16)
fn = ft.FastNewton(G, P, kc)
z, *_ = fn.solve(fc.initial_guess(G, P, kc, bc, cc, 0.05), 0.05)   # travelling wave with A = 0.05
beta, c = z[-2], z[-1]
```
`scripts/weber_cmp.py` shows continuation in A and secant iteration on β(A).

## Known limits
- For A ≳ 0.4 the solution develops a steep longitudinal front. Convergence in N then becomes algebraic (~1/N):
  N ≥ 40 is needed for 3–4 digits in β, and this is not enough for D_min and Θ_min (appendix I of the paper).
- D_φ (the ν → 0 limit) at A = 0.5 does not converge in N; the spectrum at ν ≥ 0.05 does.
