# Growth and decay of sidebands in long-domain runs

Data and script of §7.6 and figure 11 of the paper.

- `runs/<case>_s<seed>/input.txt`: input of the published code (`weber_check/src/`, unchanged equations); the lines give θ₀, d_s0, β,
  k_f, the transverse-slope coefficient, N_x, N_y, Δt, the amplitude of the initial noise, the seed, the final and the output time.
- `runs/<case>_s<seed>/modes_m1.txt.gz`: columns t, n, Re, Im of the bed-elevation coefficients of the modes (n,1), n ≤ 20.
- `predictions.csv`: Floquet–Bloch eigenvalues of the travelling waves with n bars at each admissible ν = j/n
  (`scripts/discrete_bloch.py`, N = 16, M = 12), in the present scaling. Rates of the code are 1.5 times larger.
- `sideband_rates.py`: applies one saturation criterion to all runs and writes `sideband_rates.csv`. An optional argument changes the
  amplitude threshold (default 1/3).

The histories stop at the time reached on 29 December 2026 (t = 4.2–9.5 × 10⁴). Run A1_s1 does not meet the criterion, because
several modes keep comparable amplitudes, and does not enter the figure. Two further runs at super-resonant β were made; their bars
are partially transporting, so the travelling-wave family gives no prediction, and they are not included.
