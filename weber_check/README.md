# Runs of the SpectralBars code of Weber et al. (2026)

This folder reproduces §7.5 and table 6 of the paper. It runs the published Fortran code of Weber et al.
(Zenodo, doi:10.5281/zenodo.18935289; MIT licence, see `src/LICENSE_SpectralBars.txt`) for the eight fully
developed states of their table 3, in two series:

- **A, single-wavelength domains** (`cases/A/`, 8 cases). The domain length is 2π/k_dom. The run starts from the
  single mode (1,1) with amplitude 0.01 and evolves to a steadily migrating state. Celerity and bed relief are
  compared with the travelling waves of the paper. N_x = 64, N_y = 16, Δt = 0.005.
- **B, long domains** (`cases/B/`, 9 cases). The fundamental wavenumber is k_f = 0.053 (L = 8L_c with k_c = 0.424),
  or 0.049 at θ₀ = 0.10. The case β = 18 is run with both values. The run starts from a random perturbation of
  amplitude 10⁻⁴, and the selected mode is compared with the rule of §7.4. N_x = 512, N_y = 16.

## Time step in series B

With Δt = 0.005, three of the nine B runs stopped during the growth phase, at t = 0.8–1.9 × 10⁴: two with
`Warning: depth < 0` and one with NaN. These three runs were repeated with Δt = 0.003, and the `input.txt` files
in `cases/B/` give the time step actually used.

- θ₀ = 0.18 with β = 14, and β = 18 with k_f = 0.053, then ran past that point.
- β = 18 with k_f = 0.049 stopped again at t ≈ 1.9 × 10⁴ and is reported as undecided.

The other runs used Δt = 0.005. They were stopped at t = 1.37–1.39 × 10⁵, or 5.6–5.7 × 10⁴ for the Δt = 0.003
runs. By then the selected mode had saturated.

## Use

```bash
make                    # builds ./spectralbars with gfortran and OpenMP
./run_all.sh 1 A        # series A, one thread per case, all cases in parallel
./run_all.sh 1 B        # series B
./progress.sh           # last output time and dominant mode of each case
./collect_light.sh      # packs the outputs needed for the analysis (inputs, logs, spectra, last maps)
python3 analyze_weber_runs.py results      # analysis of the stored outputs
```

On one core, a step of series B takes about 3.5 ms. A B run therefore takes 1–4 days, depending on the machine.
Outputs are written while the run proceeds, so partial results can be analysed.

## Changes to the published code (in `src/` only)

1. `rng.f90`, `input_output.f90`: the Intel library calls (`use ifport`, `seed`, `random(0)`) are replaced by the
   standard `random_seed` and `random_number`, so that the code compiles with gfortran. The random sequence
   therefore differs from that of Weber et al. It is used only for the initial perturbation of series B.
2. `params.f90`: optional morphological acceleration factor that multiplies q₀ (environment variable `MORPHFAC`,
   default 1). All runs used 1, except the sensitivity check in `results/morphfac_dt_checks.csv`.
3. `input_output.f90`: physical-space maps (`res_map_*.txt`) are written only every `MAPEVERY` outputs
   (environment variable, default 10). Spectra (`res_interm.txt`) are written at every output.

The equations, closures and coefficients are those of the published code. This includes the Exner coefficient
q₀ with p = 0.4 in place of 1 − p, which multiplies all morphological rates by 1.5 relative to the scaling stated
in Weber et al. (2026) (§7.1 of the paper).

## Stored results (`results/`)

- `cases/A/*`, `cases/B/*`: inputs, logs, history of the largest mode, spectra and the last bed and depth maps.
  The spectra are restricted to the modes used in the analysis: i ≤ 4 in A, i ≤ 12 and j = 1 in B.
- `analysis_A.csv`: celerity (phase of the fundamental over the last fifth of each run, divided by 1.5) and bed
  relief, compared with the travelling waves in `../data/weber_comparison.csv` and `../data/weber_hires.csv`.
- `analysis_B.csv`: dominant mode at the end of each run and the selected wavenumber n k_f.
- `morphfac_dt_checks.csv`: sensitivity of the single-wavelength state at (θ₀, β) = (0.2, 14) to the morphological
  factor and to Δt, and Δt check of the long-domain run.

`plot_weber_modes.py` draws figure 10 of the paper from `results/`.
