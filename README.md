# Free bars as fully nonlinear travelling waves

Code and data for

> L. Adami, *Migration and wavelength stability of finite-amplitude free bars in straight channels*,
> submitted to the Journal of Fluid Mechanics.

Release v1.1 accompanies this manuscript. Release v1.0 accompanied an earlier version, withdrawn before review,
with a different title and a different interpretation of the celerity (relative to the critical state rather than to
linear theory at the same aspect ratio); its data are all retained here.

The repository contains:

1. `freebars/`, a spectral solver for travelling-wave free alternate bars of the depth-averaged
   shallow-water–Exner equations;
2. the data behind the figures and tables of the paper;
3. the scripts that redraw all figures;
4. `weber_check/`, the runs of the published time-dependent code of Weber et al. (2026). The paper uses the
   single-wavelength runs (series A, §7.5). The long-domain runs (series B) are kept from release v1.0 but are not used in
   the paper;
5. `stability_check/`, the long-domain runs of the same code used in §7.6 to test the Floquet–Bloch growth rates.

## Installation

Python ≥ 3.11 with NumPy, SciPy, pandas, Matplotlib and JAX (CPU is enough):

```bash
pip install -e .          # installs the freebars package and its dependencies
```

The results were obtained with Python 3.13, NumPy 2.5, SciPy 1.18, pandas 3.0, Matplotlib 3.11 and JAX 0.12.
All computations are in double precision (`jax_enable_x64`).

The time-dependent runs in `weber_check/` also need `gfortran` with OpenMP (see `weber_check/README.md`).

## Redrawing the figures

From the repository root:

```bash
python figures/make_figures.py
```

The PDFs are written to `figures/`. File names follow the drafting order; the paper numbering is given below.

## Layout

| Folder / file | Content |
|---|---|
| `freebars/` | Solver: parameters and grids, residual and Newton solver (`core.py`), de-aliased Galerkin form (`dealiased.py`), diagnostics and celerity identities (`diag.py`), Floquet–Bloch spectrum (`bloch.py`), linear problem (`linear.py`), continuation helpers (`tools.py`). See `freebars/README.md`. |
| `scripts/` | Batch computations. `weber_cmp.py`: travelling waves at the states of Weber et al. (2026) and the celerity decomposition. `weber_hires.py`: the same at higher resolution. `band_theta.py`: short-wave Bloch edge k₊(A) at other Shields numbers. `hiN_run.py` and `hiM_run.py`: convergence of the high-amplitude states and of the partial-transport endpoint. `linear_model.py`: standalone linear dispersion relation. `fixed_beta_map.py`: finite-amplitude celerity correction at fixed k and β over the stable band. `fixed_beta_decomposition.py`: elongation/nonlinear decomposition of the slowdown of the simulated states (continuous and periodic references). `discrete_bloch.py`: Floquet–Bloch spectrum restricted to the perturbations admissible in a periodic domain. `chi2_split_survey.py`: linear/nonlinear split of χ₂ over the parameter survey. `linear_split.py`: streamwise/transverse split of the linear celerity and the Shields-stress phase. Run from the repository root, e.g. `python scripts/weber_cmp.py`. |
| `data/` | Results (CSV, NumPy). `fig_data/`: critical points, marginal curves, branch at k_c, endpoint, stored states, dense Bloch boundaries. `hiN/`: high-resolution states at A = 0.5 and endpoint convergence. `band_theta/`: k₊(A) for θ₀ = 0.10–0.20. Other files listed below. |
| `figures/` | `make_figures.py` and the figure PDFs as submitted. |
| `weber_check/` | The published SpectralBars code (MIT licence, with the changes listed in its README), case inputs, run and analysis scripts, and the trimmed outputs of the runs. |
| `stability_check/` | Sixteen long-domain runs (inputs and alternate-bar mode histories), Bloch predictions, measured sideband rates. See its README. |

## Where each result comes from

Paper numbering of the submitted version; figure file names in `figures/` follow the drafting order.

| Paper | Data | Produced by |
|---|---|---|
| Fig. 1, critical point, table 12 | `data/fig_data/marginal_curves.csv`, `critical_points.csv` | `freebars.linear`, `scripts/linear_model.py` |
| Fig. 2, table 1 | `data/fig_data/branch_kc_N16.csv`, `endpoint_N16.csv`; convergence in `data/branch_dealiased_convergence.csv` | `freebars.core` / `freebars.dealiased` continuation |
| Fig. 3 | `data/fig_data/sol_A*.npy`, `sol_ANT.npy` | stored travelling-wave states |
| Fig. 4 | `data/fig_data/branch_kc_N16.csv` | `freebars.diag` |
| Fig. 5, §6.3 (fixed-β correction) | `data/fig_data/branch_kc_N16.csv`, `data/fig_data/fixed_beta_map.csv`, `data/fixed_beta_residual_resolution.csv` | `scripts/fixed_beta_map.py` |
| Fig. 6, §6.3 (budget) | `data/fig_data/branch_kc_N16.csv`, `data/cxcy_fixed_beta_branch.csv`; identities in `data/celerity_identities.csv`; modal attribution in `data/chi2_modal_attribution.csv` | `freebars.diag`, `scripts/linear_split.py` |
| §6.1, §6.3, appendix F (χ₂ split) | `data/chi2_split_survey.csv` | `scripts/chi2_split_survey.py` |
| Figs. 7–8, tables 2–3 | `data/fig_data/bloch_boundaries_dense.csv`, `data/bloch_boundaries.csv`; Ginzburg–Landau limit in `data/gl_eckhaus_band.csv` | `freebars.bloch` |
| Fig. 10, table 4, §7.3 | `data/weber_comparison.csv`, `data/weber_hires.csv`, `data/fixed_beta_decomposition.csv`, `data/linear_cx_cy_phase.csv`, `data/weber_celerity_convention.csv` | `scripts/weber_cmp.py`, `scripts/weber_hires.py`, `scripts/fixed_beta_decomposition.py`, `scripts/linear_split.py` |
| Fig. 9, §7.3 (Shields-stress phase) | `data/shields_transfer_b14.csv`, `data/linear_cx_cy_phase.csv` | `scripts/linear_split.py` |
| Table 5 | `data/band_theta/kplus_all_theta.csv` | `scripts/band_theta.py` |
| Table 6, §7.5 | `weber_check/results/` (`analysis_A.csv`, `morphfac_dt_checks.csv`) | `weber_check/analyze_weber_runs.py` |
| Fig. 11, table 13, §7.6 | `stability_check/runs/`, `stability_check/predictions.csv`, `stability_check/sideband_rates.csv` | `scripts/discrete_bloch.py`, `scripts/kplus_channel.py` (k₊), `stability_check/sideband_rates.py`; table 13 in `stability_check/table_sidebands.csv` |
| Fig. 12, appendix F | `data/regime_map.csv` | `freebars` near-critical coefficients over the parameter survey |
| Tables 7–8 | `data/ls_series_coefficients.csv`, `data/cauchy_coeffs.npy`, `data/pade_vs_branch.csv` | high-order continuation |
| Fig. 13, table 10 | `data/hiN/` | `scripts/hiN_run.py`, `scripts/hiM_run.py` |
| Fig. 14, table 9 | values tabulated in `figures/make_figures.py` | see the note below |
| Table 11 | `data/whitham_check.csv` | `freebars.bloch` |

Also in `data/`: `nonlinear_coefficients_vs_k.csv` (μ₂, μ₄, χ₂, χ₄ at wavenumbers around k_c), used for the
modulation (Ginzburg–Landau) limit of the stable band.

**Note on figure 14 and table 9.** These values come from an independent dense-QZ check with a separate code and an
archived N = 14 base state. Recomputing the spectrum at A = 0.5 with `freebars.bloch` for N = 16, 24 and 32
(`data/bloch_A050_convergence.csv`) gives −1.30, −1.26 and −1.26 × 10⁻⁶ at ν = 0.05, the N = 14 row of table 9.

## Citation

See `CITATION.cff`. Each release of this repository is archived at Zenodo, which assigns it a DOI.

## Licence

Code: MIT (`LICENSE`). Data: CC BY 4.0 (`LICENSE-data`). The SpectralBars code in `weber_check/src/` keeps its own MIT
licence (`weber_check/src/LICENSE_SpectralBars.txt`, © 2026 F. Weber, M. Toffolon, M. Colombini, H. A. Dijkstra,
A. Siviglia).
