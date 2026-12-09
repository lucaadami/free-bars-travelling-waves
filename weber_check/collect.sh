#!/usr/bin/env bash
# Packs the small output files needed for the analysis (spectra time series, max-mode history, last maps, logs)
cd "$(dirname "$0")"
tar czf weber_check_results.tar.gz cases/*/*/{input.txt,res_interm.txt,res_interm_t.txt,res_max_ampl.txt,res_map_e.txt,res_map_d.txt,ctrl.txt,log}
ls -lh weber_check_results.tar.gz
