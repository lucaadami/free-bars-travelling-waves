#!/usr/bin/env bash
# Light version of collect.sh for the long-domain runs (series B only).
# Keeps: inputs, logs, max-mode history, the spectra restricted to the modes used in the analysis
# (i <= 40, j <= 2), and only the LAST map of bed (e) and depth (d). Typically a few MB in total.
cd "$(dirname "$0")"
out=light; rm -rf "$out"; mkdir -p "$out"
for d in cases/B/*/; do
  o="$out/$d"; mkdir -p "$o"
  cp "$d"/{input.txt,log,ctrl.txt,res_max_ampl.txt,res_interm_t.txt} "$o" 2>/dev/null
  [ -f "$d/res_interm.txt" ] && awk '/%time=/ || NF<4 {print; next} ($3+0)<=40 && ($4+0)<=2' "$d/res_interm.txt" > "$o/res_interm.txt"
  for m in e d; do
    f="$d/res_map_$m.txt"
    [ -f "$f" ] && awk -v n="$(grep -n '%time=' "$f" | tail -1 | cut -d: -f1)" 'NR>=n' "$f" > "$o/res_map_$m.txt"
  done
done
tar czf weber_check_light.tar.gz -C "$out" cases
rm -rf "$out"
ls -lh weber_check_light.tar.gz
