#!/usr/bin/env bash
# Shows, for each case, the last output time and the dominant mode (t, amplitude, i, j)
cd "$(dirname "$0")"
for d in cases/*/*/; do printf "%-32s %s\n" "$d" "$(tail -1 $d/res_max_ampl.txt 2>/dev/null)"; grep -l "depth < 0" $d/ctrl.txt 2>/dev/null | sed 's/^/   WARNING depth<2ds stop: /'; done
