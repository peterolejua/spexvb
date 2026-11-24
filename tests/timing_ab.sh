#!/bin/sh
# A/B timing that is robust to other load on the machine: the installed
# 0.1.0.9001 package ("base") and the working tree ("candidate") are timed in
# alternation for several rounds, and each row keeps its fastest time.
# Run from the package root:
#   TIMING_WHAT='<regex>' sh tests/timing_ab.sh <label> <rounds> [base library]
set -u
label="$1"
rounds="$2"
base_library="${3:-}"
library_dir="${TMPDIR:-/tmp}/spexvb_candidate_${label}"
rm -rf "$library_dir"
mkdir -p "$library_dir"
R CMD INSTALL --preclean --no-docs --library="$library_dir" . > "$library_dir/install.log" 2>&1 \
  || { tail -30 "$library_dir/install.log"; echo "INSTALL FAILED"; exit 1; }
if [ -z "${SKIP_COMPARE:-}" ]; then echo "== reference comparison ($label) =="
Rscript tests/reference_fits.R compare "$library_dir" 2>&1 | tail -3; fi
round=1
while [ "$round" -le "$rounds" ]; do
  TIMING_QUIET=1 Rscript tests/timing_benchmark.R "ab_${label}_base_${round}" $base_library > /dev/null 2>&1
  TIMING_QUIET=1 Rscript tests/timing_benchmark.R "ab_${label}_candidate_${round}" "$library_dir" > /dev/null 2>&1
  round=$((round + 1))
done
Rscript tests/timing_ab_summary.R "$label" 2>&1 | grep -v -e timedatectl -e "system scope" -e "running command" -e "^Warning"
