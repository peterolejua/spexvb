#!/bin/sh
# Build the working tree into a throwaway library, compare it with the
# reference, and time it against tests/timing_baseline.rds.
# Run from the package root:  sh tests/timing_check_candidate.sh <label>
set -u
label="$1"
library_dir="${TMPDIR:-/tmp}/spexvb_candidate_${label}"
rm -rf "$library_dir"
mkdir -p "$library_dir"
R CMD INSTALL --preclean --no-docs --library="$library_dir" . > "$library_dir/install.log" 2>&1 \
  || { tail -30 "$library_dir/install.log"; echo "INSTALL FAILED"; exit 1; }
echo "== reference comparison ($label) =="
Rscript tests/reference_fits.R compare "$library_dir" 2>&1 | tail -12
echo "== timing ($label) =="
Rscript tests/timing_benchmark.R "$label" "$library_dir" 2>&1 \
  | grep -v -e timedatectl -e "system scope" -e "running command" | tail -45
