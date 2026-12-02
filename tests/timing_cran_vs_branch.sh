#!/bin/sh
# Run times of CRAN 0.1.0 ("base") against the branch ("candidate"). The two
# libraries are the ones installed by tests/reference_cran_vs_branch.sh. The
# versions are timed in alternation for several rounds, and each row keeps
# its fastest time (tests/timing_ab_summary.R).
# Run from the package root:
#   sh tests/timing_cran_vs_branch.sh [rounds]
set -eu
rounds="${1:-3}"
versions_dir="${TMPDIR:-/tmp}/spexvb_versions"
label="cran_vs_branch"
round=1
while [ "$round" -le "$rounds" ]; do
  TIMING_QUIET=1 Rscript tests/timing_benchmark.R "ab_${label}_base_${round}" "$versions_dir/lib_cran" > /dev/null 2>&1
  TIMING_QUIET=1 Rscript tests/timing_benchmark.R "ab_${label}_candidate_${round}" "$versions_dir/lib_branch" > /dev/null 2>&1
  round=$((round + 1))
done
Rscript -e 'for (l in commandArgs(TRUE)) cat(l, as.character(packageVersion("spexvb", lib.loc = l)), "\n"); cat(R.version.string, "\n", extSoftVersion()[["BLAS"]], "\n"); print(Sys.time())' "$versions_dir/lib_cran" "$versions_dir/lib_branch"
Rscript tests/timing_ab_summary.R "$label" 2>&1 | grep -v -e timedatectl -e "system scope" -e "running command" -e "^Warning"
