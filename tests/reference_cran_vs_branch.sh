#!/bin/sh
# Fit the reference settings with CRAN 0.1.0 and with the current source,
# then compare. Run from the package root. Libraries are throwaway ($TMPDIR).
set -e
export TZ=America/New_York
WORK="${TMPDIR:-/tmp}/spexvb_versions"
mkdir -p "$WORK/lib_cran" "$WORK/lib_branch" "$WORK/build"
curl -sL -o "$WORK/spexvb_0.1.0.tar.gz" https://cran.r-project.org/src/contrib/spexvb_0.1.0.tar.gz
md5sum "$WORK/spexvb_0.1.0.tar.gz"
R CMD INSTALL --library="$WORK/lib_cran" "$WORK/spexvb_0.1.0.tar.gz" > "$WORK/install_cran.log" 2>&1
(cd "$WORK/build" && R CMD build --no-build-vignettes "$OLDPWD" > "$WORK/build.log" 2>&1)
R CMD INSTALL --library="$WORK/lib_branch" "$WORK"/build/spexvb_*.tar.gz > "$WORK/install_branch.log" 2>&1
Rscript tests/reference_fits.R save "$WORK/lib_cran" tests/reference_cran_v0.1.0.rds
Rscript tests/reference_fits.R save "$WORK/lib_branch" tests/reference_branch_$(git rev-parse --short HEAD).rds
Rscript tests/reference_compare_versions.R tests/reference_cran_v0.1.0.rds \
  tests/reference_branch_$(git rev-parse --short HEAD).rds \
  tests/reference_cran_vs_branch.csv
