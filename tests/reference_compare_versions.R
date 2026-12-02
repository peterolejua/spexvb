## reference_compare_versions.R: compare the fits of two package versions.
##
##   Rscript tests/reference_compare_versions.R <old.rds> <new.rds> <out.csv>
##
## Both files come from "Rscript tests/reference_fits.R save <library> <file>",
## so the two versions were fitted to the same seeded data. For every fit the
## script reports the largest absolute difference of each output element that
## both versions return, and the iteration counts.

arguments <- commandArgs(trailingOnly = TRUE)
stopifnot(length(arguments) == 3)
old <- readRDS(arguments[[1]])
new <- readRDS(arguments[[2]])
stopifnot(identical(names(old$fits), names(new$fits)))

elements <- c("beta", "mu", "omega", "sigma", "alpha", "tau_b", "tau_e",
              "mu_0", "omega_0", "c_pi_0", "d_pi_0", "tau_alpha", "CVE")

largest_difference <- function(a, b) {
  if (is.null(a) || is.null(b)) return(NA_real_)
  if (!is.numeric(a) || !is.numeric(b) || length(a) != length(b)) return(Inf)
  if (length(a) == 0) return(0)
  if (!identical(is.na(as.numeric(a)), is.na(as.numeric(b)))) return(Inf)
  finite <- is.finite(a) & is.finite(b)
  if (!any(finite)) return(0)
  max(abs(as.numeric(a)[finite] - as.numeric(b)[finite]))
}

rows <- lapply(names(old$fits), function(name) {
  a <- old$fits[[name]]
  b <- new$fits[[name]]
  differences <- vapply(elements, function(e) largest_difference(a[[e]], b[[e]]),
                        numeric(1))
  data.frame(
    fit = name,
    iterations_old = if (is.null(a$iterations)) NA else a$iterations,
    iterations_new = if (is.null(b$iterations)) NA else b$iterations,
    converged_old = if (is.null(a$converged)) NA else a$converged,
    converged_new = if (is.null(b$converged)) NA else b$converged,
    largest_beta = if (is.null(b$beta)) NA else max(abs(b$beta), na.rm = TRUE),
    t(differences),
    only_old = paste(setdiff(names(a), names(b)), collapse = " "),
    only_new = paste(setdiff(names(b), names(a)), collapse = " ")
  )
})
comparison <- do.call(rbind, rows)
comparison$max_diff <- apply(comparison[, elements], 1, max, na.rm = TRUE)
attr(comparison, "versions") <- c(old = old$package_version,
                                  new = new$package_version)
write.csv(comparison, arguments[[3]], row.names = FALSE)

message(sprintf("old: %s (%s), new: %s (%s)", old$package_version,
                old$git_commit, new$package_version, new$git_commit))
options(width = 250)
print(comparison[, c("fit", "iterations_old", "iterations_new", "largest_beta",
                     "beta", "mu", "omega", "alpha", "tau_e", "max_diff")],
      row.names = FALSE, digits = 3)
message(sprintf("%d fits; %d with a difference above 1e-8; %d with different iteration counts",
                nrow(comparison), sum(comparison$max_diff > 1e-8),
                sum(comparison$iterations_old != comparison$iterations_new,
                    na.rm = TRUE)))
