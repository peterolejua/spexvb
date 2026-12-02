## reference_fits.R: seeded reference outputs for every exported function.
##
## Run from the package root:
##   Rscript tests/reference_fits.R save               # write the reference
##   Rscript tests/reference_fits.R compare            # installed package
##   Rscript tests/reference_fits.R compare <library>  # package in <library>
##   Rscript tests/reference_fits.R save <library> <file>  # other version, own file
##
## "compare" refits everything and checks each output element against the
## reference with all.equal(tolerance = 1e-8), and requires identical
## iteration counts and convergence flags. It exits with status 1 on any
## difference.

arguments <- commandArgs(trailingOnly = TRUE)
mode <- if (length(arguments) >= 1) arguments[[1]] else "compare"
if (length(arguments) >= 2) {
  .libPaths(c(normalizePath(arguments[[2]]), .libPaths()))
}
stopifnot(mode %in% c("save", "compare"))

suppressPackageStartupMessages(library(spexvb))
# A sequential backend makes cv.glmnet(parallel = TRUE) and %dopar%
# deterministic and silent.
foreach::registerDoSEQ()

reference_file <- if (length(arguments) >= 3) {
  arguments[[3]]
} else {
  file.path("tests", "reference_v0.1.0.9001.rds")
}
tolerance <- 1e-8

simulate_linear <- function(n, p, s, beta_size, rho, seed) {
  set.seed(seed)
  X <- matrix(rnorm(n * p), n, p)
  if (rho > 0) {
    for (j in 2:p) {
      X[, j] <- rho * X[, j - 1] + sqrt(1 - rho^2) * X[, j]
    }
  }
  beta_true <- numeric(p)
  beta_true[round(seq(1, p, length.out = s))] <- beta_size
  Y <- as.numeric(X %*% beta_true) + rnorm(n)
  list(X = X, Y = Y)
}

simulate_logistic <- function(n, p, s, beta_size, seed) {
  set.seed(seed)
  X <- matrix(rnorm(n * p), n, p)
  beta_true <- numeric(p)
  beta_true[seq_len(s)] <- beta_size
  Y <- rbinom(n, 1, plogis(as.numeric(X %*% beta_true)))
  list(X = X, Y = Y)
}

linear_settings <- list(
  small_p    = list(n = 100, p = 20,    s = 3,  beta_size = 2,   rho = 0,   seed = 101),
  low_dim    = list(n = 500, p = 200,   s = 10, beta_size = 2,   rho = 0,   seed = 202),
  sparse     = list(n = 200, p = 500,   s = 5,  beta_size = 3,   rho = 0,   seed = 303),
  dense      = list(n = 150, p = 600,   s = 60, beta_size = 0.5, rho = 0,   seed = 404),
  correlated = list(n = 200, p = 1000,  s = 20, beta_size = 1,   rho = 0.8, seed = 505),
  large_p    = list(n = 300, p = 5000,  s = 20, beta_size = 1,   rho = 0,   seed = 606),
  huge_p     = list(n = 400, p = 20000, s = 20, beta_size = 1,   rho = 0.5, seed = 707)
)

logistic_settings <- list(
  small_p = list(n = 200, p = 20,    s = 3, beta_size = 2, seed = 111),
  mid_p   = list(n = 200, p = 500,   s = 5, beta_size = 2, seed = 222),
  large_p = list(n = 300, p = 2000,  s = 5, beta_size = 2, seed = 333),
  huge_p  = list(n = 400, p = 10000, s = 5, beta_size = 2, seed = 444)
)

cv_settings <- c("small_p", "sparse", "large_p")

fits <- list()

for (name in names(linear_settings)) {
  message("linear: ", name)
  data <- do.call(simulate_linear, linear_settings[[name]])
  X <- data$X
  Y <- data$Y

  fits[[paste0("get.initials/", name)]] <- get.initials(X, Y)
  fits[[paste0("spexvb/", name)]] <- spexvb(X, Y)
  fits[[paste0("hspvb/", name)]] <- hspvb(X, Y)
  fits[[paste0("spexvb_tau_alpha_0/", name)]] <- spexvb(X, Y, tau_alpha = 0)

  if (name %in% c("small_p", "sparse", "correlated")) {
    fits[[paste0("spexvb_raw/", name)]] <-
      spexvb(X, Y, standardize = FALSE, intercept = FALSE)
    fits[[paste0("hspvb_raw/", name)]] <-
      hspvb(X, Y, standardize = FALSE, intercept = FALSE)
    fits[[paste0("spexvb_no_intercept/", name)]] <-
      spexvb(X, Y, standardize = TRUE, intercept = FALSE)
    fits[[paste0("spexvb_known_tau_e/", name)]] <- spexvb(X, Y, tau_e = 2)
    fits[[paste0("spexvb_max_iter_5/", name)]] <- spexvb(X, Y, max_iter = 5)
    fits[[paste0("spexvb_tau_b_1/", name)]] <-
      spexvb(X, Y, tau_b = 1, tau_alpha = 10)
    p <- ncol(X)
    fits[[paste0("spexvb_given_initials/", name)]] <- spexvb(
      X, Y,
      mu_0 = rep(0.1, p), omega_0 = rep(0.5, p),
      c_pi_0 = 2, d_pi_0 = p - 2, tau_e = 1, update_order = (p:1) - 1
    )
    fits[[paste0("hspvb_given_initials/", name)]] <- hspvb(
      X, Y,
      mu_0 = rep(0.1, p), omega_0 = rep(0.5, p),
      c_pi_0 = 2, d_pi_0 = p - 2, tau_e = 1, update_order = (p:1) - 1,
      a_prior_tau_b = 1, b_prior_tau_b = 0.01
    )
  }

  if (name %in% cv_settings) {
    message("cv: ", name)
    fits[[paste0("cv.spexvb/", name)]] <-
      cv.spexvb(k = 5, X = X, Y = Y, verbose = FALSE, parallel = FALSE)
    fits[[paste0("cv.spexvb_dopar/", name)]] <-
      cv.spexvb(k = 3, X = X, Y = Y, tau_alpha = c(0, 1e3, 1e5),
                verbose = FALSE, parallel = TRUE)
    fits[[paste0("cv.spexvb.fit/", name)]] <-
      cv.spexvb.fit(k = 5, X = X, Y = Y, verbose = FALSE, parallel = FALSE)
  }
}

for (name in names(logistic_settings)) {
  message("logistic: ", name)
  data <- do.call(simulate_logistic, logistic_settings[[name]])
  X <- data$X
  Y <- data$Y

  fits[[paste0("get.initials.logistic/", name)]] <- get.initials.logistic(X, Y)
  fits[[paste0("spexvb.logistic/", name)]] <-
    suppressMessages(spexvb.logistic(X, Y))
  fits[[paste0("spexvb.logistic_tau_b_4/", name)]] <-
    suppressMessages(spexvb.logistic(X, Y, tau_b = 4, tau_alpha = 100))
}

iteration_counts <- vapply(
  fits,
  function(fit) if (is.null(fit$iterations)) NA_real_ else fit$iterations,
  numeric(1)
)

if (mode == "save") {
  reference <- list(
    fits = fits,
    iteration_counts = iteration_counts,
    package_version = as.character(packageVersion("spexvb")),
    git_commit = system("git rev-parse HEAD", intern = TRUE),
    date = Sys.time(),
    session_info = sessionInfo(),
    blas = extSoftVersion()[["BLAS"]],
    linear_settings = linear_settings,
    logistic_settings = logistic_settings
  )
  saveRDS(reference, reference_file)
  message(sprintf("Saved %d fits to %s", length(fits), reference_file))
  print(iteration_counts)
} else {
  reference <- readRDS(reference_file)
  stopifnot(identical(names(reference$fits), names(fits)))

  largest_difference <- function(old, new) {
    if (is.list(old)) {
      return(max(0, unlist(Map(largest_difference, old, new[names(old)]))))
    }
    if (!is.numeric(old) || length(old) != length(new)) return(0)
    finite <- is.finite(old) & is.finite(new)
    if (!any(finite)) return(0)
    max(abs(as.numeric(old)[finite] - as.numeric(new)[finite]))
  }

  comparison <- data.frame(
    fit = names(fits),
    equal = NA,
    same_iterations = NA,
    same_converged = NA,
    max_abs_diff = NA_real_
  )
  for (index in seq_along(fits)) {
    old <- reference$fits[[index]]
    new <- fits[[index]]
    check <- all.equal(old, new, tolerance = tolerance)
    comparison$equal[index] <- isTRUE(check)
    comparison$same_iterations[index] <-
      identical(old$iterations, new$iterations)
    comparison$same_converged[index] <-
      identical(old$converged, new$converged)
    comparison$max_abs_diff[index] <- largest_difference(old, new)
    if (!isTRUE(check)) {
      message(names(fits)[index], ": ", paste(check, collapse = "; "))
    }
  }
  failed <- !(comparison$equal & comparison$same_iterations &
                comparison$same_converged)
  print(comparison[failed, ], row.names = FALSE)
  message(sprintf(
    "%d fits compared, %d failed, largest absolute difference %.3g",
    nrow(comparison), sum(failed), max(comparison$max_abs_diff)
  ))
  if (any(failed)) quit(status = 1)
  message("REFERENCE CHECK PASSED")
}
