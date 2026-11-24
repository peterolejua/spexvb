## timing_benchmark.R: median run times, for before/after comparisons.
##
## Run from the package root:
##   Rscript tests/timing_benchmark.R <label> [library]
##
## Writes tests/timing_<label>.rds. If tests/timing_baseline.rds exists and
## <label> is not "baseline", it prints time(baseline) / time(<label>) for
## every row, so a value above 1 is a speedup.
##
## The three C++ loops are timed directly, with the initial values computed
## once, so that the glmnet fits do not hide a change in the loop. The
## exported functions are timed as the user calls them.

arguments <- commandArgs(trailingOnly = TRUE)
stopifnot(length(arguments) >= 1)
label <- arguments[[1]]
if (length(arguments) >= 2) {
  .libPaths(c(normalizePath(arguments[[2]]), .libPaths()))
}
suppressPackageStartupMessages(library(spexvb))
foreach::registerDoSEQ()

repetitions <- 5
# TIMING_ONLY=linear or TIMING_ONLY=logistic times one family only.
only <- Sys.getenv("TIMING_ONLY", "")

median_seconds <- function(expression_to_time) {
  expression_quoted <- substitute(expression_to_time)
  environment_of_call <- parent.frame()
  elapsed <- numeric(repetitions)
  for (repetition in seq_len(repetitions)) {
    elapsed[repetition] <-
      system.time(eval(expression_quoted, environment_of_call))[["elapsed"]]
  }
  c(median = median(elapsed), min = min(elapsed))
}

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
  small_p    = list(n = 100, p = 20,    s = 3,  beta_size = 2, rho = 0,   seed = 101),
  low_dim    = list(n = 500, p = 200,   s = 10, beta_size = 2, rho = 0,   seed = 202),
  sparse     = list(n = 200, p = 500,   s = 5,  beta_size = 3, rho = 0,   seed = 303),
  correlated = list(n = 200, p = 1000,  s = 20, beta_size = 1, rho = 0.8, seed = 505),
  large_p    = list(n = 300, p = 5000,  s = 20, beta_size = 1, rho = 0,   seed = 606),
  huge_p     = list(n = 400, p = 20000, s = 20, beta_size = 1, rho = 0.5, seed = 707)
)

logistic_settings <- list(
  small_p = list(n = 200, p = 20,    s = 3, beta_size = 2, seed = 111),
  mid_p   = list(n = 200, p = 500,   s = 5, beta_size = 2, seed = 222),
  large_p = list(n = 300, p = 2000,  s = 5, beta_size = 2, seed = 333),
  huge_p  = list(n = 400, p = 10000, s = 5, beta_size = 2, seed = 444)
)

# TIMING_WHAT is a regular expression; only the matching measurements run.
what_pattern <- Sys.getenv("TIMING_WHAT", "")
wanted <- function(what) what_pattern == "" || grepl(what_pattern, what)

rows <- list()
add_row <- function(what, setting, seconds, iterations = NA_real_) {
  rows[[length(rows) + 1]] <<- data.frame(
    what = what, setting = setting, seconds = seconds[["median"]],
    min_seconds = seconds[["min"]], iterations = iterations
  )
}

for (name in if (only == "logistic") character(0) else names(linear_settings)) {
  message("linear: ", name)
  data <- do.call(simulate_linear, linear_settings[[name]])
  X <- data$X
  Y <- data$Y
  X_means <- colMeans(X)
  X_cs <- scale(X, center = X_means, scale = sqrt(colMeans(X^2) - X_means^2))
  Y_c <- Y - mean(Y)
  initials <- get.initials(X_cs, Y_c)

  if (wanted("loop: spexvb")) {
    seconds <- median_seconds(
      fit <- spexvb:::fit_linear_alpha_remap(
        X_cs, Y_c, initials$mu_0, initials$omega_0, initials$c_pi_0,
        initials$d_pi_0, 1, 1000, 400, initials$tau_e, initials$update_order,
        1000, 1e-5
      )
    )
    add_row("loop: spexvb", name, seconds, fit$iterations)
  }

  if (wanted("loop: hspvb")) {
    seconds <- median_seconds(
      fit <- spexvb:::fit_linear_gamma_hierarchy(
        X_cs, Y_c, initials$mu_0, initials$omega_0, initials$c_pi_0,
        initials$d_pi_0, 0.1, 1, initials$tau_e, initials$update_order,
        1000, 1e-5
      )
    )
    add_row("loop: hspvb", name, seconds, fit$iterations)
  }

  if (wanted("spexvb()")) {
    seconds <- median_seconds(fit <- spexvb(X, Y))
    add_row("spexvb()", name, seconds, fit$iterations)
  }
  if (wanted("hspvb()")) {
    seconds <- median_seconds(fit <- hspvb(X, Y))
    add_row("hspvb()", name, seconds, fit$iterations)
  }

  if (wanted("spexvb(), initial values given")) {
    seconds <- median_seconds(fit <- spexvb(
      X, Y, mu_0 = initials$mu_0, omega_0 = initials$omega_0,
      c_pi_0 = initials$c_pi_0, d_pi_0 = initials$d_pi_0,
      tau_e = initials$tau_e, update_order = initials$update_order
    ))
    add_row("spexvb(), initial values given", name, seconds, fit$iterations)
  }

  if (name %in% c("small_p", "sparse", "large_p")) {
    if (wanted("cv.spexvb.fit()")) {
      seconds <- median_seconds(
        fit <- cv.spexvb.fit(k = 5, X = X, Y = Y, verbose = FALSE,
                             parallel = FALSE)
      )
      add_row("cv.spexvb.fit()", name, seconds, fit$iterations)
    }
    if (wanted("cv.spexvb()")) {
      seconds <- median_seconds(
        cv.spexvb(k = 5, X = X, Y = Y, verbose = FALSE, parallel = FALSE)
      )
      add_row("cv.spexvb()", name, seconds)
    }
  }
}

for (name in if (only == "linear") character(0) else names(logistic_settings)) {
  message("logistic: ", name)
  data <- do.call(simulate_logistic, logistic_settings[[name]])
  X <- data$X
  Y <- data$Y
  initials <- get.initials.logistic(X, Y)
  X_full <- cbind(1, X)

  if (wanted("loop: logistic")) {
    seconds <- median_seconds(
      fit <- spexvb:::fit_logistic_alpha_remap(
        X_full, Y, initials$mu_0, initials$omega_0, initials$c_pi_0,
        initials$d_pi_0, initials$update_order, 1, 10, 1, 300, 1e-4
      )
    )
    add_row("loop: logistic", name, seconds, fit$iterations)
  }

  if (wanted("spexvb.logistic()")) {
    seconds <- median_seconds(fit <- suppressMessages(spexvb.logistic(X, Y)))
    add_row("spexvb.logistic()", name, seconds, fit$iterations)
  }
}

timing <- do.call(rbind, rows)
if (Sys.getenv("TIMING_QUIET", "") != "") {
  saveRDS(timing, file.path("tests", sprintf("timing_%s.rds", label)))
  quit(status = 0)
}
attr(timing, "package_version") <- as.character(packageVersion("spexvb"))
attr(timing, "date") <- Sys.time()
attr(timing, "repetitions") <- repetitions
saveRDS(timing, file.path("tests", sprintf("timing_%s.rds", label)))

options(width = 160)
baseline_file <- file.path("tests", "timing_baseline.rds")
if (label != "baseline" && file.exists(baseline_file)) {
  baseline <- readRDS(baseline_file)
  rows_in_baseline <- match(paste(timing$what, timing$setting),
                            paste(baseline$what, baseline$setting))
  stopifnot(!anyNA(rows_in_baseline))
  baseline <- baseline[rows_in_baseline, ]
  timing$baseline_seconds <- baseline$seconds
  timing$speedup <- round(baseline$seconds / timing$seconds, 2)
  timing$same_iterations <- mapply(identical, baseline$iterations,
                                   timing$iterations)
}
timing$seconds <- signif(timing$seconds, 3)
print(timing[order(timing$what), ], row.names = FALSE)
