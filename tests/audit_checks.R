## audit_checks.R: runs each suspected problem from the audit and prints what
## the installed package really does. Nothing here changes the package.
##
## Run from the package root:  Rscript tests/audit_checks.R [library]

arguments <- commandArgs(trailingOnly = TRUE)
if (length(arguments) >= 1) {
  .libPaths(c(normalizePath(arguments[[1]]), .libPaths()))
}
suppressPackageStartupMessages(library(spexvb))
foreach::registerDoSEQ()
options(width = 120, digits = 6)

report <- function(label, expression_to_run) {
  cat("\n---", label, "---\n")
  outcome <- tryCatch(
    withCallingHandlers(
      expression_to_run,
      warning = function(w) {
        cat("WARNING:", conditionMessage(w), "\n")
        invokeRestart("muffleWarning")
      }
    ),
    error = function(e) cat("ERROR:", conditionMessage(e), "\n")
  )
  invisible(outcome)
}

set.seed(1)
n <- 100
p <- 200
X <- matrix(rnorm(n * p), n, p)
Y <- as.numeric(X[, 1:3] %*% c(3, 3, 3)) + rnorm(n)
fit <- spexvb(X, Y)

report("A1 iterations: reported count versus sweeps really run", {
  cat("reported iterations:", fit$iterations, " converged:", fit$converged,
      " length(alpha_vec):", length(fit$alpha_vec), "\n")
  same_cap <- spexvb(X, Y, max_iter = fit$iterations)
  one_more <- spexvb(X, Y, max_iter = fit$iterations + 1)
  cat("max_iter = iterations     -> converged:", same_cap$converged,
      " iterations:", same_cap$iterations, "\n")
  cat("max_iter = iterations + 1 -> converged:", one_more$converged,
      " iterations:", one_more$iterations,
      " identical mu to full fit:", identical(one_more$mu, fit$mu), "\n")
})

report("A2 alpha: returned alpha versus the alpha of the last sweep", {
  capped <- spexvb(X, Y, max_iter = fit$iterations + 1)
  cat("fit$alpha:", format(fit$alpha, digits = 15), "\n")
  cat("alpha_vec of the run capped at iterations + 1 (not converged flag =",
      !capped$converged, "), last two:\n")
  print(utils::tail(capped$alpha_vec, 2), digits = 15)
})

report("A3 max_iter = 0", spexvb(X, Y, max_iter = 0))
report("A3 hspvb max_iter = 0", hspvb(X, Y, max_iter = 0))
report("A3 logistic max_iter = 0", {
  Y_binary <- rbinom(n, 1, plogis(2 * X[, 1]))
  out <- suppressMessages(spexvb.logistic(X, Y_binary, max_iter = 0))
  str(out[c("iterations", "converged", "alpha")])
})

report("A4 type of beta, mu, omega", {
  no_intercept <- spexvb(X, Y, intercept = FALSE, standardize = TRUE)
  cat("spexvb intercept=TRUE : beta", class(fit$beta)[1], "dim",
      deparse(dim(fit$beta)), "names:", head(names(fit$beta), 3), "\n")
  cat("spexvb intercept=FALSE: beta", class(no_intercept$beta)[1], "dim",
      deparse(dim(no_intercept$beta)), "\n")
  hierarchy <- hspvb(X, Y, intercept = FALSE, standardize = TRUE)
  cat("hspvb  intercept=FALSE: beta", class(hierarchy$beta)[1], "dim",
      deparse(dim(hierarchy$beta)), "\n")
  Y_binary <- rbinom(n, 1, plogis(2 * X[, 1]))
  logistic <- suppressMessages(spexvb.logistic(X, Y_binary))
  cat("logistic: mu dim", deparse(dim(logistic$mu)), " omega dim",
      deparse(dim(logistic$omega)), " sigma dim", deparse(dim(logistic$sigma)),
      " length(beta)", length(logistic$beta), "\n")
  cat("logistic: length(convg_crit_vec)", length(logistic$convg_crit_vec),
      " iterations", logistic$iterations, " names:", names(logistic), "\n")
})

report("A5 output names of the three fitting functions", {
  hierarchy <- hspvb(X, Y)
  Y_binary <- rbinom(n, 1, plogis(2 * X[, 1]))
  logistic <- suppressMessages(spexvb.logistic(X, Y_binary))
  cat("spexvb  :", names(fit), "\n")
  cat("hspvb   :", names(hierarchy), "\n")
  cat("logistic:", names(logistic), "\n")
})

report("B1 small p with many signals: d_pi_0 = p - c_pi_0", {
  set.seed(2)
  X_small <- matrix(rnorm(200 * 20), 200, 20)
  Y_small <- as.numeric(X_small[, 1:16] %*% rep(2, 16)) + rnorm(200)
  initials <- get.initials(scale(X_small), Y_small - mean(Y_small))
  cat("c_pi_0:", initials$c_pi_0, " d_pi_0:", initials$d_pi_0, "\n")
  small_fit <- spexvb(X_small, Y_small)
  cat("NaN in omega:", sum(is.nan(small_fit$omega)), "of 20;",
      "NaN in beta:", sum(is.nan(small_fit$beta)),
      " converged:", small_fit$converged,
      " iterations:", small_fit$iterations, "\n")
  small_hierarchy <- hspvb(X_small, Y_small)
  cat("hspvb NaN in beta:", sum(is.nan(small_hierarchy$beta)), "\n")
})

report("B2 constant column in X", {
  X_constant <- X
  X_constant[, 5] <- 1
  constant_fit <- spexvb(X_constant, Y)
  cat("NaN in beta:", sum(is.nan(constant_fit$beta)), "of",
      length(constant_fit$beta), "\n")
})

report("B3 intercept = TRUE with standardize = FALSE",
       invisible(spexvb(X, Y, intercept = TRUE, standardize = FALSE)))

report("B4 data frame X", spexvb(as.data.frame(X), Y))
report("B4 Y of the wrong length", spexvb(X, Y[-1]))
report("B4 NA in X", {
  X_missing <- X
  X_missing[1, 1] <- NA
  spexvb(X_missing, Y)
})
report("B4 update_order 1-indexed (1..p)", spexvb(X, Y, update_order = 1:p))

report("C1 no parallel backend registered (fresh R process)", {
  script <- paste(
    "suppressPackageStartupMessages(library(spexvb));",
    "set.seed(1); X <- matrix(rnorm(100 * 50), 100, 50);",
    "Y <- X[, 1] * 2 + rnorm(100); invisible(spexvb(X, Y))"
  )
  output <- system2(
    file.path(R.home("bin"), "Rscript"),
    c("-e", shQuote(script)),
    stdout = TRUE, stderr = TRUE,
    env = paste0("R_LIBS=", paste(.libPaths(), collapse = ":"))
  )
  cat(output, sep = "\n")
})

report("C2 the functions reset the user's random number stream", {
  set.seed(99)
  invisible(spexvb(X, Y))
  after_fit <- runif(1)
  set.seed(12376)
  invisible(get.initials(scale(X), Y - mean(Y)))
  cat("runif(1) after spexvb():", after_fit,
      " after get.initials alone with seed 12376:", runif(1), "\n")
})

report("D1 cv.spexvb with max_iter = 100 (double)",
       cv.spexvb(k = 3, X = X, Y = Y, max_iter = 100, verbose = FALSE))
report("D1 cv.spexvb with k = 2",
       cv.spexvb(k = 2, X = X, Y = Y, verbose = FALSE))
report("D1 cv.spexvb with one tau_alpha",
       cv.spexvb(k = 3, X = X, Y = Y, tau_alpha = 1000, verbose = FALSE))
report("D1 cv.spexvb with tau_alpha = NULL",
       cv.spexvb(k = 3, X = X, Y = Y, tau_alpha = NULL, verbose = FALSE))

report("D2 cv.spexvb.fit versus spexvb at the selected tau_alpha", {
  set.seed(3)
  column_scales <- exp(rnorm(p, sd = 1))
  X_scaled <- sweep(X, 2, column_scales, "*")
  cv_fit <- cv.spexvb.fit(k = 5, X = X_scaled, Y = Y, verbose = FALSE,
                          parallel = FALSE)
  direct <- spexvb(X_scaled, Y, tau_alpha = cv_fit$tau_alpha, max_iter = 100L)
  cat("selected tau_alpha:", cv_fit$tau_alpha, "\n")
  cat("max |mu_0 difference|:", max(abs(cv_fit$mu_0 - direct$mu_0)), "\n")
  cat("tau_e: cv.spexvb.fit", cv_fit$tau_e, " spexvb", direct$tau_e, "\n")
  cat("max |beta difference|:", max(abs(cv_fit$beta - direct$beta)), "\n")
  cat("iterations: cv.spexvb.fit", cv_fit$iterations, " spexvb",
      direct$iterations, "\n")
  cat("same update_order:", identical(cv_fit$update_order,
                                      direct$update_order), "\n")

  cv_only <- cv.spexvb(k = 5, X = X_scaled, Y = Y, verbose = FALSE,
                       parallel = FALSE)
  raw_initials <- get.initials(X_scaled, Y)
  cv_with_full_initials <- cv.spexvb(
    k = 5, X = X_scaled, Y = Y, mu_0 = raw_initials$mu_0,
    omega_0 = raw_initials$omega_0, c_pi_0 = raw_initials$c_pi_0,
    d_pi_0 = raw_initials$d_pi_0, tau_e = raw_initials$tau_e,
    update_order = raw_initials$update_order, verbose = FALSE,
    parallel = FALSE
  )
  cat("CVE from cv.spexvb (initial values per fold):\n")
  print(cv_only$CVE)
  cat("CVE inside cv.spexvb.fit (full-data initial values in every fold):\n")
  print(cv_with_full_initials$CVE)
  cat("selected tau_alpha: cv.spexvb", cv_only$tau_alpha_opt,
      " inside cv.spexvb.fit", cv_with_full_initials$tau_alpha_opt, "\n")
})

report("D3 cv.spexvb(parallel = FALSE) in a fresh R process, no backend", {
  script <- paste(
    "suppressPackageStartupMessages(library(spexvb));",
    "set.seed(1); X <- matrix(rnorm(100 * 50), 100, 50);",
    "Y <- X[, 1] * 2 + rnorm(100);",
    "invisible(cv.spexvb(k = 3, X = X, Y = Y, verbose = FALSE,",
    "parallel = FALSE))"
  )
  output <- system2(
    file.path(R.home("bin"), "Rscript"),
    c("-e", shQuote(script)),
    stdout = TRUE, stderr = TRUE,
    env = paste0("R_LIBS=", paste(.libPaths(), collapse = ":"))
  )
  cat(output, sep = "\n")
})

report("E1 logistic: user-supplied initial values", {
  set.seed(4)
  Y_binary <- rbinom(n, 1, plogis(2 * X[, 1]))
  default_initials <- get.initials.logistic(X, Y_binary)
  with_mu <- get.initials.logistic(X, Y_binary, mu_0 = rep(0.5, p + 1))
  cat("mu_0 supplied alone is kept:",
      identical(with_mu$mu_0, rep(0.5, p + 1)),
      " equals the lasso value instead:",
      identical(with_mu$mu_0, default_initials$mu_0), "\n")
  with_omega <- get.initials.logistic(X, Y_binary, omega_0 = rep(0.5, p + 1))
  cat("omega_0 supplied alone is kept:",
      identical(with_omega$omega_0, rep(0.5, p + 1)), "\n")
  without_mu <- get.initials.logistic(
    X, Y_binary, omega_0 = rep(0.5, p + 1), c_pi_0 = 2, d_pi_0 = p - 2
  )
  cat("priors and omega_0 supplied, mu_0 not: mu_0 is NULL:",
      is.null(without_mu$mu_0), " update_order is NULL:",
      is.null(without_mu$update_order), "\n")
  spexvb.logistic(X, Y_binary, omega_0 = rep(0.5, p + 1), c_pi_0 = 2,
                  d_pi_0 = p - 2)
})

report("E2 logistic: Y not coded 0/1", {
  Y_signs <- ifelse(rbinom(n, 1, plogis(2 * X[, 1])) == 1, 1, -1)
  out <- suppressMessages(spexvb.logistic(X, Y_signs))
  cat("ran without error; converged:", out$converged, "\n")
})

report("E3 logistic: restart messages", {
  set.seed(5)
  X_wide <- matrix(rnorm(60 * 300), 60, 300)
  Y_wide <- rbinom(60, 1, plogis(4 * X_wide[, 1]))
  out <- spexvb.logistic(X_wide, Y_wide)
  cat("tau_alpha argument default 10; returned tau_alpha:", out$tau_alpha,
      " required_loop:", out$required_loop, "\n")
})

report("F1 hspvb defaults in the code", {
  print(formals(hspvb)[c("a_prior_tau_b", "b_prior_tau_b")])
})

report("F2 alpha convergence constant p1 = 1/2 in C++ is integer division", {
  cat("In C++ 1/2 == 0, so abs(alpha_diff * p1) <= 0.1 is always TRUE.\n")
  cat("Checked by reading src/fit_linear_alpha_remap.cpp:54 and :132.\n")
})
