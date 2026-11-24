## profile_breakdown.R: where the run time of each fitting function goes.
##
## Run from the package root:
##   Rscript tests/profile_breakdown.R [library]
##
## Each component is timed as the median elapsed time of `repetitions` runs.
## The components repeat the steps inside spexvb(), hspvb() and
## spexvb.logistic() one by one, so their sum should be close to the total.

arguments <- commandArgs(trailingOnly = TRUE)
if (length(arguments) >= 1) {
  .libPaths(c(normalizePath(arguments[[1]]), .libPaths()))
}
suppressPackageStartupMessages(library(spexvb))
foreach::registerDoSEQ()

repetitions <- 5

median_seconds <- function(expression_to_time) {
  expression_quoted <- substitute(expression_to_time)
  environment_of_call <- parent.frame()
  elapsed <- numeric(repetitions)
  for (repetition in seq_len(repetitions)) {
    elapsed[repetition] <-
      system.time(eval(expression_quoted, environment_of_call))[["elapsed"]]
  }
  median(elapsed)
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
  sparse     = list(n = 200, p = 500,   s = 5,  beta_size = 3, rho = 0,   seed = 303),
  correlated = list(n = 200, p = 1000,  s = 20, beta_size = 1, rho = 0.8, seed = 505),
  large_p    = list(n = 300, p = 5000,  s = 20, beta_size = 1, rho = 0,   seed = 606),
  huge_p     = list(n = 400, p = 20000, s = 20, beta_size = 1, rho = 0.5, seed = 707)
)

logistic_settings <- list(
  mid_p  = list(n = 200, p = 500,   s = 5, beta_size = 2, seed = 222),
  huge_p = list(n = 400, p = 10000, s = 5, beta_size = 2, seed = 444)
)

rows <- list()

for (name in names(linear_settings)) {
  message("linear: ", name)
  data <- do.call(simulate_linear, linear_settings[[name]])
  X <- data$X
  Y <- data$Y

  standardize_seconds <- median_seconds({
    X_means <- colMeans(X)
    sigma_estimate <- sqrt(colMeans(X^2) - X_means^2)
    X_cs <- scale(X, center = X_means, scale = sigma_estimate)
  })
  Y_c <- Y - mean(Y)

  lasso_seconds <- median_seconds({
    set.seed(12376)
    glmnet::cv.glmnet(X_cs, Y_c, alpha = 1, family = "gaussian",
                      standardize = FALSE, standardize.response = FALSE,
                      intercept = FALSE, parallel = TRUE)
  })
  ridge_seconds <- median_seconds({
    set.seed(12376)
    glmnet::cv.glmnet(X_cs, Y_c, alpha = 0, family = "gaussian",
                      standardize = FALSE, standardize.response = FALSE,
                      intercept = FALSE, parallel = TRUE)
  })
  initials_seconds <- median_seconds(get.initials(X_cs, Y_c))
  initials <- get.initials(X_cs, Y_c)

  spexvb_loop_seconds <- median_seconds(
    fit_cpp <- spexvb:::fit_linear_alpha_remap(
      X_cs, Y_c, initials$mu_0, initials$omega_0, initials$c_pi_0,
      initials$d_pi_0, 1, 1000, 400, initials$tau_e, initials$update_order,
      1000, 1e-5
    )
  )
  hspvb_loop_seconds <- median_seconds(
    fit_cpp_hierarchy <- spexvb:::fit_linear_gamma_hierarchy(
      X_cs, Y_c, initials$mu_0, initials$omega_0, initials$c_pi_0,
      initials$d_pi_0, 0.1, 1, initials$tau_e, initials$update_order,
      1000, 1e-5
    )
  )
  sigma_output_seconds <- median_seconds(
    1 / sqrt(initials$tau_e * (colSums(X_cs^2) + fit_cpp$tau_b))
  )
  spexvb_seconds <- median_seconds(spexvb(X, Y))
  hspvb_seconds <- median_seconds(hspvb(X, Y))

  rows[[length(rows) + 1]] <- data.frame(
    setting = name,
    n = nrow(X),
    p = ncol(X),
    spexvb_total = spexvb_seconds,
    standardize = standardize_seconds,
    initials_total = initials_seconds,
    lasso_cv = lasso_seconds,
    ridge_cv = ridge_seconds,
    spexvb_loop = spexvb_loop_seconds,
    spexvb_iterations = fit_cpp$iterations,
    sigma_output = sigma_output_seconds,
    hspvb_total = hspvb_seconds,
    hspvb_loop = hspvb_loop_seconds,
    hspvb_iterations = fit_cpp_hierarchy$iterations
  )
}
linear_breakdown <- do.call(rbind, rows)

rows <- list()
for (name in names(logistic_settings)) {
  message("logistic: ", name)
  data <- do.call(simulate_logistic, logistic_settings[[name]])
  X <- data$X
  Y <- data$Y

  initials_seconds <- median_seconds(get.initials.logistic(X, Y))
  initials <- get.initials.logistic(X, Y)
  X_full <- cbind(1, X)
  loop_seconds <- median_seconds(
    fit_cpp <- spexvb:::fit_logistic_alpha_remap(
      X_full, Y, initials$mu_0, initials$omega_0, initials$c_pi_0,
      initials$d_pi_0, initials$update_order, 1, 10, 1, 300, 1e-4
    )
  )
  restarts <- 0
  total_seconds <- median_seconds(
    restarts <- sum(grepl(
      "Running again",
      capture.output(fit <- spexvb.logistic(X, Y), type = "message")
    ))
  )
  rows[[length(rows) + 1]] <- data.frame(
    setting = name,
    n = nrow(X),
    p = ncol(X),
    logistic_total = total_seconds,
    initials_total = initials_seconds,
    one_loop = loop_seconds,
    one_loop_iterations = fit_cpp$iterations,
    restarts = restarts
  )
}
logistic_breakdown <- do.call(rbind, rows)

message("cross-validation profile")
data <- do.call(simulate_linear, linear_settings[["sparse"]])
profile_file <- tempfile(fileext = ".out")
Rprof(profile_file, interval = 0.005)
for (repetition in seq_len(3)) {
  cv_fit <- cv.spexvb.fit(k = 5, X = data$X, Y = data$Y,
                          verbose = FALSE, parallel = FALSE)
}
Rprof(NULL)
cv_profile <- summaryRprof(profile_file)
cv_seconds <- median_seconds(
  cv.spexvb.fit(k = 5, X = data$X, Y = data$Y, verbose = FALSE,
                parallel = FALSE)
)

breakdown <- list(
  linear = linear_breakdown,
  logistic = logistic_breakdown,
  cv_fit_seconds_sparse = cv_seconds,
  cv_profile_by_total = head(cv_profile$by.total, 40),
  cv_profile_by_self = head(cv_profile$by.self, 15),
  package_version = as.character(packageVersion("spexvb")),
  git_commit = system("git rev-parse HEAD", intern = TRUE),
  date = Sys.time(),
  session_info = sessionInfo()
)
saveRDS(breakdown, file.path("tests", "profile_breakdown_v0.1.0.9001.rds"))

options(width = 200, digits = 3)
print(linear_breakdown, row.names = FALSE)
print(logistic_breakdown, row.names = FALSE)
cat("cv.spexvb.fit, sparse setting, median seconds:", cv_seconds, "\n")
print(breakdown$cv_profile_by_total)
print(breakdown$cv_profile_by_self)
