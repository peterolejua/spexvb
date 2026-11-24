// [[Rcpp::depends(RcppArmadillo)]]

#include <RcppArmadillo.h>
#include <cmath>  // For std::sqrt, std::log, std::abs

#include "common_helpers.h" // Include your new general helpers header

// [[Rcpp::export(fit_logistic_alpha_remap)]]
Rcpp::List fit_logistic_alpha_remap(
    const arma::mat &X,
    const arma::vec &Y,
    arma::vec mu,
    arma::vec omega,
    double c_pi,
    double d_pi,
    const arma::uvec &update_order,
    double mu_alpha,
    const double &tau_alpha,
    double tau_b,
    const size_t &max_iter,
    const double &tol
) {
  // initialize entropy loss function
  arma::vec old_entr = entropy(omega);


  // pre-process update parameters
  arma::vec approx_mean = omega % mu;
  arma::vec sigma(omega.n_elem, arma::fill::ones);
  arma::vec omega_old = omega;
  arma::vec W = X * approx_mean;
  arma::mat X_2 = arma::square(X);
  arma::rowvec YX_vec = (Y - 0.5).t() * X;
  arma::vec eta(Y.n_elem, arma::fill::ones);
  arma::vec eta_hyp = 0.25 * arma::tanh(0.5 * eta) / arma::clamp(eta, 1e-10, arma::datum::inf);

  double const_lodds = std::log(c_pi) - std::log(d_pi) + 0.5*std::log(tau_b);

  // initial alpha (expansion parameter)
  double alpha = 1;
  arma::vec convg_crit_vec = arma::vec(max_iter, arma::fill::zeros);
  arma::vec mu_alpha_vec = arma::vec(max_iter, arma::fill::zeros);
  arma::vec alpha_vec = arma::vec(max_iter, arma::fill::zeros);
  arma::vec W_squared_vec = arma::vec(max_iter, arma::fill::zeros);

  // iteration loop
  bool converged = false;
  size_t t = 0;
  for (t = 0; t < max_iter; ++t) {
    Rcpp::checkUserInterrupt();

    // pre-processing per iteration
    arma::rowvec coef_sq = eta_hyp.t() * X_2;

    // implements equation (25) of Carbonetto et al.
    sigma = 1 / arma::sqrt(2 * coef_sq.t() + tau_b);
    omega_old = omega;

    // coordinate update loop
    for (arma::uword k = 0; k < mu.n_elem; ++k) {
      arma::uword j = update_order(k);

      double sigma_j = sigma(j);
      double sigma_j_sq = sigma_j * sigma_j;

      // sum_i eta_hyp_i x_ij (W_i - m_j x_ij) =
      //   sum_i eta_hyp_i x_ij W_i - m_j coef_sq_j,
      // so W is updated once per coordinate instead of twice.
      double x_dot_partial = arma::dot(eta_hyp % X.col(j), W) -
        approx_mean(j) * coef_sq(j);
      mu(j) = sigma_j_sq * (YX_vec(j) - 2 * x_dot_partial);

      if (j > 0) {
        double mu_over_sigma = mu(j) / sigma_j;
        omega(j) = sigmoid(const_lodds + std::log(sigma_j) +
          0.5 * mu_over_sigma * mu_over_sigma);
      }

      double new_mean = omega(j) * mu(j);
      W += (new_mean - approx_mean(j)) * X.col(j);
      approx_mean(j) = new_mean;
    }

    // implements equation (32) of the paper
    // E[W_i^2] = Var(W_i) + E[W_i]^2 is both eta^2 and the quantity the
    // calibration step needs, so one product with X_2 serves both.
    arma::vec t_W2 = X_2 * (arma::square(mu) % omega % (1 - omega) + sigma % sigma % omega) +
      arma::square(W);
    eta = arma::sqrt(t_W2);
    eta_hyp = 0.25 * arma::tanh(0.5 * eta) / arma::clamp(eta, 1e-10, arma::datum::inf);

    // step 2: find α(t+1)
    // Calibration step
    double t_YW = arma::dot(W, Y);
    W_squared_vec(t) = arma::sum(t_W2);

    alpha = (t_YW + tau_alpha*mu_alpha) / (2 * arma::dot(eta_hyp, t_W2) + tau_alpha);
    alpha_vec(t) = alpha;

    // step 3: Remapping step
    // Reverse mapping (need to consider omega>1. push that to mu.)

    mu = alpha*mu;
    sigma = std::abs(alpha)*sigma;
    tau_b = tau_b / (alpha * alpha);
    mu_alpha = 1 - (alpha - mu_alpha);
    mu_alpha_vec(t) = mu_alpha;

    approx_mean *= alpha;
    W *= alpha;

    // check for convergence
    arma::vec new_entr = entropy(omega);
    double convg_crit = arma::norm(new_entr - old_entr, "inf");
    convg_crit_vec(t) = convg_crit;
    if (convg_crit<= tol) {
      converged = true;
      break;
    } else {
      // if (i > 5 && new_bound > old_bound) {
      //   break;
      // }
      //   old_bound = new_bound;
      old_entr = new_entr;
    }
  }

  return Rcpp::List::create(
    Rcpp::Named("mu") = mu,
    Rcpp::Named("sigma") = sigma,
    Rcpp::Named("omega") = omega,
    Rcpp::Named("omega_old") = omega_old,
    Rcpp::Named("alpha") = alpha,
    Rcpp::Named("tau_b") = tau_b,
    Rcpp::Named("alpha_vec") = alpha_vec,
    Rcpp::Named("converged") = converged,
    Rcpp::Named("iterations") = t,
    Rcpp::Named("convg_crit_vec") = convg_crit_vec
  );
}
