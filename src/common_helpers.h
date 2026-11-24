// common_helpers.h
#ifndef COMMON_HELPERS_H
#define COMMON_HELPERS_H

#include <RcppArmadillo.h>
#include <cmath> // For std::log2, std::exp, std::pow, std::sqrt, std::abs

// Forward declarations of helper functions
arma::vec entropy(const arma::vec &x);
double sigmoid(const double &x);
arma::vec gram_diag(const arma::mat &X);
double r_digamma(double x);

// Removes coordinate j from the linear predictor (w -= a * x) and returns
// x'w for the updated w, in one pass over the n observations. The sum runs
// in index order, which is the order of the reference BLAS ddot.
inline double remove_and_dot(const double* x, double* w, const double a,
                             const arma::uword n) {
  double x_dot_w = 0.0;
  for (arma::uword i = 0; i < n; ++i) {
    w[i] -= a * x[i];
    x_dot_w += x[i] * w[i];
  }
  return x_dot_w;
}

#endif // COMMON_HELPERS_H
