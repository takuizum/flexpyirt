# V83 reference values (VALIDATION.md V83, DESIGN.md §40.9): log-likelihoods of response patterns
# under residual-dependence (Frank) copulas in multidimensional models, at given parameters. Run
# from the repository root:
#   Rscript validation/r/v83_copula_combinations_reference.R
# Writes tests/reference/v83_copula_combinations.json. CI does not run R; the JSON file is
# committed.
#
# No R package fits these models, so the reference is an independent implementation of the
# definition (Braeken, Tuerlinckx & De Boeck, 2007; DESIGN.md §40.1):
#   - the category probabilities P_jk(theta) come from mirt (probtrace() of an object built with
#     every parameter fixed, TOL = NaN);
#   - the copula C(u; delta) = -log(1 + prod_i(exp(-delta u_i) - 1) / (exp(-delta) - 1)^(m-1)) / delta
#     and the joint probability of a testlet's responses, the inclusion-exclusion sum
#     sum_s (-1)^|s| C(F_1(y_1 - s_1), ..., F_m(y_m - s_m)) with F_j(k) = P(Y_j <= k | theta) and
#     F_j = 1 for a missing response, are written here;
#   - the integral over theta is a sum over the FULL product grid (no dimension reduction), with
#     the weights the normalized multivariate normal density on that grid.
# flexpyirt evaluates the bifactor and two-tier cases with the Gibbons-Hedeker / Cai dimension
# reduction, so the comparison also checks how a testlet enters the reduction.
#
# Cases (2PL items except one 3-category graded item per case, which is in a testlet):
#   factors:  2 correlated factors; a testlet inside a factor and one across the two factors.
#   bifactor: general + 2 specific factors; testlets inside a specific factor, across a specific
#             factor and an item without one, and among items without a specific factor.
#   two_tier: 2 correlated primary + 2 specific factors; the same three kinds of testlets.
source(file.path("validation", "r", "setup.R"))
suppressMessages({
  library(mirt)
  library(jsonlite)
})

out_dir <- file.path("tests", "reference")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

frank_cdf <- function(u, delta) {
  # u: (Q, m) matrix.
  m <- ncol(u)
  -log1p(apply(expm1(-delta * u), 1, prod) / expm1(-delta)^(m - 1)) / delta
}

# (Q,) probability of the responses `y` (NA = missing) of a testlet with category probabilities
# `probs` (a list of (Q, K_j) matrices).
testlet_probability <- function(probs, y, delta) {
  n_nodes <- nrow(probs[[1]])
  m <- length(probs)
  upper <- matrix(1, n_nodes, m)
  lower <- matrix(NA_real_, n_nodes, m)
  for (j in seq_len(m)) {
    if (is.na(y[j])) next
    cumulative <- cbind(0, t(apply(probs[[j]], 1, cumsum)))
    cumulative[, ncol(cumulative)] <- 1
    upper[, j] <- cumulative[, y[j] + 2]
    lower[, j] <- cumulative[, y[j] + 1]
  }
  corners <- as.matrix(expand.grid(rep(list(0:1), m)))
  total <- numeric(n_nodes)
  for (r in seq_len(nrow(corners))) {
    s <- corners[r, ]
    if (any(s == 1 & is.na(y))) next
    u <- upper
    u[, s == 1] <- lower[, s == 1]
    total <- total + (-1)^sum(s) * frank_cdf(u, delta)
  }
  total
}

mvn_weights <- function(grid, sigma) {
  w <- exp(-0.5 * rowSums((grid %*% solve(sigma)) * grid))
  w / sum(w)
}

run_case <- function(name, n_cat, slopes, intercepts, testlets, sigma, n_points, bound, syntax) {
  n_items <- length(n_cat)
  items <- sprintf("i%d", seq_len(n_items) - 1)
  n_factors <- ncol(slopes)
  patterns <- as.matrix(expand.grid(lapply(n_cat, function(k) seq_len(k) - 1)))
  colnames(patterns) <- items
  itemtype <- ifelse(n_cat == 2, "2PL", "graded")
  model <- mirt.model(syntax)
  values <- mirt(patterns, model, itemtype = itemtype, pars = "values")
  for (j in seq_len(n_items)) {
    for (f in seq_len(n_factors)) {
      values$value[values$item == items[j] & values$name == sprintf("a%d", f)] <- slopes[j, f]
    }
    d_names <- if (n_cat[j] == 2) "d" else sprintf("d%d", seq_len(n_cat[j] - 1))
    for (k in seq_along(d_names)) {
      values$value[values$item == items[j] & values$name == d_names[k]] <- intercepts[[j]][k]
    }
  }
  values$est <- FALSE
  mod <- suppressWarnings(suppressMessages(
    mirt(patterns, model, itemtype = itemtype, pars = values, TOL = NaN, verbose = FALSE)
  ))
  axis <- seq(-bound, bound, length.out = n_points)
  grid <- as.matrix(expand.grid(rep(list(axis), n_factors)))
  weights <- mvn_weights(grid, sigma)
  probs <- lapply(seq_len(n_items), function(j) probtrace(extract.item(mod, j), grid))

  # 40 patterns with missing responses, after the complete ones.
  set.seed(83)
  with_missing <- patterns[sample(nrow(patterns), 40), , drop = FALSE]
  with_missing[matrix(runif(length(with_missing)) < 0.3, nrow(with_missing))] <- NA
  all_patterns <- rbind(patterns, with_missing)

  in_testlet <- unlist(lapply(testlets, function(t) t$items))
  loglik <- numeric(nrow(all_patterns))
  for (r in seq_len(nrow(all_patterns))) {
    y <- all_patterns[r, ]
    like <- rep(1, nrow(grid))
    for (j in setdiff(seq_len(n_items), in_testlet + 1)) {
      if (!is.na(y[j])) like <- like * probs[[j]][, y[j] + 1]
    }
    for (t in testlets) {
      like <- like * testlet_probability(probs[t$items + 1], y[t$items + 1], t$delta)
    }
    loglik[r] <- log(sum(weights * like))
  }
  total <- sum(exp(loglik[seq_len(nrow(patterns))]))
  stopifnot(abs(total - 1) < 1e-10)
  message(sprintf("%s: %d patterns, %d nodes, sum of probabilities - 1 = %.2e",
                  name, nrow(all_patterns), nrow(grid), total - 1))
  list(
    items = items, n_categories = n_cat, slopes = slopes, intercepts = intercepts,
    testlets = lapply(testlets, function(t) {
      list(name = t$name, items = items[t$items + 1], delta = t$delta)
    }),
    covariance = sigma, n_points = n_points, bounds = c(-bound, bound),
    patterns = unname(all_patterns), loglik = loglik
  )
}

testlet <- function(name, items, delta) list(name = name, items = items, delta = delta)

# factors: i0-i3 on f1, i4-i7 on f2, i7 also on f1; i3 is graded.
slopes <- cbind(c(1.2, 0.9, 1.5, 1.1, 0, 0, 0, 0.6), c(0, 0, 0, 0, 1.0, 1.4, 0.8, 1.1))
case_factors <- run_case(
  "factors", n_cat = c(2, 2, 2, 3, 2, 2, 2, 2), slopes = slopes,
  intercepts = list(0.4, -0.3, 0.1, c(0.9, -0.6), -0.5, 0.2, 0.7, -0.1),
  testlets = list(testlet("within", c(0, 1, 2), 2.5), testlet("across", c(3, 4), 1.2)),
  sigma = matrix(c(1, 0.4, 0.4, 1), 2), n_points = 15, bound = 5,
  syntax = "F1 = 1-4, 8\nF2 = 5-8\nCOV = F1*F2"
)

# bifactor: s1 = i0-i2 (i2 graded), s2 = i3-i5, i6-i8 general only.
slopes <- cbind(
  c(1.3, 1.0, 1.6, 0.9, 1.2, 1.1, 1.4, 0.8, 1.0),
  c(0.7, 1.1, 0.8, 0, 0, 0, 0, 0, 0),
  c(0, 0, 0, 0.9, 0.6, 1.2, 0, 0, 0)
)
case_bifactor <- run_case(
  "bifactor", n_cat = c(2, 2, 3, 2, 2, 2, 2, 2, 2), slopes = slopes,
  intercepts = list(0.3, -0.4, c(1.0, -0.7), 0.5, -0.2, 0.1, -0.6, 0.8, 0.0),
  testlets = list(testlet("inside", c(0, 1, 2), 3.0), testlet("mixed", c(5, 6), 1.5),
                  testlet("general", c(7, 8), 4.0)),
  sigma = diag(3), n_points = 11, bound = 5,
  syntax = "G = 1-9\nS1 = 1-3\nS2 = 4-6"
)

# two_tier: primary p1 = i0-i3, p2 = i4-i7; specific s1 = i0, i1, i4, s2 = i2, i5, i6 (i5 graded);
# i3 and i7 have no specific factor.
slopes <- cbind(
  c(1.2, 0.9, 1.4, 1.0, 0, 0, 0, 0),
  c(0, 0, 0, 0, 1.1, 1.3, 0.8, 1.0),
  c(0.8, 1.0, 0, 0, 0.7, 0, 0, 0),
  c(0, 0, 0.9, 0, 0, 0.6, 1.1, 0)
)
sigma <- diag(4)
sigma[1, 2] <- sigma[2, 1] <- 0.3
case_two_tier <- run_case(
  "two_tier", n_cat = c(2, 2, 2, 2, 2, 3, 2, 2), slopes = slopes,
  intercepts = list(0.2, -0.5, 0.4, 0.0, -0.3, c(0.8, -0.9), 0.6, -0.1),
  testlets = list(testlet("inside", c(0, 1), 2.0), testlet("inside2", c(5, 6), 3.5),
                  testlet("primary", c(3, 7), 1.0)),
  sigma = sigma, n_points = 7, bound = 4,
  syntax = "P1 = 1-4\nP2 = 5-8\nS1 = 1, 2, 5\nS2 = 3, 6, 7\nCOV = P1*P2"
)

res <- list(
  meta = list(case = "v83_copula_combinations",
              description = paste("V83: pattern log-likelihoods under Frank testlet copulas in",
                                  "multidimensional models; mirt probtrace(), own copula and grid"),
              r_version = R.version.string, mirt_version = mirt_version_string(),
              mirt_sha = mirt_commit_sha(), converged = TRUE),
  cases = list(factors = case_factors, bifactor = case_bifactor, two_tier = case_two_tier)
)
path <- file.path(out_dir, "v83_copula_combinations.json")
write_json(res, path, auto_unbox = TRUE, digits = NA, pretty = FALSE, na = "null")
cat("wrote", path, "\n")
