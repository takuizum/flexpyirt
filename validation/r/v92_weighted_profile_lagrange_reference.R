# V92 reference values (VALIDATION.md V92, DESIGN.md §37.8, §38.8): profile-likelihood intervals and
# Lagrange multiplier tests under sampling weights and clusters, recomputed in R. Run from the
# repository root:
#   Rscript validation/r/v92_weighted_profile_lagrange_reference.R [case ...]
# Writes tests/reference/v92_<case>.json. CI does not run R; the JSON files are committed.
#
# mirt has neither. The references are built from pieces independent of flexpyirt:
#   - the weighted fits and every restricted refit of a profile: mirt with survey.weights
#     (the weighted log-likelihood is logLik(); V34);
#   - per-person scores s_i: numDeriv::jacobian of a vectorized person log-likelihood written here
#     on mirt's quadrature grid (61 points on [-6, 6], the prior normalized on the grid, as in V57);
#   - the weighted information H_w: numDeriv::hessian of sum_i w_i log L_i (checked against mirt's
#     Oakes covariance);
#   - the design-based middle matrix: B = sum_i w_i^2 s_i s_i^T (weights) or
#     B = G / (G - 1) sum_c u_c u_c^T, u_c = sum_{i in c} w_i s_i (clusters), as in §17.6.
# Profile (case profile_school): for each parameter k, delta_k = [H^-1 B H^-1]_kk / [H^-1]_kk and the
# end points solve 2 [l_w(hat) - l_w,p(v)] = delta_k * qchisq(level, 1) by uniroot on mirt refits with
# the parameter fixed (Rao & Scott, 1984).
# Lagrange (case lagrange_twogroup): T = s' H^-1 C' (C H^-1 B H^-1 C')^-1 C H^-1 s at the restricted
# estimates, in the released model (Boos, 1992; Rao, Scott & Skinner, 1998); C has one row
# e_released - e_parent per split equality.
source(file.path("validation", "r", "setup.R"))  # mirt from GitHub; mirt_version / mirt_sha
suppressMessages({
  library(mirt)
  library(jsonlite)
  library(numDeriv)
})

out_dir <- file.path("tests", "reference")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
TOL <- 1e-10
LEVEL <- 0.95
quad <- list(quadpts = 61, theta_lim = c(-6, 6))
theta <- seq(quad$theta_lim[1], quad$theta_lim[2], length.out = quad$quadpts)
common <- list(TOL = TOL, accelerate = "none", optimizer = "NR", verbose = FALSE,
               quadpts = quad$quadpts, technical = list(NCYCLES = 100000, theta_lim = quad$theta_lim))
rich <- list(eps = 1e-4, d = 1e-4, r = 6)  # first derivatives (person scores)
# Second derivatives of the total: a relative step of 1e-4 halved 6 times loses the Hessian of a
# sum of order 1e3-1e4 to rounding (1% off mirt's Oakes covariance); 1e-2 halved 4 times does not.
rich2 <- list(eps = 1e-4, d = 1e-2, r = 4)

# Person log-likelihoods (vector over persons) of a 2PL with per-person slopes/intercepts
# (N x J matrices A, D) and per-person normal prior (vectors mu, sd), normalized on the grid.
person_ll <- function(dat, A, D, mu, sdv) {
  N <- nrow(dat); Q <- length(theta)
  logp <- matrix(0, N, Q)
  for (j in seq_len(ncol(dat))) {
    z <- outer(A[, j], theta) + D[, j]
    lp1 <- plogis(z, log.p = TRUE); lp0 <- plogis(-z, log.p = TRUE)
    y <- dat[, j]
    add <- ifelse(is.na(y), 0, ifelse(y == 1, 1, 0)) * lp1 + ifelse(is.na(y), 0, ifelse(y == 0, 1, 0)) * lp0
    logp <- logp + add
  }
  prior <- t(vapply(seq_len(N), function(i) dnorm(theta, mu[i], sdv[i]), numeric(Q)))
  prior <- prior / rowSums(prior)
  m <- apply(logp, 1, max)
  m + log(rowSums(prior * exp(logp - m)))
}

meat <- function(S, w, cluster) {
  ws <- w * S
  if (is.null(cluster)) return(crossprod(ws))
  tot <- rowsum(ws, cluster, reorder = FALSE)
  G <- nrow(tot)
  G / (G - 1) * crossprod(tot)
}

RUN <- commandArgs(trailingOnly = TRUE)
run <- function(case) length(RUN) == 0 || case %in% RUN

# ---- profile intervals: 2PL, 40 schools x 25, unequal weights, 3% MCAR -----------------------
if (run("profile_school")) {
  set.seed(20261205)
  J <- 8; G <- 40; n_per <- 25; N <- G * n_per
  school <- rep(sprintf("s%02d", 1:G), each = n_per)
  th <- rep(rnorm(G, 0, 0.6), each = n_per) + rnorm(N, 0, 0.8)
  a <- runif(J, 0.8, 2.0); d <- rnorm(J, 0, 0.9)
  dat <- simdata(matrix(a), matrix(d), N, itemtype = "2PL", Theta = matrix(th))
  dat[matrix(runif(N * J) < 0.03, N, J)] <- NA
  colnames(dat) <- sprintf("q%02d", 1:J)
  w <- rep(runif(G, 0.5, 2.5), each = n_per) * runif(N, 0.5, 1.5)
  fit_fun <- function(pars = NULL) {
    args <- c(list(dat, 1, itemtype = "2PL", survey.weights = w, SE = is.null(pars),
                   SE.type = "Oakes"), common)
    if (!is.null(pars)) args$pars <- pars
    m <- suppressMessages(do.call(mirt, args))
    stopifnot(isTRUE(extract.mirt(m, "converged")))
    m
  }
  m <- fit_fun()
  sv <- mod2values(m)
  est_rows <- which(sv$est)
  x0 <- sv$value[est_rows]  # a1, d of each item, in item order
  ll_vec <- function(x) {
    A <- matrix(x[seq(1, 2 * J, 2)], N, J, byrow = TRUE)
    D <- matrix(x[seq(2, 2 * J, 2)], N, J, byrow = TRUE)
    person_ll(dat, A, D, rep(0, N), rep(1, N))
  }
  stopifnot(abs(sum(w * ll_vec(x0)) - extract.mirt(m, "logLik")) < 1e-6)
  S <- jacobian(ll_vec, x0, method = "Richardson", method.args = rich)
  H <- -hessian(function(x) sum(w * ll_vec(x)), x0, method.args = rich2)
  Hinv <- solve(H)
  oakes_check <- max(abs(Hinv - vcov(m))) / max(abs(Hinv))
  cat(sprintf("numDeriv H^-1 vs mirt Oakes vcov: %.3g (relative)\n", oakes_check))
  stopifnot(oakes_check < 1e-4)
  stopifnot(max(abs(colSums(w * S))) < 1e-4)
  crit <- qchisq(LEVEL, 1)
  top <- extract.mirt(m, "logLik")
  profiled <- list(c("q01", "a1"), c("q01", "d"), c("q04", "a1"), c("q07", "d"))
  results <- list()
  for (design in c("weights", "cluster")) {
    B <- meat(S, w, if (design == "cluster") school else NULL)
    V <- Hinv %*% B %*% Hinv
    for (pp in profiled) {
      row <- which(sv$item == pp[1] & sv$name == pp[2])
      k <- match(row, est_rows)
      delta <- V[k, k] / Hinv[k, k]
      cut <- delta * crit
      dev <- function(v) {
        p <- sv; p$value[row] <- v; p$est[row] <- FALSE
        2 * (top - extract.mirt(fit_fun(p), "logLik")) - cut
      }
      step <- sqrt(V[k, k])
      ends <- c()
      for (dir in c(-1, 1)) {
        inner <- x0[k]; outer <- inner + dir * step
        while (dev(outer) < 0) { inner <- outer; outer <- outer + dir * step }
        r <- uniroot(dev, sort(c(inner, outer)), tol = 1e-9)
        ends <- c(ends, r$root)
      }
      results[[length(results) + 1]] <- list(design = design, item = pp[1], name = pp[2],
                                             estimate = x0[k], lower = ends[1], upper = ends[2],
                                             delta = delta)
      cat(sprintf("%s %s.%s delta=%.4f [%.5f, %.5f]\n", design, pp[1], pp[2], delta, ends[1], ends[2]))
    }
  }
  res <- list(
    meta = list(case = "profile_school", description = "2PL, 40 schools x 25, weights, 3% MCAR, J=8",
                r_version = R.version.string, mirt_version = mirt_version_string(),
                mirt_sha = mirt_commit_sha(), numDeriv_version = as.character(packageVersion("numDeriv")),
                TOL = TOL, quadpts = quad$quadpts, theta_lim = quad$theta_lim,
                grid_check = range(m@Model$Theta), converged = TRUE, level = LEVEL,
                oakes_vs_numderiv_rel = oakes_check),
    items = colnames(dat), responses = unname(dat), weights = w, cluster = school,
    loglik = top, estimates = x0, profiles = results)
  path <- file.path(out_dir, "v92_profile_school.json")
  write_json(res, path, auto_unbox = TRUE, digits = NA, pretty = FALSE, na = "null")
  cat("wrote", path, "\n")
}

# ---- Lagrange tests: two groups, all items invariant, 30 schools spanning groups -------------
if (run("lagrange_twogroup")) {
  set.seed(20261206)
  J <- 8; G <- 30; n_per <- 40; N <- G * n_per
  school <- rep(sprintf("s%02d", 1:G), each = n_per)
  grp <- ifelse(runif(N) < 0.5, "ref", "focal")
  th <- rep(rnorm(G, 0, 0.5), each = n_per) + rnorm(N, 0, 0.85) + ifelse(grp == "focal", 0.3, 0)
  a <- runif(J, 0.8, 2.0); d <- rnorm(J, 0, 0.9)
  d_f <- d; d_f[5] <- d[5] + 0.35  # DIF in q05's intercept
  p <- plogis(outer(th, a) + ifelse(grp == "focal", 1, 0) %o% d_f + ifelse(grp == "ref", 1, 0) %o% d)
  dat <- (matrix(runif(N * J), N, J) < p) * 1
  colnames(dat) <- sprintf("q%02d", 1:J)
  w <- rep(runif(G, 0.5, 2.0), each = n_per) * ifelse(grp == "focal", 1.5, 1) * runif(N, 0.7, 1.3)
  m <- suppressMessages(do.call(multipleGroup, c(list(dat, 1, group = factor(grp, levels = c("ref", "focal")),
                                                      itemtype = "2PL",
                                                      invariance = c(colnames(dat), "free_means", "free_var"),
                                                      SE = FALSE, survey.weights = w), common)))
  stopifnot(isTRUE(extract.mirt(m, "converged")))
  cf <- coef(m, simplify = TRUE)
  a_hat <- cf$ref$items[, "a1"]; d_hat <- cf$ref$items[, "d"]
  mu_f <- cf$focal$means[1]; var_f <- cf$focal$cov[1, 1]
  focal <- grp == "focal"
  # Released parameter vector: a[1:J], d[1:J], mu_f, var_f, then the focal copies of the released
  # parameters (`released`: names "a" / "d" of item q05).
  make_ll <- function(released) {
    function(x) {
      a_r <- x[1:J]; d_r <- x[J + 1:J]
      a_f <- a_r; d_f <- d_r
      for (k in seq_along(released)) {
        jj <- released[[k]]$item
        if (released[[k]]$name == "a") a_f[jj] <- x[2 * J + 2 + k] else d_f[jj] <- x[2 * J + 2 + k]
      }
      A <- t(ifelse(focal, 1, 0) %o% a_f + ifelse(focal, 0, 1) %o% a_r)
      D <- t(ifelse(focal, 1, 0) %o% d_f + ifelse(focal, 0, 1) %o% d_r)
      person_ll(dat, t(A), t(D), ifelse(focal, x[2 * J + 1], 0), ifelse(focal, sqrt(x[2 * J + 2]), 1))
    }
  }
  base <- c(a_hat, d_hat, mu_f, var_f)
  ll0 <- make_ll(list())
  stopifnot(abs(sum(w * ll0(base)) - extract.mirt(m, "logLik")) < 1e-6)
  tests <- list(list(list(item = 5, name = "d")),
                list(list(item = 5, name = "a"), list(item = 5, name = "d")),
                list(list(item = 2, name = "a")))
  results <- list()
  for (tt in tests) {
    f <- make_ll(tt)
    x0 <- c(base, vapply(tt, function(r) if (r$name == "a") a_hat[r$item] else d_hat[r$item], 0))
    p <- length(x0)
    S <- jacobian(f, x0, method = "Richardson", method.args = rich)
    H <- -hessian(function(x) sum(w * f(x)), x0, method.args = rich2)
    s <- colSums(w * S)
    Cm <- matrix(0, length(tt), p)
    for (k in seq_along(tt)) {
      parent <- if (tt[[k]]$name == "a") tt[[k]]$item else J + tt[[k]]$item
      Cm[k, 2 * J + 2 + k] <- 1; Cm[k, parent] <- -1
    }
    Hinv <- solve(H)
    labels <- vapply(tt, function(r) sprintf("focal.q%02d.%s", r$item, r$name), "")
    for (design in c("weights", "cluster")) {
      B <- meat(S, w, if (design == "cluster") school else NULL)
      g <- Cm %*% Hinv %*% s
      X2 <- drop(t(g) %*% solve(Cm %*% Hinv %*% B %*% Hinv %*% t(Cm), g))
      results[[length(results) + 1]] <- list(design = design, parameters = labels, X2 = X2,
                                             df = length(tt), model_based = drop(s %*% Hinv %*% s))
      cat(sprintf("%s %s X2=%.5f (model-based %.5f)\n", design, paste(labels, collapse = "+"), X2,
                  drop(s %*% Hinv %*% s)))
    }
  }
  res <- list(
    meta = list(case = "lagrange_twogroup",
                description = "2PL, ref/focal, all items invariant, focal mean/var free, 30 schools spanning groups",
                r_version = R.version.string, mirt_version = mirt_version_string(),
                mirt_sha = mirt_commit_sha(), numDeriv_version = as.character(packageVersion("numDeriv")),
                TOL = TOL, quadpts = quad$quadpts, theta_lim = quad$theta_lim,
                grid_check = range(m@Model$Theta), converged = TRUE),
    items = colnames(dat), responses = unname(dat), group = grp, weights = w, cluster = school,
    loglik = extract.mirt(m, "logLik"), restricted = base, tests = results)
  path <- file.path(out_dir, "v92_lagrange_twogroup.json")
  write_json(res, path, auto_unbox = TRUE, digits = NA, pretty = FALSE, na = "null")
  cat("wrote", path, "\n")
}
