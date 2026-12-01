# V68 reference values, part (b) (VALIDATION.md V68, DESIGN.md §40.9): likelihoods of response
# patterns under residual-dependence copulas, at given parameters, with sirt. Run from the
# repository root:
#   Rscript validation/r/v68_copula_reference.R
# Writes tests/reference/v68_copula.json. CI does not run R; the JSON file is committed.
#
# The data are all 2^9 response patterns of 9 binary items: testlets q1-q3, q5-q6 and q7-q9, and
# q4 outside any testlet. rasch.copula2() is called with every parameter fixed (est.b = est.a =
# est.delta = 0) and one iteration, and IRT.likelihood() gives P(pattern | theta) on theta.k.
# sirt still shifts the difficulties by a constant at the end of that iteration, after the stored
# likelihood was computed: the likelihood belongs to the parameters passed in (b.init, a.init,
# delta), which the JSON stores, not to m$item$b (flexpyirt agrees with it to 5e-15 at b.init and
# differs by 0.1 at m$item$b). The item model is P(X = 1) = plogis(a (theta - b)); the copula is
# applied to P(X <= x | theta).
# mirt is not used; setup.R is sourced only so that meta records the installed mirt's commit like
# every reference (tests/test_reference_meta.py).
source(file.path("validation", "r", "setup.R"))
suppressMessages({
  library(sirt)
  library(jsonlite)
})

out_dir <- file.path("tests", "reference")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

n_items <- 9
patterns <- as.matrix(expand.grid(rep(list(0:1), n_items)))
colnames(patterns) <- sprintf("q%d", seq_len(n_items))
itemcluster <- c(1, 1, 1, 0, 2, 2, 3, 3, 3)
b <- c(-1.0, -0.3, 0.2, 0.6, 1.0, 0.0, -0.6, 0.4, 1.3)
a <- c(1.0, 0.8, 1.3, 1.0, 0.7, 1.1, 1.5, 0.9, 1.2)
theta <- seq(-4, 4, length.out = 9)
deltas <- list(
  frank = c(1.7, 0.4, 6.0),
  cook.johnson = c(1.7, 0.4, 3.0),
  bound.mixt = c(0.7, 0.15, 0.4)
)

cases <- list()
for (type in names(deltas)) {
  sink(tempfile())
  m <- suppressWarnings(rasch.copula2(
    patterns, itemcluster = itemcluster, copula.type = type, progress = FALSE, mmliter = 1,
    delta = deltas[[type]], theta.k = theta, est.b = rep(0, n_items), est.a = rep(0, n_items),
    est.delta = rep(0, 3), b.init = b, a.init = a
  ))
  sink()
  lik <- unclass(sirt:::IRT.likelihood.rasch.copula2(m))
  attributes(lik) <- list(dim = dim(lik))
  stopifnot(max(abs(colSums(lik) - 1)) < 1e-10, all(m$summary.delta$delta == deltas[[type]]))
  cases[[type]] <- list(
    copula_type = type, b = b, a = a, delta = deltas[[type]], b_returned = unname(m$item$b),
    likelihood = lik
  )
}

# Part (c): end-to-end fits. 8 binary items, N = 2000, testlets q0-q2 and q4-q5; within a testlet,
# with probability 0.35 a person's responses share one uniform number (a boundary mixture), so
# no fitted family but "bound.mixt" is the generating one. rasch.copula2() on 61 nodes on [-6, 6]
# (flexpyirt's default grid; sirt's weights are the normalized normal density), all convergence
# criteria 1e-9. "rasch": a = 1 fixed (est.a = 0); "slopes": a slope per item (est.a = 1:I).
# deviance = -2 log-likelihood.
set.seed(68)
n_fit <- 2000
fit_cluster <- c(1, 1, 1, 0, 2, 2, 0, 0)
fit_b <- c(-1.0, -0.3, 0.2, 0.6, 1.0, 0.0, -0.6, 0.4)
fit_theta <- rnorm(n_fit)
fit_p <- plogis(outer(fit_theta, fit_b, "-"))
responses <- (matrix(runif(n_fit * 8), n_fit) < fit_p) * 1
for (cc in 1:2) {
  shared <- runif(n_fit)
  copy <- runif(n_fit) < 0.35
  for (j in which(fit_cluster == cc)) responses[copy, j] <- (shared[copy] < fit_p[copy, j]) * 1
}
colnames(responses) <- sprintf("q%d", 0:7)
fit_nodes <- seq(-6, 6, length.out = 61)

fits <- list()
for (type in names(deltas)) {
  for (variant in c("rasch", "slopes")) {
    est_a <- if (variant == "rasch") rep(0, 8) else 1:8
    sink(tempfile())
    m <- suppressWarnings(rasch.copula2(
      responses, itemcluster = fit_cluster, copula.type = type, progress = FALSE,
      theta.k = fit_nodes, est.a = est_a, glob.conv = 1e-9, conv1 = 1e-9, dev.crit = 1e-9,
      mmliter = 20000, numdiff.parm = 1e-5
    ))
    sink()
    stopifnot(m$iter < 20000)
    fits[[paste(type, variant, sep = "_")]] <- list(
      copula_type = type, variant = variant, b = unname(m$item$b), a = unname(m$item$a),
      delta = unname(m$summary.delta$delta), loglik = -m$deviance / 2, iterations = m$iter
    )
  }
}

res <- list(
  meta = list(case = "v68_copula",
              description = "V68: pattern likelihoods under residual-dependence copulas, sirt",
              r_version = R.version.string, mirt_version = mirt_version_string(),
              mirt_sha = mirt_commit_sha(), sirt_version = as.character(packageVersion("sirt")),
              converged = TRUE),
  items = colnames(patterns), itemcluster = itemcluster, theta = theta,
  patterns = unname(patterns), cases = cases,
  fit = list(items = colnames(responses), itemcluster = fit_cluster, nodes = range(fit_nodes),
             quadpts = length(fit_nodes), responses = unname(responses), cases = fits)
)
path <- file.path(out_dir, "v68_copula.json")
write_json(res, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("wrote", path, "\n")
