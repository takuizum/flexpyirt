# V98 reference values (VALIDATION.md V98, DESIGN.md §47): robust Haebara linking with the power
# loss (d^2 + eps)^(p/2) and the pseudo-Huber loss 2 delta^2 (sqrt(1 + (d/delta)^2) - 1). Run from
# the repository root:
#   Rscript validation/r/v98_robust_haebara_reference.R
# Writes tests/reference/sirt/v98_robust_haebara.json. CI does not run R; the JSON file is
# committed.
#
# Part 1 (base R): the criterion of DESIGN.md §47.2 written from its formula and minimised with
# optim(BFGS) + nlminb() and a central-difference Newton polish. The losses are applied to every
# category-curve difference of each item (both categories of a dichotomous item, as Kim & Lee,
# 2006), on a fixed grid: 61 equispaced nodes on [-4, 4] with weights proportional to dnorm(), the
# same grid in both directions of the symmetric criterion. Each robust loss is minimised from the
# squared solution. Item parameters are in flexpyirt's slope-intercept form: 2PL / 3PL
# P = g + (u - g) plogis(a theta + d); graded P(y >= k) = plogis(a theta + d_k), d_1 > d_2 > d_3.
# The source parameters are the target's moved by theta_tgt = A theta_src + B with A = 1.2,
# B = 0.4 (a_s = A a_t, d_s = d_t + a_t B), plus small noise, and a few common items drift.
#
# Part 2 (sirt): sirt::linking.haebara() estimates the common item parameters jointly with each
# study's mean and SD, which is not a pairwise link. With a large weight on the source study its
# common parameters tend to the source's and its constants to the pairwise link, A = 1/sigma,
# B = -mu/sigma (the source study is study 1, fixed at mu = 0, sigma = 1). Only the 2PL case and
# the non-symmetric power loss (sirt has no pseudo-Huber or symmetric criterion); the tolerance in
# the test reflects the weight (DESIGN.md §47.8 (c)).
#
# mirt is not used (the JSON is in tests/reference/sirt/, outside the mirt references that
# tests/test_reference_meta.py checks), so setup.R is not sourced and meta has no mirt fields.
suppressMessages({
  library(sirt)
  library(jsonlite)
})

out_dir <- file.path("tests", "reference", "sirt")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

theta <- seq(-4, 4, length.out = 61)
weights <- dnorm(theta) / sum(dnorm(theta))
A0 <- 1.2
B0 <- 0.4

# ---- Item parameter sets ----------------------------------------------------------------------

set.seed(20261215)

make_dich <- function(n_items, guessing, drift_items, drift_shift) {
  a_t <- exp(rnorm(n_items, 0, 0.3))
  b_t <- rnorm(n_items)
  d_t <- -a_t * b_t
  g_t <- if (guessing) runif(n_items, 0.1, 0.25) else rep(0, n_items)
  a_s <- A0 * a_t * exp(rnorm(n_items, 0, 0.05))
  d_s <- d_t + a_t * B0 + rnorm(n_items, 0, 0.05)
  # Drift: the source difficulty -d/a moves by drift_shift on the source scale.
  d_s[drift_items] <- d_s[drift_items] - a_s[drift_items] * drift_shift
  g_s <- if (guessing) pmin(pmax(g_t + rnorm(n_items, 0, 0.01), 0.01), 0.4) else g_t
  list(
    model = if (guessing) "3PL" else "2PL",
    n_categories = 2L,
    items = sprintf("i%02d", seq_len(n_items)),
    target = cbind(a = a_t, d = d_t, g = g_t, u = 1),
    source = cbind(a = a_s, d = d_s, g = g_s, u = 1),
    drift_items = drift_items
  )
}

make_graded <- function(n_items, drift_items, drift_shift) {
  a_t <- exp(rnorm(n_items, 0, 0.3))
  b_t <- t(apply(matrix(rnorm(3 * n_items), n_items), 1, sort))  # thresholds b_1 < b_2 < b_3
  d_t <- -a_t * b_t                                                # d_1 > d_2 > d_3
  a_s <- A0 * a_t * exp(rnorm(n_items, 0, 0.05))
  d_s <- d_t + a_t * B0 + matrix(rnorm(3 * n_items, 0, 0.05), n_items)
  d_s[drift_items, ] <- d_s[drift_items, ] - a_s[drift_items] * drift_shift
  d_s <- t(apply(d_s, 1, sort, decreasing = TRUE))
  list(
    model = "graded",
    n_categories = 4L,
    items = sprintf("i%02d", seq_len(n_items)),
    target = cbind(a = a_t, d1 = d_t[, 1], d2 = d_t[, 2], d3 = d_t[, 3]),
    source = cbind(a = a_s, d1 = d_s[, 1], d2 = d_s[, 2], d3 = d_s[, 3]),
    drift_items = drift_items
  )
}

forms <- list(
  v98_2pl = make_dich(20, FALSE, 1:3, c(0.8, -0.7, 0.9)),
  v98_3pl = make_dich(15, TRUE, 1:2, c(0.9, -0.8)),
  v98_graded = make_graded(12, 1:2, c(0.8, -0.9))
)

# ---- Category curves and the criterion ---------------------------------------------------------

curves <- function(form, side, th) {
  par <- form[[side]]
  lapply(seq_len(nrow(par)), function(j) {
    p <- par[j, ]
    if (form$model == "graded") {
      star <- cbind(1, sapply(2:4, function(k) plogis(p[["a"]] * th + p[[k]])), 0)
      star[, 1:4] - star[, 2:5]
    } else {
      p1 <- p[["g"]] + (p[["u"]] - p[["g"]]) * plogis(p[["a"]] * th + p[["d"]])
      cbind(1 - p1, p1)
    }
  })
}

rho <- function(d, loss) {
  switch(loss$name,
    squared = d^2,
    power = (d^2 + loss$smoothing)^(loss$power / 2),
    pseudo_huber = 2 * loss$huber_scale^2 * (sqrt(1 + (d / loss$huber_scale)^2) - 1)
  )
}

make_criterion <- function(form, loss, symmetric) {
  tgt_fixed <- curves(form, "target", theta)
  src_fixed <- curves(form, "source", theta)
  function(par) {
    A <- par[1]
    B <- par[2]
    if (!is.finite(A) || !is.finite(B) || A <= 0) return(1e30)
    src_moved <- curves(form, "source", (theta - B) / A)
    val <- 0
    for (j in seq_along(tgt_fixed)) {
      val <- val + sum(weights * rowSums(rho(tgt_fixed[[j]] - src_moved[[j]], loss)))
    }
    if (symmetric) {
      tgt_moved <- curves(form, "target", A * theta + B)
      for (j in seq_along(src_fixed)) {
        val <- val + sum(weights * rowSums(rho(src_fixed[[j]] - tgt_moved[[j]], loss)))
      }
    }
    val
  }
}

grad_fd <- function(fn, x, eps = 1e-6) {
  c(
    (fn(x + c(eps, 0)) - fn(x - c(eps, 0))) / (2 * eps),
    (fn(x + c(0, eps)) - fn(x - c(0, eps))) / (2 * eps)
  )
}

minimise <- function(fn, start) {
  gr <- function(x) grad_fd(fn, x)
  opt <- optim(start, fn, gr = gr, method = "BFGS",
               control = list(reltol = 1e-15, abstol = 1e-15, maxit = 2000))
  nl <- nlminb(opt$par, fn, gradient = gr,
               control = list(rel.tol = 1e-15, x.tol = 1e-13, iter.max = 2000, eval.max = 4000))
  ab <- if (nl$objective <= opt$value) nl$par else opt$par
  # Central-difference Newton polish so that |grad| reaches the finite-difference noise level.
  for (iter in seq_len(20L)) {
    g <- grad_fd(fn, ab)
    if (max(abs(g)) < 1e-12 * (1 + fn(ab))) break
    e <- 1e-5
    H <- cbind(
      (grad_fd(fn, ab + c(e, 0)) - grad_fd(fn, ab - c(e, 0))) / (2 * e),
      (grad_fd(fn, ab + c(0, e)) - grad_fd(fn, ab - c(0, e))) / (2 * e)
    )
    H <- 0.5 * (H + t(H))
    step <- tryCatch(-solve(H, g), error = function(err) rep(0, 2))
    cand <- ab + step
    if (all(is.finite(cand)) && cand[1] > 0 && max(abs(grad_fd(fn, cand))) < max(abs(g))) {
      ab <- cand
    } else {
      break
    }
  }
  grad <- grad_fd(fn, ab)
  # Central differences of a criterion of size f carry rounding noise of about 1e-16 f / 1e-6.
  stopifnot(all(is.finite(ab)), ab[1] > 0, max(abs(grad)) < 1e-9 * (1 + fn(ab)))
  list(A = ab[1], B = ab[2], criterion = fn(ab), grad_norm = max(abs(grad)))
}

losses <- list(
  list(label = "power_p1_eps1e-3", name = "power", power = 1, smoothing = 1e-3),
  list(label = "power_p1_eps1e-4", name = "power", power = 1, smoothing = 1e-4),
  list(label = "power_p0.5_eps1e-3", name = "power", power = 0.5, smoothing = 1e-3),
  list(label = "power_p0.5_eps1e-4", name = "power", power = 0.5, smoothing = 1e-4),
  list(label = "pseudo_huber_0.05", name = "pseudo_huber", huber_scale = 0.05),
  list(label = "pseudo_huber_0.1", name = "pseudo_huber", huber_scale = 0.1)
)

cases <- list()
for (case_name in names(forms)) {
  form <- forms[[case_name]]
  results <- list()
  for (symmetric in c(FALSE, TRUE)) {
    sym_label <- if (symmetric) "sym" else "nonsym"
    squared <- minimise(make_criterion(form, list(name = "squared"), symmetric), c(1, 0))
    results[[paste0("squared_", sym_label)]] <- c(
      list(loss = "squared", symmetric = symmetric), squared
    )
    for (loss in losses) {
      res <- minimise(make_criterion(form, loss, symmetric), c(squared$A, squared$B))
      params <- loss[setdiff(names(loss), c("label", "name"))]
      results[[paste0(loss$label, "_", sym_label)]] <- c(
        list(loss = loss$name, symmetric = symmetric, loss_parameters = params), res
      )
      cat(sprintf("%s %s %s: A=%.8f B=%.8f crit=%.6g |g|=%.1e\n", case_name, loss$label,
                  sym_label, res$A, res$B, res$criterion, res$grad_norm))
    }
  }
  # Criterion values at fixed constants (independent of either optimiser).
  fixed_points <- list(c(1.1, 0.3), c(1.25, 0.45))
  at_fixed <- lapply(fixed_points, function(ab) {
    vals <- list(squared = make_criterion(form, list(name = "squared"), TRUE)(ab))
    for (loss in losses) vals[[loss$label]] <- make_criterion(form, loss, TRUE)(ab)
    list(A = ab[1], B = ab[2], symmetric_criteria = vals)
  })
  cases[[case_name]] <- list(
    meta = list(case = case_name, converged = TRUE, model = form$model),
    model = form$model,
    n_categories = form$n_categories,
    items = form$items,
    param_names = colnames(form$target),
    target = unname(split(unname(form$target), row(form$target))),
    source = unname(split(unname(form$source), row(form$source))),
    drift_items = form$items[form$drift_items],
    results = results,
    at_fixed = at_fixed
  )
}

# ---- sirt::linking.haebara with a weight on the source study (2PL) ----------------------------

form <- forms$v98_2pl
a_t <- form$target[, "a"]
b_t <- -form$target[, "d"] / a_t
a_s <- form$source[, "a"]
b_s <- -form$source[, "d"] / a_s
n_items <- length(a_t)
source_weight <- 1e4
sirt_runs <- list(
  list(label = "L2", dist = "L2", pow = 2, eps = 1e-3),
  list(label = "power_p1_eps1e-3", dist = "Lp", pow = 1, eps = 1e-3),
  list(label = "power_p1_eps1e-4", dist = "Lp", pow = 1, eps = 1e-4),
  list(label = "power_p0.5_eps1e-3", dist = "Lp", pow = 0.5, eps = 1e-3)
)
sirt_results <- list()
for (run in sirt_runs) {
  itempars <- data.frame(
    study = rep(c("1_source", "2_target"), each = n_items),
    item = rep(form$items, 2),
    a = c(a_s, a_t),
    b = c(b_s, b_t),
    wgt = rep(c(source_weight, 1), each = n_items)
  )
  mod <- linking.haebara(
    itempars, dist = run$dist, pow = run$pow, eps = run$eps, theta = theta,
    optimizer = "nlminb",
    control = list(rel.tol = 1e-15, x.tol = 1e-12, iter.max = 5000, eval.max = 5000)
  )
  stopifnot(mod$pars$study[1] == "1_source")
  mu <- mod$pars$mu[2]
  sigma <- mod$pars$sigma[2]
  sirt_results[[run$label]] <- list(
    dist = run$dist, power = run$pow, smoothing = run$eps,
    A = 1 / sigma, B = -mu / sigma, mu = mu, sigma = sigma
  )
  cat(sprintf("sirt %s: A=%.8f B=%.8f\n", run$label, 1 / sigma, -mu / sigma))
}

out <- list(
  meta = list(
    case = "v98_robust_haebara",
    description = paste(
      "V98: robust Haebara linking (power and pseudo-Huber losses) written from its formula in",
      "base R, and sirt::linking.haebara with a weight on the source study."
    ),
    r_version = R.version.string,
    sirt_version = as.character(packageVersion("sirt")),
    converged = TRUE,
    true_constants = list(A = A0, B = B0),
    source_weight = source_weight
  ),
  nodes = theta,
  weights = weights,
  cases = cases,
  sirt = sirt_results
)
path <- file.path(out_dir, "v98_robust_haebara.json")
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, pretty = TRUE), path)
cat("wrote", path, "\n")
