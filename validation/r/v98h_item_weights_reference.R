# V98h reference values (VALIDATION.md V98, DESIGN.md §47.10): Haebara linking of two forms with a
# weight on every common item. Run from the repository root, after v98_robust_haebara_reference.R:
#   Rscript validation/r/v98h_item_weights_reference.R
# Writes tests/reference/sirt/v98h_item_weights.json. CI does not run R; the JSON file is
# committed. The items and the grid are those of tests/reference/sirt/v98_robust_haebara.json.
#
# Part 1 (base R): sum_j omega_j sum_q w_q sum_k rho(P_jk(target) - P_jk(moved source)), written
# from the formula and minimised with nlminb() and a central-difference Newton polish.
#
# Part 2 (sirt): sirt::linking.haebara() scales the weights of an item to sum to 1 over the
# studies. With weight source_weight / omega_j on the source study and 1 on the target study, the
# target's scaled weight is omega_j / source_weight up to a relative omega_j / source_weight, and the
# common item parameters tend to the source's: the pairwise link with item weights omega_j.
# A = 1/sigma, B = -mu/sigma. 2PL and the non-symmetric power loss only.
#
# mirt is not used, so setup.R is not sourced and meta has no mirt fields.
suppressMessages({
  library(sirt)
  library(jsonlite)
})

dir_ref <- file.path("tests", "reference", "sirt")
ref <- read_json(file.path(dir_ref, "v98_robust_haebara.json"), simplifyVector = FALSE)
theta <- unlist(ref$nodes)
weights <- unlist(ref$weights)

curves <- function(par, th) {
  if (length(par) == 4 && par[4] == 1) {
    p1 <- par[3] + (par[4] - par[3]) * plogis(par[1] * th + par[2])
    return(cbind(1 - p1, p1))
  }
  star <- cbind(1, sapply(2:4, function(k) plogis(par[1] * th + par[k])), 0)
  star[, 1:4] - star[, 2:5]
}

rho <- function(d, loss) {
  switch(loss$loss,
    squared = d^2,
    power = (d^2 + loss$smoothing)^(loss$power / 2),
    pseudo_huber = 2 * loss$huber_scale^2 * (sqrt(1 + (d / loss$huber_scale)^2) - 1)
  )
}

make_criterion <- function(src, tgt, omega, loss, symmetric) {
  tgt_fixed <- lapply(tgt, curves, theta)
  src_fixed <- lapply(src, curves, theta)
  function(ab) {
    if (ab[1] <= 0) return(1e30)
    val <- 0
    for (j in seq_along(src)) {
      moved <- curves(src[[j]], (theta - ab[2]) / ab[1])
      val <- val + omega[j] * sum(weights * rowSums(rho(tgt_fixed[[j]] - moved, loss)))
      if (symmetric) {
        moved <- curves(tgt[[j]], ab[1] * theta + ab[2])
        val <- val + omega[j] * sum(weights * rowSums(rho(src_fixed[[j]] - moved, loss)))
      }
    }
    val
  }
}

grad_fd <- function(fn, x, e = 1e-5) {
  sapply(1:2, function(i) {
    h <- replace(numeric(2), i, e)
    # Five-point rule, error of order e^4.
    (8 * (fn(x + h) - fn(x - h)) - (fn(x + 2 * h) - fn(x - 2 * h))) / (12 * e)
  })
}

minimise <- function(fn, start) {
  ab <- nlminb(start, fn, gradient = function(x) grad_fd(fn, x),
               control = list(rel.tol = 1e-15, x.tol = 1e-13, iter.max = 2000,
                              eval.max = 4000))$par
  for (iter in 1:10) {
    e <- 1e-4
    H <- sapply(1:2, function(i) {
      h <- replace(numeric(2), i, e)
      (grad_fd(fn, ab + h) - grad_fd(fn, ab - h)) / (2 * e)
    })
    cand <- ab - solve((H + t(H)) / 2, grad_fd(fn, ab))
    if (max(abs(grad_fd(fn, cand))) >= max(abs(grad_fd(fn, ab)))) break
    ab <- cand
  }
  grad <- grad_fd(fn, ab)
  stopifnot(ab[1] > 0, max(abs(grad)) < 1e-9 * (1 + fn(ab)))
  list(A = ab[1], B = ab[2], criterion = fn(ab), grad_norm = max(abs(grad)))
}

losses <- list(
  squared = list(loss = "squared"),
  power_p1 = list(loss = "power", power = 1, smoothing = 1e-3),
  power_p0.5 = list(loss = "power", power = 0.5, smoothing = 1e-3),
  pseudo_huber = list(loss = "pseudo_huber", huber_scale = 0.05)
)

set.seed(20261224)
cases <- list()
for (name in names(ref$cases)) {
  case <- ref$cases[[name]]
  src <- lapply(case$source, unlist)
  tgt <- lapply(case$target, unlist)
  omega <- round(runif(length(src), 0.2, 2), 2)
  results <- list()
  for (symmetric in c(FALSE, TRUE)) {
    start <- minimise(make_criterion(src, tgt, omega, losses$squared, symmetric), c(1, 0))
    for (label in names(losses)) {
      fn <- make_criterion(src, tgt, omega, losses[[label]], symmetric)
      res <- if (label == "squared") start else minimise(fn, c(start$A, start$B))
      key <- paste0(label, if (symmetric) "_sym" else "_nonsym")
      results[[key]] <- c(
        list(loss = losses[[label]]$loss, symmetric = symmetric),
        list(loss_parameters = losses[[label]][-1]), res
      )
      cat(sprintf("%s %s: A=%.8f B=%.8f |g|=%.1e\n", name, key, res$A, res$B, res$grad_norm))
    }
  }
  cases[[name]] <- list(item_weights = setNames(as.list(omega), unlist(case$items)),
                        results = results)
}

case <- ref$cases$v98_2pl
omega <- unlist(cases$v98_2pl$item_weights)
par_of <- function(side) do.call(rbind, lapply(case[[side]], unlist))
src <- par_of("source")
tgt <- par_of("target")
source_weight <- 1e4
sirt_results <- list()
for (label in c("squared", "power_p1", "power_p0.5")) {
  loss <- losses[[label]]
  mod <- linking.haebara(
    data.frame(
      study = rep(c("1_source", "2_target"), each = nrow(src)),
      item = rep(unlist(case$items), 2),
      a = c(src[, 1], tgt[, 1]),
      b = c(-src[, 2] / src[, 1], -tgt[, 2] / tgt[, 1]),
      wgt = c(source_weight / omega, rep(1, nrow(src)))
    ),
    dist = if (label == "squared") "L2" else "Lp",
    pow = if (label == "squared") 2 else loss$power, eps = 1e-3, theta = theta,
    optimizer = "nlminb",
    control = list(rel.tol = 1e-15, x.tol = 1e-12, iter.max = 5000, eval.max = 5000)
  )
  stopifnot(mod$pars$study[1] == "1_source")
  sigma <- mod$pars$sigma[2]
  sirt_results[[label]] <- list(A = 1 / sigma, B = -mod$pars$mu[2] / sigma)
  cat(sprintf("sirt %s: A=%.8f B=%.8f\n", label, 1 / sigma, -mod$pars$mu[2] / sigma))
}

out <- list(
  meta = list(
    case = "v98h_item_weights",
    description = "V98h: pairwise Haebara linking with common-item weights; base R and sirt.",
    r_version = R.version.string,
    sirt_version = as.character(packageVersion("sirt")),
    converged = TRUE,
    source_weight = source_weight
  ),
  cases = cases,
  sirt = sirt_results
)
path <- file.path(dir_ref, "v98h_item_weights.json")
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, pretty = TRUE), path)
cat("wrote", path, "\n")
