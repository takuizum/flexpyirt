# V107 reference values (VALIDATION.md V107, DESIGN.md §47.10): simultaneous Haebara linking of
# several forms with free common item parameters, sirt::linking.haebara(). Run from the
# repository root:
#   Rscript validation/r/v107_joint_haebara_reference.R
# Writes tests/reference/sirt/v107_joint_haebara.json. CI does not run R; the JSON file is
# committed.
#
# Four 2PL forms with an incomplete linkage plan (every item is in two to four forms), on scales
# theta_base = A_t theta_t + B_t, with small noise in the item parameters and three items that
# drifted in one form each. sirt's model of form t is a_jt = a_j sigma_t,
# b_jt = (b_j - mu_t) / sigma_t, so A_t = sigma_t and B_t = mu_t with study 1 as the base form.
#
# sirt scales the weights of every item to sum to 1 over the forms that contain it (1 / number of
# forms without a weight column); the scaled weights are stored for each run.
#
# linking.haebara() is run for dist = "L2" and dist = "Lp" (pow, eps), with and without a weight
# column. Its optimiser stops at a finite tolerance, so sirt's own objective and gradient
# functions (sirt:::sirt_rcpp_linking_haebara_*) are then minimised further by Newton steps with
# a central-difference Hessian of that gradient; both solutions are stored.
#
# mirt is not used (the JSON is outside the mirt references that tests/test_reference_meta.py
# checks), so setup.R is not sourced and meta has no mirt fields.
suppressMessages({
  library(sirt)
  library(jsonlite)
})

out_dir <- file.path("tests", "reference", "sirt")
theta <- seq(-4, 4, length.out = 61)
weights <- dnorm(theta) / sum(dnorm(theta))

set.seed(20261224)
n_items <- 24L
n_forms <- 4L
items <- sprintf("i%02d", seq_len(n_items))
forms <- sprintf("f%d", seq_len(n_forms))
A <- c(1, 1.2, 0.85, 1.1)
B <- c(0, 0.4, -0.3, 0.6)
a <- exp(rnorm(n_items, 0, 0.3))
b <- rnorm(n_items)

present <- matrix(FALSE, n_items, n_forms)
present[1:6, ] <- TRUE # in every form
for (t in seq_len(n_forms)) { # a cycle of pairs
  rows <- 6L + seq_len(4L) + 4L * (t - 1L)
  present[rows, c(t, t %% n_forms + 1L)] <- TRUE
}
present[23:24, 1:3] <- TRUE

aM <- outer(a, A) * exp(matrix(rnorm(n_items * n_forms, 0, 0.05), n_items))
bM <- sweep(outer(b, B, "-"), 2, A, "/") + matrix(rnorm(n_items * n_forms, 0, 0.05), n_items)
drift <- rbind(c(2, 2, 0.8), c(5, 4, -0.7), c(12, 3, 0.9)) # item, form, difficulty shift
for (r in seq_len(nrow(drift))) bM[drift[r, 1], drift[r, 2]] <- bM[drift[r, 1], drift[r, 2]] + drift[r, 3]
stopifnot(all(present[drift[, 1:2]]))
wgtM <- matrix(round(runif(n_items * n_forms, 0.5, 2), 2), n_items)

long <- which(present, arr.ind = TRUE)
long <- long[order(long[, 2], long[, 1]), ]
itempars <- data.frame(study = forms[long[, 2]], item = items[long[, 1]], a = aM[long], b = bM[long])

run_sirt <- function(dist, pow, eps, weighted) {
  data <- itempars
  if (weighted) data$wgt <- wgtM[long]
  mod <- linking.haebara(
    data, dist = dist, pow = pow, eps = eps, theta = theta, optimizer = "nlminb",
    control = list(rel.tol = 1e-15, x.tol = 1e-12, iter.max = 5000, eval.max = 5000)
  )
  stopifnot(identical(as.character(mod$pars$study), forms), identical(as.character(mod$item$item), items))
  W <- if (weighted) wgtM else matrix(1, n_items, n_forms)
  W[!present] <- NA
  W <- W / rowSums(W, na.rm = TRUE) # sirt scales the weights of every item to sum to 1
  common <- list(
    NI = n_items, NS = n_forms, dist = dist, aM = replace(aM, !present, NA),
    bM = replace(bM, !present, NA), theta = theta, prob_theta = weights, est_pars = present, wgtM = W
  )
  split_par <- function(x) {
    k <- 2L * n_items
    list(a = x[seq_len(n_items)], b = x[n_items + seq_len(n_items)],
         mu = c(0, x[k + 1:3]), sigma = c(1, x[k + 4:6]))
  }
  fn <- function(x) {
    do.call(sirt:::linking_haebara_optim_function_R, c(common, split_par(x), list(eps = eps, pow = pow)))
  }
  gr <- function(x) {
    k <- 2L * n_items
    as.numeric(do.call(sirt:::linking_haebara_gradient_function_R, c(
      common, split_par(x),
      list(eps = eps, pow = pow, index_a = seq_len(n_items), index_b = n_items + seq_len(n_items),
           index_mu = k + 1:3, index_sigma = k + 4:6, parnames = paste0("p", seq_along(x)),
           NP = length(x))
    )))
  }
  x <- c(mod$a, mod$b, mod$mu[-1], mod$sigma[-1])
  at_sirt <- list(A = mod$sigma, B = mod$mu, criterion = fn(x), max_gradient = max(abs(gr(x))))
  for (step in 1:20) {
    g <- gr(x)
    if (max(abs(g)) < 1e-13) break
    h <- 1e-5
    H <- sapply(seq_along(x), function(k) {
      e <- replace(numeric(length(x)), k, h)
      (gr(x + e) - gr(x - e)) / (2 * h)
    })
    x <- x - solve((H + t(H)) / 2, g)
  }
  stopifnot(max(abs(gr(x))) < 1e-10, min(eigen((H + t(H)) / 2, only.values = TRUE)$values) > 0)
  stopifnot(fn(x) <= at_sirt$criterion + 1e-12)
  p <- split_par(x)
  cat(sprintf("%s p=%g eps=%g weighted=%d: sirt's own stop differs by %.1e, |g| %.1e -> %.1e\n",
              dist, pow, eps, weighted, max(abs(c(p$sigma - mod$sigma, p$mu - mod$mu))),
              at_sirt$max_gradient, max(abs(gr(x)))))
  list(dist = dist, power = pow, smoothing = eps, weighted = weighted, A = p$sigma, B = p$mu,
       weights_used = W[long],
       item_a = p$a, item_b = p$b, criterion = fn(x), sirt = at_sirt)
}

runs <- list()
for (weighted in c(FALSE, TRUE)) {
  for (s in list(c(2, 1e-3), c(1, 1e-3), c(1, 1e-4), c(0.5, 1e-3))) {
    dist <- if (s[1] == 2) "L2" else "Lp"
    label <- sprintf("%s%s", if (dist == "L2") "L2" else sprintf("power_p%g_eps%g", s[1], s[2]),
                     if (weighted) "_weighted" else "")
    runs[[label]] <- run_sirt(dist, s[1], s[2], weighted)
  }
}

out <- list(
  meta = list(
    case = "v107_joint_haebara",
    description = "V107: simultaneous Haebara linking with free item parameters, sirt::linking.haebara.",
    r_version = R.version.string,
    sirt_version = as.character(packageVersion("sirt")),
    converged = TRUE,
    true_constants = list(A = A, B = B)
  ),
  nodes = theta, weights = weights, forms = forms, items = items,
  parameters = data.frame(form = itempars$study, item = itempars$item, a = itempars$a,
                          b = itempars$b, weight = wgtM[long]),
  runs = runs
)
path <- file.path(out_dir, "v107_joint_haebara.json")
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, pretty = TRUE), path)
cat("wrote", path, "\n")
