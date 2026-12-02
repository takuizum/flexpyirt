# Projective IRT of a weighted fit (VALIDATION.md V61f, DESIGN.md §32.2) from R mirt's pirt().
# Run from the repository root:  Rscript validation/r/v61_projection_weights_reference.R
# Writes tests/reference/v61_projection_weights.json. CI does not run R; the JSON is committed.
#
# Parent: bfactor() of a bifactor 2PL with survey.weights (lognormal weights that depend on the
# sum score, not normalized: sum(w) != N), with the settings of v61_projection_reference.R
# (optimizer = "NR", accelerate = "none", TOL = 1e-10, SE.type = "Oakes", 31 points per
# dimension on [-6, 6]).
#
# Projections (pirt(mod, project = 1), onto the general factor):
#   - estimator = "MML": pirt() takes the E-table of the weighted parent and passes
#     survey.weights = w on to its mirt() call, so the projected objective, its SEs ("Oakes",
#     "complete", "Richardson") and the log-likelihood are weighted.
#   - estimator = "LKA" and "FA": the closed forms of the weighted estimates; FA's delta-method
#     SEs use the weighted parent's Oakes covariance.
source(file.path("validation", "r", "setup.R"))  # mirt from GitHub; mirt_version / mirt_sha
suppressMessages({
  library(mirt)
  library(jsonlite)
})

out_dir <- file.path("tests", "reference")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

set.seed(20261205)
J <- 12L; N <- 1500L
a <- matrix(0, nrow = J, ncol = 4L)
a[, 1] <- c(1.5, 1.2, 1.7, 1.0, 1.3, 1.6, 1.1, 1.4, 1.2, 1.5, 0.9, 1.3)
a[1:4, 2] <- c(1.1, 0.9, 1.3, 0.8)
a[5:8, 3] <- c(1.2, 0.8, 1.0, 0.7)
a[9:12, 4] <- c(0.8, 1.0, 1.1, 0.9)
d <- matrix(seq(-1.1, 1.1, length.out = J))
dat <- as.data.frame(simdata(a, d, N, itemtype = "2PL", sigma = diag(4)))
colnames(dat) <- sprintf("w%02d", seq_len(J))
w <- rlnorm(N, 0, 0.6) * (0.7 + 0.1 * rowSums(dat))
specific <- list(s1 = sprintf("w%02d", 1:4), s2 = sprintf("w%02d", 5:8), s3 = sprintf("w%02d", 9:12))
theta_lim <- c(-6, 6); quadpts <- 31L

t0 <- proc.time()[3L]
m <- bfactor(
  dat, rep(1:3, each = 4L),
  itemtype = "2PL", SE = TRUE, SE.type = "Oakes", survey.weights = w, quadpts = quadpts,
  TOL = 1e-10, accelerate = "none", optimizer = "NR",
  technical = list(NCYCLES = 20000L, theta_lim = theta_lim), verbose = FALSE
)
conv <- isTRUE(extract.mirt(m, "converged"))
grid_check <- range(m@Model$Theta)
stopifnot(conv, all(grid_check == theta_lim))
items <- colnames(dat)

cf <- coef(m, printSE = TRUE)
parent <- lapply(items, function(i) as.list(cf[[i]]["par", c(paste0("a", 1:4), "d")]))
names(parent) <- items

se_types <- c(oakes = "Oakes", complete = "complete", hessian = "Richardson")
pms <- lapply(se_types, function(st) {
  pm <- pirt(m, TOL = 1e-10, SE.type = st, survey.weights = w)
  stopifnot(isTRUE(extract.mirt(pm, "converged")))
  pm
})
fits <- lapply(pms, function(pm) coef(pm, printSE = TRUE))
mml <- lapply(items, function(i) {
  keep <- c("a1", "d")
  par <- fits$oakes[[i]]["par", keep]
  names(par) <- c("a", "d")
  se <- lapply(fits, function(pcf) {
    v <- pcf[[i]]["SE", keep]
    names(v) <- c("a", "d")
    as.list(v)
  })
  list(estimate = as.list(par), se = se)
})
names(mml) <- items

closed <- function(mat, se = NULL) {
  res <- lapply(seq_along(items), function(k) {
    nm <- colnames(mat)
    r <- list(estimate = setNames(as.list(unname(mat[k, ])), nm))
    if (!is.null(se)) r$se <- setNames(as.list(unname(se[k, ])), nm)
    r
  })
  names(res) <- items
  res
}
lka <- pirt(m, estimator = "LKA")
fa <- pirt(m, estimator = "FA")
stopifnot(is.list(fa), !is.null(fa$SE))
colnames(fa$items) <- colnames(lka)
cat(sprintf("weighted bifactor 2PL loglik=%.6f iter=%d projected loglik=%.6f time=%.1fs\n",
            extract.mirt(m, "logLik"), extract.mirt(m, "iterations"),
            extract.mirt(pms$oakes, "logLik"), proc.time()[3L] - t0))

bundle <- list(
  meta = list(
    case = "v61_projection_weights",
    description = paste("V61f: projective IRT of a weighted bifactor 2PL (J = 12, three testlets of",
                        "four, N = 1500, lognormal weights, sum(w) != N), mirt pirt() with survey.weights"),
    r_version = R.version.string,
    mirt_version = mirt_version_string(), mirt_sha = mirt_commit_sha(),
    TOL = 1e-10, accelerate = "none", optimizer = "NR", quadpts = quadpts,
    theta_lim = theta_lim, grid_check = grid_check, converged = conv,
    iterations = extract.mirt(m, "iterations")
  ),
  items = items,
  specific = specific,
  data = unname(as.matrix(dat)),
  weights = w,
  sum_weights = sum(w),
  parent = list(loglik = extract.mirt(m, "logLik"), params = parent),
  mml = mml,
  mml_loglik = extract.mirt(pms$oakes, "logLik"),
  lka = closed(lka),
  fa = closed(fa$items, fa$SE)
)

path <- file.path(out_dir, "v61_projection_weights.json")
write_json(bundle, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("wrote", path, "\n")
