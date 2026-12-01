# V68 reference values (VALIDATION.md V68, DESIGN.md §39, #184): designs on polytomous category
# intercepts (the linear partial credit model) and designs on more than one item parameter, with
# TAM. Run from the repository root:
#   Rscript validation/r/v68_lpcm_reference.R
# Writes tests/reference/v68_lpcm.json. CI does not run R; the JSON file is committed.
#
# TAM: P(X_i = k) is proportional to exp(b_ik theta + A[i, k, ] . xi). For a PCM / GPCM item
# flexpyirt's intercept d_k (k >= 1, d_0 = 0) is A[i, k + 1, ] . xi, so the design row of
# (item i, "dk") is A[i, k + 1, ] and beta = xi. Category 0 rows of A are zero.
#   "pcm":   LPCM, 10 PCM items with 4 categories, N = 2000. d_ik = k (b0 + b1 f1 + b2 f2)
#            + [k >= 2] t2 + [k >= 3] t3 (a location in item features plus common steps);
#            latent N(0, sigma^2) with sigma^2 estimated (tam.mml).
#   "gpcm":  GPCM, 8 items with 3 categories, N = 2000, free slopes, d_ik = k (b0 + b1 f1)
#            + [k = 2] t2; latent N(0, 1) (tam.mml.2pl, irtmodel = "GPCM").
#   "multi": 2PL, 10 items, N = 2000, intercepts d_j = b0 + b1 f1 and slopes shared within two
#            slope groups (tam.mml.2pl, irtmodel = "2PL.groups", est.slopegroups); in flexpyirt
#            one design on both "a" (group indicators) and "d".
# 81 nodes on [-8, 8]; conv = convD = 1e-10. mirt is not used; setup.R is sourced only so that
# meta records the installed mirt's commit like every reference (tests/test_reference_provenance).
source(file.path("validation", "r", "setup.R"))
suppressMessages({
  library(TAM)
  library(jsonlite)
})

out_dir <- file.path("tests", "reference")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
nodes <- seq(-8, 8, length.out = 81)
ctrl <- list(nodes = nodes, conv = 1e-10, convD = 1e-10, maxiter = 50000, progress = FALSE)

# Draw responses from category intercepts d (items x categories, column 1 = 0) and slopes.
draw <- function(theta, slopes, d) {
  n_cat <- ncol(d)
  x <- matrix(0L, length(theta), nrow(d))
  for (i in seq_len(nrow(d))) {
    eta <- outer(theta * slopes[i], 0:(n_cat - 1)) + matrix(d[i, ], length(theta), n_cat,
                                                            byrow = TRUE)
    p <- exp(eta - apply(eta, 1, max))
    p <- p / rowSums(p)
    u <- runif(length(theta))
    x[, i] <- rowSums(u > t(apply(p, 1, cumsum))[, -n_cat, drop = FALSE])
  }
  x
}

# Design rows of (item, "dk"), k = 1..K-1, from A (items x K x features).
design_rows <- function(a, items) {
  rows <- list()
  for (i in seq_along(items)) {
    for (k in 2:dim(a)[2]) {
      rows[[length(rows) + 1]] <- list(item = items[i], param = sprintf("d%d", k - 1),
                                       values = unname(a[i, k, ]))
    }
  }
  rows
}

set.seed(20261201)
cases <- list()

# ---- pcm: LPCM ------------------------------------------------------------------------------
j <- 10; n <- 2000; n_cat <- 4
f1 <- rep(0:1, 5); f2 <- rep(c(0, 0, 1, 1, 0), 2)
feat <- c("location", "f1", "f2", "step2", "step3")
a <- array(0, dim = c(j, n_cat, length(feat)))
for (i in seq_len(j)) {
  for (k in 1:(n_cat - 1)) {
    a[i, k + 1, ] <- c(k, k * f1[i], k * f2[i], as.numeric(k >= 2), as.numeric(k >= 3))
  }
}
xi_true <- c(0.4, -0.6, 0.5, -0.3, -0.9)
d <- apply(a, c(1, 2), function(v) sum(v * xi_true))
x <- draw(rnorm(n, 0, 1.2), rep(1, j), d)
colnames(x) <- sprintf("p%02d", seq_len(j))
stopifnot(all(apply(x, 2, function(v) length(unique(v))) == n_cat))
m <- tam.mml(x, A = a, control = ctrl)
cases[["pcm"]] <- list(
  items = colnames(x), n_categories = n_cat, responses = unname(x),
  design = design_rows(a, colnames(x)), features = feat,
  beta = unname(m$xsi$xsi), beta_se_tam = unname(m$xsi$se.xsi),
  variance = unname(m$variance[1, 1]), loglik = -m$ic$deviance / 2, iterations = m$iter
)

# ---- gpcm: GPCM with designed intercepts ------------------------------------------------------
j <- 8; n_cat <- 3
f1 <- rep(0:1, 4)
feat2 <- c("location", "f1", "step2")
a2 <- array(0, dim = c(j, n_cat, length(feat2)))
for (i in seq_len(j)) {
  for (k in 1:(n_cat - 1)) {
    a2[i, k + 1, ] <- c(k, k * f1[i], as.numeric(k >= 2))
  }
}
slopes <- rlnorm(j, 0, 0.3)
d2 <- apply(a2, c(1, 2), function(v) sum(v * c(0.3, -0.7, -0.4)))
x2 <- draw(rnorm(n), slopes, d2)
colnames(x2) <- sprintf("g%02d", seq_len(j))
m2 <- tam.mml.2pl(x2, A = a2, irtmodel = "GPCM", control = ctrl)
cases[["gpcm"]] <- list(
  items = colnames(x2), n_categories = n_cat, responses = unname(x2),
  design = design_rows(a2, colnames(x2)), features = feat2,
  beta = unname(m2$xsi$xsi), beta_se_tam = unname(m2$xsi$se.xsi),
  slopes = unname(m2$B[, 2, 1]), loglik = -m2$ic$deviance / 2, iterations = m2$iter
)

# ---- multi: designs on slopes and intercepts ----------------------------------------------------
j <- 10
f1 <- rep(0:1, 5)
group <- rep(1:2, each = 5)
a3 <- array(0, dim = c(j, 2, 2))
a3[, 2, ] <- cbind(1, f1)
d3 <- as.vector(cbind(1, f1) %*% c(0.2, -0.8))
slopes3 <- c(0.8, 1.6)[group]
x3 <- draw(rnorm(n), slopes3, cbind(0, d3))
colnames(x3) <- sprintf("m%02d", seq_len(j))
m3 <- tam.mml.2pl(x3, A = a3, irtmodel = "2PL.groups", est.slopegroups = group, control = ctrl)
rows3 <- list()
for (i in seq_len(j)) {
  rows3[[length(rows3) + 1]] <- list(item = colnames(x3)[i], param = "a",
                                     values = c(0, 0, as.numeric(group[i] == 1),
                                                as.numeric(group[i] == 2)))
  rows3[[length(rows3) + 1]] <- list(item = colnames(x3)[i], param = "d",
                                     values = c(1, f1[i], 0, 0))
}
cases[["multi"]] <- list(
  items = colnames(x3), n_categories = 2, responses = unname(x3), design = rows3,
  features = c("intercept", "f1", "slope1", "slope2"),
  beta = c(unname(m3$xsi$xsi), unname(m3$B[c(1, 6), 2, 1])),
  beta_se_tam = unname(m3$xsi$se.xsi),
  loglik = -m3$ic$deviance / 2, iterations = m3$iter
)

res <- list(
  meta = list(case = "v68_lpcm",
              description = "V68: LPCM (PCM, GPCM category intercepts) and a design on slopes and intercepts, TAM",
              r_version = R.version.string, mirt_version = mirt_version_string(),
              mirt_sha = mirt_commit_sha(), tam_version = as.character(packageVersion("TAM")),
              converged = TRUE, theta_lim = c(-8, 8), grid_check = range(nodes), quadpts = 81),
  cases = cases
)
path <- file.path(out_dir, "v68_lpcm.json")
write_json(res, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("wrote", path, "\n")
