# V67 reference values (VALIDATION.md V67, DESIGN.md §39, #184): item parameters as linear functions
# of item features (LLTM) with TAM. Run from the repository root:
#   Rscript validation/r/v67_item_design_reference.R
# Writes tests/reference/v67_item_design.json. CI does not run R; the JSON file is committed.
#
# TAM: P(X = k) is proportional to exp(b_k theta + A_k . xi); for a dichotomous item the intercept
# is d_j = sum_k A[j, 2, k] xi_k, so flexpyirt's design Q = A[, 2, ] and beta = xi.
#   "rasch": Rasch LLTM, 12 items, N = 1500, Q = (1, f1, f2), latent N(0, sigma^2) with sigma^2
#            estimated (tam.mml).
#   "2pl":   2PL with the intercepts given by Q (10 items, N = 2000, Q = (1, f1)), free slopes,
#            latent N(0, 1) (tam.mml.2pl, irtmodel = "2PL").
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

set.seed(20261130)
cases <- list()

j <- 12; n <- 1500
q <- cbind(intercept = 1, f1 = rep(0:1, 6), f2 = rep(c(0, 0, 1), 4))
d <- as.vector(q %*% c(0.3, -0.8, 0.5))
theta <- rnorm(n, 0, 1.1)
x <- (matrix(runif(n * j), n) < plogis(outer(theta, rep(1, j)) + matrix(d, n, j, byrow = TRUE))) * 1
colnames(x) <- sprintf("i%02d", seq_len(j))
a <- array(0, dim = c(j, 2, ncol(q)))
a[, 2, ] <- q
m <- tam.mml(x, A = a, control = ctrl)
cases[["rasch"]] <- list(
  items = colnames(x), responses = unname(x), design = unname(q), features = colnames(q),
  beta = unname(m$xsi$xsi), beta_se_tam = unname(m$xsi$se.xsi),
  variance = unname(m$variance[1, 1]), loglik = -m$ic$deviance / 2, iterations = m$iter
)

j <- 10; n <- 2000
q2 <- cbind(intercept = 1, f1 = rep(0:1, 5))
d2 <- as.vector(q2 %*% c(0.2, -0.9))
slopes <- rlnorm(j, 0, 0.3)
theta <- rnorm(n)
x2 <- (matrix(runif(n * j), n) < plogis(outer(theta, slopes) + matrix(d2, n, j, byrow = TRUE))) * 1
colnames(x2) <- sprintf("k%02d", seq_len(j))
a2 <- array(0, dim = c(j, 2, ncol(q2)))
a2[, 2, ] <- q2
m2 <- tam.mml.2pl(x2, A = a2, irtmodel = "2PL", control = ctrl)
cases[["2pl"]] <- list(
  items = colnames(x2), responses = unname(x2), design = unname(q2), features = colnames(q2),
  beta = unname(m2$xsi$xsi), beta_se_tam = unname(m2$xsi$se.xsi),
  slopes = unname(m2$B[, 2, 1]), loglik = -m2$ic$deviance / 2, iterations = m2$iter
)

res <- list(
  meta = list(case = "v67_item_design",
              description = "V67: LLTM (Rasch) and 2PL with designed intercepts, TAM",
              r_version = R.version.string, mirt_version = mirt_version_string(),
              mirt_sha = mirt_commit_sha(), tam_version = as.character(packageVersion("TAM")),
              converged = TRUE, theta_lim = c(-8, 8), grid_check = range(nodes), quadpts = 81),
  cases = cases
)
path <- file.path(out_dir, "v67_item_design.json")
write_json(res, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("wrote", path, "\n")
