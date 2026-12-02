# V89 reference values (VALIDATION.md V89: adaptive QMC beyond one group without priors,
# DESIGN.md §41.11) from R mirt.
# Run from the repository root:  Rscript validation/r/v89_adaptive_qmc_reference.R
# Writes tests/reference/v89_adaptive_qmc.json. CI does not run R; the JSON is committed.
#
# flexpyirt fits these two-factor models with Quadrature.adaptive_qmc() (per-pattern nodes); the
# references are mirt's EM on a fine product grid (41 points per dimension on [-6, 6], 1,681 nodes),
# TOL = 1e-8, SE.type = "Oakes", so the comparison carries the adaptive quadrature error only.
#   (a) multipleGroup(): two groups, a confirmatory 2PL with two correlated factors, every item
#       equal across groups, the focal group's means, variances and covariance free.
#   (b) mirt() with priors: a confirmatory GRM (K = 3) with two correlated factors (free
#       covariance) and lognormal priors on the slopes, normal priors on the intercepts (MAP).
#       mirt starts a parameter with a prior at the prior's mean, so the two threshold priors have
#       different means (1 and -1): equal means start the GRM at d1 = d2, where mirt's M-step
#       stops at once.
source(file.path("validation", "r", "setup.R"))  # mirt from GitHub; mirt_version / mirt_sha
suppressMessages({
  library(mirt)
  library(jsonlite)
})

out_dir <- file.path("tests", "reference")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
quadpts <- 41L
theta_lim <- c(-6, 6)

pack_patterns <- function(dat, group = NULL) {
  keyed <- if (is.null(group)) dat else cbind(as.character(group), dat)
  key <- apply(keyed, 1, paste, collapse = ",")
  first <- !duplicated(key)
  counts <- as.integer(table(factor(key, levels = key[first])))
  list(patterns = unname(as.matrix(dat[first, , drop = FALSE])), counts = counts,
       group = if (is.null(group)) NULL else as.character(group[first]))
}

item_pars <- function(cf, items) {
  out <- lapply(items, function(i) {
    x <- cf[[i]]
    keep <- colnames(x)[grepl("^(a[0-9]+|d[0-9]*)$", colnames(x))]
    par <- as.list(x["par", keep])
    se <- x["SE", keep]
    names(se) <- paste0(keep, "_se")
    c(par, as.list(se))
  })
  names(out) <- items
  out
}

group_pars <- function(cf) {
  x <- cf$GroupPars
  keep <- colnames(x)
  par <- as.list(x["par", keep])
  se <- x["SE", keep]
  names(se) <- paste0(keep, "_se")
  c(par, as.list(se))
}

common <- list(quadpts = quadpts, SE = TRUE, SE.type = "Oakes", TOL = 1e-8, verbose = FALSE,
               technical = list(theta_lim = theta_lim, NCYCLES = 20000L))

cases <- list()

# ---- V89a: two groups --------------------------------------------------------------------------
set.seed(20261220)
J <- 10L
a <- matrix(0, J, 2)
a[1:5, 1] <- runif(5, 1.0, 2.0)
a[5:10, 2] <- runif(6, 1.0, 2.0)
d <- matrix(rnorm(J, 0, 0.8))
ref <- simdata(a, d, 1200L, itemtype = "2PL", sigma = matrix(c(1, 0.3, 0.3, 1), 2))
foc <- simdata(a, d, 1000L, itemtype = "2PL", mu = c(0.4, -0.2),
               sigma = matrix(c(1.3, 0.5, 0.5, 0.8), 2))
dat <- as.data.frame(rbind(ref, foc))
colnames(dat) <- sprintf("i%02d", seq_len(J))
grp <- factor(rep(c("ref", "foc"), c(1200L, 1000L)), levels = c("ref", "foc"))
spec <- mirt.model("F1 = 1-5\nF2 = 5-10\nCOV = F1*F2")
t0 <- proc.time()[3L]
m <- do.call(multipleGroup, c(list(dat, spec, group = grp, itemtype = "2PL",
                                   invariance = c(colnames(dat), "free_means", "free_var")),
                              common))
stopifnot(isTRUE(extract.mirt(m, "converged")))
cf <- coef(m, printSE = TRUE)
packed <- pack_patterns(dat, grp)
cases$multigroup <- list(
  meta = list(case = "multigroup", description = "V89a: two-group confirmatory 2PL, D = 2",
              quadpts = quadpts, theta_lim = theta_lim,
              grid_check = range(m@Model$Theta), TOL = 1e-8,
              converged = TRUE, iterations = extract.mirt(m, "iterations"),
              seconds = unname(proc.time()[3L] - t0)),
  items = colnames(dat),
  patterns = packed$patterns, counts = packed$counts, group = packed$group,
  loglik = extract.mirt(m, "logLik"),
  params = item_pars(cf$ref, colnames(dat)),
  latent = list(ref = group_pars(cf$ref), foc = group_pars(cf$foc))
)
cat(sprintf("multigroup: loglik=%.6f\n", extract.mirt(m, "logLik")))

# ---- V89b: priors ------------------------------------------------------------------------------
set.seed(20261221)
J <- 10L
a <- matrix(0, J, 2)
a[1:5, 1] <- runif(5, 0.9, 1.8)
a[6:10, 2] <- runif(5, 0.9, 1.8)
d <- t(sapply(seq_len(J), function(j) sort(rnorm(2, 0, 1), decreasing = TRUE)))
dat <- as.data.frame(simdata(a, d, 600L, itemtype = "graded",
                             sigma = matrix(c(1, 0.4, 0.4, 1), 2)))
colnames(dat) <- sprintf("i%02d", seq_len(J))
spec <- mirt.model(paste0(
  "F1 = 1-5\nF2 = 6-10\nCOV = F1*F2\n",
  "PRIOR = (1-5, a1, lnorm, 0.2, 0.5), (6-10, a2, lnorm, 0.2, 0.5), ",
  "(1-10, d1, norm, 1, 2), (1-10, d2, norm, -1, 2)"))
t0 <- proc.time()[3L]
m <- do.call(mirt, c(list(dat, spec, itemtype = "graded"), common))
stopifnot(isTRUE(extract.mirt(m, "converged")))
cf <- coef(m, printSE = TRUE)
packed <- pack_patterns(dat)
cases$priors <- list(
  meta = list(case = "priors", description = "V89b: confirmatory GRM (K = 3), D = 2, priors",
              quadpts = quadpts, theta_lim = theta_lim,
              grid_check = range(m@Model$Theta), TOL = 1e-8,
              converged = TRUE, iterations = extract.mirt(m, "iterations"),
              seconds = unname(proc.time()[3L] - t0)),
  items = colnames(dat),
  patterns = packed$patterns, counts = packed$counts,
  loglik = extract.mirt(m, "logLik"),
  log_posterior = extract.mirt(m, "logPrior") + extract.mirt(m, "logLik"),
  params = item_pars(cf, colnames(dat)),
  latent = group_pars(cf)
)
cat(sprintf("priors: loglik=%.6f\n", extract.mirt(m, "logLik")))

bundle <- list(
  meta = list(
    case = "v89_adaptive_qmc",
    description = "V89: adaptive QMC with groups and priors against mirt EM on a fine grid",
    r_version = R.version.string,
    mirt_version = mirt_version_string(), mirt_sha = mirt_commit_sha(),
    TOL = 1e-8,
    converged = TRUE
  ),
  cases = cases
)
path <- file.path(out_dir, "v89_adaptive_qmc.json")
write_json(bundle, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("wrote", path, "\n")
