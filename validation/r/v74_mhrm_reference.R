# V74c reference values (VALIDATION.md V74: MH-RM estimation, DESIGN.md §42) from R mirt. Run from
# the repository root:
#   Rscript validation/r/v74_mhrm_reference.R
# Writes tests/reference/v74_mhrm.json. CI does not run R; the JSON is committed.
#
# A confirmatory GRM (K = 4) with three correlated factors, two cross-loadings and N = 2000. mirt's
# MH-RM (Cai, 2010) is stochastic, so it is run with three seeds (technical = list(set.seed = ):
# mirt reseeds MH-RM itself, so set.seed() before the call has no effect), each with its MH-RM
# standard errors (SE.type = "MHRM", the Robbins-Monro Louis information at the estimate). mirt EM
# on a 21-point-per-dimension product grid with Oakes SEs gives the maximum likelihood estimate the
# MH-RM fits approximate. Parameters are reported in mirt's order of the free parameters
# (items a1..a3, d1..d3, then the latent correlations), with a label per entry.
source(file.path("validation", "r", "setup.R"))  # mirt from GitHub; mirt_version / mirt_sha
suppressMessages({
  library(mirt)
  library(jsonlite)
})

out_dir <- file.path("tests", "reference")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

pack_patterns <- function(dat) {
  key <- apply(dat, 1, paste, collapse = ",")
  first <- !duplicated(key)
  list(patterns = unname(as.matrix(dat[first, , drop = FALSE])),
       counts = as.integer(table(factor(key, levels = key[first]))))
}

set.seed(20261202)
D <- 3L
J <- 12L
N <- 2000L
a <- matrix(0, J, D)
for (m in seq_len(D)) a[(4L * (m - 1L) + 1L):(4L * m), m] <- runif(4, 1.0, 2.0)
a[5L, 1L] <- 0.7  # cross-loadings
a[9L, 2L] <- 0.6
d <- t(apply(matrix(runif(J, -0.8, 0.8)), 1, function(x) x + c(1.5, 0, -1.5)))
sigma <- matrix(c(1, 0.4, 0.3, 0.4, 1, 0.5, 0.3, 0.5, 1), 3, 3)
dat <- as.data.frame(simdata(a, d, N, itemtype = "graded", sigma = sigma))
items <- sprintf("g%02d", seq_len(J))
colnames(dat) <- items

spec <- mirt.model("
  F1 = 1-5
  F2 = 5-9
  F3 = 9-12
  COV = F1*F2*F3")

labels_of <- function(m) {
  pv <- mod2values(m)
  pv <- pv[pv$est, ]
  paste(pv$item, pv$name, sep = ".")
}

t0 <- proc.time()[3L]
em <- mirt(dat, spec, itemtype = "graded", method = "EM", quadpts = 21L, SE = TRUE,
           SE.type = "Oakes", TOL = 1e-6, verbose = FALSE)
em_seconds <- unname(proc.time()[3L] - t0)
em_fit <- list(
  loglik = extract.mirt(em, "logLik"),
  converged = isTRUE(extract.mirt(em, "converged")),
  labels = labels_of(em),
  estimate = unname(extract.mirt(em, "parvec")),
  se = unname(sqrt(diag(vcov(em)))),
  seconds = em_seconds
)
cat(sprintf("EM: loglik=%.4f time=%.0fs\n", em_fit$loglik, em_seconds))

seeds <- c(1L, 2L, 3L)
fits <- list()
for (s in seeds) {
  t0 <- proc.time()[3L]
  m <- mirt(dat, spec, itemtype = "graded", method = "MHRM", SE = TRUE, SE.type = "MHRM",
            verbose = FALSE, technical = list(set.seed = s))
  seconds <- unname(proc.time()[3L] - t0)
  fits[[as.character(s)]] <- list(
    seed = s,
    converged = isTRUE(extract.mirt(m, "converged")),
    labels = labels_of(m),
    estimate = unname(extract.mirt(m, "parvec")),
    se = unname(sqrt(diag(vcov(m)))),
    seconds = seconds
  )
  cat(sprintf("seed %d: converged=%s time=%.0fs\n", s, fits[[as.character(s)]]$converged,
              seconds))
}

packed <- pack_patterns(dat)
bundle <- list(
  meta = list(
    case = "v74_mhrm",
    description = "V74c: confirmatory GRM with three correlated factors, mirt MH-RM (3 seeds) and EM",
    r_version = R.version.string,
    mirt_version = mirt_version_string(), mirt_sha = mirt_commit_sha(),
    n_factors = D,
    converged = em_fit$converged && all(vapply(fits, function(f) f$converged, logical(1)))
  ),
  items = items,
  patterns = packed$patterns,
  counts = packed$counts,
  truth = list(a = a, d = d, sigma = sigma),
  em = em_fit,
  fits = unname(fits)
)
path <- file.path(out_dir, "v74_mhrm.json")
write_json(bundle, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("wrote", path, "\n")
