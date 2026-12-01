# V73c reference values (VALIDATION.md V73: adaptive QMC for six or more factors, DESIGN.md §41.11)
# from R mirt's MH-RM. Run from the repository root:
#   Rscript validation/r/v73_mhrm_reference.R
# Writes tests/reference/v73_mhrm.json. CI does not run R; the JSON is committed.
#
# There is no exact reference for an exploratory model with six factors. mirt's
# method = "MHRM" (Cai, 2010) is stochastic, so it is run with several seeds and flexpyirt is
# compared with their spread on quantities that do not depend on the rotation: the intercepts, the
# communalities and the oblimin loadings (columns matched by absolute inner product, as their
# order and signs are arbitrary). The log-likelihood of each MH-RM fit is mirt's Monte Carlo
# estimate (logLik with draws = 5000), recorded for information. The seed goes through
# technical = list(set.seed = ): mirt reseeds MH-RM itself (default 12345), so set.seed() before
# the call has no effect.
source(file.path("validation", "r", "setup.R"))  # mirt from GitHub; mirt_version / mirt_sha
suppressMessages({
  library(mirt)
  library(jsonlite)
})

out_dir <- file.path("tests", "reference")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

plain <- function(x) matrix(as.numeric(x), nrow = nrow(x))  # drops mirt_matrix / loadings classes

pack_patterns <- function(dat) {
  key <- apply(dat, 1, paste, collapse = ",")
  first <- !duplicated(key)
  list(patterns = unname(as.matrix(dat[first, , drop = FALSE])),
       counts = as.integer(table(factor(key, levels = key[first]))))
}

set.seed(20261207)
D <- 6L
J <- 24L
N <- 2000L
a <- matrix(0, J, D)
for (m in seq_len(D)) a[(4L * (m - 1L) + 1L):(4L * m), m] <- runif(4, 1.3, 2.3)
a[, 1] <- a[, 1] + 0.3
d <- matrix(seq(-1.0, 1.0, length.out = J))
dat <- as.data.frame(simdata(a, d, N, itemtype = "2PL"))
items <- sprintf("i%02d", seq_len(J))
colnames(dat) <- items

seeds <- c(1L, 2L, 3L)
fits <- list()
for (s in seeds) {
  set.seed(s)
  t0 <- proc.time()[3L]
  m <- mirt(dat, D, itemtype = "2PL", method = "MHRM", SE = FALSE, verbose = FALSE,
            technical = list(NCYCLES = 4000L, set.seed = s), draws = 5000L)
  seconds <- unname(proc.time()[3L] - t0)
  cf <- coef(m, simplify = TRUE)$items
  s_ob <- summary(m, rotate = "oblimin", verbose = FALSE)
  fits[[as.character(s)]] <- list(
    seed = s,
    converged = isTRUE(extract.mirt(m, "converged")),
    loglik = extract.mirt(m, "logLik"),
    seconds = seconds,
    slopes = plain(cf[, paste0("a", seq_len(D))]),
    d = unname(as.numeric(cf[, "d"])),
    h2 = unname(as.numeric(s_ob$h2)),
    oblimin = plain(s_ob$rotF),
    oblimin_phi = plain(s_ob$fcor)
  )
  cat(sprintf("seed %d: loglik=%.3f converged=%s time=%.0fs\n", s, extract.mirt(m, "logLik"),
              fits[[as.character(s)]]$converged, seconds))
}

packed <- pack_patterns(dat)
bundle <- list(
  meta = list(
    case = "v73_mhrm",
    description = "V73c: exploratory 2PL with six factors, mirt MH-RM with three seeds",
    r_version = R.version.string,
    mirt_version = mirt_version_string(), mirt_sha = mirt_commit_sha(),
    n_factors = D,
    converged = all(vapply(fits, function(f) f$converged, logical(1)))
  ),
  items = items,
  patterns = packed$patterns,
  counts = packed$counts,
  truth = list(a = a, d = as.numeric(d)),
  fits = unname(fits)
)
path <- file.path(out_dir, "v73_mhrm.json")
write_json(bundle, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("wrote", path, "\n")
