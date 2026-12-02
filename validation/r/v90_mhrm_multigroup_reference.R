# V90 reference values (VALIDATION.md V90: MH-RM with multiple groups, DESIGN.md §42) from R mirt.
# Run from the repository root:  Rscript validation/r/v90_mhrm_multigroup_reference.R
# Writes tests/reference/v90_mhrm_multigroup.json. CI does not run R; the JSON is committed.
#
# Two groups, a confirmatory 2PL with two correlated factors (item 5 loads on both), every item
# equal across groups, the focal group's means, variances and covariance free:
#   - multipleGroup(method = "MHRM", SE.type = "MHRM") with three seeds (mirt's defaults), and
#   - multipleGroup(method = "EM") on a 41-point product grid per dimension, SE.type = "Oakes",
#     TOL = 1e-8: the maximum likelihood estimate both MH-RM runs aim at.
# The group factor has levels c("ref", "foc"): mirt's reference group is the first level.
# mirt's MH-RM does not support non-normal latent densities (dentype = "EH", "Davidian-k",
# "mixture-k" stop with "only applicable when method = 'EM'") or survey weights, so V90 covers
# multiple groups only.
source(file.path("validation", "r", "setup.R"))  # mirt from GitHub; mirt_version / mirt_sha
suppressMessages({
  library(mirt)
  library(jsonlite)
})

out_dir <- file.path("tests", "reference")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

set.seed(20261230)
J <- 10L
a <- matrix(0, J, 2)
a[1:5, 1] <- runif(5, 1.0, 2.0)
a[5:10, 2] <- runif(6, 1.0, 2.0)
d <- matrix(rnorm(J, 0, 0.8))
ref <- simdata(a, d, 1500L, itemtype = "2PL", sigma = matrix(c(1, 0.3, 0.3, 1), 2))
foc <- simdata(a, d, 1500L, itemtype = "2PL", mu = c(0.4, -0.2),
               sigma = matrix(c(1.3, 0.5, 0.5, 0.8), 2))
dat <- as.data.frame(rbind(ref, foc))
colnames(dat) <- sprintf("i%02d", seq_len(J))
grp <- factor(rep(c("ref", "foc"), each = 1500L), levels = c("ref", "foc"))
spec <- mirt.model("F1 = 1-5\nF2 = 5-10\nCOV = F1*F2")
inv <- c(colnames(dat), "free_means", "free_var")


coef_list <- function(m) {
  cf <- coef(m, printSE = TRUE)
  lapply(cf, function(g) lapply(g, function(x) {
    out <- as.list(x["par", ])
    se <- x["SE", ]
    names(se) <- paste0(colnames(x), "_se")
    c(out, as.list(se))
  }))
}

t0 <- proc.time()[3L]
em <- multipleGroup(dat, spec, group = grp, itemtype = "2PL", invariance = inv, quadpts = 41L,
                    SE = TRUE, SE.type = "Oakes", TOL = 1e-8, verbose = FALSE,
                    technical = list(theta_lim = c(-6, 6), NCYCLES = 20000L))
stopifnot(isTRUE(extract.mirt(em, "converged")))
em_seconds <- unname(proc.time()[3L] - t0)
cat(sprintf("EM: loglik=%.6f\n", extract.mirt(em, "logLik")))

mhrm <- list()
for (s in 1:3) {
  t0 <- proc.time()[3L]
  m <- multipleGroup(dat, spec, group = grp, itemtype = "2PL", invariance = inv,
                     method = "MHRM", SE = TRUE, SE.type = "MHRM", verbose = FALSE,
                     technical = list(set.seed = s))
  mhrm[[s]] <- list(seed = s, converged = isTRUE(extract.mirt(m, "converged")),
                    iterations = extract.mirt(m, "iterations"),
                    seconds = unname(proc.time()[3L] - t0), coef = coef_list(m))
  cat(sprintf("MHRM seed %d: iterations=%d\n", s, extract.mirt(m, "iterations")))
}

key <- apply(cbind(as.character(grp), dat), 1, paste, collapse = ",")
first <- !duplicated(key)
bundle <- list(
  meta = list(
    case = "v90_mhrm_multigroup",
    description = "V90: two-group confirmatory 2PL, D = 2, mirt MH-RM (3 seeds) and EM",
    r_version = R.version.string,
    mirt_version = mirt_version_string(), mirt_sha = mirt_commit_sha(),
    quadpts = 41L, theta_lim = c(-6, 6), grid_check = range(em@Model$Theta), TOL = 1e-8,
    converged = TRUE, em_seconds = em_seconds
  ),
  items = colnames(dat),
  patterns = unname(as.matrix(dat[first, ])),
  counts = as.integer(table(factor(key, levels = key[first]))),
  group = as.character(grp[first]),
  em = list(loglik = extract.mirt(em, "logLik"), coef = coef_list(em)),
  mhrm = mhrm
)
path <- file.path(out_dir, "v90_mhrm_multigroup.json")
write_json(bundle, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("wrote", path, "\n")
