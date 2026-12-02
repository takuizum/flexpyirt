# V72 reference values (VALIDATION.md V72: standard errors of rotated loadings, DESIGN.md §41.7).
# Run from the repository root, after v70_exploratory_reference.R:
#   Rscript validation/r/v72_rotation_se_reference.R
# Writes tests/reference/v72_rotation_se.json. CI does not run R; the JSON is committed.
#
# mirt reports no standard errors for rotated loadings. The reference is an independent numerical
# delta method: refit the V70 data with mirt (same settings), take mirt's Oakes covariance of the
# free slopes, and differentiate the rotated quantities with respect to the slopes by central
# differences (numDeriv::jacobian, Richardson). Each evaluation standardizes the slopes,
# lambda = (a / 1.702) / sqrt(1 + ||a / 1.702||^2), and reruns GPArotation from the rotation at
# the estimate (Tmat = T_hat, eps = 1e-13), so the derivative follows the same local minimum.
# Columns are reflected with the signs fixed at the estimate (largest absolute loading positive).
# Intercepts do not enter the loadings, so only the slope block of the covariance is used.
source(file.path("validation", "r", "setup.R"))  # mirt from GitHub; mirt_version / mirt_sha
suppressMessages({
  library(mirt)
  library(jsonlite)
  library(GPArotation)
  library(numDeriv)
})

ref <- fromJSON(file.path("tests", "reference", "v70_exploratory.json"), simplifyVector = TRUE)
out_dir <- file.path("tests", "reference")

standardize <- function(a) {
  s <- a / 1.702
  s / sqrt(1 + rowSums(s^2))
}

rotations <- list(
  oblimin = list(method = "oblimin", oblique = TRUE),
  geominQ = list(method = "geomin", oblique = TRUE),
  varimax = list(method = "varimax", oblique = FALSE)
)

run_case <- function(key) {
  case <- ref$cases[[key]]
  D <- case$meta$n_factors
  items <- case$items
  dat <- as.data.frame(case$patterns[rep(seq_len(nrow(case$patterns)), case$counts), ])
  colnames(dat) <- items
  m <- mirt(dat, D, itemtype = case$meta$itemtype, quadpts = case$meta$quadpts,
            SE = TRUE, SE.type = "Oakes", TOL = 1e-8,
            technical = list(theta_lim = case$meta$theta_lim, NCYCLES = 20000L),
            verbose = FALSE)
  stopifnot(isTRUE(extract.mirt(m, "converged")))
  v <- mod2values(m)
  slope_names <- paste0("a", seq_len(D))
  rows <- v$name %in% slope_names & v$est
  parnum <- v$parnum[rows]
  item_idx <- match(v$item[rows], items)
  fac_idx <- match(v$name[rows], slope_names)
  vc <- vcov(m)
  vc_num <- as.integer(sub("^.*\\.", "", colnames(vc)))
  pos <- match(parnum, vc_num)
  stopifnot(!anyNA(pos))
  V <- vc[pos, pos]
  eta <- v$value[rows]
  A_of <- function(e) {
    A <- matrix(0, length(items), D)
    A[cbind(item_idx, fac_idx)] <- e
    A
  }
  out <- list()
  for (rname in names(rotations)) {
    spec <- rotations[[rname]]
    fun <- if (spec$oblique) GPFoblq else GPForth
    lam_hat <- standardize(A_of(eta))
    fit0 <- fun(lam_hat, method = spec$method, eps = 1e-13, maxit = 100000L)
    T_hat <- fit0$Th
    s <- apply(unclass(fit0$loadings), 2L, function(x) sign(x[which.max(abs(x))]))
    g <- function(e) {
      A <- A_of(e)
      r <- fun(standardize(A), Tmat = T_hat, method = spec$method, eps = 1e-13, maxit = 100000L)
      Tm <- r$Th
      tr <- if (spec$oblique) t(solve(Tm)) else Tm
      L <- unclass(r$loadings) %*% diag(s)
      As <- A %*% tr %*% diag(s)
      Phi <- if (spec$oblique) diag(s) %*% (t(Tm) %*% Tm) %*% diag(s) else diag(D)
      c(as.vector(t(L)), Phi[upper.tri(Phi)], as.vector(t(As)))
    }
    J <- jacobian(g, eta, method = "Richardson")
    se <- sqrt(pmax(diag(J %*% V %*% t(J)), 0))
    n <- length(items) * D
    n_phi <- D * (D - 1) / 2
    val <- g(eta)
    out[[rname]] <- list(
      pattern = matrix(val[seq_len(n)], ncol = D, byrow = TRUE),
      pattern_se = matrix(se[seq_len(n)], ncol = D, byrow = TRUE),
      phi_se = if (spec$oblique) se[n + seq_len(n_phi)] else NULL,
      slopes_se = matrix(se[n + n_phi + seq_len(n)], ncol = D, byrow = TRUE)
    )
  }
  cat(sprintf("%s: done\n", key))
  list(
    meta = list(case = key, n_factors = D, converged = TRUE,
                loglik = extract.mirt(m, "logLik")),
    rotations = out
  )
}

cases <- list(`2pl_2d` = run_case("2pl_2d"), `2pl_3d` = run_case("2pl_3d"))

bundle <- list(
  meta = list(
    case = "v72_rotation_se",
    description = "V72: delta-method SEs of rotated loadings (numDeriv over GPArotation, mirt vcov)",
    r_version = R.version.string,
    mirt_version = mirt_version_string(), mirt_sha = mirt_commit_sha(),
    gparotation_version = as.character(packageVersion("GPArotation")),
    converged = TRUE
  ),
  cases = cases
)
path <- file.path(out_dir, "v72_rotation_se.json")
write_json(bundle, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("wrote", path, "\n")
