# V76a reference values (VALIDATION.md V76: analytic rotation, DESIGN.md §41.6) from GPArotation.
# Run from the repository root:  Rscript validation/r/v76_rotation_reference.R
# Writes tests/reference/v76_rotation.json. CI does not run R; the JSON is committed.
#
# flexpyirt.rotate() is compared with GPArotation on fixed loading matrices, so no IRT estimation
# error enters: each rotation is run to a tight tolerance (eps = 1e-10) from the identity. Promax
# is mirt's own promax (Rotate()): varimax (stats::varimax, Kaiser-normalized; here with
# eps = 1e-14 so that its tolerance does not limit the comparison), the power-4 target and a
# least-squares fit, Phi = U^-1 U^-T. Loadings are reflected as mirt does (largest absolute loading
# of each column positive).
source(file.path("validation", "r", "setup.R"))  # recorded: mirt calls this GPArotation
suppressMessages({
  library(mirt)
  library(GPArotation)
  library(jsonlite)
})

out_dir <- file.path("tests", "reference")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

reflect <- function(L, Phi) {
  s <- apply(L, 2L, function(x) sign(x[which.max(abs(x))]))
  list(loadings = unname(t(s * t(L))), phi = unname(diag(s, length(s)) %*% Phi %*% diag(s, length(s))))
}

gpa <- function(A, method, oblique, normalize = FALSE, ...) {
  fun <- if (oblique) GPFoblq else GPForth
  r <- fun(A, method = method, normalize = normalize, eps = 1e-10, maxit = 100000L,
           methodArgs = list(...))
  Phi <- if (oblique) r$Phi else diag(ncol(A))
  out <- reflect(unclass(r$loadings), Phi)
  out$criterion <- r$Table[nrow(r$Table), 2L]
  out$converged <- isTRUE(r$convergence)
  out
}

mirt_promax <- function(A, m = 4) {
  xx <- varimax(A, eps = 1e-14)
  x <- xx$loadings
  Q <- x * abs(x)^(m - 1)
  U <- lm.fit(x, Q)$coefficients
  d <- diag(solve(t(U) %*% U))
  U <- U %*% diag(sqrt(d))
  z <- unclass(x %*% U)
  U <- xx$rotmat %*% U
  ui <- solve(U)
  out <- reflect(z, ui %*% t(ui))
  out$criterion <- NA_real_
  out$converged <- TRUE
  out
}

rotations <- function(A, target) {
  list(
    quartimin = gpa(A, "quartimin", TRUE),
    oblimin_0.5 = gpa(A, "oblimin", TRUE, gam = 0.5),
    oblimin_normalized = gpa(A, "oblimin", TRUE, normalize = TRUE),
    geomin_oblique = gpa(A, "geomin", TRUE, delta = 0.01),
    geomin_orthogonal = gpa(A, "geomin", FALSE, delta = 0.01),
    varimax = gpa(A, "varimax", FALSE),
    varimax_normalized = gpa(A, "varimax", FALSE, normalize = TRUE),
    quartimax = gpa(A, "quartimax", FALSE),
    target_oblique = gpa(A, "target", TRUE, Target = target),
    target_orthogonal = gpa(A, "target", FALSE, Target = target),
    promax = mirt_promax(A)
  )
}

# ---- Harman's 24 psychological tests: unrotated 4-factor ML loadings -------------------------
harman <- unclass(factanal(covmat = Harman74.cor, factors = 4, rotation = "none")$loadings)
harman_target <- matrix(NA_real_, nrow(harman), 4)
harman_target[1:4, 2:4] <- 0
harman_target[5:9, c(1, 3, 4)] <- 0
harman_target[10:13, c(1, 2, 4)] <- 0
harman_target[14:18, 1:3] <- 0

# ---- A 3-factor IRT-like loading matrix with cross-loadings ---------------------------------
set.seed(20261206)
lam <- matrix(0, 12, 3)
lam[1:4, 1] <- runif(4, 0.5, 0.8)
lam[5:8, 2] <- runif(4, 0.5, 0.8)
lam[9:12, 3] <- runif(4, 0.5, 0.8)
lam[c(4, 8), c(2, 3)] <- 0.3
rot <- qr.Q(qr(matrix(rnorm(9), 3, 3)))
irt <- lam %*% rot  # an arbitrary orientation, as an unrotated solution would have
irt_target <- matrix(NA_real_, 12, 3)
irt_target[1:3, 2:3] <- 0
irt_target[5:7, c(1, 3)] <- 0
irt_target[9:11, 1:2] <- 0

cases <- list(
  harman = list(loadings = unname(harman), target = harman_target,
                rotations = rotations(harman, harman_target)),
  irt3 = list(loadings = unname(irt), target = irt_target,
              rotations = rotations(irt, irt_target))
)

bundle <- list(
  meta = list(
    case = "v76_rotation",
    description = "V76a: analytic rotations of fixed loading matrices against GPArotation",
    r_version = R.version.string,
    mirt_version = mirt_version_string(), mirt_sha = mirt_commit_sha(),
    gparotation_version = as.character(packageVersion("GPArotation")),
    eps = 1e-10,
    converged = all(unlist(lapply(cases, function(x) lapply(x$rotations, `[[`, "converged"))))
  ),
  cases = cases
)

path <- file.path(out_dir, "v76_rotation.json")
write_json(bundle, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("wrote", path, "\n")
