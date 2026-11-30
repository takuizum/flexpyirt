# V63 reference values (VALIDATION.md V63, DESIGN.md §35, #180): standard errors of IRT equated
# scores and chain linking, with equateIRT. Run from the repository root:
#   Rscript validation/r/v63_equating_se_reference.R
# Writes tests/reference/v63_equating_se.json. CI does not run R; the JSON file is committed.
#
# Data: equateIRT's est2pl, forms test1, test2 and test3 (2PL, 20 items each, separate
# calibrations; test1 and test2 share I1-I10, test2 and test3 share I11-I20). est2pl gives each
# form's estimates (intercept d, slope a: P = logistic(d + a theta)) and their covariance matrix
# in the order (d_1..d_20, a_1..a_20). No parameters are estimated here: the Python tests fix
# flexpyirt fits at these estimates and covariance matrices.
#
# - Direct links test1 -> test2 and test2 -> test3 by Haebara and Stocking-Lord (direc(),
#   nlminb; quadrature: statmod::gauss.quad.prob(30, "normal") on the target form's scale, stored).
# - Chain link test1 -> test2 -> test3 (chainec()).
# - Equated scores and their standard errors (score(..., se = TRUE)): true-score equating (TSE)
#   and observed-score equating (OSE, synthetic weight 0.5, populations on the stored grid) for
#   test1 -> test2 (direct) and test1 -> test3 (chain).
# mirt is not used, so this script is not in run_references.sh (which lists the scripts that
# load mirt) and is rerun by hand. setup.R is sourced so that meta records the installed mirt's
# commit like every reference in tests/reference/ (tests/test_reference_provenance.py).
source(file.path("validation", "r", "setup.R"))
suppressMessages({
  library(equateIRT)
  library(statmod)
  library(jsonlite)
})

out_dir <- file.path("tests", "reference")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

data(est2pl)
forms <- c("test1", "test2", "test3")
mods <- modIRT(coef = est2pl$coef[1:3], var = est2pl$var[1:3], names = forms, display = FALSE)
gq <- gauss.quad.prob(30, dist = "normal")
# Populations of observed-score equating: 61 equispaced nodes on [-6, 6], N(0, 1) weights.
ose_nodes <- seq(-6, 6, length.out = 61)
ose_weights <- dnorm(ose_nodes) / sum(dnorm(ose_nodes))

form_json <- function(k) {
  co <- est2pl$coef[[k]]
  list(items = I(rownames(co)), d = unname(co[, 1]), a = unname(co[, 2]),
       vcov = unname(est2pl$var[[k]]))
}

link_json <- function(l) {
  list(A = unname(l$A[1]), B = unname(l$B[1]),
       vcov = unname(l$varAB))
}

score_json <- function(sc) {
  out <- list(score = sc[[grep("^test", names(sc))[1]]], equated = sc[[grep("^test", names(sc))[2]]],
              se = sc$StdErr)
  if ("theta" %in% names(sc)) out$theta <- sc$theta
  out
}

cases <- list()
converged <- TRUE
for (method in c("Haebara", "Stocking-Lord")) {
  key <- if (method == "Haebara") "haebara" else "stocking_lord"
  links <- alldirec(mods = mods, method = method)
  l12 <- links[["test1.test2"]]
  l23 <- links[["test2.test3"]]
  ch <- chainec(direclist = links, pths = forms)
  ch13 <- ch[[1]]
  tse12 <- score(l12, method = "TSE", se = TRUE)
  ose12 <- score(l12, method = "OSE", se = TRUE, w = 0.5, theta = ose_nodes,
                 weights = ose_weights)
  tse13 <- score(ch13, method = "TSE", se = TRUE)
  ose13 <- score(ch13, method = "OSE", se = TRUE, w = 0.5, theta = ose_nodes,
                 weights = ose_weights)
  cases[[key]] <- list(
    link12 = link_json(l12), link23 = link_json(l23), chain13 = link_json(ch13),
    tse12 = score_json(tse12), ose12 = score_json(ose12),
    tse13 = score_json(tse13), ose13 = score_json(ose13)
  )
}

res <- list(
  meta = list(case = "v63_equating_se",
              description = paste("V63: equated-score SEs and chain linking, equateIRT est2pl",
                                  "test1-test3 (2PL)"),
              r_version = R.version.string, mirt_version = mirt_version_string(),
              mirt_sha = mirt_commit_sha(),
              equateIRT_version = as.character(packageVersion("equateIRT")),
              statmod_version = as.character(packageVersion("statmod")),
              converged = converged),
  forms = lapply(setNames(1:3, forms), form_json),
  link_nodes = gq$nodes, link_weights = gq$weights,
  ose_nodes = ose_nodes, ose_weights = ose_weights, synthetic_weight = 0.5,
  cases = cases
)
path <- file.path(out_dir, "v63_equating_se.json")
write_json(res, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("wrote", path, "\n")
