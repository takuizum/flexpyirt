# V70 reference values (VALIDATION.md V70, DESIGN.md §35, #180): simultaneous linking of several
# forms (multiple equating coefficients) with equateMultiple. Run from the repository root:
#   Rscript validation/r/v70_link_multiple_reference.R
# Writes tests/reference/v70_link_multiple.json. CI does not run R; the JSON file is committed.
#
# Data: equateIRT's est2pl and est3pl, five forms each (20 items; forms 1-2, 2-3, 3-4, 4-5 and 5-1
# share 10 items, so the linkage plan is a cycle). modIRT() turns them into the IRT
# parameterization (Gussng c on the probability scale, Dffclt b, Dscrmn a: P = c + (1 - c)
# logistic(a (theta - b))) with the covariance matrices transformed by the delta method; those are
# stored. No parameters are estimated here: the Python tests fix flexpyirt fits at these estimates
# and covariance matrices.
#
# - multiec() with the methods mean-mean, mean-gmean, irf (Haebara) and trf (Stocking-Lord), base
#   form 1; irf also with base form 3. irf and trf use statmod::gauss.quad.prob(30, "normal") on
#   every form's own scale (stored).
# - score() of the irf, base 1 result: true-score (TSE) and observed-score equating (OSE,
#   synthetic weight 0.5, populations on 61 equispaced nodes with N(0, 1) weights), with standard
#   errors, for the 2PL forms.
# mirt is not used, so this script is not in run_references.sh (which lists the scripts that
# load mirt) and is rerun by hand. setup.R is sourced so that meta records the installed mirt's
# commit like every reference in tests/reference/ (tests/test_reference_provenance.py).
source(file.path("validation", "r", "setup.R"))
suppressMessages({
  library(equateIRT)
  library(equateMultiple)
  library(statmod)
  library(jsonlite)
})

data(est2pl, package = "equateIRT")
data(est3pl, package = "equateIRT")
out_dir <- file.path("tests", "reference")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

forms <- paste0("form", 1:5)
gq <- gauss.quad.prob(30, dist = "normal")
ose_nodes <- seq(-6, 6, length.out = 61)
ose_weights <- dnorm(ose_nodes) / sum(dnorm(ose_nodes))

form_json <- function(m) {
  co <- m$coef
  list(names = I(names(co)), values = unname(co), vcov = unname(as.matrix(m$var)),
       vcov_names = I(rownames(m$var)))
}

result_json <- function(r) {
  T <- length(r$A)
  out <- list(A = unname(r$A), B = unname(r$B), A_se = unname(r$se.A), B_se = unname(r$se.B),
              vcov = unname(as.matrix(r$varAB)), vcov_names = I(rownames(r$varAB)))
  if (!is.null(r$convergence)) out$convergence <- r$convergence
  out
}

converged <- TRUE
datasets <- list()
for (key in c("2pl", "3pl")) {
  est <- if (key == "2pl") est2pl else est3pl
  mods <- modIRT(coef = est$coef, var = est$var, names = forms, display = FALSE)
  cases <- list()
  for (spec in list(list("mean_mean", "mean-mean", 1), list("mean_geometric_mean", "mean-gmean", 1),
                    list("haebara", "irf", 1), list("stocking_lord", "trf", 1),
                    list("haebara_base3", "irf", 3))) {
    r <- multiec(mods = mods, base = spec[[3]], method = spec[[2]], se = TRUE, nq = 30,
                 trace = FALSE)
    if (!is.null(r$convergence) && r$convergence != 0) converged <- FALSE
    case <- result_json(r)
    case$method <- spec[[2]]
    case$base <- spec[[3]]
    if (key == "2pl" && spec[[1]] == "haebara") {
      tse <- score(r, method = "TSE", se = TRUE)
      ose <- score(r, method = "OSE", se = TRUE, w = 0.5, theta = ose_nodes,
                   weights = ose_weights)
      case$tse <- as.list(tse)
      case$ose <- as.list(ose)
    }
    cases[[spec[[1]]]] <- case
  }
  datasets[[key]] <- list(forms = lapply(mods, form_json), cases = cases)
}

res <- list(
  meta = list(case = "v70_link_multiple",
              description = paste("V70: multiple equating coefficients (multiec) on equateIRT's",
                                  "est2pl and est3pl, five forms"),
              r_version = R.version.string, mirt_version = mirt_version_string(),
              mirt_sha = mirt_commit_sha(),
              equateIRT_version = as.character(packageVersion("equateIRT")),
              equateMultiple_version = as.character(packageVersion("equateMultiple")),
              statmod_version = as.character(packageVersion("statmod")),
              converged = converged),
  form_names = forms,
  link_nodes = gq$nodes, link_weights = gq$weights,
  ose_nodes = ose_nodes, ose_weights = ose_weights, synthetic_weight = 0.5,
  datasets = datasets
)
path <- file.path(out_dir, "v70_link_multiple.json")
write_json(res, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("wrote", path, "\n")
