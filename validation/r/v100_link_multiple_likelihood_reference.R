# V100 reference values (VALIDATION.md V100, DESIGN.md §35.18): likelihood-based simultaneous linking
# of several forms, which weights the item parameter estimates by their covariance matrices
# (Battauz, 2017), with equateMultiple. Run from the repository root:
#   Rscript validation/r/v100_link_multiple_likelihood_reference.R
# Writes tests/reference/v100_link_multiple_likelihood.json. CI does not run R; the JSON file is
# committed.
#
# Data: the forms of V70 (equateIRT's est2pl and est3pl, five forms of 20 items in a cycle,
# converted by modIRT()); the estimates and covariance matrices are read by the Python tests from
# tests/reference/v70_link_multiple.json, so they are not stored again.
#
# - multiec(method = "lik"), base forms 1 and 3: the profile likelihood with the full covariance
#   matrix of each form, standard errors by the delta method (obsinf = FALSE) and from the
#   observed information (obsinf = TRUE, stored for information only).
# - multiec(method = "indlik"), base form 1: the same with the variances only.
# multiec() minimizes with optim(method = "BFGS") at its default relative tolerance of 1e-8, which
# leaves the constants accurate to about 1e-5. Each case therefore also stores "polished"
# constants: the same objective functions of the package (profLikRcpp, ProfLik_unc_Rcpp, called
# with the arguments multiec() builds) minimized by nlminb() from multiec()'s solution to a
# gradient of rounding size, and the value of the objective there.
# mirt is not used, so this script is not in run_references.sh and is rerun by hand. setup.R is
# sourced so that meta records the installed mirt's commit like every reference.
source(file.path("validation", "r", "setup.R"))
suppressMessages({
  library(equateIRT)
  library(equateMultiple)
  library(data.table)
  library(numDeriv)
  library(jsonlite)
})

data(est2pl, package = "equateIRT")
data(est3pl, package = "equateIRT")
out_dir <- file.path("tests", "reference")
forms <- paste0("form", 1:5)

# The objective of multiec(method = "lik") as a function of c(A[-base], B[-base]): the argument
# construction is copied from equateMultiple:::multiec_lik (1.2.0).
lik_objective <- function(mods, base) {
  num.forms <- length(mods)
  itmparFull <- rbindlist(mapply(FUN = equateMultiple:::getitmpar, mods = mods, t = 1:num.forms,
                                 SIMPLIFY = FALSE))
  itmparFull[, items.t := paste(items, t, sep = ".")]
  itmpar <- equateMultiple:::delGussng(itmparFull)
  DscrmnNum <- grep("Dscrmn", itmpar$items)
  DffcltNum <- grep("Dffclt", itmpar$items)
  varFull <- lapply(mods, FUN = function(x) x$var)
  for (i in seq_along(varFull)) {
    rownames(varFull[[i]]) <- colnames(varFull[[i]]) <- paste(rownames(varFull[[i]]), i, sep = ".")
  }
  itmvar <- lapply(varFull, equateMultiple:::delGussng2)
  X <- model.matrix(~ factor(items) - 1, data = itmpar)
  X_list <- lapply(1:num.forms, function(f) X[itmpar$t == f, ])
  pos <- match(itmpar$items, substr(colnames(X), 14, 100))
  function(par) {
    equateMultiple:::profLikRcpp(par = par, coef = itmpar$coef, t = itmpar$t - 1, X_list = X_list,
                                 itmvar = itmvar, numforms = num.forms,
                                 notbase = (1:num.forms)[-base] - 1, DffcltNum = DffcltNum - 1,
                                 DscrmnNum = DscrmnNum - 1, pos = pos - 1)
  }
}

# The objective of multiec(method = "indlik"): copied from equateMultiple:::multiec_lik_unc.
indlik_objective <- function(mods, base) {
  num.forms <- length(mods)
  itms <- sort(unique(unlist(lapply(mods, function(x) names(x$coef)))))
  tab <- data.frame(itms = itms)
  tab_vars <- data.frame(itms = itms)
  for (k in 1:num.forms) {
    tab <- merge(tab, mods[[k]]$coef, by.x = "itms", by.y = 0, all = TRUE,
                 suffixes = c(k - 1, k))
    tab_vars <- merge(tab_vars, diag(mods[[k]]$var), by.x = "itms", by.y = 0, all = TRUE,
                      suffixes = c(k - 1, k))
  }
  type <- substr(as.character(tab$itms), 1, 6)
  bj1T <- as.matrix(tab[type == "Dffclt", ][, -1])
  aj1T <- as.matrix(tab[type == "Dscrmn", ][, -1])
  var_bj1T <- as.matrix(tab_vars[type == "Dffclt", ][, -1])
  var_aj1T <- as.matrix(tab_vars[type == "Dscrmn", ][, -1])
  function(par) {
    equateMultiple:::ProfLik_unc_Rcpp(par = par, notbase = (1:num.forms)[-base] - 1,
                                      numforms = num.forms, aj1T = aj1T, bj1T = bj1T,
                                      var_aj1T = var_aj1T, var_bj1T = var_bj1T, Xmat = NULL)
  }
}

polish <- function(objective, start) {
  best <- start
  for (round in 1:5) {
    opt <- nlminb(best, objective, control = list(rel.tol = 1e-15, x.tol = 1e-15, abs.tol = 0,
                                                  eval.max = 5000, iter.max = 5000))
    best <- opt$par
  }
  gradient <- grad(objective, best, method = "Richardson")
  list(par = best, value = objective(best), grad_max = max(abs(gradient)))
}

result_json <- function(r, objective, base) {
  T <- length(r$A)
  fine <- polish(objective, c(r$A[-base], r$B[-base]))
  A <- rep(1, T); B <- rep(0, T)
  A[-base] <- fine$par[1:(T - 1)]
  B[-base] <- fine$par[T:(2 * T - 2)]
  list(A = unname(r$A), B = unname(r$B), A_se = unname(r$se.A), B_se = unname(r$se.B),
       vcov = unname(as.matrix(r$varAB)), vcov_names = I(rownames(r$varAB)),
       convergence = r$convergence, base = base,
       A_polished = A, B_polished = B, objective_polished = fine$value,
       objective_multiec = objective(c(r$A[-base], r$B[-base])),
       objective_grad_max = fine$grad_max)
}

converged <- TRUE
datasets <- list()
for (key in c("2pl", "3pl")) {
  est <- if (key == "2pl") est2pl else est3pl
  mods <- modIRT(coef = est$coef, var = est$var, names = forms, display = FALSE)
  cases <- list()
  for (spec in list(list("likelihood", "lik", 1), list("likelihood_base3", "lik", 3),
                    list("independent_likelihood", "indlik", 1))) {
    base <- spec[[3]]
    if (spec[[2]] == "lik") {
      r <- multiec(mods = mods, base = base, method = "lik", se = TRUE, obsinf = FALSE,
                   trace = FALSE)
      objective <- lik_objective(mods, base)
    } else {
      r <- multiec(mods = mods, base = base, method = "indlik", se = TRUE, trace = FALSE)
      objective <- indlik_objective(mods, base)
    }
    if (r$convergence != 0) converged <- FALSE
    case <- result_json(r, objective, base)
    case$method <- spec[[2]]
    if (spec[[2]] == "lik") {
      info <- multiec(mods = mods, base = base, method = "lik", se = TRUE, obsinf = TRUE,
                      trace = FALSE)
      case$vcov_observed_information <- unname(as.matrix(info$varAB))
    }
    cases[[spec[[1]]]] <- case
  }
  datasets[[key]] <- list(cases = cases)
}

res <- list(
  meta = list(case = "v100_link_multiple_likelihood",
              description = paste("V100: likelihood-based multiple equating coefficients",
                                  "(multiec lik, indlik) on equateIRT's est2pl and est3pl"),
              r_version = R.version.string, mirt_version = mirt_version_string(),
              mirt_sha = mirt_commit_sha(),
              equateIRT_version = as.character(packageVersion("equateIRT")),
              equateMultiple_version = as.character(packageVersion("equateMultiple")),
              converged = converged),
  form_names = forms,
  datasets = datasets
)
path <- file.path(out_dir, "v100_link_multiple_likelihood.json")
write_json(res, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("wrote", path, "\n")
