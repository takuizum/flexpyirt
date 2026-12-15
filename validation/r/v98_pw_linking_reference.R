# V98 reference values (VALIDATION.md V98: precision-weighted linking, DESIGN.md §47, #315).
# Run from the repository root, after m5_linking_reference.R:
#   Rscript validation/r/v98_pw_linking_reference.R
# Writes tests/reference/v98_pw_linking.json. CI does not run R; the JSON is committed.
#
# mirt has no scale linking, so this script calls no mirt function. It reads the mirt calibrations
# of V20 (tests/reference/v20_linking.json: mirt's estimates and Oakes covariance blocks of the
# common items' free parameters) and computes precision-weighted linking in base R from the
# formulas (van der Linden & Barrett, 2016, Eqs. 44, 45, 61, 62), with hand-derived gradients:
#   u_j = a_j^src / a_j^tgt,   v_j = b_j^tgt - u_j b_j^src = (d_j^src - d_j^tgt) / a_j^tgt,
#   w_j = 1 / Var(u_j) and 1 / Var(v_j) (first-order delta method),
#   A = sum w^u u / sum w^u,   B = sum w^v v / sum w^v,
#   Cov(A, B) = J_s V_s J_s' + J_t V_t J_t' with the weights held fixed (full covariance), and
#   the paper's independent-item standard errors (sum w)^(-1/2) (Eq. 62).
# The mirt version is that of the V20 calibrations, copied into meta.
suppressMessages(library(jsonlite))

v20 <- fromJSON(file.path("tests", "reference", "v20_linking.json"), simplifyVector = TRUE)
out_dir <- file.path("tests", "reference")

side_block <- function(block) {
  labels <- block$labels
  list(
    item = labels[, 1],
    param = labels[, 2],
    values = as.numeric(block$values),
    vcov = as.matrix(block$vcov)
  )
}

pw_case <- function(key) {
  case <- v20$cases[[key]]
  items <- case$common_items
  src <- side_block(case$common_vcov$source)
  tgt <- side_block(case$common_vcov$target)
  pos <- function(side, item, param) which(side$item == item & side$param == param)
  n_items <- length(items)
  m_s <- length(src$values)
  m_t <- length(tgt$values)
  # Rows 1..J: u_j; rows J+1..2J: v_j. Columns: the side's free parameters.
  g_s <- matrix(0, 2 * n_items, m_s)
  g_t <- matrix(0, 2 * n_items, m_t)
  u <- v <- numeric(n_items)
  for (j in seq_len(n_items)) {
    ia_s <- pos(src, items[j], "a")
    id_s <- pos(src, items[j], "d")
    ia_t <- pos(tgt, items[j], "a")
    id_t <- pos(tgt, items[j], "d")
    a_s <- src$values[ia_s]
    d_s <- src$values[id_s]
    a_t <- tgt$values[ia_t]
    d_t <- tgt$values[id_t]
    u[j] <- a_s / a_t
    v[j] <- (d_s - d_t) / a_t
    g_s[j, ia_s] <- 1 / a_t
    g_t[j, ia_t] <- -a_s / a_t^2
    g_s[n_items + j, id_s] <- 1 / a_t
    g_t[n_items + j, id_t] <- -1 / a_t
    g_t[n_items + j, ia_t] <- -(d_s - d_t) / a_t^2
  }
  item_cov <- g_s %*% src$vcov %*% t(g_s) + g_t %*% tgt$vcov %*% t(g_t)
  var_u <- diag(item_cov)[seq_len(n_items)]
  var_v <- diag(item_cov)[n_items + seq_len(n_items)]
  cov_uv <- item_cov[cbind(seq_len(n_items), n_items + seq_len(n_items))]
  w_u <- 1 / var_u
  w_v <- 1 / var_v
  A <- sum(w_u * u) / sum(w_u)
  B <- sum(w_v * v) / sum(w_v)
  j_s <- rbind(
    colSums((w_u / sum(w_u)) * g_s[seq_len(n_items), , drop = FALSE]),
    colSums((w_v / sum(w_v)) * g_s[n_items + seq_len(n_items), , drop = FALSE])
  )
  j_t <- rbind(
    colSums((w_u / sum(w_u)) * g_t[seq_len(n_items), , drop = FALSE]),
    colSums((w_v / sum(w_v)) * g_t[n_items + seq_len(n_items), , drop = FALSE])
  )
  vcov_ab <- j_s %*% src$vcov %*% t(j_s) + j_t %*% tgt$vcov %*% t(j_t)
  list(
    meta = c(
      case$meta[c("case", "itemtype", "quadpts", "theta_lim", "converged")],
      list(
        description = paste0("V98 precision-weighted linking on ", case$meta$description),
        source_case = key,
        mirt_version = v20$meta$mirt_version,
        mirt_sha = v20$meta$mirt_sha
      )
    ),
    common_items = items,
    item_constants = list(
      u = u, v = v, u_se = sqrt(var_u), v_se = sqrt(var_v), cov_uv = cov_uv,
      u_weight = w_u / sum(w_u), v_weight = w_v / sum(w_v)
    ),
    A = A,
    B = B,
    vcov = unname(vcov_ab),
    A_se = sqrt(vcov_ab[1, 1]),
    B_se = sqrt(vcov_ab[2, 2]),
    A_se_independent = 1 / sqrt(sum(w_u)),
    B_se_independent = 1 / sqrt(sum(w_v))
  )
}

cases <- list(
  v98a_2pl = pw_case("v20a_2pl"),
  v98b_3pl = pw_case("v20d_3pl")
)

out <- list(
  meta = list(
    description = "V98: precision-weighted linking on the mirt calibrations of V20a and V20d",
    r_version = R.version.string,
    mirt_version = v20$meta$mirt_version,
    mirt_sha = v20$meta$mirt_sha,
    converged = TRUE,
    theta_lim = v20$meta$theta_lim,
    note = "Base R only; inputs are mirt's estimates and Oakes covariance blocks from v20_linking.json."
  ),
  cases = cases
)
write_json(out, file.path(out_dir, "v98_pw_linking.json"), auto_unbox = TRUE, digits = NA,
           pretty = TRUE)
cat("wrote", file.path(out_dir, "v98_pw_linking.json"), "\n")
for (k in names(cases)) {
  cat(k, ": A =", format(cases[[k]]$A, digits = 10), "(", format(cases[[k]]$A_se, digits = 6),
      ", indep", format(cases[[k]]$A_se_independent, digits = 6), ")  B =",
      format(cases[[k]]$B, digits = 10), "(", format(cases[[k]]$B_se, digits = 6), ")\n")
}
