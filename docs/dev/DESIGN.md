# flexpyirt design (DESIGN)

English | [日本語](DESIGN.ja.md)

> Status: draft v0.2 (2026-11-20, reflects the M1 implementation). Decisions are marked
> "Decision"; open questions are in §12 "Open questions".

## 1. Goals and non-goals

### Goals
- A Python IRT estimation library built around **marginal maximum likelihood estimation (MMLE) with
  the Bock–Aitkin EM algorithm (BA-EM; Bock & Aitkin, 1981)**.
- Provide, with a Pythonic API, what R `mirt` does in practice:
  - multiple-group calibration (equality constraints across groups, partial anchors)
  - fixed item parameter calibration (FIPC)
  - flexible latent distributions (Normal / Empirical Histogram / Davidian curves / normal
    mixtures)
  - priors on item parameters (Bayes modal = MAP estimation; EM finds the posterior mode)
  - standard errors (Oakes' 1999 identity, via automatic differentiation)
- jit, vmap and GPU support through JAX, and easy extension through autodiff (new item models and
  linking criteria without hand-written derivatives).

### Non-goals (at least for v1)
- Covering every feature of R `mirt`. MCEM, CDM and CAT are out of scope (exploratory MIRT,
  including six or more factors through adaptive QMC: §41; MH-RM as a second, stochastic
  estimator: §42; Bayesian estimation by Gibbs sampling, experimental: §43; stochastic
  optimisation with MALA and minibatches: §46).
- Reproducing R's `mirt.model` string syntax.
- Beating mirt (C++) on speed for its own sake. Small problems may lose to jit compilation time.
  The selling points are "verified correctness" and "differentiable, extensible".

## 2. Layers

```
┌──────────────────────────────────────────────────────────────┐
│ ① Spec layer (written by the user, immutable)                │
│   Model, ItemSpec(TwoPL, GRM, ...), Group, LatentSpec(Normal, │
│   EmpiricalHistogram), Prior, constraints (fix / equal)       │
├──────────────────────────────────────────────────────────────┤
│ ② Compile layer (Python, validation)                         │
│   Spec + Data → ParameterTable (like mirt's pars='values')    │
│   → FreeMap (free-parameter vector ⇄ all parameters)          │
│   → response-pattern compression, padding, identification     │
├──────────────────────────────────────────────────────────────┤
│ ③ Core layer (pure JAX, jit)                                  │
│   e_step, m_step_items, m_step_latent, em_loop(lax.while_loop) │
│   squarem, oakes_information, scoring                         │
├──────────────────────────────────────────────────────────────┤
│ ④ Result layer (Python)                                       │
│   FitResult: parameter tables (DataFrame), SE, logLik,        │
│   AIC/BIC, convergence history, score(), summary(), repr_html │
└──────────────────────────────────────────────────────────────┘
```

**Decision**: ③ knows nothing about names, strings or DataFrames. Its inputs and outputs are
pytrees only (nested `jax.Array`s and our own frozen dataclasses registered with
`@jax.tree_util.register_dataclass`, not `NamedTuple` / `flax.struct`).

## 3. Notation

| Symbol | Meaning |
|---|---|
| $g=1..G$ | Groups (populations); $g=1$ is the reference group |
| $j=1..J$ | Items |
| $p$ | Unique response patterns within a group; $c_p$ is its frequency |
| $q=1..Q$ | Quadrature nodes $\theta_q$ |
| $w_{gq}$ | Quadrature weights of group $g$'s latent distribution ($\sum_q w_{gq}=1$) |
| $\xi_j^{(g)}$ | Parameters of item $j$ in group $g$ (identical across groups under equality constraints) |
| $\eta$ | Free-parameter vector (expanded into the parameters of $\xi$ and $w$ by the FreeMap) |

## 4. Algorithms

### 4.1 Preprocessing: response-pattern compression
- Make each group's response matrix (missing as `-1`) unique to get frequencies $c_p$. With
  sampling weights, $c_p$ is the sum of the weights of the rows with pattern $p$ (§17.4).
- To limit jit recompilation, **pad the number of patterns to a bucket** (rows with frequency 0).
  The buckets are $\{1, 1.5\}\times 2^k$ with at least 8 rows (8, 12, 16, 24, 32, 48, ...;
  `pattern_bucket`, #152): the padded size is at most 1.5 (on average about 1.2) times the number
  of patterns, against 2 (about 1.4) with powers of two, at the cost of twice as many possible
  compiled shapes. Padding rows have count 0 and add exactly nothing to the likelihood, the
  expected counts or their derivatives. Chunked consumers (Oakes cross term, scores of the
  sandwich) pad to their own chunk sizes and do not assume a power of two.
- Groups have different numbers of patterns, so all groups are concatenated into one array plus
  a `group_index` (no per-group Python loop inside jit).

### 4.2 E-step
For each pattern and node,
$$\ell_{pq}=\sum_j m_{pj}\log P_j(y_{pj}\mid\theta_q;\xi_j^{(g)}),\qquad m_{pj}=\mathbf 1[y_{pj}\ \text{observed}]$$
$$h_{pq}=\operatorname{softmax}_q\big(\ell_{pq}+\log w_{g(p)q}\big)$$
Expected counts ("artificial data"):
$$\bar n_{gq}=\sum_{p\in g}c_p h_{pq},\qquad \bar r_{gjkq}=\sum_{p\in g}c_p h_{pq}\mathbf 1[y_{pj}=k]$$
Marginal log-likelihood: $\ell(\eta)=\sum_p c_p\operatorname{logsumexp}_q(\ell_{pq}+\log w_{g(p)q})$.

Implementation note: $\bar r$ is an einsum of `one_hot(y)` and $c_p h_{pq}$. To avoid
$P\times J\times K\times Q$ memory, contract the `(P,Q)` weights with the `(P,J,K)` one-hot to get
`(G,J,K,Q)` directly.

**Fast paths (#152).** None changes the result beyond summation order (the tests compare each with
the generic path to $10^{-12}$ at fixed parameters), and none changes the `ItemKernel` protocol.

- *Complete families.* `compile_problem` marks a family `complete` (a static flag of
  `FamilyBlock`) when no real pattern row has a missing response to its items. Every item is then
  observed, so with category 0 as the reference
  $$\ell_{pq}=\sum_j\log P_{j0}(\theta_q)+\sum_j\sum_{k\ge1}\mathbf 1[y_{pj}=k]\,\Delta_{jkq},\qquad
  \Delta_{jkq}=\log P_{jk}(\theta_q)-\log P_{j0}(\theta_q),$$
  $$\bar r_{gj0q}=\bar n_{gq}-\sum_{k\ge1}\bar r_{gjkq}.$$
  The first sum is one `(G,Q)` offset; the contractions with the patterns run over $K_f-1$
  categories instead of $K_f$, which halves them for dichotomous items. The flag is computed
  from the compiled responses; code that replaces `y` afterwards (`_jsi.without_item`, the
  sandwich's middle matrix) goes through `_core.with_responses`, which resets every flag to
  `False`, the always-correct generic path. With missing responses the same split needs an
  observed-mask product as wide as the one-hot it replaces, so it is not used.
  $\bar r_{gj0q}$ is a difference, so a cell whose true value is far below
  $\bar n_{gq}$ carries an absolute error of order $\epsilon\,\bar n_{gq}$ (and may be
  $-10^{-12}$ instead of 0); the M-step objective weights it by $\log P_{j0}$ and is unaffected
  at that level.
- *Rank-$D$ contrasts.* For the exact built-in `DichotomousKernel` (2PL, Rasch) and `GPCMKernel`
  (GPCM, PCM) types, $\Delta_{jkq}=k\,\mathbf a_j^\top\boldsymbol\theta_q+d_{jk}$
  ($\log\sigma(z)-\log\sigma(-z)=z$ for the 2PL). A complete family then contracts the patterns
  with the `(J_f, K_f-1, D+1)` coefficients $(k\mathbf a_j, d_{jk})$ and multiplies the `(P, D+1)`
  result once by $(\boldsymbol\theta_q, 1)$: $O(PJ_fK_fD+PDQ)$ instead of $O(PJ_fK_fQ)$ for the
  log joint (the expected counts still need the full $O(PJ_fK_fQ)$ product; EM avoids them, next
  item but one). The dispatch is
  internal (`_core._is_rank_d`, an exact `type` check), so subclasses and user kernels keep the
  generic path. The offset still comes from the kernel's own $\log P_{j0}$.
- *Extreme parameters (#193).* The split adds the offset and the contrasts, which at an extreme
  slope ($a\approx10^{25}$, reached when EM is pushed far out, e.g. by a profile likelihood) are
  both about $\pm10^{26}$ and cancel catastrophically in float64: the marginal log-likelihood came
  out above the saturated one. Two guards keep the split exact enough everywhere:
  (1) the E-step's item tables use $\log P$ floored at `LOG_PROB_FLOOR` $=-10^4$ (in every path, so
  there is one definition of the likelihood; a probability below $e^{-10^4}$ is 0 in float64
  anyway), which bounds the cancelling terms and the rounding error by about $J\cdot10^4\varepsilon$;
  (2) a rank-$D$ family whose linear predictors exceed `RANK_D_MAX_LOGIT` $=10^3$ anywhere on the grid
  takes the generic split with the floored tables instead (`lax.cond` on a scalar flag computed from
  the item parameters; the predicate does not depend on the patterns, so it stays a branch under the
  blocked E-step's `vmap`). Within $10^3$, $\log P\ge-10^3-\log K$, so the floor is inactive and the
  two splits are the same function. Callers that use the probabilities themselves
  (`_item_log_probs`: information, M2, simulation, the M-step and Oakes tables) are unchanged.
  `tests/test_extreme_parameters.py` compares the marginal log-likelihood with a direct sum over
  patterns and nodes at slopes of $10^{18}$–$10^{25}$ (3PL, 2PL, GPCM, with and without missing
  responses, $10^{-9}$ relative). Speed is unchanged (2PL 20000×40 E-step 9.89 ms before and after).
- *Moments instead of expected counts (#283).* For a rank-$D$ family the item part of $Q$ (§4.3)
  needs the table $\bar r$ only through its first moments. With
  $\log P_{jk}=\log P_{j0}+k\,\mathbf a_j^\top\boldsymbol\theta+d_{jk}$ and
  $\bar r_{j0q}=\bar n_q-\sum_{k\ge1}\bar r_{jkq}$,
  $$Q_j(\xi_j)=\sum_{k\ge1}(k\,\mathbf a_j,\,d_{jk})\,\mathbf T_{jk}^\top
  +\sum_q\bar n_q\log P_{j0}(\boldsymbol\theta_q;\xi_j)+\log\pi(\xi_j),$$
  $$\mathbf T_{jk}=\sum_q\bar r_{jkq}(\boldsymbol\theta_q,1)
  =\sum_pc_p\mathbf 1[y_{pj}=k]\,(\bar{\boldsymbol\theta}_p,1),\qquad
  \bar{\boldsymbol\theta}_p=\sum_qh_{pq}\boldsymbol\theta_q .$$
  For the 2PL the gradient is
  $\sum_pc_py_{pj}\bar{\boldsymbol\theta}_p-\sum_q\bar n_q\sigma(z_{jq})\boldsymbol\theta_q$ in
  $\mathbf a_j$. The posterior means cost $O(PQD)$ once, the item sums $O(PJ_fK_fD)$; no
  $P\times J_f\times Q$ product is left. The function is the same, so are its maxima, the
  priors, the equality constraints and SQUAREM / Anderson (their stored counts hold
  $\mathbf T$ in place of $\bar r$).
  - *Who reads the table.* Oakes' information (own Hessian and centering), `item_fit()`, DIF,
    `project()`, item designs and batched fits (§30) read $\bar r$. They are unchanged: the form is a
    static flag, `CompiledProblem.moments`, set by `_core.with_moments` only on the copy that
    `fit()` hands to the EM loop. With the flag, `ExpectedCounts.r` of such a family has no node
    axis (length 0), so a reader of the table that got it by mistake fails on the shape.
  - *Rule.* One group, `float64`, no 16-bit E-step, and at least `MOMENT_MIN_CONTRASTS` $=5$
    contrasts $\sum_j(K_j-1)$ per factor in the rank-$D$ families. Other families of the same
    model (GRM, 3PL, 4PL, nominal, user kernels, any family with a missing response) keep their
    tables. The nominal model does not fit: its scoring parameters $\mathrm{ak}_k$ are free, so
    its contrast is linear in $\boldsymbol\theta$ but not covered by the $(k\mathbf a,d_k)$
    coefficients; it could be added the same way.
  - *Steep items.* $\mathbf T$ minus its model value is a difference of sums over all persons, so
    the gradient is known to about $\varepsilon N$ absolutely; the table form keeps relative
    precision node by node. For slopes of 20 and 40 on the 41-point grid the two agree to
    $2\times10^{-11}$ after five iterations, but at a slope of 150 the information about the slope
    ($10^{-20}$) is below the round-off and the Newton step from moments reaches $10^{26}$. After
    the run `fit()` therefore checks the adjacent-category logits
    $|\mathbf a_j^\top\boldsymbol\theta_q+d_{jk}-d_{j,k-1}|$ on the grid
    (`_core.moments_reliable`): above `MOMENT_MAX_LOGIT` $=100$, or with a non-finite estimate,
    the run is discarded and repeated with the table from the same start.
  - *Chunks of patterns.* If every family uses moments (and there are no covariates or
    testlets), nothing of shape $(P,Q)$ leaves the E-step. When $P\times Q$ exceeds 32 MiB it
    runs over chunks of patterns whose `(B, Q)` arrays are at most 16 MiB, so the working memory
    is $O(BQ+PJK)$ instead of $O(PQ)$.
- *One group.* Without groups the expected counts are a plain `(J_f K_f, P) × (P, Q)` product,
  without the `(P, G)` group one-hot of the multi-group einsum (which XLA did not reduce to a
  matrix product: about 2.7× slower at `P = 24576`, `J = 40`, `Q = 61`).
- *One exponential.* $h_{pq}$ and $\log\sum_q e^{\lambda_{pq}}$ share
  $e_{pq}=\exp(\lambda_{pq}-\max_q\lambda_{pq})$ instead of a `logsumexp` followed by a second
  `exp`.

The bifactor / two-tier E-step (§17.1) keeps the generic one-hot path.

*Measured (#152).* Warm `fit()` time, plain EM, `se=None`, minimum of two back-to-back runs on 8
pinned CPU cores, against the code just before #152 (s): 2PL 20000×40 0.922 → 0.612; 2PL 5000×40
0.298 → 0.235; 3PL 5000×30 0.504 → 0.337; GRM(4) 0.178 → 0.187; GPCM(4) 0.335 → 0.303; 2D MIRT
5000×20 0.850 → 0.649; two groups 1.028 → 0.629. GRM has no rank-$D$ path and is about 5% slower
from the offset bookkeeping; every other case is 10–40% faster. The converged log-likelihoods agree to $2\times10^{-14}$ relative.

*Measured (#283).* `studies/table_free_em.py`: one EM iteration (E-step, item and latent M-step) with
the table and with moments, the two programs run alternately, minimum of 3–5 runs; 16-core Linux
VM, 2026-12-22/23, 8 pinned cores, load average 4–6 (1–3 for the last three rows). "temp" is XLA's
temporary memory.

| Case ($N\times J$) | $Q$ | table, ms | moments, ms | ratio | temp, MiB |
|---|---:|---:|---:|---:|---:|
| 1-D 2PL, 20000×40 | 61 | 11.6 | 7.5 | 0.65 | 53 → 53 |
| 1-D 2PL, 5000×40 | 61 | 3.2 | 2.3 | 0.72 | 13 → 13 |
| 1-D GPCM(5), 5000×20 | 61 | 4.7 | 3.7 | 0.79 | 19 → 19 |
| 2-D 2PL, 5000×20 | 961 | 22.2 | 18.0 | 0.81 | 95 → 34 |
| 2-D GPCM(5), 5000×20 | 961 | 27.3 | 23.4 | 0.86 | 107 → 44 |
| 3-D 2PL, 2000×15 | 3375 | 52.1 | 52.1 | 1.00 | 83 → 30 |
| 3-D 2PL, 2000×30 | 3375 | 80.8 | 71.0 | 0.88 | 113 → 34 |
| 3-D GPCM(5), 5000×60 | 3375 | 330 | 206 | 0.62 | 401 → 166 |
| 4-D 2PL, 2000×20 | 5000 | 102–112 | 109–114 | 0.97–1.12 | 163 → 27 |
| 4-D GPCM(5), 2000×40 | 5000 | 232 | 176 | 0.76 | 212 → 153 |
| 5-D 2PL, 2000×25 | 5000 | 127 | 126 | 0.99 | 165 → 30 |
| 5-D 2PL, 2000×50 | 5000 | 156 | 139 | 0.90 | 173 → 38 |
| 5-D 2PL, 2000×50 | 20000 | 537 | 480 | 0.89 | 683 → 131 |
| 5-D GPCM(5), 2000×50 | 20000 | 786 | 714 | 0.91 | 873 → 754 |
| 5-D 2PL, 5000×100 | 20000 | 1569 | 1278 | 0.81 | 2002 → 186 |
| 1-D 2PL, 500×10 | 61 | 0.25 | 0.21 | 0.83 | 0 → 0 |
| 2-D 2PL, 500×10 | 961 | 4.2 | 3.1 | 0.75 | 6 → 6 |
| 5-D 2PL, 2000×15 (table kept) | 5000 | 110 | 123 | 1.11 | 161 → 28 |

After the same number of iterations the estimates differ by at most $1.2\times10^{-14}$. On two
cores the gain is larger (eight more repeats, load 3–6): 2-D 39 → 25 ms, 3-D with 15 items 79 → 57,
4-D with 20 items 178 → 129, 5-D with 25 items 202 → 154, 5-D with 15 items 186 → 147. Compile times
are the same (1.3–2.3 s).

The $O(PJKQ)$ product was *not* the main cost, contrary to what #283 assumed: it is a BLAS-type
product, and on 8 cores the $PQ$ exponentials of the posterior and, for $D\ge3$, the Newton steps
of the latent distribution (autodiff Hessian over $D(D+3)/2$ parameters at every node) take most of
the iteration. So the gain is 0–40%, not a factor, and a large $Q$ stays expensive in proportion
to $PQ$; what does fall by a factor is the memory. Two regions are slower and keep the table:

- fewer than five contrasts per factor, on 8 cores: 5-D with 15 items +8 to +11% (though −21% on
  2), the 4-D exploratory model of V75 (16 items, 10,000 nodes) +11 to +16% (−7% on 3), 6-D with
  24 items and 16,384 nodes +5%; 6-D with 30 items, five per factor, −3%;
- several groups. The blocked E-step (§26) already works in 32 MiB batches, so there is no memory to
  save, and the times went both ways: on 8 cores −19% (3-D, two groups, GPCM) to +11% (2-D, three
  groups), on 2 cores −14% (1-D, two groups) to +24% (2-D, three groups), 50 groups 0 to +4%.

### 4.3 M-step (items)
The expected complete-data log-likelihood of item $j$ over groups, plus the log prior:
$$Q_j(\xi_j)=\sum_g\sum_q\sum_k \bar r_{gjkq}\log P_{jk}(\theta_q;\xi_j^{(g)})\;+\;\log\pi(\xi_j)$$
- Equality constraints across groups stay **within one item**, so the item-wise decomposition holds
  (multiple groups can still be solved item by item).
- **Decision (v1)**: item-wise Newton–Raphson (gradient and Hessian by autodiff,
  $\dim\xi_j\le 5$ or so). Items of the same item model ("item family") are stacked and `vmap`ed.
  A backtracking line search guarantees that $Q_j$ increases (monotone, as a generalized EM). The
  M-step need not converge fully; a few Newton steps are enough.
  The Newton runs on the natural scale with a bounded active set (§15.2) by default;
  `BAEM(m_step_scale="unconstrained")` runs it on logit/log scales of the bounded coordinates
  instead, with the same objective (§15.47).
- Fixed parameters are not part of $\eta$ (they come from the ParameterTable as constants).
- **Equality constraints across items** (e.g. one common $a$ for all items) break the
  decomposition. **Decision (M5, §16.1)**: items connected by shared `free_id`s form a component
  that is solved by one joint masked Newton over the union of its free parameters; items outside
  such components keep the item-wise `vmap` path.

### 4.4 M-step (latent distribution)
- **Normal** (when group $g$'s mean or variance is free):
  **Decision (M1)**: the quadrature weights are the density normalized on the grid,
  $w_{gq}(\mu_g,\sigma_g^2)=\phi(\theta_q;\mu_g,\sigma_g^2)/\sum_{q'}\phi(\theta_{q'};\mu_g,\sigma_g^2)$, so
  the M-step maximizes the discretized expected log-likelihood
  $Q_g^{\text{lat}}=\sum_q\bar n_{gq}\log w_{gq}(\mu_g,\sigma_g^2)$ with the same masked Newton as the
  items (§4.3). The closed-form moments
  $\mu_g=\frac{1}{N_g}\sum_q\bar n_{gq}\theta_q$, $\sigma_g^2=\frac{1}{N_g}\sum_q\bar n_{gq}(\theta_q-\mu_g)^2$
  maximize over the continuous density and are not an exact EM step for the discretized marginal
  likelihood (monotonicity is no longer guaranteed, and they are inconsistent with Oakes'
  identity). The difference is negligible on 61 equally spaced points, but exactness comes first.
  Parameters are kept on their natural scale (mean and **variance**); $\sigma^2>0$ is enforced by
  the line search's feasibility check.
  (Confirmed in M1: mirt uses the closed form, which gives Rasch variances up to ~8e-5 apart; see
  VALIDATION.md.)
  **Decision (2026-11-20, reviewed)**: keep only the exact M-step; the mirt-style closed-form
  update is not offered even as an option. The difference comes from the grid cut-off
  ($V_w(\sigma^2)<\sigma^2$); the stationary conditions are
  exact: $V_w(\hat\sigma^2)=\hat m$, closed form: $\hat\sigma^2=\hat m$ ($\hat m$ is the second moment of
  the expected counts). The reported `var` is the parameter of the normal distribution before the
  grid cuts it off; the variance of the distribution on the grid is $V_w(\hat\sigma^2)$. For groups
  with a large mean or variance (e.g. M2 focal groups) the cut-off also affects the mean, so the
  grid width matters.
  **Decision (2026-12-23): groups that share a latent parameter are solved as one block.** When the
  table gives the same row of several groups one `free_id`, $Q^{\text{lat}}=\sum_g Q_g^{\text{lat}}$
  no longer separates by group. For the set $S$ of groups with a shared parameter, one Newton
  maximizes $\sum_{g\in S}Q_g^{\text{lat}}$ over all their distinct free parameters
  (`_m_step_shared_latent`; also for Davidian curves and normal mixtures). The other groups are
  `vmap`ed as before, and nothing changes without sharing. A latent regression keeps the path of
  §34.11. Before, each group was solved on its own and the last one overwrote the shared value, so
  the log-likelihood fell and the estimates were wrong. Such tables are not rejected, because an
  equality constraint is what `free_id` is for (§5.1), and the information matrices and MH-RM
  differentiate with respect to $\eta$, so they handled sharing correctly. Checked against direct
  maximization of a grid log-likelihood written in NumPy (`tests/test_shared_latent.py`).
- **Empirical Histogram (EH)** (`EmpiricalHistogram(*, min_weight=1e-10)`; Woods, 2007; §15.34–§15.38):
  Each group's latent distribution is represented by discrete weights $w_{g1},\dots,w_{gQ}$ on the
  fixed quadrature grid $\theta_1<\dots<\theta_Q$ (default 61 equispaced points on $[-6,6]$),
  enforcing a configurable positive floor $w_{gq}\ge\tau$ ($\tau=\texttt{min\_weight}>0$,
  $\tau Q<1$) so $\log w_{gq}$ is always finite. The EH M-step solves the exact constrained
  complete-data problem $\max_{w\in\Delta^{Q-1},\,w_q\ge\tau}\sum_q\bar n_{gq}\log w_q$ by exact
  KKT water-filling $w_{gq}=\max(\tau,\,c_g^*\bar n_{gq})$ (reducing identically to
  $\bar n_{gq}/N_g$ whenever no node hits the floor).
  **Decision (M3, resolves §12-1)**: the reference group ($g=0$) is standardized to mean 0 and
  variance 1 at **every** EM iteration (mean iff no intercept is fixed in the reference group's
  connected component; variance iff no nonzero slope is fixed in that component; **exception**:
  under FIPC with fixed slopes and intercepts nothing is standardized and all groups' EH weights
  are free; for Rasch/PCM with fixed slopes and free intercepts only the mean is standardized;
  fixed intercepts without a fixed nonzero slope raise `IdentificationError`, because a
  variance-only constraint is not linear in the weights). The standardization is part of the
  reference group's M-step, which solves
  $\max\sum_q\bar n_{0q}\log w_q$ subject to $w_q\ge\tau$, $\sum_q w_q=1$,
  $\sum_q w_q\theta_q=0$ and $\sum_q w_q\theta_q^2=1$ (§15.34). EM therefore stays exactly
  monotone and no item parameters are transformed. (The first implementation rescaled $\theta$
  affinely, transformed the item parameters back and re-gridded every group's weights by CDF
  interpolation, as mirt's `EHW` and Woods (2007) re-grid the histogram; the interpolation error
  made the log-likelihood decrease between iterations and stalled SQUAREM, so it was replaced
  before release.)
  When EH is used in a multiple-group model, **every group uses
  EH** (mixing `EmpiricalHistogram` and `Normal` raises `SpecificationError`).
- **Davidian curves** (`DavidianCurve(degree, *, mean=0.0, var=1.0, free_mean=False, free_var=False)`;
  Zhang & Davidian, 2001; Woods & Lin, 2009; §16.4):
  Single-group, unidimensional seminonparametric density $h_k(z;\boldsymbol\phi)=P_k(z;\boldsymbol\phi)^2\varphi(z)$
  expanded in normalized probabilists' Hermite polynomials $He_j(z)/\sqrt{j!}$ with unit-sphere
  coefficients $\mathbf c(\boldsymbol\phi)\in S^k$ parameterized by $k\in\{1,\dots,10\}$ angles
  $\boldsymbol\phi=(\phi_1,\dots,\phi_k)$ ($\boldsymbol\phi=\mathbf 0$ gives $N(0,1)$ non-singularly).
  Analytically standardized by the closed-form continuous moments $(\mu_Z(\boldsymbol\phi),\sigma_Z^2(\boldsymbol\phi))$
  of $h_k$ so that $\theta=\mu+\sigma(Z-\mu_Z)/\sigma_Z$ has exact continuous mean $\mu$ and
  variance $\sigma^2$ for every $\boldsymbol\phi$. Quadrature weights are the density normalized on
  the grid, and the latent M-step maximizes $Q^{\text{lat}}=\sum_q \bar n_q\log w_q(\mu,\sigma^2,\boldsymbol\phi)$
  with the existing masked Newton (`_newton.py`), keeping EM monotone (non-decreasing), SQUAREM
  applicable, and Oakes' identity exact.
- **Normal mixtures** (`NormalMixture(n_components, *, mean=0.0, var=1.0, free_mean=False,
  free_var=False, means=None, variances=None, weights=None)`; Mislevy, 1984; §16.7):
  Single-group, unidimensional finite mixture of $k\in\{2,\dots,10\}$ normal components with one
  common set of item parameters. The shape is parameterized as in mirt's `dentype = "mixture-k"`
  (raw component 1 is $N(0,1)$; components $c\ge 2$ have raw means, raw variances and logits
  $\log(\pi_c/\pi_1)$) and the mixture is analytically standardized by its exact continuous
  moments so that $\theta$ has mean $\mu$ and variance $\sigma^2$, as for Davidian curves. Each
  component is normalized on the grid and then mixed; the latent M-step maximizes
  $Q^{\text{lat}}=\sum_q \bar n_q\log w_q$ with the same masked Newton.

### 4.5 Identification rules (checked in the Compile layer)
- Default: the reference group is fixed at $N(0,1)$; focal groups' means and variances are free.
  Freeing a focal group needs anchor items with all parameters equal across groups (for 2PL, one
  item identifies in theory; several are recommended in practice, with a warning when there are
  few).
- **FIPC**: the fixed items set the scale, so every group's mean and variance may be free. With no
  fixed items, the reference group is fixed. Estimating the non-fixed items with the latent
  distribution held at $N(0,1)$ shifts the scale (Kim, 2006), so FIPC updates the latent
  distribution (Normal mean and variance, or EH weights) at every EM iteration by default
  (equivalent to Kim's MWU-MEM).
- **Empirical Histogram (EH)**: when every group uses `EmpiricalHistogram`, the reference group's
  location (mean) is identified by fixed intercepts if present in its connected component, and
  otherwise by the mean-0 constraint of §4.4; its scale (variance) is identified by fixed
  nonzero slopes if present in its connected component, and otherwise by the variance-1
  constraint (so FIPC leaves all EH weights free, Rasch/PCM standardizes mean only, and
  free-slope/intercept models standardize both mean and variance). Every focal group's EH weights
  carry free location and scale and must be linked to an identified group (or have fixed items) via
  anchor slopes and anchor intercepts, else `IdentificationError` (same graph check and single
  location-anchor warning as `Normal`).
- **Rasch and PCM (Decision, M1/M3)**: Rasch and PCM fix $a_j=1$ and free $d_j$ ($d_{jk}$); the
  slopes set the scale, so the **latent variance is estimated** and the mean is fixed at 0 (as
  mirt's `itemtype="Rasch"`, which fits the Rasch model on dichotomous data and the PCM on
  polytomous data: `a1` fixed, `MEAN_1` fixed, `COV_11` free). In a single-group model without an
  explicit latent distribution, **the default is $N(0,\sigma^2)$ (variance free) when every item is
  Rasch or PCM**, and $N(0,1)$ fixed otherwise.
- General rule (checked in M1): a free variance needs at least one item with a fixed slope
  (nonzero value); a free mean needs at least one item with a fixed intercept.
- Unidentified specifications raise `IdentificationError` before fitting.

### 4.6 Convergence and acceleration
- Convergence: largest absolute change of the free parameters (natural-scale $\eta$) between
  successive accepted iterates $<$ `tol` (default 1e-4, the same definition as mirt's `TOL`). The
  histories of the log-likelihood, log posterior, largest change, cumulative EM map evaluations and
  SQUAREM safeguard triggers are kept; monotonicity in the log posterior (log-likelihood without
  priors) is checked by tests.
  **Decision (M1)**: the stopping rule is the largest absolute change only (adding a
  log-likelihood change condition would break the correspondence with mirt).
- **SQUAREM** (Varadhan & Roland, 2008, scheme S3) via `BAEM(squarem=True)` (default `False` in M3
  until wall-time benchmarks against mirt are run; §15.13). If an extrapolated candidate leaves the
  parameter bounds (intersected with any active prior support) or yields a non-finite or lower log
  posterior than $\theta_1$, $\alpha$ is stepped back towards $-1$ up to a fixed number of halvings;
  if still unacceptable, $\theta_2$ is used directly, guaranteeing monotone log posterior
  (§15.11–§15.12, §15.17). The candidate's log posterior comes from its own E-step, which the
  stabilizing EM step reuses (#155, §15.50).
  SQUAREM always works on the natural scale, whatever `m_step_scale` is (§15.47).
- **Anderson acceleration** via `BAEM(anderson=True)` (#155, §15.50; default `False`, exclusive
  with `squarem`): memory 5 on the log scale of §15.47 for parameters with one bound and the
  natural scale for the others (#265), one EM map evaluation per
  iteration, a restart from the plain EM step when a candidate leaves the bounds or lowers the log
  posterior, and a stopping rule that needs two accelerated iterates below `tol`, or 20
  accepted iterates of any kind below `tol` in a row (#265).
- Plain EM, SQUAREM and Anderson acceleration run entirely on device in `lax.while_loop` (no Python iteration loop or
  host callbacks). `fit(..., progress=True)` adds one `jax.debug.callback` per loop pass (§33).
- `BAEM(warmup_dtype="float32")` (#156) runs EM first on a `float32` copy of the problem to
  $\max(10\,\mathtt{tol},10^{-3})$, then in `float64` to `tol` as above (§29).

### 4.7 MAP (Bayes modal)
- **Decision (M3, §15.14–§15.17)**: public frozen prior distributions `NormalPrior(mean, sd)`,
  `LogNormalPrior(mean_log, sd_log)`, and `BetaPrior(a, b)` (each with `log_pdf` and parameter validation;
  `NormalPrior` avoids clashing with the latent `Normal`).
- Priors are defined on the **natural parameter scale** ($a, d, g, u, d_k$ and so on) without
  a Jacobian term (the posterior mode on the natural scale; verified against R mirt 1.46's
  `LL.Priors`, where `expbeta` evaluates `dbeta(plogis(logit_g), a, b, log = TRUE)` with no logit
  Jacobian; see VALIDATION.md).
- Even if optimization runs on a transformed scale (`BAEM(m_step_scale="unconstrained")`,
  §15.47), the objective is evaluated with the natural-scale prior.
- **Decision (#15, §15.48)**: `LogitNormalPrior(mean_logit, sd_logit)` is a fourth prior, a
  distribution on $(0,1)$ with $\operatorname{logit}X\sim N(\mu,s^2)$. Its natural-scale density
  contains the logit Jacobian because that is part of the density of $X$ itself, not a change
  of optimization scale. `LogitNormalPrior(..., mode_scale="logit")` drops that Jacobian to give
  the logit-metric posterior mode of flexMIRT and mirt (§15.48).
- Fixed parameters ignore their priors; a parameter shared across groups (same `free_id`) is
  counted **once**. Priors on latent-distribution parameters are out of scope (`SpecificationError`).
- Results report `loglik` (likelihood only) and `log_posterior` (equal to `loglik` without priors)
  separately; `history` records both `loglik` and `log_posterior`. `aic`/`bic` emit a
  `FlexpyirtWarning` when priors are active.

### 4.8 Standard errors
- **Decision**: the default is Oakes' (1999) identity
  $$I(\hat\eta)=-\Big[\tfrac{\partial^2 Q_{\mathrm{post}}(\eta\mid\eta')}{\partial\eta\,\partial\eta^\top}+\tfrac{\partial^2 Q_{\mathrm{post}}(\eta\mid\eta')}{\partial\eta\,\partial\eta'^\top}\Big]_{\eta=\eta'=\hat\eta}$$
  where $Q_{\mathrm{post}}(\eta\mid\eta')=Q(\eta\mid\eta')+\log\pi(\eta)$ ("E-step weights computed
  at $\eta'$, complete-data likelihood plus log prior evaluated at $\eta$"). All derivatives come
  from JAX autodiff, exploiting the block structure of the first term and pattern-chunked category
  co-occurrences for the cross term while reusing a single E-step (§15.20).
- Alternatives: the observed (posterior) information $-\nabla^2_\eta[\ell(\eta)+\log\pi(\eta)]$ by
  chunked forward-over-reverse autodiff (`jax.linearize(jax.grad(...))` over basis batches; also
  used to check Oakes).
- **Decision (M7, §17.5)**: `se="crossprod"` inverts the cross-product of the per-pattern scores,
  $B_{\mathrm{post}}=\sum_p c_p s_p s_p^\top-\nabla^2_\eta\log\pi(\hat\eta)$, and `se="sandwich"` is
  the robust covariance $H^{-1}B_{\mathrm{post}}H^{-1}$ with $H$ the observed (posterior)
  information above (Huber, 1967; White, 1982).
- With MAP, both `oakes` and `hessian` add $-\nabla^2_\eta\log\pi(\hat\eta)$ to the information
  matrix and remain mathematically identical. Fixed parameters are not in $\eta$ and are excluded
  automatically.

### 4.9 Quadrature
- **Decision**: the unidimensional default is 61 equally spaced points on $[-6,6]$ (the same grid
  can be shared with EH; Normal weights come from the density).
- Gauss–Hermite is available for Normal latent distributions (`Quadrature.gauss_hermite(n)`, §15.44).
- **Multidimensional product grids (M4, §15.30)**: 2- and 3-dimensional models use the Cartesian
  product of the 1-D equispaced grid (`Quadrature.grid(n_factors)` → `(Q, D)`). Default points per
  dimension match mirt's `select_quadpts` via `Quadrature.default(n_factors)`: 61 for 1D, 31 per
  dimension ($31^2 = 961$) for 2D, and 15 per dimension ($15^3 = 3{,}375$) for 3D on $[-6, 6]$.
  More than 3 dimensions is out of scope (non-goal) for product grids; bifactor models reduce
  any number of specific factors to $(1+1)$-dimensional grids (§17.1). Smolyak sparse grids were
  studied and rejected for BA-EM (signed weights; §12, item 6).
- **Quasi-Monte Carlo (§31)**: `Quadrature.qmc(n)` gives fixed Halton nodes reweighted to the normal
  latent, for multidimensional models with 2–6 factors (the only shared nodes for 4–6 factors).

### 4.10 Starting values
- $d_j$: logit of the proportion correct; $a_j$: converted from the item–total point-biserial
  correlation (classical starting values as in mirt). GRM thresholds: logits of the cumulative
  category proportions.
- **Decision (M1, 2PL/Rasch)**: from the proportion correct $p_j$ (clipped to $[0.01,0.99]$) and
  the item–rest point-biserial correlation $r_j$,
  $a_j^{(0)}=\operatorname{clip}(1.7\,r_j/\sqrt{1-r_j^2},\,0.25,\,3)$ (1 for Rasch),
  $d_j^{(0)}=\operatorname{logit}(p_j)\sqrt{1+(a_j^{(0)}/1.7)^2}$ (to roughly match the marginal
  probability). The variance starts at 1. Starting values are assumed not to affect the converged
  point, and the validation tests check this.
- **Decision (M3, 3PL/4PL)**: $g_j^{(0)}=\min(0.2,\,p_j/2)$ and $u_j^{(0)}=\max(0.95,\,(1+p_j)/2)$
  (4PL) or $1$ (3PL) with $p_j$ clipped to $[0.01,0.99]$, so $g_j^{(0)}<p_j<u_j^{(0)}$; $a_j^{(0)}$
  as for 2PL, and $d_j^{(0)}$ from the rescaled proportion $(p_j-g_j^{(0)})/(u_j^{(0)}-g_j^{(0)})$
  (§15.4).
- **Decision (M3, GPCM/PCM)**: $a_j^{(0)}$ from the item–rest correlation as for 2PL (1 for PCM),
  and $d_{jk}^{(0)}=\sum_{c=1}^{k}\operatorname{logit}(p_{jc})\sqrt{1+(a_j^{(0)}/1.7)^2}$ where
  $p_{jc}=\operatorname{clip}(\hat P(y_j\ge c),\,0.01,\,0.99)$ (§15.9). Reduces identically to the
  2PL/Rasch start when $K=2$.
- User starting values override these through the ParameterTable's `value` column.

## 5. Data structures

### 5.1 ParameterTable (Compile layer, also public)
A long table like mirt's `pars='values'`. **Every constraint is expressed in its columns.**

| Column | Type | Meaning |
|---|---|---|
| `group` | str | Group name |
| `item` | str | Item name (`"__latent__"` for latent-distribution parameters) |
| `param` | str | Internal parameter name such as `a`, `d`, `g`, `u`, `d1..dK` |
| `value` | float | Starting value (the fixed value if not free) |
| `free` | bool | Whether it is estimated |
| `lower`, `upper` | float | Bounds |
| `prior` | `Prior \| None` (object) | Prior distribution on the natural scale (`None` when absent; ignored if fixed) |
| `free_id` | int \| -1 | Free-parameter number. **Equality constraints are expressed by sharing a `free_id`** |

- Users take the table out with `spec.parameter_table(data)`, edit values, fixed flags, bounds,
  priors or `free_id` with pandas and pass it to `fit(..., table=edited)` (keeping mirt's
  pars-editing workflow). Rows sharing a `free_id` must agree on their prior.
- The `FreeMap` (in the code, the `free_index` arrays of `FamilyBlock` and `LatentBlock`; there is no
  class of that name) holds gather indices from `free_id` into "all parameters (group × family × item ×
  parameter, padded)". $\eta\mapsto\xi$ is one line:
  `xi = fixed_values.at[idx].set(eta[free_id])`.

### 5.2 The pytree passed to the Core
```python
@register_dataclass
@dataclass(frozen=True)
class CompiledProblem:
    y: Array  # (P, J) int, missing -1, padding rows have frequency 0
    counts: Array  # (P,)
    group: Array  # (P,) int
    nodes: Array  # (Q, D) float, D in {1, 2, 3}
    families: tuple[FamilyBlock, ...]  # one block per item kernel (static)
    latent: LatentBlock  # (G, L_D): L_1=2 (mean, var), L_2=5, L_3=9 (means, vars, cors)
    priors: PriorBlock  # per free_id prior parameters
    node_log_base: Array  # (Q,) fixed log base weight of each node (0 on equispaced grids; §15.44)
    n_groups: int  # static
    # optional, empty or None when unused:
    coupled: tuple[CoupledBlock, ...] = ()  # items tied by equalities across items (§16.1)
    reduction: BifactorBlock | None = None  # bifactor / two-tier reduction (§17)
    blocks: GroupBlocks | None = None  # group-blocked pattern index (§26)
    covariates: Array | None = None  # latent-regression covariates per pattern (§34)
    copulas: tuple[CopulaBlock, ...] = ()  # testlets with residual dependence (§40)
```
`families` (including each kernel's `n_factors` and `n_categories`) and `n_groups` are static (jit
static); parameter values and arrays are dynamic.

## 6. Extension protocols

```python
class ItemKernel(Protocol):
    n_factors: int  # 1, 2, or 3
    param_names: tuple[str, ...]  # ("a", "d") or ("a1", ..., "aD", "d")
    n_categories: int
    slope_params: tuple[str, ...]
    intercept_params: tuple[str, ...]

    def with_factors(self, n_factors: int) -> ItemKernel: ...
    def log_prob(self, theta: Array, params: Array) -> Array: ...  # theta (Q, D) -> (Q, K)

    # optional: display thresholds (empty for D > 1)
    irt_names: tuple[str, ...]
    irt_dependency_indices: tuple[tuple[int, ...], ...]

    def irt_thresholds(self, params: Array) -> Array: ...
```
The design goal: writing `log_prob` on `(Q, D)` nodes is enough for a new item kernel to get the
E-step, M-step (autodiff Newton), Oakes/Hessian SEs, and EAP scoring for $D \in \{1, 2, 3\}$.
This protocol, with `ItemModel`, is public: §20 fixes the contract for user-defined item models.

## 7. Item models (in stages)
| Model | Internal parameters | Milestone |
|---|---|---|
| Rasch / 2PL | $a, d$ ($P=\sigma(a\theta+d)$) | M1 |
| 3PL / 4PL | $a, d, g, u$ (natural scale, $0<g<u\le 1$; §15.2) | M3 |
| GRM | $a, d_1>\dots>d_{K-1}$ | M2 |
| GPCM / PCM | $a, d_1..d_{K-1}$ | M3 |
| Nominal | $a, \mathrm{ak}_1..\mathrm{ak}_{K-2}, d_1..d_{K-1}$ ($\mathrm{ak}_0=0, \mathrm{ak}_{K-1}=K-1, d_0=0$; §16.6) | M5 |

The display IRT parameterization ($b=-d/a$ for 2PL/Rasch/3PL/4PL, $b_k=-d_k/a$ for GRM, and
step difficulties $b_k=-(d_k-d_{k-1})/a$ with $d_0=0$ for GPCM/PCM) is computed in the Result layer
(`FitResult.items`) with delta-method SEs (`b_se` / `bk_se`) using JAX forward-mode autodiff for
the Jacobian (§15.18).

## 8. Scoring
`FitResult.score(data, *, method="EAP"|"MAP"|"ML"|"WLE"|"PV"|"EAPsum", group=None, item_names=None, key=None, n_draws=5)`:
- **EAP** (Bock & Mislevy, 1982): posterior mean and posterior SD on the fitted model's quadrature
  grid using the respondent's group's estimated latent distribution as the prior.
- **MAP**: Bayes modal estimate maximizing $\log L(\theta\mid y) + \log\phi(\theta;\mu_g,\sigma_g^2)$
  with the group's estimated normal latent distribution as a continuous prior; SE from the observed
  posterior information $(-\partial^2/\partial\theta^2)^{-1/2}$ at the mode (§15.22).
- **ML**: maximum likelihood estimate maximizing $\log L(\theta\mid y)$; SE from the observed
  information $(-\partial^2\log L/\partial\theta^2)^{-1/2}$. Patterns with no finite maximum return
  $-\infty$ / $+\infty$ (or NaN for all-missing) with SE NaN (§15.23).
- **WLE** (Warm, 1989; Firth, 1993): weighted likelihood estimate solving
  $\partial\log L/\partial\theta + J(\theta)/(2I(\theta)) = 0$ with Fisher test information
  $I(\theta)$ over observed items and $J(\theta) = \partial I/\partial\theta$ from JAX autodiff,
  equivalently maximizing $\log L(\theta\mid y) + \tfrac{1}{2}\log I(\theta)$; finite for extreme
  patterns; SE from the observed curvature of the WLE objective matching mirt's default (§15.24).
- **PV** (Mislevy, 1991): `n_draws` independent draws per respondent from the posterior on a fine
  equispaced grid with piecewise-linear inverse-CDF interpolation, returning columns `pv1..pvM`.
  Requires an explicit `key: jax.Array` (`SpecificationError` if missing); deterministic given `key`
  (§15.25).
- **EAPsum** (Thissen, Pommerich, Billeaud & Williams, 1995): posterior mean and SD given the
  summed score, looked up in the summed-score table of the respondent's group; NaN for a
  respondent with any missing response; unidimensional `Normal` models only (§18.2).

Missing responses are dropped from the likelihood (and from $I(\theta)$ in WLE) for every method
except EAPsum. All other methods compress unique patterns with bucket padding (§4.1) and run inside `jit` with
data-independent shapes (§15.21).

## 9. Performance
- Pattern compression and bucket padding limit recompilation.
- `vmap` per item family. Mixed item types loop only over the (static) families.
- Opt-in `float32` warmup for hardware with slow `float64`; pattern-axis sharding was
  prototyped and rejected (§29).
- The default target is "fast enough on CPU". GPU should help for large problems
  (N ≥ 10^5, J ≥ 100).
- Benchmarks: wall time against R mirt (`TOL=1e-4`, default settings and validation settings) in
  the benchmark notebooks of [flexpyirt-tutorials](https://github.com/takuizum/flexpyirt-tutorials) (§16.25); the Apple M5 CPU results are in
  [benchmarks/results/2026-11-21-apple-m5.md](https://github.com/takuizum/flexpyirt-tutorials/blob/main/benchmarks/results/2026-11-21-apple-m5.md).
  Summary of that single-machine measurement (61 quadrature points on $[-6, 6]$, CPU only; XLA CPU
  may use multiple threads while mirt is single-threaded by default):
  - **Warm fits**: faster than mirt default across all six tested cases (`0.16×–0.60×` with plain
    EM, `0.12×–0.46×` with `squarem=True`), with $|\Delta \log L| \le 1.5 \times 10^{-3}$ at
    `TOL = 1e-4`.
  - **Cold fits**: a first call including JAX/XLA compilation takes ~0.8–1.1 s for EM (more with
    Oakes SE on `20000 × 40`), so mirt is faster for a single one-off fit without SEs (all six
    cases); with Oakes SEs flexpyirt's cold fit is faster on four of the six.
  - **Oakes SE at large `(N, J)`**: on `2PL (20000 × 40)`, `se="oakes"` takes ~3.1–3.5 s warm vs.
    ~0.28–0.39 s for EM alone.
  - **SQUAREM trade-off**: `BAEM(squarem=True)` reduces EM evaluations by 33–69% and warm EM time
    (`0.38×–0.90×` of plain EM on every case, biggest gains on 2-group 2PL and 3PL), but adds
    ~0.05–0.4 s of cold compilation overhead (more with Oakes SE on `20000 × 40`). The default (`squarem=False`) is kept unchanged pending a maintainer
    decision on cold vs. warm/slow-model priority. #154 made the SQUAREM loop hold one EM map and removed most of this
    extra compile time (§28.1).

## 10. Errors and warnings
- `SpecificationError`: inconsistent specification (fixing an unknown item, wrong number of
  categories, ...)
- `IdentificationError`: not identified (focal group free without anchors, ...)
- `ConvergenceWarning`: maximum iterations reached, frequent SQUAREM safeguard
- `HeywoodWarning`: boundary solution — emitted after fitting when a free item parameter ends
  within `1e-4` of a finite bound (e.g. $g\to 0$ or $u\to 1$) or a free slope has $|a|>20$ (§15.6).

## 11. Testing (details in VALIDATION.md)
- Unit: probabilities of each `log_prob` sum to 1, finite-difference gradient checks, E-step count
  conservation ($\sum_q\bar n_{gq}=N_g$).
- Property: hypothesis generates random parameters and data; EM must increase monotonically.
- Recovery: parameter recovery in simulations (bias, RMSE).
- Agreement: estimates, SEs and log-likelihood match R mirt within tolerance.

## 12. Open questions
1. ~~**Identification for EH**~~ → **Decision (2026-11-21)**: standardize the reference group to
   mean 0 and variance 1 at every iteration (not under FIPC), implemented as a moment-constrained
   EH M-step (§4.4, §15.34).
2. ~~Many groups (e.g. school × grade). Keep the per-group latent distributions `vmap`-able.~~
   → **Decision (2026-11-26, #79)**: group-blocked pattern layout; the E-step is mapped over
   fixed-size single-group blocks and the latent M-step stays `vmap`ped over the stacked
   `(G, L)` latent parameters (§26).
3. ~~Missing-data design~~ → exclusion under MAR only (§14.8, 2026-11-20).
4. ~~Package name~~ → `flexpyirt` (2026-11-20).
5. ~~How to implement the M-step with equality constraints across items (§4.3)~~ → joint
   Newton per connected component of items (§16.1, 2026-11-21).
6. ~~Smolyak sparse grids for models with 4 or more dimensions (#152, "future extensions")~~ →
   **Decision (2026-11-28): rejected for BA-EM. $D\ge4$ product grids stay a non-goal (§4.9). If
   the question is reopened, the candidate is fixed-node quasi-Monte Carlo with importance
   reweighting, validated against mirt's `QMCEM`, with adaptive quadrature second.** Follow-up (#164): that QMC route is implemented for 2–6 factors (§31) and validated against mirt's
   EM on a fine product grid instead, because `QMCEM` fails on the validation case (§31.8, V60); product
   grids stay at $D\le3$. The study
   code is not part of the package: the generator is `studies/sparse_grid.py` (tested against
   R `SparseGrid` in `tests/test_sparse_grid.py`), the tables below come from
   `studies/sparse_grid_study.py`, and the KPN rules from `validation/r/sparse_grid_reference.R`.

   **Construction.** With a sequence of 1-D rules $U^i$ for $N(0,1)$ (level $i\ge1$), the Smolyak
   rule of level $L$ in $D$ dimensions is the combination
   $$A_{L,D}=\sum_{L\le|\mathbf i|\le L+D-1}(-1)^{L+D-1-|\mathbf i|}\binom{D-1}{L+D-1-|\mathbf i|}
   \,U^{i_1}\otimes\cdots\otimes U^{i_D}$$
   (Smolyak, 1963; Gerstner & Griebel, 1998; Heiss & Winschel, 2008); nodes shared by several
   tensor terms are merged and their weights summed, and the nodes for $N(\boldsymbol\mu,\Sigma)$ are
   $\boldsymbol\mu+\mathbf L\mathbf z_q$ with $\Sigma=\mathbf L\mathbf L^\top$. Two 1-D sequences
   were compared: Gauss–Hermite with $i$ points (non-nested, "GQN"; exact for total degree $2L-1$)
   and the nested Genz–Keister (Kronrod–Patterson) extensions with 1, 3, 9, 19, 35 points
   ("KPN"; Genz & Keister, 1996), which reuse nodes across levels and so need fewer points for the
   same degree. Gauss–Legendre/Clenshaw–Curtis rules on a box were not considered: the latent
   density is normal and its tails matter for the M-step. The GQN generator reproduces R
   `SparseGrid` 0.8.2 nodes and weights to $10^{-13}$, and integrates every MVN moment of total
   degree $\le2L-1$ to $10^{-11}$, including correlated moments after the Cholesky transform.

   **Point counts.** Smolyak needs far fewer points than the product rule of the same
   polynomial degree once $D\ge4$, but a large share of the weights are negative and
   $\sum_q|w_q|$ (the factor by which rounding and integrand errors are amplified) grows
   quickly:

   | $D$ | GQN $L=4$ (deg. 7) | KPN $L=4$ | product $4^D$ | GQN $L=5$ (deg. 9) | KPN $L=5$ | product $5^D$ | GQN $L=5$: share $w<0$, $\sum\lvert w\rvert$ | mirt EM default |
   |---|---|---|---|---|---|---|---|---|
   | 2 | 29 | 17 | 16 | 53 | 37 | 25 | 0.38, 9 | $31^2=961$ |
   | 3 | 69 | 39 | 64 | 165 | 93 | 125 | 0.30, 41 | $15^3=3{,}375$ |
   | 4 | 137 | 81 | 256 | 385 | 201 | 625 | 0.27, 129 | $9^4=6{,}561$ |
   | 5 | 241 | 151 | 1,024 | 781 | 401 | 3,125 | 0.24, 321 | $7^5=16{,}807$ |
   | 6 | 389 | 257 | 4,096 | 1,433 | 749 | 15,625 | 0.22, 681 | $3^6=729$ |
   | 8 | 849 | 609 | 65,536 | 3,905 | 2,193 | 390,625 | 0.18, 2,241 | $3^8$ |
   | 10 | 1,581 | 1,201 | 1,048,576 | 8,761 | 5,301 | 9,765,625 | 0.16, 5,641 | $3^{10}$ |

   KPN weights are all positive only for the smallest rules ($D=2$, $L\le4$; $D=3$, $L\le3$); from
   $D=4$ on, 0.7–24% of them are negative, with $\sum|w|$ up to 37 at $D=10$. Positive-weight rules
   of the same degree exist (Tchakaloff, 1957; at most $\binom{D+m}{m}$ nodes for degree $m$,
   e.g. 2,002 for $D=5$, $m=9$) but rest on the same polynomial-exactness criterion, which is the
   problem below.

   **Negative weights and BA-EM.** Every piece of §4.2–§4.8 assumes $w_q\ge0$:
   - *Marginal likelihood.* $\tilde L_p=\sum_q w_qL_p(\boldsymbol\theta_q)$ can be $\le0$, and
     then $\log\tilde L_p$ does not exist. It is not a corner case: in the accuracy study below,
     2–50% of simulated patterns get $\tilde L_p\le0$ under GQN and 0.2–13% under KPN in 5-D, and
     direct fits with GQN $L\ge4$ in 5-D stop with an undefined log-likelihood.
   - *E-step.* $h_{pq}=w_qL_p(\boldsymbol\theta_q)/\tilde L_p$ is signed, so $h_{p\cdot}$ is not a
     distribution and $\bar n_{gq}$, $\bar r_{gjkq}$ can be negative. The core works in log
     space ($\log w_q=b_q+\log\phi-\operatorname{logsumexp}$, §15.44), which has no place for a
     sign; every `logsumexp` over nodes would need a sign argument and would fail as soon as a
     pattern's sum is $\le0$.
   - *Item M-step.* With $\bar r_{jkq}<0$, the term $\bar r_{jkq}\log P_{jk}(\boldsymbol\theta_q)$
     rewards $P_{jk}\to0$ at that node: $Q_j$ is no longer concave for the 2PL/GPCM and can be
     unbounded above, so the masked Newton and its line search (§13.1) lose their footing.
   - *Monotonicity.* The EM ascent property uses Jensen's inequality with $h_{p\cdot}$ as a
     probability distribution; with signed $h$ it fails, and with it the SQUAREM safeguard
     (§4.6). The Fisher identity $\nabla\tilde\ell=\sum_pc_p\sum_qh_{pq}\nabla\log L_p$ still holds
     algebraically where $\tilde L_p>0$, so a fixed point is a stationary point of $\tilde\ell$, but
     nothing makes the iteration go there.
   - *Exact latent M-step.* $Q^{\text{lat}}=\sum_q\bar n_q\log w_q(\boldsymbol\mu,\Sigma)$ needs
     $w_q>0$. Reweighting fixed nodes by $\phi(\cdot;\boldsymbol\mu,\Sigma)/\phi(\cdot;0,I)$ (as for
     Gauss–Hermite, §15.44) keeps the signs but the normalizer $\sum_q w_q$ can approach 0; moving
     the nodes ($\boldsymbol\mu+\mathbf L\mathbf z_q$, as mirt's `QMCEM`) puts the latent
     parameters inside every item likelihood, so the latent M-step is no longer separate or exact.
   - *Oakes.* Oakes' identity is a differentiation identity and survives signed weights where
     $\tilde L_p>0$, but it then gives the Hessian of an inaccurate $\tilde\ell$.
   - *Scoring.* EAP $\sum_qh_{pq}\boldsymbol\theta_q$ is defined but the posterior variance can be
     negative (no PSD); plausible values cannot sample from a signed posterior; ML/WLE/MAP do not
     use the grid. Summed-score recursions (S-X2, §18) would produce signed probabilities.
   - *Other latents.* EH stores free weights on an equispaced grid and has no meaning on a sparse
     grid; Davidian curves and normal mixtures are unidimensional, where Smolyak is just
     Gauss–Hermite.

   **Accuracy when defined.** Smolyak rules are exact for polynomials of low *total* degree and
   are accurate for integrands with bounded mixed derivatives. A response pattern's likelihood
   is neither: it is a product over factors of peaked functions (posterior SD about
   $1/\sqrt{\text{information}}$), and the combination technique adds and subtracts large tensor
   terms whose 1-D errors at low levels are of order 1. Per-pattern error of
   $\log\int L_p\phi$ (500 simulated 2PL patterns, simple structure, independent factors so the
   exact value factorizes into 1-D integrals; "share" = patterns with $\tilde L_p\le0$, excluded
   from the error):

   | $D$, items per factor | rule | $Q$ | mean / max error | share $\tilde L\le0$ |
   |---|---|---|---|---|
   | 3, 5 | GQN $L=7$ | 681 | 0.32 / 4.9 | 2.6% |
   | 3, 5 | KPN $L=8$ | 381 | 0.015 / 0.083 | 0 |
   | 3, 5 | product GH $7^3$ | 343 | 0.025 / 0.094 | 0 |
   | 3, 5 | product equispaced $15^3$ (current default) | 3,375 | 0.0021 / 0.0076 | 0 |
   | 3, 5 | Halton QMC | 5,000 | 0.0026 / 0.030 | 0 |
   | 5, 5 | GQN $L=6$ | 2,203 | 0.92 / 4.2 | 30% |
   | 5, 5 | KPN $L=7$ | 2,033 | 0.072 / 0.77 | 0.2% |
   | 5, 5 | product GH $5^5$ | 3,125 | 0.12 / 0.41 | 0 |
   | 5, 5 | Halton QMC | 1,000 / 5,000 | 0.066 / 0.85; 0.019 / 0.24 | 0 |
   | 5, 5 | adaptive GH $3^5$ per pattern | 243 | 0.024 / 0.044 | 0 |
   | 5, 10 | KPN $L=7$ | 2,033 | 0.28 / 2.7 | 3.8% |
   | 5, 10 | Halton QMC | 5,000 | 0.047 / 0.80 | 0 |
   | 5, 10 | adaptive GH $3^5$ per pattern | 243 | 0.021 / 0.049 | 0 |

   GQN does not converge with the level at all (5-D errors stay near 1 from $L=3$ to $L=6$).
   KPN converges, but is no better than Halton QMC with the same number of points, gets worse as
   tests lengthen, and still produces $\tilde L_p\le0$.

   **Fits.** Direct marginal ML of a correlated confirmatory 2PL (5 items per factor,
   $N=2{,}000$, L-BFGS with JAX gradients on $\sum_pc_p\log\tilde L_p$, nodes moved by the
   correlation Cholesky factor; signed weights cannot go through the EM core). Maximum absolute
   differences from a fine product Gauss–Hermite reference ($21^3$ in 3-D, where $15^3$ agrees with
   it within $8\times10^{-4}$; $7^5$ in 5-D, itself uncertain by a few $10^{-2}$ since $5^5$ differs
   from it by 0.12):

   | $D$ ($\rho$) | rule | $Q$ | $\max\lvert\Delta a\rvert$ | $\max\lvert\Delta d\rvert$ | $\max\lvert\Delta\rho\rvert$ | $\Delta\log L$ |
   |---|---|---|---|---|---|---|
   | 3 (0.5) | GQN $L=8$ | 1,233 | 0.50 | 0.080 | 0.079 | −92 |
   | 3 (0.5) | KPN $L=8$ | 381 | 0.027 | 0.014 | 0.0034 | −1.0 |
   | 3 (0.5) | product GH $7^3$ | 343 | 0.027 | 0.011 | 0.0017 | +0.47 |
   | 3 (0.5) | Halton QMC | 5,000 | 0.0048 | 0.0044 | 0.0002 | +0.29 |
   | 3 (0.5) | mirt 1.48 EM, $15^3$ equispaced | 3,375 | 0.0026 | 0.0009 | 0.0001 | −0.03 |
   | 3 (0.5) | mirt 1.48 `QMCEM` (default) | 5,000 | 0.0023 | 0.0012 | 0.0020 | −0.06 |
   | 5 (0.4) | GQN $L=4,6,7$ | 241–5,593 | failed ($\tilde L_p\le0$) | | | |
   | 5 (0.4) | KPN $L=7$ | 2,033 | 0.069 | 0.047 | 0.023 | +0.32 |
   | 5 (0.4) | product GH $5^5$ | 3,125 | 0.12 | 0.075 | 0.0084 | −6.7 |
   | 5 (0.4) | Halton QMC | 1,000 / 5,000 | 0.055 / 0.050 | 0.033 / 0.021 | 0.016 / 0.0072 | +1.6 / +1.7 |

   Timing is not the issue: every rule here is a few seconds per fit on 2 cores (mirt's 3-D EM
   took 76 s and its `QMCEM` 43 s on the same 2 cores). A sparse rule as accurate as QMC needs
   about as many points, so it would save no time either.

   **How it would have fit the API.** `Quadrature.sparse(n_factors, level, rule="kpn")` would
   give nodes `(Q, D)` and base weights as data, like `Quadrature.gauss_hermite` (§15.44):
   `CompiledProblem.nodes` plus `node_log_base`, with the MVN latent either reweighting fixed
   standard nodes (exact EM structure, accuracy degrading as $\Sigma$ moves away from $I$) or
   moving them by the Cholesky factor (as mirt). Both need a `node_sign` array and signed
   `logsumexp` throughout the core, and neither solves the problems above.

   **Alternatives.**
   - *Bifactor and two-tier reduction* (§17.1, §17.2): exact, already implemented, and covers
     the most common high-dimensional confirmatory structure with $(1+1)$- or
     $(P+1)$-dimensional grids.
   - *Quasi-Monte Carlo* (Halton, 1960): positive equal weights, so the E-step, item M-step,
     monotonicity and Oakes work unchanged. With fixed points $\Phi^{-1}(\mathbf u_q)$ and the
     §15.44 reweighting by $\phi(\cdot;\boldsymbol\mu,\Sigma)/\phi(\cdot;0,I)$, the exact latent
     M-step is kept too. Error is about $O((\log Q)^D/Q)$; 5,000 points cost 1.5× the current
     3-D grid per E-step and become cheap with #152's rank-$D$ factorization. mirt's `QMCEM` is a
     reference, but it moves the nodes each cycle, so the two agree only to QMC error
     (about $2\times10^{-3}$ in the 3-D fit above).
   - *Adaptive Gauss–Hermite* (Schilling & Bock, 2005): the most accurate per point (243 nodes
     per pattern in 5-D beat 5,000 QMC points), but nodes are per pattern, so the shared-node
     tables $\bar n_q$, $\bar r_{jkq}$ and the item-wise M-step on them go away, Oakes must
     differentiate through the adaptation, and mirt has no EM reference for it.
   - *MH-RM* (Cai, 2010, *Psychometrika* 75(1)) and MCEM: stochastic; mirt has both; outside the
     deterministic BA-EM design (§1 non-goals). MH-RM was added later as a separate estimator
     (§42), not as a quadrature.

   **mirt and R references.** mirt 1.48 offers `method = "QMCEM"` (Halton points from
   `sfsmisc::QUnif` with `leap = 409` through `qnorm`, moved by $\boldsymbol\mu$ and
   $\operatorname{chol}(\Sigma)$ every cycle, equal weights, 5,000 points by default; Oakes SEs
   allowed), `"MCEM"` and `"MHRM"`, and for $D\ge4$ EM it suggests QMCEM or MCEM; it has no sparse
   grids. `technical = list(customTheta = ...)` takes user nodes but weights them by the density,
   so signed base weights cannot be passed. R `SparseGrid` (Heiss–Winschel GQN/KPN tables) and
   `mvQuad` build rules only and fit no IRT models; `SparseGrid` serves as the reference for the
   generator.

## 13. Implementation decisions (M1)
1. **Newton in the M-step**: every gradient and Hessian comes from JAX autodiff (`jax.grad` /
   `jax.hessian`); there are no hand-written analytic derivatives. Only the loop (step update and
   line search) is our own: Newton masked to the free coordinates. Fixed coordinates get Hessian
   $-I$ and gradient 0 so they do not move. If the Newton direction is not an ascent direction
   (the Hessian is not negative definite), switch to the gradient. Step sizes
   $2^{-k}\ (k=0,1,\dots,29)$ are tried in order in a `lax.while_loop`, and the first (largest)
   one that does not decrease the objective and stays within bounds is taken (none: do not move).
   This shape keeps Python branches out of jit. Under the item `vmap` the loop runs until every
   item has stopped (usually after $k=0$ or $1$), instead of evaluating all 30 candidates (#150;
   the candidates and the acceptance rule are those of the earlier `vmap`-over-30 form, so the
   chosen step is the same). The value, gradient and Hessian come from one forward-over-reverse
   pass (`jacfwd` of `value_and_grad`, with the value and gradient as auxiliary outputs). An
   unrolled $LDL^\top$ solve for $n\le4$ local parameters in place of `jnp.linalg.solve` was
   measured and not adopted: no warm gain on 2PL/3PL/GRM and about 0.3 s more compile time.
   "Does not decrease" allows round-off: a trial value at most $64\,\varepsilon\max(|f_0|,1)$
   below the current value $f_0$ is a tie and is accepted (#256). Near the maximum the true
   increase of a Newton step ($\approx\tfrac12\delta^\top H\delta$, about $10^{-12}$ for steps of
   $10^{-7}$) is the size of the round-off of $Q$, so the strict test $f\ge f_0$ halved the step on
   round-off alone, sometimes four times in a row. The EM change then dipped below a tight `tol`
   for one iteration while the iterates were still about $10^{-6}$ from the maximum (seen with
   `tol=1e-9` on a two-group 2PL). The default `tol=1e-4` is far above this level.
2. **FreeMap**: per family, `free_index (J_f, P_f)` (-1 if fixed) and `fixed_values`.
   $\xi=\text{where}(\text{free\_index}\ge0,\ \eta[\text{free\_index}],\ \text{fixed})$.
   After the M-step, write back with `eta.at[free_index].set(xi, mode="drop")`. In M1, sharing a
   `free_id` between different items is a `SpecificationError` (§4.3; supported in M5).
3. **Explicitly reject what M1 does not cover**: multiple groups (`group=`), missing data (NaN) and
   non-equispaced quadrature come in M2 or later. The E-step itself is written with a missing-data
   mask, but the data layer rejects missing data until validation (V9) is done. Items where
   everyone gave the same response make the MLE diverge and raise `SpecificationError`.
   (Multiple groups and missing data were enabled in M2, §14.)
4. **Dependencies**: pandas is required (results are DataFrames); polars is optional.
5. **SE**: the information matrix for $\eta$ (natural scale). Oakes differentiates
   $Q(\eta\mid\eta')$ with `jax.jacfwd(jax.grad(Q, 0), argnums=(0, 1))`. The direct method is
   `jax.hessian` of the marginal log-likelihood. The two agree as an identity, so the internal
   consistency test compares them near machine precision (relative 1e-6).

## 14. Implementation decisions (M2)
1. **Per-group item parameters**: the ParameterTable has group × item × parameter rows, with a
   separate `free_id` per group by default (as in mirt `multipleGroup`).
   `equal_across_groups(items=..., params=None)` gives the selected items' rows the same `free_id`
   across groups. In the Core, each family has `free_index (G, J_f, P_f)`.
2. **Item-local parameters**: to solve item $j$ including its parameters shared across groups,
   each item gets a local vector $u_j$ (padded to length $G\cdot P_f$), expanded with
   `local_index (G, J_f, P_f)` as $\xi^{(g)}_j=u_j[\text{local}]$. The M-step maximizes
   $\sum_g Q_{jg}(\xi_j^{(g)}(u_j))$ over $u_j$ with the masked Newton (§13.1), `vmap`ed. `free_id`s
   do not cross items (until M5), so the local vector stays within the item.
3. **Groups in the E-step**: $\ell_{pq}$ is computed for every group with
   `einsum("pjk,gjqk->pgq")`, then each pattern's own group is selected (no
   $P\times J\times Q\times K$ intermediate). $\bar r$ is `(G, J_f, K, Q)`.
4. **Declaring groups**: `Model.with_groups(**latents)` defines the groups in keyword order; the
   first is the reference group. The values of `fit(..., group=labels)` must match these group
   names (missing or extra groups are a `SpecificationError`). Passing `group=` without
   `with_groups` is also an error.
5. **Identification (multiple groups)**: for the mean, build a graph with groups as nodes and
   shared intercept `free_id`s as edges, and require every connected component to contain "a group
   with a fixed mean" or "a fixed intercept" (likewise for the variance with slopes). This is a
   necessary condition, not a sufficient one. Warn when a group with a free mean is connected by a
   single anchor.
6. **FIPC**: `Model.fix_from(bank, items=..., parameterization="slope_intercept" | "irt")` fixes the
   item parameters, and the user frees the latent distribution with `with_latent(Normal.free())`
   (the default does not change; the §4.5 identification check allows it). The IRT form ($b$) is
   converted with $d=-ab$ (2PL; for GRM, $b_k$ → $d_k=-ab_k$).
7. **GRM** (Samejima, 1969): $P(y\ge k\mid\theta)=\sigma(a\theta+d_k)$, $d_1>\dots>d_{K-1}$, categories
   $0..K-1$. Log-probabilities are computed stably as $\log\sigma(-z_1)$ and $\log\sigma(z_{K-1})$ for
   the end categories and
   $\log\sigma(z_k)+\operatorname{log1mexp}(\log\sigma(z_{k+1})-\log\sigma(z_k))$ in between (log1mexp
   clamps each branch's input to its safe domain with a double `where` so gradients have no NaN).
   The ordering constraint is kept by the line search rejecting non-finite candidates. One family
   per $K$ of `GRM(n_categories=K)`. Items with a category that never occurs in the data have a diverging
   threshold and raise `SpecificationError`.
8. **Missing data (MAR)**: NaN is coded as `-1` and the E-step's one-hot row is all zeros, which
   drops it from the likelihood ($m_{pj}$ in §4.2). An item missing for everyone is an error.
   Starting values use observed values only. Not-reached responses are not handled (this settles
   §12-3).
9. **Grid for validation**: validation cases with a free latent mean or variance (V4, V5) use
   81 points on $[-8,8]$ (the same 0.2 spacing as the default) in both mirt and flexpyirt, as set
   out in VALIDATION.md.

## 15. Implementation decisions (M3)
1. **3PL and 4PL item models**: `ThreePL()` ($P(y=1\mid\theta)=g+(1-g)\sigma(a\theta+d)$;
   Birnbaum, 1968) and `FourPL()` ($P(y=1\mid\theta)=g+(u-g)\sigma(a\theta+d)$; Barton & Lord, 1981)
   share one kernel, `FourPLKernel`, with internal parameters `(a, d, g, u)` (same names as mirt),
   so 3PL and 4PL items form one family (like Rasch and 2PL share `DichotomousKernel`). `ThreePL`
   fixes `u = 1` by default; `FourPL` frees `u`.
2. **Natural scale and bounded active-set Newton**: `g` and `u` stay on the natural scale in $\eta$
   with bounds `0 < g < 1`, `0 < u < 1` when free (fixed `g = 0` or `u = 1` is allowed, and
   $g < u$ is enforced). Standard errors are therefore on the natural scale directly (when
   comparing with mirt, whose `coef(..., printSE=TRUE)` reports `logit(g)` / `logit(u)` and
   logit-scale SEs, convert mirt's SEs with the delta method $SE_g = g(1-g)\,SE_{\mathrm{logit}(g)}$).
   In the masked Newton M-step (`_newton.py`), a coordinate whose step would leave `(lower, upper)`
   moves halfway to its bound instead of shrinking the step of every other coordinate, and a free
   coordinate within $10^{-8}$ of a bound whose gradient points outwards is held for that step
   ($\varepsilon$-active set; Bertsekas, 1982) so a boundary asymptote does not block `a` and `d`
   from converging. The objective-ascent check still guarantees EM monotonicity.
   `BAEM(m_step_scale="unconstrained")` replaces this box with logit/log coordinates (§15.47);
   the default stays this active-set Newton.
3. **Numerical stability at $g=0$ and $u=1$**: log-probabilities are computed as
   $$\log P_1 = \operatorname{logaddexp}\big(\log g,\ \log(u-g)+\log\sigma(z)\big),\qquad
   \log P_0 = \operatorname{logaddexp}\big(\log(1-u),\ \log(u-g)+\log\sigma(-z)\big)$$
   with $z=a\theta+d$. Using the double-`where` pattern (replacing the argument of $\log$ with $1$
   where $g=0$ or $u=1$ and selecting the core branch), holding `g = 0` and/or `u = 1` fixed
   returns exactly the 2PL log-probabilities and finite gradients and Hessians for every parameter,
   so masked Newton never sees NaN/inf in a fixed coordinate. Invalid asymptotes ($u\le g$, $g<0$,
   or $u>1$) yield NaN and are rejected by the line search (and rejected up front in
   `validate_table`).
4. **Starting values**: for proportion correct $p_j$ clipped to $[0.01,0.99]$,
   $g_j^{(0)}=\min(0.2,\,p_j/2)$ and $u_j^{(0)}=\max(0.95,\,(1+p_j)/2)$ (4PL) or $1$ (3PL), ensuring
   $g_j^{(0)}<p_j<u_j^{(0)}$; $a_j^{(0)}$ uses the same item–rest correlation formula as 2PL (§4.10),
   and $d_j^{(0)}$ uses the 2PL intercept formula applied to the rescaled proportion
   $(p_j-g_j^{(0)})/(u_j^{(0)}-g_j^{(0)})$.
5. **Display**: `FitResult.items` keeps adding `b = -d/a`; `g`, `u`, `g_se`, `u_se` appear
   automatically from the parameter table. `Model.fix_from()` passes `g` and `u` through unchanged
   in both `"slope_intercept"` and `"irt"` parameterizations, and allows omitting `u` for 3PL items.
6. **HeywoodWarning**: after fitting, `fit()` checks every free item parameter and emits one
   `flexpyirt.errors.HeywoodWarning` naming all affected items whenever a free parameter ends within
   `1e-4` of a finite bound (`g` or `u` near 0 or 1) or a free slope has $|a|>20$.
7. **Identification**: `g` and `u` carry neither latent scale nor location
   (`slope_params=("a",)`, `intercept_params=("d",)`), so fixing asymptotes alone does not identify
   a free latent mean or variance.
8. **GPCM and PCM item models**: `GPCM(n_categories)` (Muraki, 1992) and `PCM(n_categories)` (Masters, 1982)
   share one kernel per `n_categories`, `GPCMKernel(n_categories)`, with categories `0..K-1` (`n_categories >= 2`
   validated) and slope–intercept form matching mirt's `itemtype="gpcm"` (scoring coefficients
   $\mathrm{ak}_k=k$ and $d_0=0$ fixed, not parameters):
   $$P(y=k\mid\theta)=\frac{\exp(k\,a\theta+d_k)}{\sum_{c=0}^{K-1}\exp(c\,a\theta+d_c)},\qquad d_0=0.$$
   Internal parameters are `(a, d1, ..., d{K-1})`. Log-probabilities are computed with
   `jax.nn.log_softmax` (numerically stable, smooth derivatives, no ordering constraint on `d`).
   `PCM(n_categories)` fixes `a = 1` by default, and the single-group default latent rule (§4.5) is
   extended so that a model whose items are all `Rasch` or `PCM` gets $N(0,\sigma^2)$ with the
   variance free (matching mirt's `itemtype="Rasch"` on polytomous data). With `n_categories = 2`,
   `GPCM(2)` equals `TwoPL` and `PCM(2)` equals `Rasch` exactly.
9. **GPCM/PCM starting values, identification, and estimability**: $a_j^{(0)}$ uses the item–rest
   correlation as for 2PL (`1.0` for PCM); each step starts at
   $\delta_{jc}^{(0)}=\operatorname{logit}(p_{jc})\sqrt{1+(a_j^{(0)}/1.7)^2}$ from the cumulative
   proportion $p_{jc}=\operatorname{clip}(\hat P(y_j\ge c),\,0.01,\,0.99)$, summed to
   $d_{jk}^{(0)}=\sum_{c=1}^{k}\delta_{jc}^{(0)}$. Identification uses `slope_params=("a",)` and
   `intercept_params=("d1", ..., "d{K-1}")`. Every category `0..K-1` must be observed in the data
   for items with free parameters (same rule as GRM, enforced in `_check_estimable`).
10. **GPCM/PCM display and FIPC**: `FitResult.items` displays step difficulties
    $b_k=-(d_k-d_{k-1})/a$ (with $d_0=0$) as `b1`…`b{K-1}` for GPCM/PCM items while leaving
    2PL/Rasch/3PL/4PL (`b = -d/a`) and GRM (`bk = -dk/a`) unchanged, even when mixed in the same
    model. `Model.fix_from(..., parameterization="irt")` inverts this via
    $d_k=-a\sum_{c=1}^{k}b_c$, and allows omitting `a` for PCM items.
11. **SQUAREM scheme S3 (Varadhan & Roland, 2008)**: implemented as `_core.squarem` inside
    `lax.while_loop`. Starting from accepted iterate $\theta_0$, two EM map applications give
    $\theta_1=F(\theta_0)$ and $\theta_2=F(\theta_1)$, with $r=\theta_1-\theta_0$,
    $s=\theta_2-\theta_1$, $v=s-r$, and step length $\alpha=\min(-\|r\|_2/\|v\|_2,\,-1)$
    (falling back to $\alpha=-1$ when $\|v\|_2=0$ or $-\|r\|_2/\|v\|_2$ is non-finite). Writing
    $\delta=\alpha+1\le 0$ turns $\theta'(\alpha)=\theta_0-2\alpha r+\alpha^2 v$ into the
    algebraically identical $\theta'(\alpha)=\theta_2-2\delta s+\delta^2 v$, which equals
    $\theta_2$ exactly at $\delta=0$ (no cancellation) and makes halving towards $-1$
    ($\alpha\leftarrow(\alpha-1)/2$) simply $\delta\leftarrow\delta/2$.
12. **SQUAREM monotonicity and feasibility safeguard**: when $\alpha<-1$, $\theta'(\alpha)$ is
    checked against strict per-coordinate bounds `(lower, upper)` extracted once before the loop
    from `FamilyBlock.slot_lower/upper` and `LatentBlock.lower/upper` (`_core._eta_bounds`), so
    feasibility uses the exact same bounds as the M-step (including latent variance $>0$,
    $0<g,u<1$, and any user-edited table bounds). If strictly inside bounds, a full E-step at
    $\theta'$ is run via `lax.cond` (skipped when out of bounds) and the candidate is accepted iff
    its log posterior is finite and $\ge\ell(\theta_1)$ — this also rejects GRM disordered
    thresholds and 4PL $g\ge u$ because their kernels return NaN. On rejection, an inner
    `lax.while_loop` halves $\delta$ up to 10 times. An accepted $\theta'$ takes one stabilizing
    EM step $\theta_{\text{new}}=F(\theta')$ whose M-step uses the expected counts of that
    accepting E-step (3 EM map evaluations for the iteration); $\delta=0$ (i.e. $\alpha=-1$, the
    EM image $\theta_2$) is accepted without the comparison. If all halvings fail,
    $\theta_{\text{new}}=\theta_2$ is used directly (2 EM map evaluations). Because $F$ is
    monotone, $\ell(\theta_1)\ge\ell(\theta_0)$ and every accepted iterate satisfies
    $\ell(\theta_{\text{new}})\ge\ell(\theta_0)$.
    **Change (#155)**: the reference was $\max(\ell(\theta_2),\ell(\theta_0))$, evaluated with
    `marginal_loglik` at $\theta_2$ and again at the candidate, before a separate E-step at
    $\theta'$ for the stabilizing step: two marginal log-likelihood evaluations per iteration that
    the new rule does not need. The reference $\ell(\theta_1)$ is free (the E-step at
    $\theta_1$ computes it) and still at least $\ell(\theta_0)$, so monotonicity is unchanged. On
    the single-group benchmark cases and $G=10$ the accepted steps were the same as before (one
    fewer safeguard on `3pl_n5000_j30`); on $G=50$ and $G=200$ the paths differ (§15.50).
13. **SQUAREM API default, history, and warnings**: `BAEM(squarem: bool = False)` keeps plain EM
    as the default in M3 because wall-time benchmarks against mirt (including JIT overhead and
    small- vs. large-problem trade-offs) are scheduled later in M3. The stopping rule stays
    $\max_i|\eta^{(t+1)}_i-\eta^{(t)}_i|<\text{tol}$. `FitResult` adds `n_em_evaluations` (total
    calls to $F$; equals `n_iter` for plain EM) and `n_safeguards` (iterations on which the
    safeguard stepped $\alpha$ back or fell back to $\theta_2$; 0 for plain EM). `history` keeps
    a uniform schema (`iter`, `loglik`, `max_change`, `em_evaluations`, `safeguard`) regardless of
    `squarem`. `ConvergenceWarning` reports safeguard/fallback counts when `max_iter` is reached,
    and also fires on a converged SQUAREM fit when full fallbacks to $\theta_2$
    (`3 * n_iter - n_em_evaluations`) are at least 5 and exceed 50% of iterations (partial
    step-backs that still accelerate do not trigger spurious warnings).
14. **Prior distributions and natural-scale MAP objective (M3, §4.7)**: `NormalPrior(mean, sd)`,
    `LogNormalPrior(mean_log, sd_log)`, and `BetaPrior(a, b)` are public frozen dataclasses in `priors.py`
    validating their parameters (`SpecificationError`) and providing `log_pdf(x)`. Priors are
    evaluated on the natural parameter scale without a Jacobian term — verified in R against
    `mirt` 1.46's `LL.Priors` (`expbeta` evaluates `dbeta(plogis(logit_g), a, b, log = TRUE)` with
    no logit Jacobian; note mirt 1.46's `DerivativePriors` / `BL.LL` defects documented in
    VALIDATION.md). `BetaPrior.log_pdf` computes $\log B(a, b)$ via `gammaln(a) + gammaln(b) - gammaln(a + b)`
    rather than `jax.scipy.special.betaln`, which loses ~1e-7 accuracy in float64.
15. **Prior attachment, table editing, and scope**: `Model.prior(*, param, dist, items=None)`
    attaches `dist` to `param` of the selected items across all groups. The ParameterTable adds a
    `prior` column (`object` dtype, `None` when absent); `fit(..., table=...)` accepts and validates
    edited priors (rejecting non-`Prior` objects, priors on `__latent__` rows, starting values
    outside the prior's open support for free parameters, bounds disjoint from the prior's support,
    and conflicting priors on rows sharing a `free_id`). Fixed parameters ignore their prior, and
    a parameter shared across groups (`free_id`) is counted **once**. Priors on latent-distribution
    parameters are out of scope and raise `SpecificationError`.
16. **Branch-free Core prior representation**: `CompiledProblem` carries `priors: PriorBlock`
    (`kind: (n_free,) int32`, `param1/param2: (n_free,) float64`, one entry per unique `free_id`),
    evaluated elementwise by `eval_log_prior` using double-`where` guards on every branch so
    unselected branches and unused padding slots (`PRIOR_NONE = 0`) never produce NaN/inf
    derivatives. Inside `m_step`, each item gathers its local-slot priors from `prob.priors` via
    `slot_free_index` and adds them to `q_item`, keeping the item-wise decomposition (§14.2) and
    counting shared parameters once. `compile_problem` intersects `slot_lower`/`slot_upper` with
    each free slot's prior support (`(0, inf)` for `LogNormalPrior`, `(0, 1)` for `BetaPrior`) so both
    bounded Newton and SQUAREM respect prior support without altering the ParameterTable's model
    domain bounds.
17. **MAP results, history, SQUAREM safeguard, and posterior SEs**: `FitResult.loglik` stays
    marginal log-likelihood only; `FitResult.log_posterior` reports $\ell(\hat\eta)+\log\pi(\hat\eta)$
    (equal to `loglik` when no active priors exist). `history` keeps uniform columns
    `("iter", "loglik", "log_posterior", "max_change", "em_evaluations", "safeguard")`, where
    `log_posterior` is non-decreasing across EM and SQUAREM iterations and SQUAREM's safeguard
    compares `log_posterior`. `FitResult.aic` and `FitResult.bic` still use `loglik` and emit a
    `FlexpyirtWarning` when at least one free parameter has a prior. `information_oakes` adds
    `log_prior(prob, e)` to $Q(\eta\mid\eta')$ and `information_hessian` differentiates
    `log_posterior(prob, e)`, adding $-\nabla^2_\eta\log\pi(\hat\eta)$ identically to both.
18. **Delta-method SEs for display IRT thresholds (M4, §7)**: each `ItemKernel` defines
    `irt_names` (e.g. `("b",)` or `("b1", ..., "b{K-1}")`), `irt_dependency_indices` (which internal
    parameters enter each threshold), and pure JAX `irt_thresholds(params)` ($b = -d/a$ for
    2PL/Rasch/3PL/4PL, $b_k = -d_k/a$ for GRM, and $b_k = -(d_k - d_{k-1})/a$ with $d_0 = 0$ via
    `jnp.diff` for GPCM/PCM). In `FitResult.items`, a per-kernel cached jitted
    `(irt_thresholds, jax.jacfwd(irt_thresholds))` evaluates both the display values and their
    Jacobian $J = \partial g/\partial\xi$ without hand-written derivatives. For each threshold $m$,
    $\operatorname{Var}(g_m(\hat\xi)) \approx J_m\Sigma_\xi J_m^\top$ (Casella & Berger, 2002;
    Oehlert, 1992) is computed over the free parameters entering $g_m$ by indexing `FitResult.vcov`
    with their `free_id`s. Fixed parameters contribute zero variance (so Rasch/PCM with $a=1$ fixed
    give `b_se = d_se` / `b1_se = d1_se`, and PCM step differences include $\operatorname{Cov}(d_{k-1},d_k)$);
    across-group equalities share `free_id` and automatically use the shared covariance entries
    (including partial equalities such as shared `a` with group-specific `d`). When `vcov` is
    `None`, non-PD (NaN), or no parameter entering a threshold is free (e.g. FIPC fixed items or
    3PL with `a, d` fixed and `g` free), `b_se` / `bk_se` is NaN.
19. **Result summaries (`FitResult.summary()` and `FitResult._repr_html_()`) (M4, §2 ④)**:
    `FitResult.summary(*, digits=4)` returns a plain-text report with model/estimation type
    (`MMLE` or `MAP`), data/parameter counts, groups, convergence/iterations/EM evaluations (and
    SQUAREM safeguards or Anderson restarts when nonzero), SE method, quadrature, log-likelihood, log-posterior, AIC/BIC,
    latent distribution table, and item parameter table (including `b_se` / `bk_se`). When priors
    are active, an inline note warns that AIC/BIC use the marginal log-likelihood at the MAP
    estimate rather than the MLE, without emitting duplicate runtime `FlexpyirtWarning`s.
    `FitResult._repr_html_()` renders the same information in plain, self-contained HTML/CSS with
    no external assets, light/dark-safe styling, and `html.escape()` on all names. `__repr__`
    remains a concise single-line summary.
20. **Structured Oakes and chunked Hessian performance (M3, §4.8, §9)**: the initial
    `information_oakes` ran `jax.jacfwd(jax.grad(q, argnums=0), argnums=(0, 1))(eta, eta)` over the
    full problem, pushing all $n_{\text{free}}$ tangents simultaneously through the E-step and
    materializing `(n_free, P, Q)` intermediates alongside dense $J$-item einsums per direction.
    On a 2PL with $N=20{,}000, J=40$ ($19{,}926$ unique patterns padded to $P=32{,}768$, $Q=61$,
    $n_{\text{free}}=80$), it took ~2.66 s warm (5.46 s cold) and ~6.11 GB peak RSS delta while EM
    itself took ~0.43 s. The structured implementation keeps Oakes' identity exact and derives every
    kernel, latent, and prior derivative strictly via JAX autodiff:
    - **Single E-step**: `_e_step_details` computes `counts` and posterior responsibilities $h_{pq}$
      once and is shared with `e_step`.
    - **Block-structured first term** (`_oakes_own_hessian`): $\partial^2 Q_{\mathrm{post}}/\partial\eta\,\partial\eta^\top$
      is evaluated block-by-block with `vmap(jax.hessian)` over each item's local parameter slots
      (matching `m_step`, never differentiating fixed boundary coordinates), `vmap(jax.hessian)`
      over each group's latent `(mean, var)`, and diagonal `vmap(jax.grad(jax.grad(...)))` over
      `prob.priors`, scatter-adding every block into `(n_free, n_free)`.
    - **Structured cross term** (`_oakes_cross_hessian`): writing
      $Q(\eta\mid\eta')=\sum_p c_p\sum_q h_{pq}(\eta')\,\psi_{pq}(\eta)$ with
      $h_{pq}(\eta')=\operatorname{softmax}_q(\psi_{pq}(\eta'))$ yields
      $\partial^2 Q/\partial\eta\,\partial\eta'^\top|_{\eta'=\eta}=\sum_p c_p(\sum_q h_{pq}s_{pq}s_{pq}^\top-\bar s_p\bar s_p^\top)$
      ($s_{pq}=\nabla_\eta\psi_{pq}$, $\bar s_p=\sum_q h_{pq}s_{pq}$; Oakes, 1999; Louis, 1982).
      Per-item and latent score tables come from `jax.jacfwd` and are centered across $q$ per
      `(g, j, k, s)` using $\bar r$ weights (algebraically invariant in $s_{pq}-\bar s_p$ while
      preventing cancellation). For each group, a pattern-chunked `lax.scan` skips zero-count
      padding chunks via `lax.cond` and accumulates node-level category co-occurrences
      $C_{g,q}=\sum_{p\in g}c_p h_{pq}x_p x_p^\top$ and $\sum_{p\in g}c_p\bar s_p\bar s_p^\top$
      (bounding the `(Q, B, D)` workspace to ~32 MB, without materializing `(P, Q, n_free)` or
      `(P, D)`), followed by a `lax.scan` over $q$ contracting $\sum_q L_{g,q}^\top C_{g,q} L_{g,q}$
      without materializing `(G, Q, D, n_free)`.
    - **Chunked direct Hessian**: `information_hessian` evaluates
      `jax.linearize(jax.grad(log_posterior), eta)` on batches of 8 basis vectors via `lax.scan`
      instead of all $n_{\text{free}}$ directions at once.
    - **Indicative measurements** (same 2PL $N=20{,}000, J=40$ case, CPU, median of 5 warm runs in
      isolated subprocesses, measured on a shared machine):
      `information_oakes`: warm **2.658 s → 0.0843 s** (~31.5× faster), cold **5.464 s → 0.365 s**
      (~15× faster), peak RSS delta **6,110 MB → 9.6 MB**;
      `information_hessian`: warm **0.768 s → 0.602 s** (~1.28× faster), cold **1.215 s → 0.898 s**,
      peak RSS delta **4,991 MB → 612 MB**.
      Across V1–V11 (2PL, Rasch, GRM, 2-group anchors, FIPC, missing data, 3PL, GPCM, PCM, MAP
      priors), agreement with the previous `jacfwd(grad(q))` implementation is
      $\max|\Delta I|/\max|I|\le 8.8\times 10^{-16}$ (elementwise $\le 3.1\times 10^{-12}$;
      `tests/test_oakes.py`).
    - **Idle-machine measurement** (maintainer, same 2PL $20{,}000\times40$ data, warm median of 5
      fits including EM ≈ 0.41 s): `fit(..., se="oakes")` 3.39 s → **0.50 s** (the Oakes part
      ≈ 2.98 s → ≈ 0.09 s); `se="hessian"` 1.16 s → 1.07 s; covariance matrices agree with the
      previous implementation to $8.5\times10^{-16}$ (relative to the largest entry).
    - **Smaller cross term and a one-pass sandwich (#151)**: three changes to the cross term, all
      exact rewrites of the same sums.
      (1) *Category-0 column dropped for complete families.* When no pattern has a missing
      response on any item of a family, $\mathbb 1[y_{pj}=0]=1-\sum_{k>0}\mathbb 1[y_{pj}=k]$, so
      $d_{j,y_{pj},q}=d_{j0q}+\sum_{k>0}\mathbb 1[y_{pj}=k](d_{jkq}-d_{j0q})$: $d_{j0q}$ moves to
      the constant row 0 of $L_q$ and the remaining columns become $d_{jkq}-d_{j0q}$. For a 2PL
      this halves $D$ (from $1+2J$ to $1+J$). `FamilyBlock.complete` is a static flag set once
      in `compile_problem` from the real pattern rows (padding rows are category 0 with count 0
      and are excluded). Every code path that replaces `y` (`_jsi.without_item`, the weighted or
      clustered sandwich meat in `fit`) goes through `_core.with_responses`, which resets the
      flag to `False`; the column-dropping form is then simply not used. Since the flag is
      static, a complete and an incomplete problem compile separately; this costs one compile per
      family layout, not per item, and the jackknife reuses one compile for every removed item.
      (2) *Upper triangle of $C_q$.* $C_q$ is symmetric, so each chunk forms only its upper
      triangle, as one GEMM `w.T @ (x[:, iu] * x[:, ju])` of shape `(Q, D(D+1)/2)`; `_oakes_t1`
      rebuilds the full matrix once per group before $\sum_q L_q^\top C_q L_q$. The chunk size
      budgets `D(D+1)/2 + Q` elements per row.
      (3) *Fused sandwich.* `information_oakes_and_cross_product` returns Oakes' information and
      the score cross product $\sum_p c_p s_ps_p^\top$ from the same pattern pass. The raw score
      $s_p$ is the centered $\bar s_p$ plus the $q$-independent centering gathered at the
      pattern's categories (exact, since $\sum_q h_{pq}=1$); the prior's diagonal is subtracted as
      in §17.5. `fit()` uses it for `se="sandwich"` without weights or clusters (with them the
      separate calls remain); models with a dimension reduction (bifactor, two-tier, §17.1–§17.2)
      and $n_{\text{free}}=0$ fall back to the separate calls inside the function.
      Measurements (idle 16-core Linux machine, warm minimum of 7 jitted calls, s; "tri" and
      "drop" are each change alone; base = #150):

      | case | base Oakes | tri | drop | kept (both) | base Oakes + cross product | fused |
      |---|---|---|---|---|---|---|
      | 2PL 20000×40 | 0.177 | 0.123 | 0.110 | **0.077** | 0.514 | **0.090** |
      | 2PL 5000×40 | 0.049 | 0.042 | 0.026 | **0.021** | 0.146 | **0.023** |
      | 3PL 5000×30 | 0.046 | 0.028 | 0.023 | **0.021** | 0.134 | **0.024** |
      | GRM(4) 2000×20 | 0.022 | 0.024 | 0.023 | **0.014** | 0.075 | **0.014** |
      | two groups 6000×30 | 0.059 | 0.034 | 0.034 | **0.026** | 0.158 | **0.028** |
      | 200 groups (blocked)† | 5.22 | – | 3.76 / 3.96 | 3.84 / 3.82 | 23.1 | 3.44 / 3.94 |

      † Pinned to 8 cores while other jobs ran on the remaining cores; two runs of each variant.

      Both changes together beat either one alone on every single- and two-group case; with 200
      groups the drop dominates and the triangle adds nothing measurable, but costs nothing either (an earlier
      measurement on a loaded machine showed tri alone ahead for GRM; it did not reproduce).
      Cold times do not change measurably. Oakes' information and the cross product agree with the
      base to $\max|\Delta|/\max|I|\le 8\times10^{-16}$ on these cases (200 groups: $3\times10^{-16}$ for Oakes,
      $5\times10^{-15}$ for the cross product). `tests/test_oakes.py`
      compares the complete and missing forms, many chunks, four blocked groups, the jackknife
      reset, and the fused form against the separate calls.
21. **Scoring API and shared Core structure (M4, §8)**: `FitResult.score(data, *, method="EAP", group=None, item_names=None, key=None, n_draws=5)` supports `Literal["EAP", "MAP", "ML", "WLE", "PV"]`.
    EAP (`_core.eap`) is unchanged. The new scoring kernels live in `_scoring.py` (pure JAX Core
    layer), compress unique `(group, pattern)` pairs and pad to buckets (§4.1) as for EAP,
    drop missing responses (`y == -1`) via masking, and run inside `jit` with shapes independent of
    the data values. Passing `key` to a non-PV method, omitting or passing a non-PRNG `key` for PV,
    or passing an invalid `method` or `n_draws` raises `SpecificationError`.
22. **MAP scoring (`method="MAP"`, M4, §8)**: maximizes
    $f_{\mathrm{MAP}}(\theta)=\log L(\theta\mid y) - (\theta-\mu_g)^2/(2\sigma_g^2)$ using the
    respondent's group's estimated normal latent distribution $(\mu_g,\sigma_g^2)$ as a
    **continuous** prior (not the quadrature grid), with
    $\mathrm{SE}=(-f''_{\mathrm{MAP}}(\hat\theta))^{-1/2}$ at the mode. Optimization runs a
    1-D safeguarded Newton ascent (`_newton_1d`, `vmap`-ed over unique patterns, starting from EAP):
    derivatives $f', f''$ come strictly from JAX autodiff; when $f''\ge -10^{-12}$ (e.g. non-concave
    3PL/4PL regions) the direction falls back to gradient ascent; candidate steps $2^{-k}\delta$
    ($k=0..29$, with step magnitude capped at `10.0`) are evaluated together with `vmap` so the
    objective never decreases. An all-missing row has $\log L\equiv 0$ and therefore returns the
    continuous prior mode $\mu_g$ and SD $\sigma_g$ (consistent with flexpyirt's EAP returning the
    prior mean and SD; note mirt strips completely empty rows to `NA` for all methods).
23. **ML scoring (`method="ML"`, M4, §8)**: maximizes $f_{\mathrm{ML}}(\theta)=\log L(\theta\mid y)$
    over $[-20, 20]$ (matching mirt's default `max_theta = 20`) via the same `vmap`-ed safeguarded
    1-D Newton starting from EAP (and, for models that are not concave, from a grid: item 52),
    with observed-information SE
    $(-f''_{\mathrm{ML}}(\hat\theta))^{-1/2}$ (matching mirt's default `expected.info = FALSE`).
    Extreme-pattern conventions: all-missing returns `(NaN, NaN)`; all observed items in their
    lowest-$\theta$ category (category `0` for $a_j>0$, `K_j-1` for $a_j<0$) return `(-inf, NaN)`;
    all observed items in their highest-$\theta$ category return `(+inf, NaN)`. For non-concave
    models (3PL/4PL), patterns whose likelihood still has no finite interior maximum (e.g. low-score
    patterns where $\log L(\theta)$ increases monotonically toward $-\infty$ due to guessing) are
    also detected — when $|\hat\theta|$ hits the `±20` rail, $f''(\hat\theta)\ge 0$,
    $\mathrm{SE}>30$ (mirt's threshold in `mirt:::ML`), or $f(\pm 20) > f(\hat\theta)$ — and return
    `±inf` with SE NaN. The sign of `±inf` comes from whichever endpoint dominates when
    $f(\pm 20) > f(\hat\theta)$, and otherwise follows $\operatorname{sign}(\hat\theta)$ (matching
    `mirt:::ML`'s `Inf * sign(est)`). In particular, on bimodal 3PL likelihoods where the
    $-\infty$ lower-asymptote plateau strictly exceeds a strictly concave interior local mode,
    flexpyirt intentionally returns the true global supremum `(-inf, NaN)` (the actual maximum
    likelihood), whereas mirt 1.46.1's local `nlm` search starting from EAP stops at the interior
    local mode (25 of 3,790 unique patterns in `v11_3pl`; this check also cleanly handles the
    boundary cases where `nlm`'s finite-difference Hessian fails to trigger `SEest > 30`; see
    VALIDATION.md V13).
24. **WLE scoring (`method="WLE"`, M4, §8)**: Warm's (1989) weighted likelihood estimator is
    implemented by maximizing the Jeffreys/Firth (1993) penalized log-likelihood
    $f_{\mathrm{WLE}}(\theta)=\log L(\theta\mid y)+\tfrac{1}{2}\log I(\theta)$ on $[-20, 20]$ with
    the same `vmap`-ed safeguarded 1-D Newton starting from EAP, where
    $I(\theta)=\sum_{j:\,y_j\ge 0}\sum_k P_{jk}(\theta)\,(\partial\log P_{jk}/\partial\theta)^2$
    is the observed-item Fisher test information computed strictly via JAX autodiff (`jax.jacfwd` on
    each kernel's `log_prob`, working for every item family with no hand-written derivatives). Its
    stationary condition is identically $\partial\log L/\partial\theta + J(\theta)/(2I(\theta)) = 0$
    with $J(\theta)=\partial I/\partial\theta$, matching `mirt:::WLE.mirt` across 2PL, Rasch, GRM,
    GPCM, PCM, 3PL, and 4PL (for exponential-family models $J=\partial I/\partial\theta$ equals
    Warm's $\sum P'P''/P$ identically; for 3PL/4PL/GRM it matches Firth's Jeffreys-prior bias
    reduction and mirt). Extreme patterns (all-lowest / all-highest) have finite WLEs; all-missing
    patterns have $I(\theta)=0$ and return `(NaN, NaN)`. The SE is
    $(-f''_{\mathrm{WLE}}(\hat\theta))^{-1/2}$ from JAX autodiff, matching mirt's default
    `fscores(..., method="WLE", full.scores.SE=TRUE)` (whereas Warm's asymptotic $I(\hat\theta)^{-1/2}$
    corresponds to mirt's `expected.info=TRUE` and differs on short tests and extreme patterns; see
    VALIDATION.md V13).
25. **Plausible values (`method="PV"`, M4, §8)**: draws `n_draws` (default `5`) independent samples
    per respondent from the posterior $p(\theta\mid y_i;\mu_{g(i)},\sigma_{g(i)}^2)$, returned as a
    DataFrame with columns `pv1..pvM`. To produce continuous draws without quadrature quantization
    while keeping shapes static and fast inside `jit`, the posterior density is evaluated per unique
    (compressed, bucket-padded) pattern on a fine equispaced grid of `501` nodes spanning the
    fitted model's quadrature interval `[quad.lower, quad.upper]`, integrated via the trapezoidal
    rule to a piecewise-linear CDF on $[0, 1]$, and inverted via branch-free `searchsorted(..., side="right")`
    linear interpolation against `jax.random.uniform(key, (N_pad, n_draws))` (padded to a
    power-of-two respondent bucket `N_pad` and sliced to `N`). Respondents sharing the same response
    pattern reuse the same posterior CDF but receive independent uniform variates and thus
    independent draws; all-missing rows draw from the group's prior. Requires an explicit JAX PRNG
    `key` (`jax.random.key` or `jax.random.PRNGKey`, `SpecificationError` if absent or invalid) and
    is fully deterministic given `key`.
26. **`FitResult` JSON I/O API and versioned format (M4, API §7)**:
    `FitResult.to_json(path=None, *, indent=2) -> str` serializes a fitted result to a strict JSON
    string and also writes UTF-8 text to `path` (`str` or `os.PathLike`) when given;
    `FitResult.from_json(source) -> FitResult` loads from a file path or JSON string without
    refitting. Plain JSON is used (no `pickle` and never `eval`). The top-level object carries
    `"format": "flexpyirt.FitResult"`, `"schema_version"` (4 since the naming refactor of §15.46, 5 since bifactor models, §17.1, 6 since two-tier models, §17.2, 7 since sampling weights, §17.4; older versions are still read), and
    `"flexpyirt_version": flexpyirt.__version__`. `FitResult` stores `_method: BAEM` alongside
    `_model` and `_quadrature` so estimation settings round-trip as well. `from_json` calls
    `check_precision()` at entry (since §44 it computes in the dtype of JAX's flag and no longer
    raises `PrecisionError`).
27. **Strict JSON and exact float64 round-tripping (M4)**:
    Serialization uses `json.dumps(..., allow_nan=False)` so output is always strict RFC 8259 JSON,
    and deserialization passes a rejecting `parse_constant` to `json.loads` so bare `NaN`/`Infinity`
    literals are rejected with `SpecificationError`. Finite IEEE-754 float64 values are written as
    standard JSON numbers (Python's `repr`-exact shortest decimal representation, round-tripping
    every finite float64 bit-for-bit, including `-0.0`). Non-finite values (`NaN`, `+Inf`, `-Inf`)
    in float-typed fields (such as unbounded `lower`/`upper`, fixed or unavailable `se`, or non-PD
    `vcov`) are encoded explicitly as `"NaN"`, `"Infinity"`, and `"-Infinity"`; only float-typed
    schema slots decode these strings, so string fields such as item or group names are unaffected.
28. **Explicit registries and full state preservation (M4)**:
    Item models (`"2PL"`, `"Rasch"`, `"3PL"`, `"4PL"`, `"GRM"`, `"GPCM"`, `"PCM"`, recording
    `n_categories` for polytomous models), latent distributions (`"Normal"`), priors (`"NormalPrior"`,
    `"LogNormalPrior"`, `"BetaPrior"`), quadrature (`"equispaced"`), and estimation methods (`"BAEM"`) are
    (de)serialized through explicit name registries in `_json.py`. Unknown format tags, schema
    versions, registry names, invalid JSON, or inconsistent table/shape invariants raise
    `SpecificationError` with a clear message. Both the full `Model` specification (item names and
    order, item models, `fixed`, `latent`, `groups`, `equal`, `priors`) and the validated
    `ParameterTable` with `estimate` and `se` (preserving any user `table=` edits), `vcov`,
    `loglik`/`log_posterior`, convergence info and `history`, `quadrature`, `method`, `se_method`,
    and `n_obs` are stored; `_eta` is reconstructed from the validated free rows of `parameters`
    (checking contiguous `0..n_free-1` `free_id`s, identical estimates on shared `free_id`s, and
    matching `vcov` shape) so estimates have a single source of truth. Loaded results reproduce
    every public attribute, `items`, `latent`, `summary()`, `_repr_html_()`, `aic`/`bic`, and
    `score()` for every method identically.
29. **Confirmatory 2–3 dimensional MIRT specification and kernels (M4, §4.9, §6)**:
    `Model.with_factors(factors, *, correlated=True)` declares a confirmatory loading pattern over
    2 or 3 named factors (`Mapping[str, ItemSelector]`). An item may load on multiple factors
    (cross-loading); every factor requires at least one item, every item must load on at least one
    factor, and slopes on unloaded factors are fixed at 0. Calling `Model.uniform(...)` or
    `Model.from_items(...)` without `with_factors()` stays strictly unidimensional (`n_factors=1`)
    and bit-for-bit unchanged. All four kernels (`DichotomousKernel`, `FourPLKernel`,
    `GradedKernel`, `GPCMKernel`) take a static `n_factors: int = 1` and `with_factors(n_factors)`
    and evaluate the linear predictor $z = \mathbf a^\top\boldsymbol\theta + d$ (using `params[0] *
    theta[:, 0]` for $D=1$ and `theta @ params[:D]` for $D \in \{2, 3\}$), so all seven item models
    (`TwoPL`, `Rasch`, `ThreePL`, `FourPL`, `GRM`, `GPCM`, `PCM`) work in 2D and 3D automatically.
    For $D > 1$, internal item parameters are named `a1..aD` and `d` (`d1..d{K-1}` for GRM / GPCM /
    PCM), matching mirt, and unidimensional display thresholds (`b` / `bk`) are omitted. 
    `with_latent()` for $D > 1$ and `fix_from(..., parameterization="irt")` for $D > 1$ raise
    `SpecificationError` (multiple groups for $D > 1$: §15.43).
30. **Product quadrature and exact MVN latent M-step (M4, §4.4, §4.9)**:
    `Quadrature.default(n_factors)` selects mirt's `select_quadpts` defaults (`61` for 1D, `31` per
    dimension for 2D → $961$ nodes, `15` per dimension for 3D → $3{,}375$ nodes on $[-6, 6]$), and
    `Quadrature.grid(n_factors)` returns the `(Q, D)` Cartesian product grid (while `nodes()` stays
    the 1-D `(n_points,)` axis). `CompiledProblem.nodes` has shape `(Q, D)`. For $D \in \{2, 3\}$,
    the multivariate normal latent distribution is parameterized on the natural scale in
    `ParameterTable` and `LatentBlock` as `(mean_1..D, var_1..D, cor_ij...)` ($L_2 = 5$, $L_3 = 9$,
    pairs $1 \le i < j \le D$): $\Sigma_{ii} = v_i > 0$ (`lower = 0`) and
    $\Sigma_{ij} = \rho_{ij}\sqrt{v_i v_j}$ with $\rho_{ij} \in (-1, 1)$ (`lower = -1, upper = 1`).
    When variances are fixed at 1 (default for 2PL / GRM / 3PL / 4PL / GPCM), `cor_ij` equals
    $\Sigma_{ij}$ identically (matching mirt's `COV_ji` and its SE); when every item is `Rasch` or
    `PCM`, `var_1..var_D` are free by default alongside `cor_ij`. `mvn_log_weights(nodes, params)`
    dispatches to the unchanged 1D `normal_log_weights` for $D = 1$, and for $D \in \{2, 3\}$
    computes normalized grid log-weights via `log_softmax` using the closed-form quadratic form
    ($D = 2$) or Cholesky + `solve_triangular` ($D = 3$), checking positive definiteness of the
    correlation matrix via Sylvester's criterion (leading principal minors $> 0$) with double-`where`
    guards so derivatives at valid PD points are smooth and NaN-free while non-PD candidates return
    NaN and are rejected by bounded Newton line search and the SQUAREM safeguard. As in 1D (§4.4),
    the latent M-step maximizes the exact discretized $Q_g^{\text{lat}} = \sum_q \bar n_{gq}\log w_{gq}$
    (keeping EM strictly monotone and Oakes' identity exact).
31. **Identification, sign indeterminacy, and starting values for $D > 1$ (M4, §4.5, §4.10)**:
    `_check_identification_mirt` checks necessary conditions before fitting: every factor must have
    at least one active loading (free or fixed nonzero); a free `var_m` requires at least one fixed
    nonzero slope `a{m}`; a free `mean_m` requires at least one item loading on factor $m$ with a
    fixed intercept; for confirmatory rotational identification, each factor with $c_m$ free
    correlations must have at least $c_m$ fixed slopes (typically 0s) and no two factors may share
    identical free loading sets without fixed nonzero slopes (Bollen, 1989; Reckase, 2009).
    **Sign indeterminacy**: negating $\theta_m$, all $a_{jm}$, $\mu_m$, and $\rho_{mm'}$ ($m' \neq m$)
    leaves the marginal likelihood invariant (as in 1D). Slopes remain unbounded (`(-inf, inf)`) so
    reverse-scored items and natural-scale SEs are unaffected by artificial bounds; orientation is
    anchored to the positive direction by computing strictly positive default starting slopes
    $a_{jm}^{(0)} \in [0.25, 3.0]$ from factor-specific item–rest correlations scaled by
    $1/\sqrt{L_j}$ ($L_j$ = number of factors item $j$ loads on; intercepts and asymptotes use
    $\|\mathbf a_j^{(0)}\|$), starting free correlations at `0.0` ($R^{(0)} = I_D$, always PD), and
    rejecting edited tables where all starting slopes on a factor are 0 (`SpecificationError`).
32. **Multidimensional results, Oakes SEs, and EAP scoring (M4, §4.8, §8)**:
    The Core E-step, M-step, SQUAREM, structured Oakes (`_oakes_own_hessian`,
    `_oakes_cross_hessian`), and chunked Hessian work identically for $D \in \{1, 2, 3\}$ with
    shape-static pytrees and autodiff only. `FitResult.items` displays `a1..aD`, `d` (`d1..`), and
    their SEs; `FitResult.latent` displays `mean_1..D`, `var_1..D`, `cor_ij`, and their SEs.
    `FitResult.score(data, method="EAP")` returns columns `theta_<factor>` and `se_<factor>` in
    declared factor order; `"MAP"` (§15.39), `"ML"`, `"WLE"` (§15.41) and `"PV"` (§15.42) are
    supported as well.
33. **JSON I/O for multidimensional `FitResult` (schema version 2, M4)**: the model object in the
    JSON payload stores `"factors"` (`null`, or a list of `{"name", "items"}` in declared order)
    and `"correlated_factors"`, so `to_json()` / `from_json()` round-trip 2–3 dimensional results
    exactly (`items`, `latent`, `parameters`, `vcov`, `summary()`, and EAP scores). On load the
    factor structure is rebuilt through `Model.with_factors()`, so the same validation applies as
    when it was declared, and fixed values, equalities and priors are checked against the
    multidimensional parameter names (`a1`..`aD`); a model with factors must not carry `latent`
    or `groups`. `schema_version` is 2; version-1 files (written before factors were stored) are
    still read and must not contain the two new keys. `model_parameter_schema()` repeats the slope
    bounds for `a1`..`aD` exactly as `build_table()` does.
34. **Empirical Histogram (`EmpiricalHistogram`) specification, KKT floor, and moment-constrained reference M-step (M3, §4.4, §4.5, resolves §12-1)**:
    `EmpiricalHistogram(*, min_weight: float = 1e-10)` is a public frozen dataclass exported from
    `flexpyirt`, validating `0 < min_weight < 1` at construction and `min_weight * Q < 1` at
    compile time (`SpecificationError`). Mixing `EmpiricalHistogram` and `Normal` across groups in
    `Model.with_groups()` raises `SpecificationError`: when EH is used, every group uses EH.
    Weights initialize from the standard normal density on the quadrature grid projected onto the
    floored simplex. In the EH M-step, every unstandardized group (focal groups, and the reference
    group under FIPC) solves $\max_{w\in\Delta^{Q-1},\,w_q\ge\tau}\sum_q\bar n_{gq}\log w_q$
    ($\tau=\texttt{min\_weight}$) exactly via KKT water-filling
    $w_{gq}=\max(\tau,\,c_g^*\bar n_{gq})$ (computed in $O(Q\log Q)$ with `jnp.sort`; reduces
    identically to $\bar n_{gq}/N_g$ when no node hits the floor). The standardized reference group
    (`standardize_mean` iff no fixed intercept in its connected component; `standardize_var` iff no
    fixed nonzero slope in it; neither under FIPC; mean only for Rasch/PCM; variance without mean
    is rejected with `IdentificationError`) adds the linear moment constraints
    $\sum_q w_q\theta_q=0$ and (if `standardize_var`) $\sum_q w_q\theta_q^2=1$
    (`eh_constrained_weights`). With $\phi_q=(1,\theta_q,\theta_q^2)$ and multipliers $\lambda$,
    the KKT solution is $w_q=\max\{\tau,\,p_q/\lambda^\top\phi_q\}$ ($p_q=\bar n_{0q}/N_0$), where
    $\lambda$ minimizes the smooth convex dual
    $G(\lambda)=\sum_q[p_q\log w_q(\lambda)-(\lambda^\top\phi_q)w_q(\lambda)]+\lambda^\top c$ on
    $\{\lambda^\top\phi_q>0\ \forall q\}$ (Boyd & Vandenberghe, 2004, §5.2). It is solved by damped
    Newton ($K\le 3$ unknowns, `lax.while_loop`, backtracking that never leaves the domain) from
    $\lambda=(1,0,0)$, until the constraint residual $\nabla G$ is below $10^{-13}$. Because this
    is the exact maximizer of the latent Q-function over the identified set, EM is exactly
    monotone, the reference histogram has mean 0 and variance 1 after every iteration, and item
    parameters are never transformed. The minimizer is interior whenever every $p_q>0$ (E-step
    counts always are); if some $p_q=0$ and the optimum needs mass on those nodes, the dual
    infimum lies on the boundary, Newton stops early, and `fit()` emits `ConvergenceWarning` when
    the final reference moments miss their targets by more than $10^{-8}$.
35. **EH parameter counts and conditional item standard errors (M3, §4.8)**:
    EH weights are counted as parameters in `FitResult.n_params` (and hence `aic`/`bic`):
    $Q - 1 - \mathbf{1}[\text{standardize\_mean}] - \mathbf{1}[\text{standardize\_var}]$ for the
    reference group ($Q-3$ when both mean and variance are standardized, $Q-2$ for Rasch/PCM,
    $Q-1$ under FIPC) plus $Q-1$ for every focal group. For standard errors, the full joint
    observed information including all $G(Q-1)$ discrete histogram weights on the default 61-point
    grid is mathematically rank-deficient (analytic IRT item likelihoods span a much smaller
    subspace of $\mathbb R^Q$, giving numerical rank $\approx 20\ll 60$ and zero/negative
    curvature at boundary/floored nodes). Therefore, `information_oakes` and `information_hessian`
    compute the **conditional observed (posterior) information for the free item parameters holding
    the converged EH weights $\hat w$ fixed**, keeping `vcov` strictly positive definite,
    preserving the exact identity `oakes == hessian` (relative $<10^{-10}$), and matching R
    `mirt`'s `vcov(m)` shape (`n_free_items × n_free_items`) and `SE.type = "Richardson"`
    definition (which holds `EHPrior` fixed in `mirt:::BL.LL`). The `ParameterTable` contains item
    rows only for EH models (no `__latent__` rows, because EH weights depend on `Quadrature`,
    which is passed to `fit()`, not `Model.parameter_table()`).
36. **SQUAREM on the square-root weight scale for EH (M3, §4.6)**:
    When `BAEM(squarem=True)` is used with `EmpiricalHistogram`, SQUAREM extrapolates the joint
    vector $(\eta_{\text{items}},\,z)$ with $z_{gq}=\sqrt{w_{gq}}$, and candidates map back by
    $w_{gq}\propto z_{gq}^2$ (always on the simplex, whatever the sign of $z$) followed by the same
    M-step map used for expected counts (KKT floor; for the standardized reference group the
    moment-constrained I-projection of §15.34, which returns a feasible input unchanged). A
    candidate whose projection misses the moment constraints by more than $10^{-10}$ is set to NaN,
    so the monotonicity safeguard (`log_posterior(cand) >= max(log_posterior(theta2),
    log_posterior(theta0))`, halving $\delta$ up to 10 times and falling back to $\theta_2$ if
    needed) rejects it. The square-root scale makes the multinomial Fisher information isotropic
    ($4I$). The centered log-weight (softmax) scale decided first lets near-empty nodes, which
    barely affect the likelihood, dominate the step length ($\log w$ moves by whole units at
    $w\approx10^{-9}$): on V6a and two free 2PL examples (21 and 61 nodes) the safeguard fired on
    >99% of iterations, against <1% on the square-root scale, which also converged 3.5× faster
    on the 21-node example and reached a higher log-likelihood in the same iteration budget on the
    others. Both plain EM and SQUAREM measure convergence by
    $\max(\max_i|\Delta\eta_i|,\;\max_{g,q}|\Delta w_{gq}|)<\text{tol}$ (probability-scale weight
    changes alongside natural-scale item changes).
37. **EH scoring (M3, §8)**:
    `FitResult.score()` with `EmpiricalHistogram` supports `"EAP"` (posterior mean and SD on the
    fitted quadrature grid using each group's estimated EH weights), `"ML"` and `"WLE"`
    (likelihood-only, identical to Normal), and `"PV"` (piecewise-linear interpolation of each
    group's EH density from `prob.nodes` onto the 501-node fine grid, renormalized, followed by
    trapezoidal inverse-CDF sampling). `method="MAP"` raises `SpecificationError` for EH models
    because MAP mode-finding and curvature SE require a twice-differentiable continuous latent
    prior (note R `mirt` 1.46.1's `fscores(..., method="MAP")` silently ignores `EHW` weights and
    falls back to $N(0,1)$).
38. **EH reporting and JSON I/O (M3, §2 ④, §15.26–§15.28)**:
    For EH models, `FitResult.latent` reports per-group summary moments up to the 4th — columns
    `("group", "mean", "var", "sd", "skewness", "kurtosis")`, where `kurtosis` is Fisher's excess
    kurtosis $\mu_4/\sigma^4 - 3$ (`0` for Normal) — and the new attribute
    `FitResult.latent_weights` returns a DataFrame with columns `("group", "node", "weight")`
    (`None` for `Normal` models). Both the moments table and the weights table are rendered in
    `FitResult.summary()` and `FitResult._repr_html_()`. In `_json.py`, `"EmpiricalHistogram"` is
    registered in the latent-distribution registry (`{"type": "EmpiricalHistogram", "min_weight": ...}`)
    and EH results include a `"latent_weights"` field (shape `(G, Q)`, validated on load as finite,
    strictly positive, summing to 1, and matching `n_groups` and `quadrature.n_points`; omitted and
    forbidden for `Normal` models so existing schema-version-1 payloads remain unchanged). `_n_eh_params`
    is recomputed deterministically from `(model, parameters, quadrature)` on load.
39. **MAP scoring for multidimensional models (M4, §8)**: `score(method="MAP")` for
    $D \in \{2, 3\}$ maximizes
    $f(\boldsymbol\theta)=\log L(\boldsymbol\theta\mid y)-\tfrac12(\boldsymbol\theta-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\boldsymbol\theta-\boldsymbol\mu)$
    with the estimated multivariate normal ($\Sigma_{ij}=\rho_{ij}\sqrt{v_iv_j}$) as a continuous
    prior, starting from EAP, by safeguarded $D$-dimensional Newton (`_newton_nd`: Newton
    direction when the autodiff Hessian is negative definite, otherwise the gradient; step norm
    capped at 10; step sizes $2^{-k}$, $k=0..29$, evaluated together so $f$ never decreases).
    SEs are $\big[(-\nabla^2 f(\hat{\boldsymbol\theta}))^{-1}\big]_{mm}^{1/2}$, as in mirt's
    `fscores(method = "MAP")`; all-missing rows return the prior mean and $\sqrt{\Sigma_{mm}}$.
    `ML` and `WLE` for $D > 1$ are in §15.41 and `PV` in §15.42.
40. **S-X2 item fit (M5, `FitResult.item_fit`)**: Orlando and Thissen's (2000, 2003) S-X2 for
    single-group unidimensional models with a `Normal` latent distribution and complete data.
    Expected proportions
    $E_j[s,k]=\sum_q P_{jk}(\theta_q)L_{-j}(s-k\mid\theta_q)w_q/\sum_q L(s\mid\theta_q)w_q$ come
    from the Lord–Wingersky recursion (Lord & Wingersky, 1984) on the fitted quadrature grid and
    latent weights, for summed scores $1,\dots,S-1$, and are scaled by the observed number of
    respondents at each score. Sparse cells are collapsed by a line-by-line port of
    `mirt:::collapseCells` (mirt 1.46–1.48; its heuristics, including the row flags computed
    before single-observation rows are merged, are reproduced exactly so the statistic and the
    degrees of freedom match), and $df_j$ = kept cells − rows − free parameters of item $j$ −
    free latent parameters, as in mirt (which subtracts the latent parameters from every item).
    RMSEA and the $\chi^2$ p-value follow mirt. Tables are post-fit NumPy bookkeeping (data
    dependent shapes, outside `jit`); category probabilities come from the JAX item kernels.
    EH and missing-data cases raise `SpecificationError` until they are
    validated (mirt imputes missing data and ignores EH weights for S-X2); multiple groups:
    §15.45; confirmatory multidimensional models (product grid): §16.19.
41. **ML and WLE scoring for multidimensional models (M4, §8)**: for $D \in \{2, 3\}$, `"ML"`
    maximizes $\log L(\boldsymbol\theta\mid y)$ and `"WLE"` maximizes the Jeffreys/Firth penalized
    $\log L(\boldsymbol\theta\mid y)+\tfrac12\log\det\mathbf I(\boldsymbol\theta)$ (`mirt:::WLE.mirt`;
    Warm, 1989; Wang, 2015), where $\mathbf I$ is the expected test information matrix of the
    observed items from autodiff, over the box $|\theta_m|<20$ (mirt's `max_theta`) by the bounded
    `_newton_nd`, starting from EAP. SEs are square roots of the diagonal of the inverse negative
    Hessian of the objective. ML: patterns whose observed responses are all in the lowest (highest)
    raw category return $-\infty$ ($+\infty$) on every dimension (as mirt does before optimizing);
    a dimension that reaches the bound or has SE $>30$ returns $\pm\infty$ with SE NaN, and the
    remaining dimensions take SEs from the inverse of their own block of the negative Hessian.
    mirt instead sometimes stops such a dimension at a finite value near $\pm20$ with SE 0 (its
    `diag(hessian) > 0` sub-selection); flexpyirt reports the signed infinity. WLE is finite on
    extreme patterns. All-missing rows return NaN.
42. **Plausible values for multidimensional models (M4, §8)**: for $D \in \{2, 3\}$, each unique
    pattern's posterior
    $\log L(\boldsymbol\theta\mid y)-\tfrac12(\boldsymbol\theta-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\boldsymbol\theta-\boldsymbol\mu)$
    (continuous MVN prior) is evaluated on its own equispaced lattice of 61 (2D) or 25 (3D) points
    per dimension spanning EAP $\pm 6$ posterior SD (clipped to the fitted grid's range). Each draw
    picks a cell from the discrete posterior (`jax.random.categorical`) and adds uniform jitter
    within the cell, so draws are continuous; the jitter inflates the variance by $\Delta_m^2/12$
    (about 0.2% in 2D and 0.6% in 3D of the posterior variance). Per-respondent keys come from
    `jax.random.split(key, N)`, so draws are independent across respondents sharing a pattern and
    deterministic given `key`. Patterns and respondents are processed with `lax.map` in batches to
    bound memory. Columns are `pv<m>_<factor>`. Validated statistically: with 4,000 draws the
    sample mean, SD and correlations match the grid posterior within Monte Carlo error (mirt's
    default plausible values use a normal approximation, so they are not a reference).
43. **Multiple-group multidimensional models (M4, §4.5, §4.9)**: `with_factors()` and
    `with_groups()` combine in either order (Normal latents only; `EmpiricalHistogram` stays
    unidimensional). Each group's `Normal` applies to every factor: its `mean` / `var` and
    `free_mean` / `free_var` set `mean_1..D` / `var_1..D` of that group, and `cor_ij` follow
    `with_factors(correlated=...)` in every group, as in mirt's `multipleGroup(...,
    invariance = c(anchors, "free_means", "free_var"))` with `COV = F1*F2`. Identification runs
    the rotational checks of §15.31 within each group, and scale/location linking per factor across
    groups: groups are connected by shared free `a{m}` (scale) or shared free intercepts of items
    loading on factor $m$ (location), and every free `var_m` / `mean_m` must be connected to a fixed
    nonzero `a{m}`, a fixed intercept, or a group with that parameter fixed (`IdentificationError`
    naming the group and factor otherwise). The JSON schema already stores groups and factors
    (§15.33); a model with factors may carry `Normal` groups.
44. **Gauss–Hermite quadrature (`Quadrature.gauss_hermite(n)`, §4.9)**: fixed nodes
    $\theta_q=\sqrt2x_q$ from the Gauss–Hermite rule $(x_q, w_q)$ for $e^{-x^2}$ (Golub & Welsch,
    1969; `numpy.polynomial.hermite.hermgauss`), and a fixed per-node log base weight
    $b_q=\log(w_q/\sqrt\pi)+\tfrac12\theta_q^2$ (summed over dimensions for product rules). The
    latent weights are $\operatorname{softmax}_q\big(b_q+\log\phi(\boldsymbol\theta_q;\boldsymbol\mu,
    \boldsymbol\Sigma)\big)$, i.e. the Gauss–Hermite rule for $N(0,1)$ reweighted by
    $\phi(\cdot;\boldsymbol\mu,\boldsymbol\Sigma)/\phi(\cdot;0,I)$, so nodes never move and free means,
    variances and correlations keep the exact EM structure (E-step, exact latent M-step, Oakes,
    SQUAREM) unchanged. `CompiledProblem.node_log_base` carries $b_q$ (0 for equispaced grids) and
    is added wherever latent log weights are formed (`_normal_logw`). Accuracy degrades for latent
    variances well above 1, where the reweighting factor grows in the tails. `EmpiricalHistogram`
    requires an equispaced grid (`SpecificationError`). PV for $D=1$ samples on its own fine
    equispaced grid (base weights 0). JSON stores `{"type": "gauss_hermite", "n_points": n}`.
    Validated against `scipy.integrate.quad` (marginal log-likelihood with $N(0.3, 1.4)$, 61 nodes:
    relative error $1.2\times10^{-10}$) and against fits on very fine equispaced grids (Rasch with
    free variance, 41 nodes vs 401 points on $[-12,12]$: estimates within $2\times10^{-10}$; 2D 2PL,
    $31^2$ vs $121^2$: within $5\times10^{-7}$); mirt does not use Gauss–Hermite in EM.
45. **S-X2 for multiple-group models (M5, §15.40)**: `item_fit(data, group=...)` computes S-X2
    within each group, as mirt's `itemfit()` does for a `multipleGroup` fit (`MGC2SC`): group
    $g$'s respondents give the observed table and $N_s$, the expected proportions use group $g$'s
    item parameters and latent weights $w_{gq}$, and
    $df_{gj}$ = kept cells − rows − free parameters of item $j$ in group $g$ − free latent
    parameters of group $g$ (an anchor shared across groups counts in every group; the reference
    group with mean 0 and variance 1 fixed subtracts none). RMSEA uses the group's $N_g$. Every
    category must be observed within each group. The result has a leading `group` column. Validated
    against mirt 1.48 (V15): V4's two-group 2PL at mirt's estimates, and Science (GRM) split into
    two groups with all items invariant, at mirt's estimates (mirt stops ~2e-4 short in the item
    parameters there): df identical, S-X2 within 1e-6 relative.

46. **Naming refactor (schema version 4)**: public names follow Python conventions rather than
    mirt/R argument names. Item models take `n_categories` (was `n_cat`); `Quadrature.equispaced`
    and `Quadrature.default` take `bounds=(lower, upper)` (was `lim`), and the default point
    counts are `quadrature.DEFAULT_N_POINTS`; all priors end in `Prior` (`NormalPrior`,
    `LogNormalPrior(mean_log, sd_log)`, `BetaPrior(a, b)`, were `LogNormal(meanlog, sdlog)` and
    `Beta`); `FitResult.item_fit(min_cell=...)` (was `mincell`, mirt's name); string options are
    snake_case (`parameterization="slope_intercept"`, `link(method="stocking_lord")`); and
    `Model.is_empirical_histogram` replaces `Model.is_eh`. Nothing had been released, so the old
    names are removed without deprecation aliases. JSON `schema_version` is 4: item models store
    `n_categories` and priors are registered as `"NormalPrior"`, `"LogNormalPrior"` (keys
    `mean_log`, `sd_log`) and `"BetaPrior"`. Files with versions 1–3 are still read: before
    validation, `_upgrade_legacy_names` renames `n_cat`, `LogNormal`/`meanlog`/`sdlog` and `Beta`
    to their version-4 names. Mathematical notation stays in internal kernels (`G`, `Q`, `K_f`, …)
    and in `LinkResult.A`/`B` (the linking constants of Kolen & Brennan, 2014), and the port of
    mirt's cell collapsing (`_itemfit.collapse_cells`) keeps mirt's local names so it can be
    compared line by line.
47. **Optional unconstrained M-step scale (`BAEM(m_step_scale="unconstrained")`, #15, V45)**:
    $\eta$, the ParameterTable, priors, standard errors and SQUAREM all stay on the natural scale
    (§4.7, §15.2). Only the masked Newton of the M-step (`_newton.newton_ascent`, used by the
    item-wise, coupled, latent and two-tier latent M-steps) can run on an unconstrained scale.
    `BAEM.m_step_scale: Literal["natural", "unconstrained"]` defaults to `"natural"`, the bounded
    active-set Newton of §15.2, so existing results do not change.
    - **Which coordinates.** With `"unconstrained"`, each free coordinate of the M-step box
      `(lower, upper)` (the table bounds intersected with the prior support, §15.16) is mapped by
      $$z=\begin{cases}\operatorname{logit}\frac{x-l}{u-l}, & l,u\text{ finite},\\
      \log(x-l), & \text{only } l \text{ finite},\\ \log(u-x), & \text{only } u \text{ finite},\\
      x, & \text{unbounded},\end{cases}$$
      with inverses $x=l+(u-l)\,\sigma(z)$, $x=l+e^{z}$, $x=u-e^{z}$. This gives logit($g$),
      logit($u$), log($\sigma^2$) for latent variances (also the mixture `rvar_c`), and
      $2\operatorname{atanh}(\rho)$ for MVN correlations in $(-1,1)$. The rule follows the bounds, not
      the parameter name: slopes keep $(-\infty,\infty)$ and are **not** transformed (an
      $\exp(a)$ scale would add the constraint $a>0$, while negative slopes are legitimate), but
      a slope whose box is $(0,\infty)$ because of a `LogNormalPrior` or user-edited bounds is
      optimized on $\log a$, which adds no constraint the box did not already impose.
    - **Objective and step.** The Newton step maximizes $f(T^{-1}(z))$, where $f$ is the same
      natural-scale objective (expected complete-data log-likelihood plus the natural-scale log
      prior). Gradient and Hessian in $z$ come from autodiff through $T^{-1}$ (the chain rule; no
      Jacobian term is added, because the objective is not a density in $z$). The step is the
      same as §15.2 without the box: Newton direction on $z$, gradient fallback if it is not an
      ascent direction, and halving $2^{-k}$ for $k<30$. A candidate is accepted iff its
      natural-scale value $x=T^{-1}(z)$ lies strictly inside `(lower, upper)` on the free
      coordinates (a saturated $\sigma(z)$ that rounds onto a bound is rejected), the objective
      is finite, and $f(x_{\text{cand}})\ge f(x)$. The iterate is carried on the natural scale
      and the comparison uses $f(x)$ itself, so a rejected step returns $x$ bit for bit and EM
      stays monotone exactly as in §15.2.
    - **Interior and boundary solutions.** $T$ is a monotone bijection of the open box, so
      interior fixed points of EM are the same on both scales (only the path differs, because
      the M-step is a partial Newton maximization). A boundary optimum cannot be reached:
      $z\to\pm\infty$, the natural-scale change per iteration shrinks geometrically, and EM
      stops by the $\max|\Delta\eta|<$ `tol` rule with the parameter close to but not at the
      bound, often after many more iterations than the active-set Newton. `HeywoodWarning`
      (§15.6) still uses the natural-scale distance $<10^{-4}$, so it fires only once the
      parameter has drifted that close; a slow drift that is stopped earlier by `tol` can end
      without the warning. That is why `"natural"` stays the default.
    - **SQUAREM** (§15.11–§15.12) is unchanged: it extrapolates the natural-scale $\eta$ and
      checks the same natural-scale bounds. `m_step_scale` only changes the EM map $F$ it calls.
    - **Not changed**: the ParameterTable (`value`, `lower`, `upper`), standard errors (Oakes,
      Hessian, cross-product and sandwich are all on natural $\eta$, so Wald intervals of $g$ are
      not confined to $(0,1)$ by this option), priors, and the stopping rule. `BAEM` is saved in
      the JSON (schema version 8 adds the `m_step_scale` key; versions $\le 7$ read as
      `"natural"`).
48. **Logit-normal prior (`LogitNormalPrior(mean_logit, sd_logit)`, #15, V45)**: a prior on a
    parameter in $(0,1)$ (usually $g$ or $u$) under which $\operatorname{logit}X\sim
    N(\mu,s^2)$ (Aitchison & Shen, 1980). On the natural scale, as every
    prior in §4.7, its density includes the Jacobian of the logit:
    $$\log\pi(x)=-\log x-\log(1-x)-\log s-\tfrac12\log(2\pi)-\frac{(\operatorname{logit}x-\mu)^2}{2s^2},\qquad 0<x<1,$$
    and $-\infty$ outside $(0,1)$. The support is $(0,1)$, so it is intersected with the box like
    `BetaPrior` (§15.16); the Core code is `PRIOR_LOGITNORMAL = 4` in `eval_log_prior`; a starting
    value outside the box moves to the prior median $\sigma(\mu)$.
    - **Relation to flexMIRT.** flexMIRT (Houts & Cai) estimates the 3PL lower asymptote on the
      logit metric, $\lambda=\log[g/(1-g)]$, and its `Prior ..., Guessing : Normal(μ, s);` (e.g.
      `Normal(-1.09, 0.5)` for $g\approx 1/4$) is a normal prior on $\lambda$. Its posterior mode
      maximizes $\ell+\log\phi(\lambda;\mu,s)$ over $\lambda$, which is the mode over $g$ of
      $\ell+\log\phi(\operatorname{logit}g;\mu,s)$ — the same normal kernel **without** the
      $-\log g-\log(1-g)$ term. `LogitNormalPrior` is the proper density on $g$, so its natural-scale
      MAP (§4.7) differs from flexMIRT's estimate by that term. The term grows towards both bounds,
      so the `LogitNormalPrior` mode lies further from $1/2$ than flexMIRT's; the prior itself (as a
      distribution of $g$) is the same.
      R mirt's `norm` prior on `g` acts on mirt's internal logit($g$) and behaves like flexMIRT's.
      `mode_scale="logit"` (below) reproduces that mode.
    - **`mode_scale: Literal["natural", "logit"] = "natural"`** (keyword-only). `"natural"` is the
      density above. `"logit"` drops the Jacobian and evaluates the normal log density of
      $\lambda=\operatorname{logit}x$ at the natural-scale value,
      $$\log\tilde\pi(x)=-\log s-\tfrac12\log(2\pi)-\frac{(\operatorname{logit}x-\mu)^2}{2s^2},\qquad 0<x<1,$$
      ($-\infty$ outside). Because $\operatorname{logit}$ is a bijection of $(0,1)$ and no Jacobian
      is added, $\arg\max_g[\ell+\log\tilde\pi]=\sigma(\arg\max_\lambda[\ell+\log\phi(\lambda;\mu,s)])$:
      the MAP is flexMIRT's `Guessing : Normal(μ, s)` and mirt's `PRIOR = (..., g, norm, μ, s)`
      estimate, and `log_posterior` equals their logit-metric log posterior (mirt's `logPrior` is
      $\sum\log\phi(\operatorname{logit}g)$). $\log\tilde\pi$ is not a density of $x$ (it is the
      density of $\lambda$); `log_pdf` returns it as the objective term, as for every prior (§4.7).
      - Core: a separate code `PRIOR_LOGITNORMAL_LOGIT = 5` in `eval_log_prior` with the same two
        parameters, so `PriorBlock` and the jit kernels are unchanged (branch-free double-`where`
        like the other codes). Support, box intersection and start value ($\sigma(\mu)$, which is
        also the logit-scale prior mode) are as for `"natural"`.
      - Standard errors use the same objective on natural $\eta$, so they are consistent with it:
        at a stationary point the natural-scale Hessian is $J^\top H_\lambda J$ with
        $J=\operatorname{diag}(g(1-g))$, hence $\mathrm{SE}(g)=g(1-g)\,\mathrm{SE}(\lambda)$, the
        delta-method SE of the logit-scale estimate. `m_step_scale` (§15.47) is independent: it
        changes the Newton path, not the objective.
      - JSON: the `"LogitNormalPrior"` object gains a `mode_scale` key within schema version 8,
        written always and optional on read (absent → `"natural"`).
    - The hyperparameters are validated like `LogNormalPrior` (`mean_logit` finite, `sd_logit`
      positive and finite). JSON registers it as `"LogitNormalPrior"` with keys `mean_logit` and
      `sd_logit` (schema version 8).

49. **Optional mixture (EMM) M-step for 3PL / 4PL items (`BAEM(asymptote_m_step="mixture")`, #165, V58)**:
    Zheng, Meng, Guo & Liu (2018) write the 3PL as a mixture: a response is a guess (correct with
    probability 1) or an ability-based response ($P^*=\sigma(z)$, $z=\mathbf a^\top\boldsymbol\theta+d$).
    A third state, a slip (incorrect with probability 1), extends this to the 4PL. The
    states are chosen independently of $\boldsymbol\theta$ with probabilities $g$, $1-u$ and $u-g$, so
    $P(y=1\mid\boldsymbol\theta)=g+(u-g)P^*$ as in §15.1.
    - **E-step.** The state is a second missing variable. Its posterior at node $q$, given the response
      and the previous iterate $\xi'$, is $\omega^G_q=g'/P'_{1q}$ (correct responses) and
      $\omega^S_q=(1-u')/P'_{0q}$ (incorrect responses). With the usual expected counts
      $\bar r_{kq}$ (§4.3), the expected state counts are $n_G=\sum_q\bar r_{1q}\omega^G_q$,
      $n_S=\sum_q\bar r_{0q}\omega^S_q$, $s_{1q}=\bar r_{1q}(1-\omega^G_q)$,
      $s_{0q}=\bar r_{0q}(1-\omega^S_q)$ and $n_A=\sum_q(s_{1q}+s_{0q})$. They come from the existing
      counts and $\xi'$, so the E-step does not change; only the item's M-step objective does.
    - **M-step objective.**
      $$Q^{\mathrm{mix}}(\xi\mid\xi')=n_G\log g+n_S\log(1-u)+n_A\log(u-g)+\sum_q\big[s_{1q}\log\sigma(z_q)+s_{0q}\log\sigma(-z_q)\big].$$
      The asymptote part and the weighted 2PL part are separate, and both are concave. Its gradient
      at $\xi=\xi'$ equals that of the usual $Q$ (Fisher's identity), so the fixed points, the
      maximum, the priors and the standard errors (always from the observed-data likelihood, §4.8)
      are unchanged.
    - **Closed-form asymptotes, then Newton.** For slots shared across groups, the state counts are
      summed over those groups. With both asymptotes free, $\hat g=n_G/N$ and $\hat u=1-n_S/N$
      ($N=n_G+n_S+n_A$). With $u$ fixed, $\hat g=u\,n_G/(n_G+n_A)$; with $g$ fixed,
      $\hat u=(n_A+g\,n_S)/(n_A+n_S)$. If the groups sharing a slot have different fixed values of the
      other asymptote, their mean is used. The closed form, clipped strictly inside the bounds, is
      the start of the existing masked Newton (§15.2) on $Q^{\mathrm{mix}}$ plus the item's priors,
      and is kept only if it does not lower that objective. Without priors the Newton steps then
      leave the asymptotes in place (the Hessian is block diagonal and their gradient is zero) and
      fit $(\mathbf a,d)$. A prior on $g$ or $u$ makes the Newton steps finish the update. Each
      M-step therefore never lowers $Q^{\mathrm{mix}}$, which keeps EM monotone (generalized EM).
    - **Scope.** Only the item-wise M-step of `FourPLKernel` items. Items linked across items
      (§16.1) keep the usual objective, and so do other item models. The two augmentations combine
      into one complete-data model, so mixing them keeps EM monotone. `m_step_scale` and
      `squarem` work as before.
    - **Speed (studies/results/2026-11-28-emm-3pl.md).** The extra missing variable makes the EM
      rate closer to 1: 4–60× more iterations and 3–40× the wall time of `"joint"`, with or without
      SQUAREM. At the same `tol` the fit stops farther from the maximum. In replicated small-sample
      3PL simulations ($N\in\{500,1000\}$, $J\in\{10,20\}$) it did not converge more often than
      `"joint"`. The stability reported by Zheng et al. (2018) is relative to MMLE/EM software, and
      the active-set Newton of §15.2 already provides it. Hence `"joint"` stays the default, and
      `"mixture"` is kept as an option for comparison and research.
    - **JSON.** Schema version 10 adds the method key `asymptote_m_step`. It is written only when it
      is `"mixture"`; when absent it reads as `"joint"`.

50. **EM acceleration study and Anderson-accelerated EM (`BAEM(anderson=True)`, #155)**:
    #155 proposed three ways to cut EM map evaluations on slowly converging models. Each was
    prototyped and counted on the benchmark cases (61 points on $[-6,6]$, `tol = 1e-4`; the
    many-group cases of §26). Accuracy is measured against a SQUAREM fit at `tol = 1e-8`
    ("ref"); "E-equivalents" counts E-steps plus marginal log-likelihood evaluations, which cost
    about the same.
    - **Adopted: SQUAREM reuses the candidate's E-step (§15.12).** The old safeguard spent two
      marginal log-likelihood evaluations per iteration (at $\theta_2$ and at the candidate) and
      then an E-step at the accepted candidate. Checking the candidate against $\ell(\theta_1)$
      with a full E-step whose counts feed the stabilizing M-step removes both. E-equivalents per
      fit: 2PL 5000×40 30 → 18, 3PL 41 → 24, 2-group 56 → 34, $G=10$ 98 → 62, $G=50$ 284 → 180,
      in the prototype. In the jitted fits the accepted steps are those of the old rule on the
      single-group cases and $G=10$ (one fewer safeguard on 3PL); on $G=50$ and $G=200$ the
      weaker reference accepts a few different candidates and the paths diverge (50 → 54 and
      137 → 126 iterations, table below), ending at the same `tol`. In the phased loop of §28.1
      (one M-step per pass), the counts of the accepting E-step are carried in the loop state and
      the stabilizing pass (phase 2) runs only the M-step, so the loop body still traces one
      E-step and one M-step besides the candidate's E-step in the backtracking loop.
    - **Adopted (opt-in): Anderson acceleration.** Anderson (1965) mixing, type II (Fang & Saad,
      2009), of the EM map with memory $m=5$, as used for EM by Henderson & Varadhan (2019).
      `_core.anderson`, inside one `lax.while_loop`; the formula is in its docstring.
      - *Scale.* Residuals and differences are taken on $z=T(\eta)$: the log transform of §15.47
        for a coordinate with one bound, the identity for the others. EH weights enter as
        $\sqrt w$ and go back through the EH projection (§15.36). On the natural scale the
        prototype (memory 3) needed 97 instead of 39 evaluations on $G=50$, where the latent
        variances move multiplicatively. Coordinates with two bounds (the asymptotes $g$, $u$)
        were on the logit scale until #265 and are on the natural scale since (next but one
        item); a candidate that leaves their box is replaced by $F(\eta_k)$.
      - *Safeguards.* One E-step per iteration evaluates the candidate's log posterior. A
        candidate below the last accepted log posterior (less a $10^{-13}$ relative rounding
        slack, without which rounding-level rejections near convergence prevented stopping) is
        rejected: the history is cleared and the next iterate is $F(\eta_{\text{acc}})$, already
        computed and accepted without a check because EM is monotone. A non-finite or
        out-of-box candidate is replaced by $F(\eta_k)$ before any E-step. `n_iter` counts
        accepted iterates, `n_em_evaluations` every E-step, and `n_safeguards` the accepted
        iterates that follow a rejection or an infeasible candidate. `history["loglik"]` is
        monotone.
      - *Stopping.* The plain-EM rule $\lVert F(\eta)-\eta\rVert_\infty<$ `tol` applied after a
        restart stopped $G=50$ at $|\Delta\ell|=1.1\times10^{-2}$ from ref (as plain EM does, at
        a point where EM moves slowly). The rule kept is: the larger of the accepted change
        $\lVert\eta_k-\eta_{k-1}\rVert_\infty$ and the EM step $\lVert F(\eta_k)-\eta_k\rVert_\infty$
        is below `tol` on two Anderson iterates with no accepted iterate above `tol` in between
        (plain steps after a restart neither count nor reset); the estimate returned is
        $F(\eta_k)$. With one Anderson iterate instead of two (prototype, memory 3), $G=10$ stopped at
        $|\Delta\ell|=2.4\times10^{-4}$.
      - *Two-sided bounds on the natural scale, and a second stopping rule (#265).* Case: 3PL,
        $N=3000$, 8 items, `asymptote_m_step="mixture"` (§15.49), where the estimate of one $g$
        is at its lower bound 0. The mixture M-step moves that $g$ towards 0 ever more slowly
        ($10^{-5}$ after 1000 iterations, $10^{-7}$ after 4000) and never holds it at the bound.
        On the logit scale that coordinate goes to $-\infty$ and the map has no fixed point: the
        candidate built from the one secant pair after a restart lowers the log posterior (by
        $10^{-5}$ at iteration 950, by more than $10^{3}$ from iteration 1200 on) and is
        rejected every time, the loop repeats "rejection, two plain EM steps, candidate", no
        Anderson iterate is accepted, and the stopping rule is never met although every accepted
        change is below `tol`. At `tol = 1e-8` the fit stopped by chance after 12018 iterations
        on macOS and not within 20000 on the CI runner (before #257 the round-off dips of the
        M-step line search, #256, had stopped it after 4155). The joint M-step does not show
        this: its Newton step holds a coordinate within $10^{-8}$ of a bound (§15.2), and the
        same data take 52 iterations.
        Two alternatives were run on this case, without the second stopping rule below
        ("distance" is the largest difference from the estimates of a SQUAREM fit at
        `tol = 1e-10`):

        | Anderson step | `tol` | iterations | EM evaluations | distance |
        |---|---|---:|---:|---:|
        | logit (before) | 1e-4 | 198 | 245 | 3.4e-2 |
        | | 1e-6 | 749 | 1015 | 4.3e-4 |
        | | 1e-8 | 12018 | 13481 | 9.1e-9 |
        | natural scale for two-sided bounds (adopted) | 1e-4 | 380 | 522 | 3.6e-2 |
        | | 1e-6 | 702 | 947 | 8.5e-4 |
        | | 1e-8 | 919 | 1226 | 1.4e-6 |
        | coordinate within $10^{-3}$ of a bound left to plain EM | 1e-8 | 15327 | 15552 | 6.0e-5 |
        | the same, within $10^{-4}$ | 1e-8 | 1083 | 1350 | 4.3e-5 |
        | the same, within $10^{-6}$ | 1e-8 | 3606 | 4854 | 5.6e-7 |

        Leaving the coordinate near the bound out of the extrapolation (it takes the plain EM
        step, the others are extrapolated) depends strongly on the threshold (within $10^{-2}$:
        not converged in 20000 iterations), because the others then wait for a coordinate that
        moves at the speed of plain EM; rejected. The natural scale is adopted for coordinates
        with two bounds only; one-sided bounds keep the log scale (the $G=50$ result above). On
        the same data with the joint M-step the natural scale takes 42 iterations instead of 52
        at `tol = 1e-8` (28 instead of 35 at `1e-4`); benchmark 3PL 5000×30 takes 16 evaluations
        at `tol = 1e-4` on both scales and 24 instead of 26 at `1e-8`; the many-group 2PL cases
        have no such coordinate and are unchanged (22 / 55 / 94 evaluations for
        $G=10,50,200$). The cost is the mixture case at `tol = 1e-4` (380 instead of 198
        iterations, same distance).
        *Second stopping rule.* The fit also stops when the stopping quantity is below `tol` on
        20 accepted iterates of any kind in a row (`_ANDERSON_PLAIN_STOP_RUN`). This is the
        plain-EM rule, for fits in which candidate after candidate is rejected; a log-scale
        coordinate that runs to its bound would repeat the loop above. On the mixture case with
        the natural scale the longest run below `tol` before the first rule stops the fit is
        10 or 11 at every `tol` from `1e-4` to `1e-8`, so a run of 10 stops it early (`1e-4`:
        271 iterations, distance $7.6\times10^{-2}$ instead of $3.6\times10^{-2}$; `1e-8`: 831,
        $4.1\times10^{-5}$ instead of $1.4\times10^{-6}$), and 20 or 30 change nothing. No case
        is known where the second rule is the one that stops the fit; the test reaches it by
        raising `_ANDERSON_STOP_RUN`.
      - *Memory.* $m=3$ needed fewer evaluations on $G=50$ but ended further from ref
        ($9\times10^{-4}$ vs $1.2\times10^{-4}$ in the estimates); $m=5$ was better or equal on
        the other cases. $m$ is a constant (`ANDERSON_MEMORY`), not an option.
      - *API.* `BAEM.anderson: bool = False`; `squarem=True` together with it is a
        `SpecificationError`. JSON schema version 11 adds the method key `anderson` (older files
        read as `false`). Tests: `tests/test_anderson.py` (monotone on random 2PL / Rasch / GRM /
        3PL / GPCM problems, the plain-EM fixed point at `tol = 1e-9` with less than half the
        evaluations on four slow V cases, and V11 3PL/4PL and V6 EH against mirt at those
        modules' tolerances).
      - *Default.* Plain EM stays the default (§15.13). Anderson changes every default fit at the
        `tol` level and only the V cases above are run with it against mirt. Against ref (SQUAREM
        at `tol = 1e-8`) its estimates were closer than SQUAREM's on six of seven cases
        ($G=50$: $6\times10^{-5}$ vs $7\times10^{-3}$; $G=10$: $6\times10^{-6}$ vs
        $5\times10^{-4}$), but on 2PL 20000×40 it stopped $4\times10^{-4}$ away
        ($|\Delta\ell|=5.6\times10^{-4}$), as far as plain EM ($2.9\times10^{-4}$), while SQUAREM
        was at $9\times10^{-6}$: the stopping rule bounds the change, not the distance to the
        maximum. Switching the default is left to a later decision with the full V suite
        run under `anderson=True`.
    - **Rejected: SQUAREM extrapolated on the unconstrained scale (#155 (a)).** The premise was
      that the safeguard fires because candidates leave the box (e.g. $\sigma_g^2\le0$). Counting
      the rejected trials showed none out of the box: all rejections ($G=10$: 8, $G=50$: 24,
      $G=200$: 46) were lower log posteriors, which the scale of the extrapolation does not
      remove. Extrapolating $T(\eta)$ instead of $\eta$ gave
      iterations 6/8/5/14/18/64/153 against 6/8/5/11/18/52/107 (2PL, 3PL, GRM, 2-group,
      $G=10,50,200$): no gain, and worse on many groups, where the latent variances move on a
      log scale whose curvature the scalar step length does not fit.
    - **Rejected: adaptive M-step Newton schedule (#155 (c)).** One Newton step per M-step instead
      of three gave the same EM iteration counts (GRM 24/24, 3PL 47/51, 2PL 20000×40 28/28), so a
      schedule that uses one step early and three late cannot do better than
      `m_step_newton_steps=1`, which users can already set. The M-step is 7–15% of an EM
      iteration on these cases (about 45% on GRM) since #150, which bounds the gain; the default
      stays 3 (the mirt agreement tests use it).
    - **Rejected: coarse-to-fine quadrature warm start (#155 (c)).** A 2-D (31², 30 items,
      $N=4000$) and a 3-D (15³) 2PL were first fitted on 15² / 9³ points to `tol = 1e-2` and the
      estimates used as the start on the full grid. 2-D: plain EM 1.28 s → 1.03 s, SQUAREM
      1.36 s → 1.21 s; 3-D: plain 5.13 s → 5.75 s, SQUAREM 5.52 s → 6.43 s. The fine fit still
      needs most of its iterations (the coarse start only removes the first few, which are the
      fast ones), so it is not implemented.
    - **Measurements** (`benchmarks/run_flexpyirt.py`, base = the #153 tip, back to back on two
      cores of a shared 16-core Xeon at load average about 30, warm median of 3 (many groups:
      1), `se=None`; the Oakes runs show the same pattern). EM evaluations are deterministic.
      Wall times are noisy on this machine: plain EM, whose code did not change, ran up to 2×
      faster in the later "new" run of the single-group suite (2-group 1.06 → 0.56 s), so the
      SQUAREM base → new ratio there mixes load and code; the many-group runs were steadier
      (plain EM $G=50$ 6.44 / 6.35 s).

    | Case | plain EM evals | SQUAREM base evals (iter, sg) | SQUAREM new | Anderson evals (iter, sg) | warm s: SQUAREM base / new / Anderson | cold s: SQUAREM base / new / Anderson |
    |---|---:|---|---|---|---|---|
    | 2PL 1000×20 | 18 | 12 (4, 0) | 12 (4, 0) | 9 (9, 0) | 0.105 / 0.113 / 0.119 | 8.9 / 11.2 / 7.0 |
    | 2PL 5000×40 | 32 | 18 (6, 0) | 18 (6, 0) | 11 (11, 0) | 0.403 / 0.348 / 0.250 | 8.9 / 8.0 / 5.5 |
    | 2PL 20000×40 | 28 | 15 (5, 0) | 15 (5, 0) | 8 (8, 0) | 1.177 / 0.979 / 0.678 | 9.1 / 8.0 / 5.1 |
    | GRM 2000×20 | 24 | 15 (5, 0) | 15 (5, 0) | 11 (11, 0) | 0.252 / 0.120 / 0.108 | 9.9 / 5.7 / 4.2 |
    | 3PL 5000×30 | 51 | 24 (8, 1) | 24 (8, 0) | 16 (16, 0) | 0.470 / 0.286 / 0.219 | 12.8 / 7.7 / 4.9 |
    | 2-group 2PL | 105 | 33 (11, 1) | 33 (11, 1) | 18 (18, 0) | 0.573 / 0.257 / 0.180 | 14.2 / 7.7 / 5.8 |
    | $G=10$ | 200 | 54 (18, 8) | 54 (18, 8) | 22 (22, 0) | 0.240 / 0.221 / 0.212 | 5.4 / 6.8 / 5.1 |
    | $G=50$ | 777 | 150 (50, 18) | 162 (54, 21) | 53 (45, 8) | 2.323 / 1.744 / 0.632 | 7.8 / 7.0 / 4.7 |
    | $G=200$ | — | 411 (137, 46) | 378 (126, 43) | 94 (75, 19) | 26.703 / 20.525 / 5.542 | 31.8 / 25.5 / 9.3 |

    Anderson is the fastest warm on every case except 2PL 1000×20 (all ≈ 0.1 s), 3.7× faster
    than the new SQUAREM on $G=200$ and 2.8× on $G=50$, and its cold time is the lowest
    because the loop body traces one E-step and one M-step (SQUAREM traces several).

    After merging with #154's phased SQUAREM loop (§28.1): `run_flexpyirt.py --quick`, base =
    develop after #154 (`ea1c46b`), back to back on an 8-core Apple laptop, `se=None`, warm = one
    repeat. SQUAREM takes the same iterations and EM evaluations as the base on every case, and
    the log-likelihoods differ by at most $2.5\times10^{-10}$ (rounding); warm time drops 10–40%
    on the larger cases ($G=50$ 0.894 → 0.519 s, two groups 0.106 → 0.074 s, 3PL 0.103 →
    0.083 s). Cold times are within noise of the base (both loops trace one M-step).
    Anderson (new only): warm 0.043 / 0.058 / 0.040 / 0.048 / 0.066 / 0.183 s on 2PL 5000×40,
    3PL, GRM, two groups, $G=10$, $G=50$ against SQUAREM's 0.060 / 0.083 / 0.055 / 0.074 / 0.102
    / 0.519 s.

51. **Item names must be `str` (#285)**: item names are compared by exact string equality
    everywhere (data columns, `fix`/`equal_across_groups` selectors, the parameter table, JSON),
    so a non-`str` label is an error rather than being converted with `str()`. Before #285,
    `Model.uniform(items=df.columns)` turned integer columns into `"33"`, `"4"`, … while `fit`
    looked up those strings in the original frame and failed with a bare `KeyError`; converting
    the data columns as well would make `1` and `"1"` the same item. `_names.require_str_names`
    raises `SpecificationError` (listing the offending labels and their types, with a conversion
    hint such as `df.rename(columns=str)`) in `Model.__post_init__`, `Model.uniform`,
    `Model.from_items`, the `item` column of `Model.fix_from`'s bank, and for the column labels
    of a response DataFrame and `item_names=` in `fit` and the other entry points that share
    `coerce_responses`. `numpy.str_` subclasses `str` and is accepted. Saved results always
    stored `str` names, so the JSON schema is unchanged.
52. **Global search in 1-D ML, MAP and WLE scoring (#287)**: `_newton_1d` from EAP finds the
    local maximum of the basin EAP lies in. With 3PL / 4PL items, testlets or custom items the
    objective can have several local maxima, and the one found need not be the highest. The
    audit's case: slopes (3, 1), intercepts (−6, −2), guessing 0.2, pattern (1, 0), where
    $L=0.8(0.2+x^3)/((1+x^3)(1+x))$, $x=e^{\theta-2}$, tends to 0.16 at $-\infty$ and has its
    maximum 0.262127 at $\hat\theta=2.346365$ (SE 0.837843); the search from EAP ended on the
    plateau and ML returned $-\infty$.
    - **Search** (`_global_newton_1d`). After the search from EAP, the objective is evaluated on
      an equispaced grid of $[-20,20]$ (end points excluded). If its largest value there is more
      than $10^{-9}$ above the maximum found, a second search starts from that grid point and
      the higher of the two results is kept. Otherwise the second search starts at the maximum
      already found and stops after one iteration, so under `vmap` the usual cost is the grid
      plus one iteration. The rules of item 23 (rails, SE > 30, end points) then apply to the
      result as before, so a plateau that is higher than every finite maximum still gives
      $\pm\infty$.
    - **Grid size** (`start_grid_size`). An item's log-likelihood changes over a range of
      $\theta$ of the order $1/|a_j|$, so the spacing is at most $0.5/\max_j|a_j|$: the smallest
      of 161, 321, 641, 1281 points that gives it (1281 for slopes above 16). The size is
      computed outside `jit` from the estimates and passed as a static argument (at most four
      compiled variants). The search from EAP is always kept.
    - **Steep items** (`steep_item_count`, #297). For slopes above 16 the finest grid (0.03125)
      is wider than $0.5/|a_j|$, and a maximum next to such an item was missed: the case above
      compressed by $\theta'=2.015625+(\theta-2)/k$ (slopes $(3k,k)$, the same likelihood) gave
      $-\infty$ from $k=100$. A 2PL / 3PL / 4PL item depends on $\theta$ through
      $z_j=a_j\theta+d_j$, so the same spacing is kept around its location only: for each
      observed item with $|a_j|>16$, 81 extra start points $\theta=(z-d_j)/a_j$,
      $z=-20,-19.5,\dots,20$, clipped to $[-20,20]$, are evaluated with the grid. They shrink
      with $1/|a_j|$, so no slope is too large for them. The range is wider than the transition
      ($|z_j|\lesssim8$) on purpose: a maximum can sit on the flat side of a steep item, where
      the item's $e^{-|z_j|}$ balances a small slope from the other items (measured: a maximum 17
      logits from the location of an item with slope 631, $7\times10^{-6}$ above the tail, was
      missed with $|z|\le8$). The number of steep items (the largest over families and
      groups) is a static argument: each pattern gets that many blocks of 81 points, for the
      steepest items of its group, and 0 when no item is that steep, so the kernels of ordinary
      models are the same as before. (Sizing the blocks by all items instead took 2.4 GB for 20
      items and 5000 patterns.)
      The idea of seeding at the items' transition points is from M. T. Eser's review of #292;
      its host-side interval search (branch and bound with analytic bounds, ML with dichotomous
      items only) was not taken: on 3PL, 20 items, 5000 respondents it returned the same scores
      in 26.1 s against 3.4 s, outside `jit` and for one of the three objectives.
    - **Effect on scores** (3PL, 20 items of which 5 have slopes 40–900, simulated
      respondents; scores with and without the extra starts). Of 5000 rows, ML changed in 5 and
      MAP in 6. On a sample of 1500, every changed row has a higher objective (ML 2, MAP 1, WLE
      631; none lower). WLE changes in many rows, and every new WLE score is within 0.02 of a
      steep item's location: $\tfrac12\log I(\theta)$ has a peak of height about
      $\log(|a_j|/2)$ and width $1/|a_j|$ there, which the grid stepped over. That is the
      maximum of the WLE objective as defined, and it shows that WLE is not a useful estimator
      next to such items. Models without a slope above 16 give the same scores as before.
      Time, warm, 5000 respondents: one steep item ML 3.2 → 2.4 s, MAP 0.89 → 0.85 s, WLE 3.9 →
      2.6 s; five steep items ML 1.8 → 2.0 s, MAP 0.96 → 0.94 s, WLE 2.7 → 2.9 s (differences
      within the noise of single runs). Memory is dominated by the 1281-point grid, about 5 GB
      for that case.
    - **Limits of the steep-item starts.** Only dichotomous kernels get them: a polytomous
      item with a slope above 16 still relies on the grid. A maximum narrower than the grid
      that lies farther than 20 logits from every steep item is not looked for, and neither is
      one that exceeds the value already found by less than $10^{-9}$. A likelihood that is
      flat to machine precision between two steep items has no usable curvature, and item
      23's rule (SE > 30) reports it as $\pm\infty$; that is a convention, not a missed
      maximum.
    - **Which objectives.** ML and MAP skip the grid when every item is a 2PL / Rasch, graded,
      (generalized) partial credit or nominal item and there are no testlets: every
      $\log P_{jk}(\theta)$ is then concave, and so is the objective (`_concave_in_theta`, a
      Python value inside `jit`). WLE always uses the grid: $\tfrac12\log I(\theta)$ is not
      concave even for 2PL items (two groups of items far apart give two humps), and a search
      from EAP did stop at a lower local maximum for a three-item 3PL pattern.
    - **Multidimensional scoring.** Item 53.
    - **Cost** (warm, CPU, one run each): 3PL, 20 items, 5000 respondents: ML 5.8 → 7.0 s, MAP
      0.49 → 0.63 s, WLE 2.0 → 2.5 s. 2PL, 40 items, 20000 respondents: ML and MAP unchanged
      (no grid), WLE 5.6 → 13.7 s.
    - **Tests** (`tests/test_m4_scoring.py`): the audit's case against its mirt trace values and
      a closed-form maximization; every pattern of three three-item 3PL models (one with a
      slope of 12, one with slopes 148, 28.5 and 613) against the maximum of each objective on
      400001 grid points; the compressed case for $k=1,10,100,1000$ against its closed form.
      Outside the suite: 600 patterns of 100 random three-item 3PL models with slopes up to
      3900, ML and MAP against a reference refined around every item: 0 misses (7 without the
      steep-item starts); 75 ML patterns are flat to SE > 30 and reported as infinite.

53. **Global search in multidimensional ML, MAP and WLE scoring (#294)**: item 52 for `_newton_nd`
    (items 39 and 41). A search from EAP did stop at a lower local maximum: four 3PL items on
    two factors (slopes (0.5, 0), (0, 0.48), (1.64, 1.13), (0, 0.68), intercepts −2.87, 1.65,
    −0.49, −1.32, guessing 0.24, 0.29, 0.23, 0.13), pattern (1, 0, 0, 1). The WLE objective is
    −7.1925 at the point found from EAP, (−0.488, 0.572), and −5.9264 at its maximum,
    (7.782, −11.493).
    - **Concave objectives.** For a 2PL / Rasch, graded, (generalized) partial credit or nominal
      item, every $\log P_{jk}$ is a concave function of linear predictors
      $\mathbf a_j^\top\boldsymbol\theta+d$ (log-sigmoid, the log of a difference of two
      sigmoids with ordered intercepts, log-softmax), so it is concave in the vector
      $\boldsymbol\theta$ for any $D$. Without testlets the log-likelihood is then concave, and
      so is the MAP objective (the multivariate normal log density is concave). ML and MAP of
      such models keep the single search from EAP and return the same bits as before
      (`_concave_in_theta`, now built on `concave_kernels`, which only looks at kernel types).
    - **Search** (`_global_newton_nd`). Otherwise, after the search from EAP the objective is
      evaluated at a set of start points; if its largest value there is more than $10^{-9}$
      above the maximum found, a second `_newton_nd` starts from that point and the higher of
      the two results is kept (as in item 52). WLE always does this:
      $\tfrac12\log\det\mathbf I(\boldsymbol\theta)$ is not concave.
    - **Start points** (`start_nodes`). A lattice as fine as item 52's grid is not affordable in
      $D$ dimensions ($161^D$ points per pattern), so the starts are the fit's quadrature nodes:
      $31^2$ or $15^3$ product nodes on $[-6,6]^D$ by default, or the QMC nodes. More than 4096
      nodes are thinned to 4096, evenly spaced in node order. MAP uses the nodes as they are
      (its maximum is where the prior has mass). ML and WLE have no prior and are searched over
      $|\theta_m|<20$, which the nodes do not fill, so they also use the same nodes scaled
      about the origin until the largest coordinate is 19.5 (spacing 1.3 for $31^2$ nodes, 2.8
      for $15^3$): twice as many starts. The maximum of the example above lies outside
      $[-6,6]^2$. The objective is evaluated directly at the starts (the same function the
      search maximizes, so testlets and latent regression need nothing extra); patterns are
      processed 64 at a time (`lax.map`) to bound the $(S, J, K)$ array per pattern.
    - **Diverging dimensions.** The rules of item 41 (bound, SE > 30) are applied to the result
      as before. What changes is which point they are applied to: with 3PL / 4PL items the
      likelihood of some patterns is higher on a guessing plateau towards the bound than at
      every finite local maximum, the wide starts find it, and ML then reports $\pm\infty$ on
      the dimensions that diverge where it used to report the finite local maximum next to EAP.
      This is the convention item 52 and item 23 already have for $D=1$ (an end point that beats
      the maximum gives $\pm\infty$). On simulated data (3PL, standard normal traits,
      correlation 0.3): $D=2$, 20 items, 2000 respondents: 34 ML scores change (5 to a higher
      finite maximum, 27 from finite to infinite on a dimension, 2 infinite on other
      dimensions), 1 WLE score and no MAP score; $D=3$, 18 items, 1000 respondents: 53 ML
      scores (2, 49, 2), 3 WLE scores, no MAP score. No objective value went down. The finite
      coordinates of a pattern with a diverging dimension are still where the search stopped
      near the bound, not the maximum along that edge.
    - **Adaptive QMC fits** (`_adaptive._point_scores`). Each row's adaptive nodes surround one
      mode, so they are not used. The starts are the standard points of the fit's quadrature
      under the row's group's latent distribution,
      $\boldsymbol\mu_g+\mathbf L_g\mathbf z_q$ (what fixed QMC nodes would be), with the
      same rules.
    - **Not covered.** The starts are coarse, and sparse for $D\ge4$ (QMC): a maximum whose
      basin contains no start is still missed. Bifactor and two-tier models have no MAP / ML /
      WLE scoring (§17.1), so nothing changes there.
    - **Cost** (warm, CPU, one run each; before → after). 3PL, $D=2$, 20 items, 2000
      respondents: MAP 0.21 → 0.45 s, ML 1.96 → 2.71 s, WLE 3.63 → 3.08 s (compile: 3.4 → 6.5,
      4.0 → 6.8, 10.0 → 13.1 s). 2PL, same size: MAP and ML unchanged, WLE 0.85 → 1.71 s. 3PL,
      $D=3$, 18 items, 1000 respondents: MAP 0.12 → 0.50 s, ML 1.23 → 2.66 s, WLE 1.13 →
      6.18 s.
    - **Tests** (`tests/test_m4_scoring_multidim.py`): every pattern of three four-item 2-D 3PL
      models against the maximum of each objective on a $401\times401$ lattice of
      $[-20,20]^2$; the example above with and without the second start; the helper on a
      two-bump function; 2PL / graded models never call the second start for ML and MAP; the
      adaptive point scorer on the example.

54. **Memory of WLE scoring for many respondents (#334)**: `score(method="WLE")` ran out of
    memory for tens of thousands of respondents while ML and MAP did not.
    - **Cause.** The 1-D WLE search always uses item 52's grid (its objective is not concave),
      and `wle_scores` solved every unique pattern under one `jax.vmap`. The grid step
      evaluates the objective, which holds the test information $I(\theta)$ and its derivative
      through `jacfwd`, at every start point of every pattern at once, so each intermediate has
      $P\cdot n_{\text{starts}}\cdot\sum_f J_fK_f$ elements ($n_{\text{starts}}$ = 161–1281
      grid points, plus 81 per steep item). The line search of `_newton_1d` adds
      $P\cdot30\cdot\sum_f J_fK_f$. ML and MAP of concave models skip the grid, so their largest
      intermediate is that line search. Example: $P=30000$ unique patterns, 40 graded items with
      4 categories, 161 grid points: $30000\cdot159\cdot160\approx7.6\times10^8$ elements, 6.1
      GB per float64 intermediate, with several of them (log-probabilities, their tangents, the
      kernel's own intermediates) live at once; the line search of ML / MAP is 1.2 GB per
      intermediate. The multidimensional WLE already ran 64 patterns at a time (item 53), but
      with $S$ up to 8192 starts and the $D$ tangents of `jacfwd` a chunk of 64 could still
      hold $64\cdot8192\cdot3\cdot\sum_fJ_fK_f$ elements (2 GB for 160 item-categories).
    - **Fix.** The patterns are solved in chunks (`_map_patterns`, `jax.lax.map` with
      `batch_size`; each chunk is a `vmap`). `_pattern_batch_size` chooses the largest chunk
      $B\ge1$ with $B\cdot n_{\text{points}}\cdot\sum_fJ_fK_f\le$ `_CHUNK_ELEMENTS` $=2^{23}$
      (64 MiB per float64 intermediate), with $n_{\text{points}}$ the start points of a pattern
      (1-D: grid plus steep-item starts; $D>1$: $S\cdot D$, and at most 64 patterns as before).
      It depends on shapes only, so it is a Python value inside `jit`, and when the chunk covers
      every pattern the plain `vmap` is used (small problems compile as before). For the example
      above $B=325$. The objective, its derivatives and the searches are unchanged: every
      pattern is solved on its own, and a batched `while_loop` keeps the state of a finished
      pattern fixed while the others iterate, so the chunk a pattern falls in does not change
      its result. The peak is then of the order of the chunk's intermediates plus the
      $(P, Q)$ arrays of EAP (the starts), not $P\cdot n_{\text{starts}}$.
    - **Not covered.** ML and MAP of non-concave models (3PL / 4PL, testlets, custom items)
      also run item 52's grid under one `vmap` over all patterns and have the same growth; they
      were left as they are to keep this change small. The budget counts the items' categories,
      not the joint categories of testlets. Chunks run one after another, which on a GPU uses
      less parallelism than one `vmap` when $B$ is small.
    - **Test** (`tests/test_m4_scoring.py`): a 2PL with 40 patterns (extreme and all-missing
      ones included) gives the same WLE scores and SEs (to $10^{-12}$) with one `vmap` and with
      a budget that makes chunks of 7 patterns with a remainder.
    - **Measuring the peak** (on the compute machine, not a laptop):
      `validation/simulation/wle_memory.py --method {EAP,MAP,ML,WLE} --n-obs 30000` simulates 40
      graded items, fits only the latent distribution, scores with one method per process and
      prints the peak resident set size before and after scoring and the time. Run it on
      `develop` and on this branch and compare WLE with ML / MAP.

55. **Multimodal search is optional (`score(..., multimodal=False)`, #338)**: items 52 and 53 made
    ML, MAP and WLE search a grid (1-D) or the quadrature nodes ($D>1$) besides EAP whenever the
    objective can have several local maxima, and WLE always. That is slower (item 52: 2PL, 40
    items, 20000 respondents, WLE 5.6 → 13.7 s), dominated WLE's memory until item 54, and for WLE
    next to a very steep item it moves the estimate to a narrow peak of $\tfrac12\log I$ (item
    52), which is the maximum as defined but not a useful score.
    - **Decision.** One keyword `multimodal: bool = False` on `FitResult.score()`, used by
      `"MAP"`, `"ML"` and `"WLE"` (a `SpecificationError` for the other methods, so it is never
      silently ignored), for one and several factors and for the adaptive QMC point scorer. The
      name says when it matters (the objective has several local maxima) rather than how it is
      handled, so a later change of the search (below) keeps it.
    - **Default `False`: one safeguarded Newton search from the pattern's EAP estimate** (clipped
      to $|\theta|<19.999$ for ML and WLE), with item 23's rules (bound, SE > 30, end points
      that beat the maximum) unchanged. Why EAP: (1) mirt's `fscores()` starts `nlm()` from the
      EAP estimates for MAP, ML and WLE (`fscores.internal.R`: `scores` from `EAP(...,
      return_zeros = TRUE)`, then `nlm(MAP.mirt / WLE.mirt, scores[ID, ])`), so the default
      reproduces the reference method; (2) EAP is already computed, costs one pass over the
      nodes, and is finite for every pattern (extreme ones included); (3) it uses the whole
      posterior, so it lies in the basin of the posterior's bulk, which is where MAP's mode is
      and, for ML and WLE, the basin a single search should report. A start at 0 or the prior
      mean ignores the responses; a MAP start would need a second search for ML and WLE.
    - **`True`**: items 52 and 53 as they were, with item 54's chunks. Models whose objective is
      concave (2PL / Rasch, graded, (generalized) partial credit, nominal, no testlets; for ML
      and MAP) make one search either way, so their scores are the same bits.
    - **What changes by default.** WLE for every model, and ML / MAP with 3PL / 4PL items,
      testlets or custom items, return to the maximum reached from EAP (the behaviour before
      #287). Unit tests that check global maxima (`tests/test_m4_scoring.py`: the #287 case, the
      dense-grid checks of three 3PL models, the compressed case, the steep-item starts, item
      54's chunks; `tests/test_m4_scoring_multidim.py`: the lattice checks, the WLE case, the
      start-node and adaptive tests) now pass `multimodal=True`. The #287 case also asserts the
      default's $-\infty$ (the plateau reached from EAP), and the 2-D WLE case asserts that the
      default stops at the local maximum $-7.1925$. The mirt comparisons (V13 `v13_fscores`, V14
      `v14_mirt_mlwle`, including the 3PL cases, and V53's WLE person fit) keep the default, because mirt searches once from EAP: they passed with that search before #287,
      and #287 / #294 changed none of them. `test_ml_3pl_bimodal_global_supremum_returns_neg_inf`
      depends on item 23's end-point rule, not on the grid, and is unchanged.
    - **Global search: options considered.** Cost is per pattern, $G$ = grid points ($161$–$1281$),
      $C=\sum_fJ_fK_f$, $n$ = Newton iterations.
      - (a) *Dense grid of the objective, then Newton from the best point* (now). Finds every
        maximum wider than the spacing ($0.5/\max|a_j|$, item 52) and narrower ones next to
        steep dichotomous items; misses a maximum that is narrower than the spacing elsewhere or
        exceeds the found one by less than $10^{-9}$. Cost $G\cdot C$ objective evaluations
        (WLE: with the information and its derivative), memory bounded by item 54's chunks.
        Fixed shapes, so it runs under `jit`/`vmap`. $D>1$: a lattice costs $G^D$, so the
        quadrature nodes are used instead (item 53), which is coarse.
      - (b) *1-D: sign changes of the estimating equation on the grid, a safeguarded Newton
        refinement of every bracket, the best objective kept.* A cell with $f'(x_i)>0\ge
        f'(x_{i+1})$ brackets a local maximum, so a maximum is found when its rising and its
        falling side each hold a grid point, even if no grid point is near its top. (a) needs a
        grid point near the top whose value beats every other grid value, so on the same grid
        (b) finds at least what (a) finds: a narrow peak whose samples are all lower than
        another region's samples is missed by (a) and found by (b). Both miss a bump narrower
        than one cell. Cost: the value and the derivative on the grid (`jax.value_and_grad`; for
        WLE, Warm's modified score, a second derivative of $\log P$), 2–3 times (a)'s grid, plus
        one Newton run per bracket. The number of brackets varies by pattern, so under `jit` the
        $K$ brackets with the highest end-point values are refined ($K$ fixed, e.g. 8; a pattern
        has about as many maxima as steep items plus one or two). Memory: item 54's chunks with
        2–3 times the elements per point. No extension to $D>1$ (a sign change of one component
        of a gradient does not bracket a root).
      - (c) *A few starts* (EAP, MAP, EAP ± 2 and ± 4 posterior SD, the bounds), a search from
        each, then the best, with a gradient / curvature check. Cost $k\cdot n\cdot C$ with
        $k\approx6$, far below (a) in 1-D, and it extends to $D>1$ unchanged ($2D+2$ starts along
        the axes). It finds the #287 case (a maximum 2.3 above EAP) but has no resolution: the
        narrow maxima next to steep items (item 52's slopes 148 / 613) are missed. In $D=2$ it
        misses item 53's example, whose maximum $(7.78, -11.49)$ is far outside EAP ± 4 SD and was
        found by the widened nodes; and the $S$ node evaluations of item 53 cost about as much as
        $k$ Newton runs (each about $n\cdot 35$ evaluations with the line search).
      - (d) *Run the expensive search only where it can matter.* A pattern whose every observed
        term $\log P_{jk}$ is concave has a concave ML / MAP objective and needs one search. For
        a 3PL item only the lowest category gives a concave term, $\log(1-g)+\log(1-\sigma)$, so
        in a test of 3PL items only the all-lowest pattern (already $-\infty$ for ML) is
        certified; the saving appears only in tests that mix a few 3PL items with concave ones.
        WLE's penalty is never certified. Under `vmap` a chunk pays for its slowest pattern, so
        certified and other patterns would have to be split before `jit`.
      - (e) *Others.* Interval branch and bound with analytic bounds was measured in #292's
        review: the same scores, 26.1 s against 3.4 s, outside `jit` and for ML with
        dichotomous items only. With equal (or commensurate) slopes, the 3PL likelihood is a
        rational function of $x=e^{a\theta}$, and the stationary points are the real positive
        roots of a polynomial of degree about $J$ (companion-matrix eigenvalues): exact, but only
        for that special case, ill-conditioned for long tests, and not for WLE's penalty.
    - **Recommendation (settled with the owner).** Default: one search from EAP (above). With
      `multimodal=True`:
      - **1-D: (b) on (a)'s grid.** The same start points (grid and steep-item points), the
        derivative evaluated with the value, the $K$ best maximum brackets refined by
        `_newton_1d` bounded to the bracket, and the best of these and the search from EAP
        kept. It finds at least what (a) finds on the same grid for 2–3 times the grid cost.
        This needs the dense-grid checks of item 52 (400001 points, three 3PL models, the
        compressed case for $k$ up to 1000) and the timings rerun on the compute machine before
        it replaces (a), so it is a follow-up PR; (a) stays until then. Done in item 56.
      - **$D>1$: keep (a)'s start nodes.** (c) alone misses item 53's example and costs about
        as much. Adding EAP ± 2 SD along each axis to the nodes is cheap and may be part of the
        follow-up.
      - **(d): not done.** It saves almost nothing for tests made of 3PL items and nothing for
        WLE.
      - (e) is slower (interval methods) or covers only equal slopes (polynomial roots).
    - **Tests** (`tests/test_m4_scoring.py`): `multimodal=True` with EAP / EAPsum and a non-bool
      value raise; without it, the grid helpers are never called for 3PL ML, MAP and WLE; 2PL ML
      and MAP give identical frames with and without it. Not yet run: the suite runs in CI and
      the slow and mirt-reference tests on the compute machine.

56. **1-D multimodal search by root bracketing (#340)**: item 55's settled recommendation (b) for
    one factor, with `multimodal=True`.
    - **Search** (`_global_newton_1d`, used by ML, MAP and WLE). After the search from EAP, the
      start points of item 52 (the interior points of the grid on $[-20,20]$ and the points
      across steep items) are sorted, and $f$ and $f'$ are evaluated together at each in forward
      mode (`jax.jvp`: one pass for a scalar $\theta$, no reverse-mode tape). A cell with
      $f'(x_i)>0\ge f'(x_{i+1})$ brackets a local maximum. Of these cells, the $K=8$ with the
      highest end-point value $\max(f(x_i),f(x_{i+1}))$ are kept (`lax.top_k`, a static
      shape), minus the cell that holds the maximum found from EAP (already searched). Each is
      refined by `_newton_1d` from its higher end, bounded to the cell. One more search starts
      from the point with the highest value when that value beats the maximum found from EAP by
      more than $10^{-9}$, which is (a) itself, so (b) finds everything (a) found: (b) alone
      misses a peak whose cell holds two sign changes, which (a) may still catch. A result
      replaces the maximum from EAP only when it is higher by more than $10^{-9}$, as before;
      among the results the first highest wins, and non-finite values or derivatives bracket
      nothing.
    - **Cost.** The searches a pattern needs (0 to 9) are moved to the front and run in a
      `while_loop` over that count, so under `vmap` a chunk runs as many as its pattern with the
      most, and for most patterns of most models that is none. The first version ran all nine
      slots for every pattern (`lax.map`) and refined the cell of the EAP maximum too, which made
      WLE up to 7 times slower than (a); with that fixed, reverse-mode `value_and_grad` on the grid
      still made WLE 1.7 (3PL, 3.43 s) and 3.1 (2PL, 17.6 s) times slower than forward mode.
    - **Memory.** Item 54's chunks count `_GRAD_ELEMENTS` $=2$ times the elements per point (the
      value and the tangent), through `_grid_batch_size`. ML and MAP of models whose objective
      can have several maxima now run in the same chunks; item 54 had left them under one
      `vmap` over all patterns. The chunk a pattern falls in does not change its result.
    - **$D>1$.** The start nodes of item 53 get EAP $\pm2$ posterior SD along each axis
      (`_axis_starts`, clipped to $|\theta_m|\le19.5$ for ML and WLE), passed as `spread` to
      `_global_newton_nd` by the fixed-node scorers. The adaptive QMC point scorer is
      unchanged.
    - **Timings** (compute machine, CPU, `validation/simulation/multimodal_timing.py`,
      `multimodal=True`, warm seconds, first call in brackets; (a) on `develop`, the mean of two
      runs that agreed within 1%, and (b) on this branch, measured right after them; two earlier
      runs of (b) agreed with it within 3%):

      | Model | Method | (a) | (b) |
      |---|---|---|---|
      | 3PL, 20 items, 5000 respondents (4403 patterns) | MAP | 0.89 [2.57] | 0.73 [4.65] |
      | | ML | 5.98 [7.51] | 8.49 [12.33] |
      | | WLE | 1.44 [11.50] | 1.95 [12.86] |
      | 2PL, 40 items, 20000 respondents (19521 patterns) | MAP | 0.99 [1.75] | 0.97 [1.73] |
      | | ML | 7.24 [7.88] | 7.23 [7.85] |
      | | WLE | 4.32 [9.02] | 5.52 [10.94] |

      Peak resident memory: 3PL WLE 1091 → 1192 MiB, 2PL WLE 1016 → 1138 MiB, others within
      ±25 MiB. 2PL MAP and ML make one search either way (concave). Estimates: identical to (a)
      for every pattern of the six cases (no difference above $10^{-6}$; the largest finite
      difference 0). So on these data (b) costs 1.36 (3PL) and 1.28 (2PL) times (a) for WLE
      and 1.42 times for 3PL ML, is faster for 3PL MAP (0.82), and compiles about 2–2.5 s longer
      for 3PL MAP and ML.
    - **Tests.** `tests/test_m4_scoring.py`: a narrow bump (height 2, SD 0.05, at 3.1, between
      the grid points 3.0 and 3.25) next to a broad one (height 1 at −5, where the search from
      EAP ends): every grid sample of the narrow bump is below 0.3, so (a) never starts a second
      search, and (b) returns 3.1; the same with unsorted extra starts and ML's bounds; without
      the narrow bump the result is the search from EAP to the bit. Item 54's chunk test uses
      `_grid_batch_size`. On the compute machine: the dense-grid checks of item 52 (three 3PL
      models, 400001 points), the compressed case for $k$ up to 1000, the #287 case, the 2-D and
      3-D lattice checks of item 53 and the mirt references pass unchanged.
57. **Group labels that share a name are an error (#290)**: a group is matched by its name, the
    label as a string, so integer labels keep working (`1` is the group `"1"`), unlike item
    names (item 51), which must be `str`. Before #290 the labels went through
    `np.asarray(group).astype(str)`, so `[1, "1", 2]` was estimated as two groups without a word.
    - **Rule.** When different labels become the same name, `SpecificationError` lists them with
      their types (`1 (int), '1' (str)`). Two labels are the same when their kind (`str`, `bool`,
      `int`, `float`, else the type) and value agree, with NumPy scalars counted as their Python
      value: `1` and `np.int64(1)` are one group; `1` / `"1"`, `True` / `"True"`, `1.0` / `"1.0"`
      and `b"1"` / `"1"` collide.
    - **`1`, `1.0` and `True`** are equal in Python but have the names `"1"`, `"1.0"` and `"True"`,
      so they do not collide: each is its own group if declared, otherwise "not declared".
      `np.asarray` made them one group in a list; a list or tuple of mixed types now becomes an
      object array (`_names.label_array`), so a list and an object array give the same
      result. As a consequence a list such as `[1, 2.5]` has the names `"1"` and `"2.5"`, not
      `"1.0"` and `"2.5"`.
    - **Missing labels** (NaN, `None`, `pd.NA`, polars null) are always an error, as for
      `cluster=`. Before, they became `"nan"`, `"None"` or `"<NA>"`, which a group of that name
      took in. The strings `"nan"` and `"None"` are ordinary labels.
    - **Where.** `coerce_groups` (fit, scoring, bootstrap, DIF, curves, information,
      classification, simulation with covariates), `simulate_responses(theta=, group=)`, which had
      its own copy of the conversion, the keys of the `with_groups()` mapping (`{1: ..., "1": ...}`
      silently lost a group) and of `n_obs`, and the experimental Gibbs samplers. The samplers
      keep the original labels as group names, so there equal labels of different types (`1` and
      `True`) are an error too.
    - **Limit.** An array the caller already converted (`np.array([1, "1"])` is an array of
      strings) holds no trace of the original types.
    - **Cost.** The distinct labels are named once (§28.4). Object arrays are keyed by (type,
      value); $10^6$ rows and 200 groups take 0.20–0.29 s, against 0.17–0.33 s before.
58. **Two rules for mixed types and missing values (#366)**: every input is either labels or
    numbers, and each kind has one conversion.
    - **Labels** (`_names.py`: `names_of`, `encode_labels`): groups, clusters, covariate, testlet,
      factor, feature, form, model and administration names, and lists of items. Item 57's rule
      holds for all of them: matched by `str(label)`, different labels with one name and missing
      labels raise `SpecificationError`. Names of response columns stay `str` only (item 51), except
      in `polychoric()` and the Gibbs samplers, which always took other labels.
    - **Labels without declared names** (`cluster=`, the samplers' `group`): `1`, `1.0` and `True`
      are equal in Python but have different names. No declaration can reveal the split, so they
      raise too. Before, `cluster=` kept `1` and `"1"` apart and changed the standard errors.
    - **Numbers** (`_values.to_float_array`): responses, weights, person and item covariates, item
      designs. A cell counts if it reads as a number, so `1`, `"1"` and `True` are 1: unlike two
      labels, they can mean only one thing. Missing is None, NaN, `pd.NA`, NaT, a polars null or a
      masked entry, never a string: `"nan"` was read as missing before, while `"NA"` raised a bare
      `ValueError`. The error gives the column, the first bad row, the value and its type.
    - **Missing numbers** are missing responses (MAR); for weights, covariates and designs they are
      an error.
    - **polars** frames are converted column by column through NumPy (`to_pandas` needs pyarrow).
      `covariates=` now matches polars columns by name; before, it took them by position.
    - **Not covered**: flexpyctt has its own conversion.
    - **Cost.** Each distinct cell is parsed once per column. For 200,000 × 40 responses: numeric
      columns 0.24 s (0.25 s before), object 1.2 s (0.6 s), `Int64` 0.6 s (0.25 s), strings 0.9 s
      (1.0 s).


## 16. Implementation decisions (M5)
1. **Equality constraints across items (`Model.equal_across_items`, shared `free_id`s)**:
   `Model.equal_across_items(*, items, params)` makes each parameter in `params` of the selected
   items (at least two) equal within every group, by giving their free rows one `free_id` (as
   mirt's `CONSTRAIN = (items, param)`; in a multiple-group model the constraint applies within
   each group, as `CONSTRAIN` does in `multipleGroup`). It combines with `equal_across_groups`:
   all equalities of the model are merged by union–find over rows, so overlapping constraints
   share one id. Fixed rows are not affected. Rows sharing a `free_id` (from the model or from an
   edited table) may now belong to different items and different item models (e.g. a common
   slope for 2PL and GRM items), but within one item a `free_id` still maps to one parameter, and
   the rows must agree on bounds and prior (as before). The default starting value of a shared
   parameter is the mean of its rows' default starting values.
   **M-step**: the expected complete-data log posterior is
   $Q(\eta)=\sum_j Q_j(\xi_j(\eta))+\log\pi(\eta)$, so the item-wise decomposition (§4.3) holds
   between connected components of the item graph whose edges are shared `free_id`s, not between
   items. The Compile layer finds the components by union–find over items; a component with two
   or more items becomes a `CoupledBlock` (per member family: the static family index, the
   dynamic item positions and a `(G, n, P_f)` local index into the component's vector $u_c$ of
   free parameters; plus $u_c$'s `free_id`s and bounds). Its M-step maximizes
   $\sum_{j\in c}\sum_g Q_{jg}(\xi_j^{(g)}(u_c))+\sum_{s}\log\pi(u_{cs})$ over $u_c$ with the
   same masked, bounded, monotone Newton (§13.1, §15.2; gradient and Hessian by autodiff, each
   member family's items `vmap`ed), so each shared prior is counted once and EM stays monotone.
   Items of a component are masked out of the item-wise `vmap` (their slots are held) and the
   component step runs after it, reading the component's parameters from the previous iterate
   (they are disjoint from every other block's). Components are a static Python loop, so a model
   with many small components traces one Newton block per component. A common slope over $J$
   2PL items gives one block of $1+J$ parameters, whose dense Hessian is cheap at the sizes of
   interest.
   **Standard errors and SQUAREM**: Oakes' first term scatter-adds each item's Hessian block by
   `free_id`, and the cross term accumulates scores by `free_id`, so parameters shared across
   items are summed exactly with no change (likewise `information_hessian`, which differentiates
   the marginal log posterior directly, and the SQUAREM bounds). Delta-method SEs, `n_params`
   (counted once per `free_id`) and JSON (model field `equal_items`, schema version 3) follow
   from the table.
   **Identification**: the necessary conditions of §4.5 and §14.5 are unchanged (for example a
   common free slope with a free latent variance is still rejected, because no slope is fixed).
2. **DIF by multiple-group likelihood-ratio tests (`FitResult.dif`)**:
   `FitResult.dif(data, *, group, items, params=None, scheme="add", p_adjust="holm",
   item_names=None)` tests each
   item in `items` for differential item functioning across the groups of a fitted
   multiple-group model (Thissen, Steinberg & Wainer, 1993), as mirt's `DIF()`. For
   `scheme="add"` the fitted model is the baseline and each item's `params` (default: all of
   its parameters) are made equal across groups; for `scheme="drop"` they are freed (one
   `free_id` per group; with other equality constraints on these parameters, see item 26). Each modified model is refitted with the same `BAEM` settings and
   quadrature, starting from the baseline estimates, and
   $X^2=2(\ell_{\text{free}}-\ell_{\text{constrained}})$ with
   $df=|k_{\text{base}}-k_{\text{new}}|$ gives $p=P(\chi^2_{df}>X^2)$. The result has one row per
   item with `item`, `converged`, the differences (item free minus item constrained, mirt's sign,
   so negative values favour DIF) of AIC,
   SABIC ($-2\ell+k\log((N+2)/24)$), HQ ($-2\ell+2k\log\log N$) and BIC, `x2`, `df`, `p` and
   `adj_p` (adjusted over the tested items: Holm, 1979, by default as mirt's `p.adjust = "holm"`;
   `p_adjust="BH"` for Benjamini & Hochberg, 1995, or `"none"`). Changes are made in the parameter table, so identification is checked as
   for any fit (freeing the only anchors raises `IdentificationError`), and an item whose
   parameters are already equal (`"add"`) or already free (`"drop"`) raises
   `SpecificationError`. MAP fits are rejected (the statistic needs the marginal likelihood at
   the MLE). DIF is post-fit orchestration in the Result layer; only the refits run in `jit`.
3. **Limited-information goodness of fit (`FitResult.m2`, $M_2$ / $M_2^*$)**:
   `FitResult.m2(data, *, item_names=None, ci=0.90)` computes the limited-information
   goodness-of-fit statistic of Maydeu-Olivares & Joe (2005, 2006) on the first- and second-order
   item-score moments — the $J$ item means $E[y_j]$ and $\binom{J}{2}$ cross-products
   $E[y_iy_j]$ ($i < j$, in column-major pair order, matching mirt's default `M2(type = "M2*")`;
   for dichotomous items this is exactly $M_2$) — for single-group, complete-data
   MLE fits with a `Normal` latent distribution (bifactor / two-tier and `EmpiricalHistogram`
   fits raise `SpecificationError`; confirmatory multidimensional models on a product grid are
   covered by §16.19, and multiple groups, missing data and MAP fits by §16.23).
   With sample margins $\hat p_2$, model-implied margins $\pi_2(\hat\eta)$ integrated on the fitted
   quadrature grid with the normalized normal weights, asymptotic covariance $\Xi_2$ of
   $\sqrt{N}(\hat p_2-\pi_2)$ under local independence (using conditional first and second moments
   $m_{1,jq}=\sum_k kP_{jk}(\theta_q)$ and $m_{2,jq}=\sum_k k^2P_{jk}(\theta_q)$), and Jacobian
   $\Delta_2=\partial\pi_2/\partial\eta^\top$ by JAX forward-mode autodiff over the free vector
   $\eta$ (shared parameters appear once, matching column summation for equality constraints):
   $$M_2 = N\,(\hat p_2-\pi_2)^\top C_2\,(\hat p_2-\pi_2),\qquad
     C_2 = \Delta_c(\Delta_c^\top\Xi_2\Delta_c)^{-1}\Delta_c^\top,\qquad
     df = s - q,$$
   where $s = J + \binom{J}{2}$, $q = \text{n\_params}$ (all free parameters, including any free
   latent mean/variance), and $\Delta_c$ is an orthonormal basis for the orthogonal complement of
   $\operatorname{col}(\Delta_2)$ obtained from the SVD of $\Delta_2$. The asymptotic $\chi^2_{s-q}$
   distribution requires $df = s - q > 0$ and full column rank $\operatorname{rank}(\Delta_2) = q$
   (local identification from first- and second-order moments; Maydeu-Olivares & Joe, 2005,
   Theorem 1; 2006, Theorem 2). Whenever $df \le 0$ or $\operatorname{rank}(\Delta_2) < \operatorname{ncol}(\Delta_2)$
   (for example when a polytomous item has more free parameters than items, $P_j > J$, or a fixed
   zero slope, even if $df > 0$), flexpyirt emits a `FlexpyirtWarning` noting that the model is not
   locally identified with residual degrees of freedom from first- and second-order moments and
   returns `NaN` for `m2`, `p`, RMSEA, its CI, `tli` and `cfi` (keeping `df` and `srmsr` finite);
   it never pairs an $(s - r)$-dimensional quadratic form with $df = s - q$.
   **Free latent parameters in $\Delta_2$**: mirt up to 1.48.5 excludes free latent mean/variance columns
   from $\Delta_2$ while still subtracting them in $df$ (mirt 1.49 includes them). Following Maydeu-Olivares & Joe (2005,
   2006), flexpyirt includes every free parameter (item and latent) in $\Delta_2$ by default; the
   internal helper `_m2.m2_statistic` accepts a private `_latent_in_delta: bool = True` flag so
   validation tests can verify both the theoretical definition and agreement with mirt when set to
   `False` (for models with no free latent parameters both are identical).
   **Auxiliary fit indices**:
   - $p = P(\chi^2_{df} > M_2)$ (survival function).
   - $\mathrm{RMSEA} = \sqrt{\max(0, M_2/df - 1)/(N - 1)}$ (`NaN` for $df \le 0$ or $N \le 1$), with
     $(100\,\mathrm{ci})\%$ confidence interval $\sqrt{\lambda/(N\,df)}$ by inverting the
     noncentral $\chi^2$ CDF (MacCallum, Browne & Sugawara, 1996; matching mirt's `RMSEA.CI`,
     returning 0 when $P(\chi^2_{df}\le M_2)$ is already at or below the target probability, and
     expanding the upper search bracket from $\max(N, 5M_2)$ if needed so the upper bound cannot
     spuriously collapse to 0). Column names follow `ci` (e.g. `rmsea_5`, `rmsea_95` for `ci=0.90`).
   - $\mathrm{SRMSR} = \sqrt{\binom{J}{2}^{-1}\sum_{i<j}(r_{ij} - \hat\rho_{ij})^2}$ from the
     observed and model-implied item-score correlation matrices (diagonal variance uses
     $E[y_j^2] - E[y_j]^2$).
   - **Null model, TLI and CFI**: for dichotomous models ($K_j = 2$ for every item), the
     independence (null) model has every slope fixed at 0 and $J$ free item intercepts whose MLE
     reproduces the observed proportions; its orthogonal complement simplifies analytically to
     $M_{2,\text{null}} = N\sum_{i<j} r_{ij}^2$ with $df_{\text{null}} = \binom{J}{2}$ (exact,
     closed-form, matching mirt's `M2(null.mod)`). When $M_{2,\text{null}} > M_2$ and $df > 0$,
     $\mathrm{TLI} = (M_{2,\text{null}}/df_{\text{null}} - M_2/df)/(M_{2,\text{null}}/df_{\text{null}} - 1)$
     (uncapped) and $\mathrm{CFI} = \operatorname{clip}(1 - (M_2 - df)/(M_{2,\text{null}} - df_{\text{null}}), 0, 1)$;
     when $M_{2,\text{null}} \le M_2$, a `FlexpyirtWarning` is emitted and both are `NaN`.
     For models containing any polytomous item ($K_j > 2$), `tli` and `cfi` are returned as `NaN`:
     under $M_2^*$'s item-score margins the $K_j - 1$ intercept columns of each item in the null
     model's $\Delta_{\text{null}}$ are strictly collinear ($\operatorname{rank}(\Delta_{\text{null}}) = J < \sum_j(K_j - 1)$),
     so the null $M_2^*$ with $df_{\text{null}} = s - \sum_j(K_j - 1)$ is ill-posed (mirt 1.46.1
     slices `qr.Q(qr(delta), complete = TRUE)` after `ncol(delta)` without rank checking, discarding
     arbitrary directions that depend on item order and floating-point roundoff).
   Moment integration and $\Delta_2$ use JAX; $\Xi_2$, the SVD complement, and all summary indices
   run in NumPy/SciPy outside `jit`.
4. **Davidian-curve latent distributions (`DavidianCurve`, §4.4, V19)**:
   `DavidianCurve(degree, *, mean=0.0, var=1.0, free_mean=False, free_var=False)` (plus
   `DavidianCurve.free(degree, *, mean=0.0, var=1.0)`) specifies a single-group unidimensional
   Davidian-curve density of degree $k\in\{1,\dots,10\}$ (Zhang & Davidian, 2001; Woods & Lin,
   2009). Multiple-group (`Model.with_groups`) and multidimensional (`Model.with_factors`) models
   with `DavidianCurve` raise `SpecificationError` (mirt 1.46.1 forbids free mean/variance
   hyper-parameters and standard errors for Davidian curves).
   **Density and analytical standardization**:
   Let $\psi_j(z)=He_j(z)/\sqrt{j!}$ ($j=0,\dots,k$) be the normalized probabilists' Hermite
   polynomials (orthonormal under $\varphi(z)=(2\pi)^{-1/2}e^{-z^2/2}$) and let
   $h_k(z;\boldsymbol\phi)=P_k(z;\boldsymbol\phi)^2\varphi(z)$ with
   $P_k(z;\boldsymbol\phi)=\sum_{j=0}^k c_j(\boldsymbol\phi)\psi_j(z)$, where the unit vector
   $\mathbf c(\boldsymbol\phi)\in S^k$ uses the cosine-first spherical chart
   $c_0=\prod_{m=1}^k\cos\phi_m$, $c_j=\sin\phi_j\prod_{m=j+1}^k\cos\phi_m$ ($j=1,\dots,k$).
   `dcurver`'s sine-first chart ($c_0=\sin\phi_1$) places $N(0,1)$ at the polar singularity
   $\phi_1=\pi/2$, where $\partial\mathbf c/\partial\phi_{2:k}=\mathbf 0$; this chart places
   $N(0,1)$ at $\boldsymbol\phi=\mathbf 0$ with identity Jacobian
   $\partial c_j/\partial\phi_m|_{\mathbf 0}=\delta_{jm}$ and nests degree $k-1$ at $\phi_k=0$.
   Both charts cover all of $S^k$ and therefore span the exact same family of densities
   (identified up to $\mathbf c\mapsto-\mathbf c$, which leaves $P_k^2$ unchanged). The chart alone
   does **not** make $N(0,1)$ a non-stationary point: the first-order perturbations
   $\psi_1(z)\varphi(z)$ and $\psi_2(z)\varphi(z)$ are pure location and scale changes, which
   analytical standardization removes (and which free items absorb in mirt's unstandardized
   parameterization), so the score in $\phi_1,\phi_2$ is identically zero at
   $\boldsymbol\phi=\mathbf 0$ for every data set (for $k=1$, $\phi=0$ is always stationary).
   mirt 1.46.1 stalls at $N(0,1)$ on V19b ($k=2$) for the same reason combined with the polar
   singularity in $\phi_2$; flexpyirt escapes it through the perturbed default starts below.
   **Singular information at $\boldsymbol\phi=\mathbf 0$**: consequently the Fisher information
   is singular in the $(\phi_1,\phi_2)$ directions at $\boldsymbol\phi=\mathbf 0$ (in $\phi_1$
   for $k=1$). When the true latent density is close to normal, $\hat{\boldsymbol\phi}$ is
   poorly determined, the likelihood can have several local maxima, the angle SEs (and the
   Wald tests built on them) are unreliable, and a likelihood-ratio test of `DavidianCurve`
   against `Normal` does not have its usual $\chi^2$ reference distribution (the null lies
   where the model is not first-order identified). Users should compare degrees with
   AIC/BIC (as in Woods & Lin, 2009) rather than with LR tests against `Normal`.
   From the Hermite three-term recurrence, $Z\sim h_k(\cdot;\boldsymbol\phi)$ has closed-form
   continuous moments
   $$\mu_Z(\boldsymbol\phi)=2\sum_{j=0}^{k-1}\sqrt{j+1}\,c_jc_{j+1},\qquad
     \sigma_Z^2(\boldsymbol\phi)=\sum_{j=0}^k(2j+1)c_j^2+2\sum_{j=0}^{k-2}\sqrt{(j+1)(j+2)}\,c_jc_{j+2}-\mu_Z(\boldsymbol\phi)^2>0.$$
   Standardizing analytically to $\theta=\mu+\sigma(Z-\mu_Z)/\sigma_Z$ gives the density
   $f_k(\theta;\mu,\sigma^2,\boldsymbol\phi)=(\sigma_Z/\sigma)h_k(z(\theta);\boldsymbol\phi)$
   with $z(\theta)=\mu_Z(\boldsymbol\phi)+\sigma_Z(\boldsymbol\phi)(\theta-\mu)/\sigma$, which
   has exact continuous mean $\mu$ and variance $\sigma^2$ for every $\boldsymbol\phi\in\mathbb R^k$
   (and reduces identically to `dcurver::ddc` when $\mu=\mu_Z$, $\sigma^2=\sigma_Z^2$).
   **Grid weights, M-step, and comparison with mirt**:
   Quadrature log-weights are normalized on the grid via
   $\log w_q=\operatorname{log\_softmax}_q(\log(P_k(z_q)^2)-\tfrac12 z_q^2)$ (with double-`where`
   guards for exact polynomial roots $P_k(z_q)=0$). Angles $\phi_1,\dots,\phi_k$ are unbounded in
   `(-inf, inf)` during optimization so Newton and SQUAREM are never blocked when a coefficient
   $c_j$ changes sign. The `ParameterTable` stores `mean`, `var`, and `phi_1..phi_k` under
   `item="__latent__"`, `model="Davidian"`; identification follows §4.5 (`mean`/`var` follow the
   same rules as `Normal`, and priors on latent parameters raise `SpecificationError`). Because
   analytical standardization cancels the first-order derivative in $\phi_1,\phi_2$ at
   $\boldsymbol\phi=\mathbf 0$, default starts apply a small skewness-aligned perturbation
   (`phi_1 = 0.1 * sign` for $k=1$; `phi_1 = -0.1 * sign, phi_2 = 0.1, phi_{3..k} = 0` for
   $k\ge 2$, where `sign` comes from empirical total-score skewness). These starts give the
   standardized start density a third standardized moment with the same sign as `sign`: to
   leading order it is $\approx 4\phi_1^3$ for $k=1$ (`+0.0039` at $\phi_1=0.1$) and
   $\approx -8.3\,\phi_1\phi_2$ for $k\ge 2$ (`+0.083` at $(\phi_1,\phi_2)=(-0.1,0.1)$), while
   $\phi_2=0.1$ moves the start off the stationary point at $\boldsymbol\phi=\mathbf 0$ (checked
   in `tests/test_m5_davidian.py`). The latent M-step maximizes
   $Q^{\text{lat}}=\sum_q \bar n_q\log w_q$ with the existing masked Newton (`_newton.py`),
   keeping EM monotone (non-decreasing), SQUAREM working without special cases, and Oakes == Hessian SEs
   exact to $\sim 10^{-12}$ (by contrast, mirt up to 1.48.5 applies Woods' linear-interpolation
   `standardizeQuadrature` to expected counts before calling `nlminb` on unnormalized `ddc`,
   which breaks EM monotonicity, disables `SE = TRUE`, and forbids free mean/variance; on V19a it
   stops at a point that is non-stationary for mirt's own discretized likelihood (score
   $\approx 56.7$ in `PHI_3`), and on V19b it stalls at the $N(0,1)$ stationary point; both
   with strictly lower log-likelihood; see VALIDATION.md V19).
   **Scoring, reporting, and JSON**:
   `FitResult.latent` displays `mean`, `var`, `phi_1..phi_k` and their SEs; `latent_weights`
   stays `None` (parametric). `score()` uses the fitted Davidian density for `"EAP"` (on the
   quadrature grid) and `"PV"` (on the 501-node fine grid), keeps `"ML"` and `"WLE"`
   likelihood-only, and rejects `"MAP"` with `SpecificationError` because $P_k(z)^2\varphi(z)$
   can be multimodal and vanish at real roots of $P_k$ (matching mirt's `use_dentype_estimate`).
   `item_fit()` rejects `DavidianCurve` until validated. `"DavidianCurve"` is registered in
   `_json.py` without changing the JSON payload shape (`schema_version` remains 3).
5. **Differentiable IRT scale linking (`link`, `LinkResult`, V20)**:
   Characteristic-curve linking of two separately calibrated unidimensional scales via common items
   (§1), solving for linear transformation constants $(A, B)$ with $A > 0$ such that
   $\theta^* = A\theta + B$ maps the `source` (new) scale onto the `target` (base) scale
   (Kolen & Brennan, 2014). Under $\theta = (\theta^* - B)/A$, slope–intercept item parameters
   transform with $a^* = a / A$ and:
   - `DichotomousKernel` (2PL/Rasch) and `FourPLKernel` (3PL/4PL): $d^* = d - aB/A$ (asymptotes
     $g, u$ unchanged);
   - `GradedKernel` (GRM): $d_k^* = d_k - aB/A$ for $k = 1, \dots, K-1$ (preserving $d_1 > \dots > d_{K-1}$);
   - `GPCMKernel` (GPCM/PCM): $d_k^* = d_k - k\,aB/A$ for $k = 1, \dots, K-1$ (with $d_0 = 0$),
     preserving $k a^* \theta^* + d_k^* = k a\theta + d_k$ and step difficulties $b_k^* = A b_k + B$.
   - `NominalKernel` (nominal response model; V40): the scoring coefficients are unchanged,
     $\mathrm{ak}_k^* = \mathrm{ak}_k$ ($k = 1, \dots, K-2$; $\mathrm{ak}_0 = 0$ and
     $\mathrm{ak}_{K-1} = K-1$ stay fixed), and $d_k^* = d_k - \mathrm{ak}_k\,aB/A$ for
     $k = 1, \dots, K-1$ (with $d_0 = 0$), preserving
     $\mathrm{ak}_k a^* \theta^* + d_k^* = \mathrm{ak}_k a\theta + d_k$. The transformation is the
     GPCM's with $k$ replaced by $\mathrm{ak}_k$; it stays inside mirt's identification
     ($\mathrm{ak}_0 = 0$, $\mathrm{ak}_{K-1} = K-1$, $d_0 = 0$) because only $a$ absorbs $1/A$.
   For the 4PL the upper asymptote $u$ is invariant like $g$ (both are probabilities, not
   locations on $\theta$), so only $a$ and $d$ change (V40).
   Because $P_j(y=k \mid \theta^*; \xi_j^*) = P_j(y=k \mid (\theta^* - B)/A; \xi_j)$ for any
   unidimensional `ItemKernel`, the criteria are evaluated directly from `kernel.log_prob` with no
   hand-written derivatives:
   - **Haebara** (Haebara, 1980; polytomous form Kim & Lee, 2006):
     $H_{\mathrm{fwd}}(A,B) = \sum_q w_q^{(t)} \sum_{j\in\mathcal{C}} \sum_{k=0}^{K_j-1} [P_{jk}^{\mathrm{tgt}}(\theta_q^{(t)}) - P_{jk}^{\mathrm{src}}((\theta_q^{(t)}-B)/A)]^2$.
     The sum runs over all categories, including both categories of a dichotomous item (the
     Kim & Lee, 2006 convention), so a dichotomous item contributes $2[P^{\mathrm{tgt}} - P^{\mathrm{src}}]^2$,
     twice Haebara's (1980) original term: the solution is unchanged when all common items are
     dichotomous, reported criterion values are doubled, and in mixed-format anchors dichotomous
     items carry the Kim & Lee weight relative to polytomous items.
   - **Stocking–Lord** (Stocking & Lord, 1983; polytomous form Kim & Lee, 2006):
     $\mathrm{SL}_{\mathrm{fwd}}(A,B) = \sum_q w_q^{(t)} [\mathrm{TCC}^{\mathrm{tgt}}(\theta_q^{(t)}) - \mathrm{TCC}^{\mathrm{src}}((\theta_q^{(t)}-B)/A)]^2$,
     where $\mathrm{TCC}(\theta) = \sum_{j\in\mathcal{C}}\sum_{k=0}^{K_j-1} k\,P_{jk}(\theta)$.
     A nominal item is scored by its category index $k$ like every other item (mirt's
     `expected.item()`), not by $\mathrm{ak}_k$: the criterion is still a valid loss (zero iff the
     curves coincide when the transformation holds exactly), but the scores of a nominal item
     depend on how its categories are coded, so with unordered categories Haebara, which does
     not use scores, is the natural choice.
   - **Symmetric variants** (`symmetric=True`; Kim & Lee, 2006): add the reverse-direction term
     comparing $P_{jk}^{\mathrm{src}}(\theta_q^{(s)})$ against $P_{jk}^{\mathrm{tgt}}(A\theta_q^{(s)} + B)$
     (likewise for $\mathrm{TCC}$). By default, $(\theta^{(t)}, w^{(t)})$ is the target group's
     fitted latent distribution on its quadrature grid and $(\theta^{(s)}, w^{(s)})$ is the source
     group's, making symmetric linking exactly reversible: swapping `source` and `target` yields
     $(1/A, -B/A)$. Explicit `nodes` / `weights` override the grid (weights are normalized to sum
     to 1; uniform if `nodes` is given without `weights`).
   **Optimization**: starting from Mean/Mean ($A_0 = \sum |a_j^{\mathrm{src}}| / \sum |a_j^{\mathrm{tgt}}|$,
   $B_0 = \bar b^{\mathrm{tgt}} - A_0 \bar b^{\mathrm{src}}$), a jitted, shape-static 2-D bounded
   monotone Newton minimizer (`_linking.solve_linking`, `lax.while_loop`) uses `jax.grad` and
   `jax.hessian` on `LinkingProblem` pytrees with $A > 0$ enforced by halfway-to-bound projection,
   Levenberg–Marquardt fallback when the Hessian is not positive definite, the Euclidean step
   norm capped at `_MAX_STEP = 1` (so a poor start cannot jump onto a flat plateau where the curves
   no longer overlap), 40 parallel backtracking step sizes, and a 1-ULP gradient-polish step near
   the optimum. Convergence is $\|\nabla F\|_\infty \le$ `tol` (absolute, default $10^{-10}$, not
   rescaled: $F$ uses weights summing to 1 and grows with the number of common items); a step
   that no longer decreases $F$ before reaching `tol` ends the loop with `converged = False` and a
   `ConvergenceWarning`. Mean/Mean is only a starting value: it sums absolute slopes and pools
   every display threshold of every common item, so polytomous items weigh more than in per-item
   averages. A nominal item has no display thresholds; it enters $\bar b$ with the single location
   $-d_{K-1}/((K-1)a)$ (where its first and last category curves cross), which transforms as
   $Ab + B$.
   **Standard errors (Ogasawara, 2001)**: from the stationarity condition
   $g(c, \eta_s, \eta_t) = \nabla_c F(c, \eta_s, \eta_t) = 0$ at $\hat c = (\hat A, \hat B)$, the
   implicit function theorem gives $J_s = -H_{cc}^{-1} H_{c,\eta_s}$ and
   $J_t = -H_{cc}^{-1} H_{c,\eta_t}$ via `jax.jacfwd(g, 0)` and `jax.jacrev(g, 1/2)` over the
   common items' unique free parameters (respecting fixed parameters and shared `free_id`s), so
   $\mathrm{Cov}(\hat A, \hat B) = J_s \Sigma_s J_s^\top + J_t \Sigma_t J_t^\top + J_s \Sigma_{st} J_t^\top + J_t \Sigma_{st}^\top J_s^\top$.
   Separate `FitResult`s are treated as independent calibrations ($\Sigma_{st} = 0$); when the
   same `FitResult` is passed as `source` and `target` (two groups of one multiple-group fit),
   $\Sigma_{st}$ is the cross block of its joint `vcov`, so equality-constrained anchors shared by
   both groups give $(A, B) = (1, 0)$ with zero covariance. Distinct `FitResult`s fitted to
   overlapping data are not detected. **Quadrature weights are held fixed.** By default they are
   the fitted latent distributions (estimates when a group's mean/variance is free or the
   distribution is EH), but this is exact to first order under a correctly specified model:
   $\partial g/\partial w_q$ is a weighted sum of curve residuals times curve derivatives and the
   residuals vanish at the population solution, so $H_{c,w} = 0$ there; under item parameter drift
   or DIF (non-zero population residuals) the weights' sampling variability is ignored. SEs are
   computed only at a converged solution; non-convergence, unavailable `vcov` on a side with free
   common-item parameters, or a non-PD $H_{cc}$ yields `vcov = None` and `NaN` SEs.
   **Transformed items and scores**: `LinkResult.items` holds every source item on the target
   scale; fixed-slope models (Rasch, PCM) get $a^* = 1/A$ (not 1), and `Model.fix_from` fixes
   that slope. `transform_theta` maps `theta` and every `pv*` column by $A\theta + B$ and `se` by
   $A\,\mathrm{se}$, treating $(A, B)$ as known (linking error is not added).
   **Validation in the Python shell**: multidimensional fits, multiple-group fits without explicit
   `source_group` / `target_group`, mismatched item kernels or category counts on common items, and
   invalid nodes/weights raise `SpecificationError`.
6. **Nominal response model (`Nominal(n_categories)`, `NominalKernel(n_categories, n_factors=1)`, V23)**:
   Bock's (1972) nominal response model in Thissen, Cai & Bock's (2010) overall-slope ×
   scoring-function parameterization, matching R mirt's `itemtype = "nominal"` (Chalmers, 2012):
   $$P(y=k\mid\boldsymbol\theta)=\frac{\exp\big(\mathrm{ak}_k\,\mathbf a^\top\boldsymbol\theta+d_k\big)}{\sum_{c=0}^{K-1}\exp\big(\mathrm{ak}_c\,\mathbf a^\top\boldsymbol\theta+d_c\big)},\qquad k=0,\dots,K-1,\quad \mathrm{ak}_0=0,\ \mathrm{ak}_{K-1}=K-1,\ d_0=0,$$
   for categories `0..K-1` (`n_categories >= 2` validated) and $D\in\{1,2,3\}$ (evaluated with
   `_linear_predictor(theta, params[:D], D)` multiplying the scoring vector $\mathrm{ak}$ and
   `jax.nn.log_softmax`).
   - **Parameters and bounds**: mirt's `coef(m)` / `pars = "values"` reports `a1` (`a1..aD`),
     `ak0..ak{K-1}`, and `d0..d{K-1}` with `ak0 = 0`, `ak{K-1} = K - 1`, and `d0 = 0` fixed
     (`est = FALSE`) and all bounds `(-Inf, Inf)`. As in `GPCMKernel` (§15.8), the three fixed
     identification constants are part of the kernel rather than `ParameterTable` rows (so
     `_check_identification` does not treat them as user-fixed slopes or intercepts):
     `param_names` is `("a", "ak1", ..., "ak{K-2}", "d1", ..., "d{K-1}")` for $D=1$ and
     `("a1", ..., "aD", "ak1", ..., "ak{K-2}", "d1", ..., "d{K-1}")` for $D\in\{2,3\}$, all free
     by default and unbounded `(-inf, inf)`. Fixing $\mathrm{ak}_k=k$ ($k=1,\dots,K-2$) reduces
     `Nominal(K)` to `GPCM(K)` identically (`Nominal(2)` has no free `ak` parameters and equals
     `GPCM(2)` / `TwoPL`).
   - **Starting values, identification, and estimability**: mirt's default starting values
     (`a1 = 0.851`, `ak1 = ... = ak{K-2} = 0.5`, `d1 = ... = d{K-1} = 0`) give interior
     categories $1,\dots,K-2$ identical predictors at iteration 0 and can cause mirt's undamped
     `optimizer = "NR"` to hit an indefinite joint Hessian and trap `a1 = 0` (e.g. on `Science`).
     flexpyirt starts `Nominal(n_categories)` at the GPCM starting point: $a_j^{(0)}$ from the item–rest
     correlation (§4.10; factor-specific item–rest correlations for $D>1$, §15.31), distinct
     scoring coefficients $\mathrm{ak}_{jk}^{(0)}=k$ ($k=1,\dots,K-2$), and GPCM starting
     intercepts $d_{jk}^{(0)}$ (`_gpcm_intercept_starts`, §15.9). This breaks category symmetry at
     iteration 0 while allowing items with non-monotone or negative true $\mathrm{ak}_k$ to
     converge to the unordered MLE. For §4.5 / §15.31 identification checks, `slope_params` is
     `("a",)` (`("a1", ..., "aD")`) and `intercept_params` is `("d1", ..., "d{K-1}")`;
     `ak1..ak{K-2}` carry relative category shape (fixing $\mathrm{ak}_k=k$ yields GPCM and does
     not identify a free latent variance or mean). Every category `0..K-1` must be observed for
     items with free parameters (`_check_estimable`).
   - **Display thresholds, FIPC, JSON, and ML scoring**: mirt's `coef(m, IRTpars = TRUE)` converts
     nominal items to Bock's (1972) zero-sum slopes and intercepts
     $a_k^*=a\,\mathrm{ak}_{k-1}-\overline{a\,\mathrm{ak}}$ (`a1..aK`) and $c_k^*=d_{k-1}-\bar d$
     (`c1..cK`) rather than $\theta$-scale difficulty thresholds $b_k$, and adjacent category
     intersections $-(d_k-d_{k-1})/[a(\mathrm{ak}_k-\mathrm{ak}_{k-1})]$ are singular whenever
     $\mathrm{ak}_k=\mathrm{ak}_{k-1}$. `NominalKernel` therefore sets `irt_names = ()` and
     `irt_dependency_indices = ()` (no `b` / `bk` columns in `FitResult.items`), and `Model.fix_from()`
     supports `Nominal` items with `parameterization="slope_intercept"` while raising
     `SpecificationError` for `parameterization="irt"` on `Nominal` items. `"Nominal"` is added to
     the polytomous item registry in `_json.py` (keeping schema version 3 and older versions 1–2
     readable). In 1-D ML scoring (`_scoring._pattern_flags`), an item's lowest- and
     highest-$\theta$ categories are determined from the effective category slopes
     $s_c=a\,\mathrm{ak}_c$ ($s_{y_j}=\min_c s_c$ and $s_{y_j}=\max_c s_c$ with $a\neq 0$), which
     handles non-monotone categories ($\mathrm{ak}_k<0$ or $\mathrm{ak}_k>K-1$) and reduces to
     $0$ and $K-1$ when $0\le\mathrm{ak}_k\le K-1$. This deliberately differs from mirt up to 1.48.5 (1.49 agrees),
     whose `fscores(method = "ML")` returns $\mp\infty$ for every all-category-0 /
     all-top-category pattern regardless of $\mathrm{ak}$: with $\mathrm{ak}_1<0$ the all-0 pattern
     has an interior ML estimate, which flexpyirt returns (VALIDATION.md V23).
   - **Degenerate items**: `fit()` emits a `HeywoodWarning` for a `Nominal` item ($K\ge 3$) with a
     free slope whose slope norm is below $10^{-3}$ (the item carries no information and
     $\mathrm{ak}_1..\mathrm{ak}_{K-2}$ are unidentified: the saddle that traps mirt's NR from its
     default starts) or whose $|\mathrm{ak}_k|$ or $|d_k|$ exceeds 50 (diverging categories).
   - **Validation (V23)**: `validation/r/m5_nominal_reference.R` starts mirt's NR at the GPCM point
     (mirt's default nominal starting values stop NR at a saddle on `Science`) and restarts it from
     the best of five alternative mirt starts when that is higher (on the mostly non-monotone V23e
     data the GPCM-point NR stops at a local maximum). flexpyirt fits from its own defaults and
     reaches mirt's solution in all cases within the VALIDATION.md tolerances: unidimensional
     (`Science`, simulated with unordered / negative $\mathrm{ak}$, nominal + 2PL, mostly
     non-monotone items) and a two-factor confirmatory model (V23f). Three-factor nominal models
     are unit-tested only. mirt also leaves one true $+\infty$ V23e pattern at its `max_theta = 20`
     bound; ML extremes are checked against an independent R log-likelihood scan.

7. **Normal-mixture latent distributions (`NormalMixture`, §4.4, V22)**:
   `NormalMixture(n_components, *, mean=0.0, var=1.0, free_mean=False, free_var=False,
   means=None, variances=None, weights=None)` (plus `NormalMixture.free(n_components, ...)`)
   specifies a single-group unidimensional latent density that is a finite mixture of
   $k\in\{2,\dots,10\}$ normal components (Mislevy, 1984), with **one common set of item
   parameters**: a single population with a non-normal latent density. This is not a mixture
   IRT model with class-specific item parameters (Rost, 1990; Bolt, Cohen & Wollack, 2001),
   which is mirt's default for `dentype = "mixture-k"` and is out of scope.
   Multiple-group (`Model.with_groups`) and multidimensional (`Model.with_factors`) models with
   `NormalMixture` raise `SpecificationError`.
   **Raw (gauge) parameterization**: with $\boldsymbol\lambda=(0,\lambda_2,\dots,\lambda_k)$ and
   $\pi=\operatorname{softmax}(\boldsymbol\lambda)$,
   $$h(z)=\sum_{c=1}^k\pi_c\,\phi(z;\tilde\mu_c,\tilde\sigma_c^2),\qquad
     \tilde\mu_1=0,\ \tilde\sigma_1^2=1,$$
   with free `rmean_c` $=\tilde\mu_c$, `rvar_c` $=\tilde\sigma_c^2>0$ and `logit_c`
   $=\lambda_c=\log(\pi_c/\pi_1)$ for $c=2,\dots,k$. These are exactly mirt's `MEAN_1`, `COV_11`
   and `PI` of class `MIXTURE_c` in `multipleGroup(..., dentype = "mixture-k", invariance =
   c(<all items>, "free_means", "free_var"))`, where class 1 is fixed at $N(0,1)$ with `PI = 0`
   and the items are constrained equal across classes (mirt stores the mixing coefficients as
   log ratios to class 1). Raw component 1 only fixes the location/scale gauge of $z$; it is not
   a "reference class" of the population.
   **Analytical standardization**: the raw mixture has exact continuous moments
   $M=\sum_c\pi_c\tilde\mu_c$ and $V=\sum_c\pi_c(\tilde\sigma_c^2+\tilde\mu_c^2)-M^2>0$. As for
   Davidian curves (§16.4), $\theta=\mu+\sigma(Z-M)/\sqrt V$, so on the $\theta$ scale component
   $c$ is $N(\mu_c,\sigma_c^2)$ with
   $$\mu_c=\mu+\sigma\,\frac{\tilde\mu_c-M}{\sqrt V},\qquad \sigma_c^2=\sigma^2\,\frac{\tilde\sigma_c^2}{V},$$
   and $\sum_c\pi_c\mu_c=\mu$, $\sum_c\pi_c(\sigma_c^2+\mu_c^2)-\mu^2=\sigma^2$ exactly for every
   shape. `mean` $=\mu$ and `var` $=\sigma^2$ are fixed at 0 and 1 by default and follow the
   `Normal` identification rules of §4.5 when freed (`free_var=True` for Rasch/PCM,
   `NormalMixture.free(k)` under FIPC); the shape adds $3(k-1)$ free parameters.
   **Why standardize (Decision)**: mirt's own parameterization fixes class 1 at $N(0,1)$ and
   lets the item parameters carry the scale of class 1. Starting items are calibrated for an
   overall $N(0,1)$ (§4.10), which matches no component of a bimodal population, so EM from
   generic starts drifts through badly scaled regions and can stall at inferior stationary
   points (for example a free component absorbing nearly all the mass, $\pi_1\to 0$, where the
   scale is not identified). On the V22a data the same EM (node-level M-step, below) in mirt's
   parameterization stopped 12.7–47.6 log-likelihood points below the maximum from two of four
   starting shapes (component 2 at $+1.5$ or $-1.5$) and needed 3,848–4,505 plain EM iterations
   from the other two; standardized, it reached the maximum from all four in 602–661 plain EM
   iterations (28–93 with SQUAREM), while mirt itself needed 4,555 EM cycles at `TOL = 1e-10`
   from the generating values (VALIDATION.md V22). The
   item parameters are on the overall-standardized scale, which is the same convention as
   `Normal`, `EmpiricalHistogram` and `DavidianCurve` fits and therefore comparable with them.
   Equivalence with mirt: flexpyirt's model on the grid $\theta_q$ is mirt's model on the grid
   $z_q=M+\sqrt V\theta_q$ (for $\mu=0,\sigma^2=1$) with $a=a^{\text{mirt}}\sqrt V$ and
   $d_k=d_k^{\text{mirt}}+s_k\,a^{\text{mirt}}M$ ($s_k=1$ for 2PL/3PL/4PL/GRM, $s_k=k$ for
   GPCM/PCM), because each normalized component density is invariant under the affine map.
   **Grid weights**: each component is normalized on the grid and then mixed, as mirt's
   `dentype = "mixture-k"` stacks per-class normalized densities:
   $$\log w_q=\log\sum_{c=1}^k\pi_c\tilde w_{cq},\qquad
     \log\tilde w_{cq}=\operatorname{log\_softmax}_q\Big(b_q-\frac{(\theta_q-\mu_c)^2}{2\sigma_c^2}\Big),$$
   with the fixed node log base weights $b_q$ (0 on equispaced grids). Each component therefore
   gets exactly the weights a `Normal` with $(\mu_c,\sigma_c^2)$ would get on the same grid, so
   Gauss–Hermite grids (§15.44) are supported as for `Normal`, and $\pi_c$ is the exact grid mass
   of component $c$. Non-positive variances return NaN (rejected by the line search and
   SQUAREM).
   **M-step**: the complete data are (pattern, node), as for every latent distribution: the
   latent part $Q^{\text{lat}}=\sum_q\bar n_q\log w_q(\mu,\sigma^2,\tilde{\boldsymbol\mu},
   \tilde{\boldsymbol\sigma}^2,\boldsymbol\lambda)$ is maximized jointly by the existing masked,
   bounded, monotone Newton (`_newton.py`; gradient and Hessian by autodiff), so EM stays
   monotone, SQUAREM works unchanged, and Oakes' identity (§4.8) and the observed-information
   Hessian need no new code. mirt instead treats the class as further missing data (closed-form
   class proportions clipped to $[10^{-4},1-10^{-4}]$ plus per-class mean/variance updates);
   both EMs have the same fixed points, but the class augmentation adds missing information and
   converges more slowly.
   **Starting values**: `means`, `variances` and `weights` (length $k$; defaults
   $(0,1.5,-1.5,3,-3,\dots)$, all 1, and $1/k$) give the starting shape in any affine scale;
   they are mapped to the raw gauge by $\tilde\mu_c=(m_c-m_1)/\sqrt{v_1}$,
   $\tilde\sigma_c^2=v_c/v_1$, $\lambda_c=\log(\pi_c/\pi_1)$. Identical components are a
   stationary point (the first-order effect of separating them is a location/scale change, which
   the standardization removes, as for Davidian curves at $\boldsymbol\phi=\mathbf 0$), so the
   defaults are distinct.
   **Label switching and degenerate solutions**: the likelihood is invariant to permutations of
   the components (including which physical component is raw component 1) and can have several
   local maxima (McLachlan & Peel, 2000); EM is deterministic and monotone, so labels do not
   switch during a fit, and users should compare fits from several starting shapes. After
   fitting, `fit()` emits a `HeywoodWarning` when a component's weight is below $10^{-3}$ (its
   location and scale are then unidentified and the information matrix is near singular), when
   a component is narrower than the grid ($\sigma_c$ below half the smallest node spacing, so the grid
   cannot resolve it), when a component mean lies outside the grid, or when two components
   nearly coincide ($|\mu_c-\mu_{c'}|<10^{-3}$ and $|\sigma_c^2-\sigma_{c'}^2|<10^{-3}$, a
   collapsed mixture).
   **Reporting, scoring and other methods**: the `ParameterTable` stores `mean`, `var`,
   `rmean_c`, `rvar_c`, `logit_c` under `item="__latent__"`, `model="Mixture"` (priors on latent
   parameters raise `SpecificationError`, as for every latent distribution). `FitResult.latent`
   adds the standardized components `pi_c`, `mean_c`, `var_c` ($c=1,\dots,k$) with delta-method
   SEs (JAX forward-mode Jacobian of the map above); `latent_weights` stays `None`. `score()`
   uses the fitted mixture for `"EAP"` (quadrature grid) and `"PV"` (501-node fine grid, each
   component renormalized there), keeps `"ML"` and `"WLE"` likelihood-only, and rejects `"MAP"`
   with `SpecificationError` because a mixture prior can be multimodal (mirt 1.46.1 also rejects
   MAP for mixtures). `item_fit()` and `m2()` reject `NormalMixture` until validated, `dif()`
   needs a multiple-group fit, and `link()` uses the fitted mixture grid weights by default.
   `"NormalMixture"` is registered in `_json.py` without changing the payload shape
   (`schema_version` stays 3).
   **Validation (V22)**: `validation/r/m5_mixture_reference.R` re-codes the standardized
   discretized likelihood independently in R, polishes mirt's solution to its exact maximum
   (Richardson-Hessian SEs and EAPs in R), and refits built-in `mirt(dentype = "mixture-k")` on
   the image grid $z_q=M+\sqrt V\theta_q$ (asymmetric `theta_lim`), mapping its estimates and
   EAPs to flexpyirt's scale: 2PL $k=2$ (bimodal), GRM $k=2$ (small component) and GPCM $k=3$
   (121 grid points; VALIDATION.md V22). SEs are checked against the R Richardson Hessian, because in mirt up to 1.48.5
   `SE.type = "Oakes"` for mixtures is not the observed information (its latent SEs are several
   times too small, close to the complete-data SEs with known class membership).
8. **Dimensionality diagnostics (plan, decided 2026-11-24; nothing implemented yet)**:
   **Scope**: two questions are kept apart, because one majority vote over both is meaningless.
   (A) *How many dimensions?* returns an integer $k$ (parallel analysis, MAP, EKC, Hull, CD).
   (B) *Is essential unidimensionality (Stout, 1990) tenable?* returns a verdict, a $p$ value or a
   graded index (DIMTEST, DETECT, local-dependence statistics of a fitted model, $M_2$ / RMSEA,
   model-based parallel analysis, first-to-second eigenvalue ratio). No single method is trusted on
   its own (Auerswald & Moshagen, 2019), so the user-facing entry point is an ensemble.
   **Out of scope**: feeding (A) into a fit; (A) is a diagnostic, and exploratory MIRT (§41,
   decided 2026-12-01) takes the number of factors from the user;
   learned predictors (Factor Forest; Goretzko & Bühner, 2020), because they ship a trained model
   that cannot be validated from formulas; the Kaiser criterion is reported for reference only and
   never counted. EGA (Golino & Epskamp, 2017) and bifactor indices (ECV, $\omega_h$, PUC;
   Rodriguez, Reise & Haviland, 2016) are deferred.
   **EFA (revised 2026-11-24)**: the plan was to call `factor_analyzer` as an optional extra, but
   its last release (0.5.1, February 2024) fails in `fit()` with scikit-learn 1.8 and later (it
   passes the removed `force_all_finite` argument to `check_array`). ULS and ML EFA are therefore
   implemented in flexpyirt (§16.14) with SciPy only and checked against EFAtools and `psych::fa`
   on the same matrices; there is no `efa` extra.
   **Stages** (each validated before the next; ROADMAP M5):
   D1 polychoric / tetrachoric correlations (two-step, Olsson, 1979; pairwise `vmap`) with
   smoothing of non-positive-definite matrices, against `psych::polychoric` and `lavaan::lavCor`.
   D2 eigenvalues, parallel analysis (Horn, 1965; polychoric, PCA and FA eigenvalues, percentile
   per Glorfeld, 1995; Garrido, Abad & Ponsoda, 2013), revised MAP (Velicer, Eaton & Fava, 2000) and
   EKC (Braeken & van Assen, 2017), against `psych::fa.parallel`, `psych::vss` and `EFAtools::EKC`
   (deterministic parts exactly; simulated reference eigenvalues by passing R's simulated data or
   with a Monte Carlo tolerance).
   D3 local dependence of a fitted unidimensional model, Q3 (Yen, 1984), Q3* (Christensen, Makransky
   & Horton, 2017), LD-$X^2$ (Chen & Thissen, 1997) and JSI (Edwards, Houts & Cai, 2018), against
   `mirt::residuals`; model-based parallel analysis (Drasgow & Lissak, 1983) against
   `ltm::unidimTest`.
   D4 DETECT, confirmatory and exploratory (Zhang & Stout, 1999; Zhang, 2007), with ASSI and $R$,
   against `sirt::conf.detect` / `expl.detect`; the partition search runs in the outer layer.
   D5 EFA (§16.14) and Hull (Lorenzo-Seva, Timmerman & Kiers, 2011), against EFAtools' `EFA` /
   `HULL` and `psych::fa`; comparison data (Ruscio & Roche, 2012) against `EFAtools::CD`.
   D6 DIMTEST with bootstrap bias correction (Stout, Froelich & Gao, 2001; Froelich & Habing, 2008).
   No CRAN reference exists, so it is accepted on a simulation study (type I error at the nominal
   level for unidimensional data, power for two-dimensional data) recorded in VALIDATION.md.
   **Ensemble** (`dimensionality()`, after D3): each method returns a common result (question A or
   B, the suggested $k$ or verdict, its statistic, the threshold used and its source). The summary
   lists every method; the consensus for (A) is the mode and median of $k$ with the agreement count
   (ties reported, not broken), and for (B) the count of methods supporting essential
   unidimensionality. No weighted voting until a simulation study supports weights. Thresholds
   (DETECT 0.2 / 0.4 / 1, Q3* 0.2, RMSEA) are arguments with their sources in docstrings. The
   polychoric matrix is computed once and shared; simulations use a JAX PRNG key. The ensemble
   itself is checked by a simulation study (unidimensional, two-dimensional and bifactor data).
9. **Polychoric / tetrachoric correlations (`polychoric()`, D1 of §16.8, V24; the JAX version,
   see §16.18 for the NumPy one)**:
   `flexpyirt.polychoric(data, *, smooth=True, zero_cell_correction=0.5, tol=1e-10, max_iter=100)`
   in `correlation.py` (shell) and `_polychoric.py` (jit kernels) returns a frozen
   `PolychoricResult`. **Data**: any numeric codes; each item is recoded to $0..K_j-1$ over its
   observed values (ascending), so unobserved codes are not categories (psych and lavaan do the
   same in effect: an empty category only adds zero-probability cells). An item with one observed
   category, a pair with no jointly observed respondent, or a pair in which one item is constant
   among them raise `SpecificationError`. **Thresholds**: $\hat\tau_{jk}=\Phi^{-1}(\hat P(Y_j\le k))$
   from every observed response to the item (available cases), shared by all pairs (two-step).
   Pair tables use respondents who answered both items. This is lavaan's `missing = "pairwise"`
   and psych's `global = TRUE`; psych switches to per-pair thresholds (`global = FALSE`) when
   items differ in category counts, so it is compared on complete data only.
   **Bivariate normal**: Genz's (2004) `BVNU` with the 20-point Gauss–Legendre rule for every $r$
   (the 6- and 12-point rules are only cheaper), Drezner & Wesolowsky's (1990) expansion for
   $|r|\ge0.925$, every branch evaluated and selected with `jnp.where`, infinite limits exact
   (finite stand-in $\pm40$ inside formulas). A `custom_jvp` supplies the analytic derivatives
   $\partial_r\Phi_2=\phi_2$ and $\partial_h\Phi_2=\phi(h)\Phi((k-rh)/\sqrt{1-r^2})$, so second
   derivatives for Newton are exact too. It agrees with Plackett's integral by adaptive quadrature
   to $10^{-14}$ in absolute value. **Per pair**: cells
   $\pi_{ab}=\Phi_2(\tau_a,\tau'_b)-\Phi_2(\tau_{a-1},\tau'_b)-\Phi_2(\tau_a,\tau'_{b-1})+\Phi_2(\tau_{a-1},\tau'_{b-1})$
   on a grid padded to $K_{\max}$ with $+\infty$ (padded cells have zero counts and probability),
   $\ell=\sum n_{ab}\log\pi_{ab}$ maximized in $z=\operatorname{atanh}\rho$ by Newton (gradient
   step when not concave, step halving, $|z|\le 8$), all pairs under `vmap` + `lax.while_loop`.
   Start: atanh of the clipped Pearson correlation of the codes. Converged when the projected
   gradient is $\le$ `tol` $\times n$ or the step is below $10^{-14}$. **Boundary**: when $\ell$
   increases monotonically to $|\rho|=1$ (e.g. a 2 x 2 table with an empty cell) its gradient in $z$
   decays exponentially and the loop stops early, so after the loop $\ell$ at $\pm8$ (the side of
   $\hat z$) is compared with $\ell(\hat z)$; if it is at least as large the estimate is
   $\pm\tanh 8$, `at_boundary` is set and `HeywoodWarning` is emitted. **Zero cells**: lavaan's
   default (`zero.add = c(0.5, 0)`, `zero.keep.margins = TRUE`): a 2 x 2 table with exactly one empty
   cell gets $+c$ on the empty cell's diagonal and $-c$ on the other, margins unchanged; larger
   tables are not corrected. The default $c=0.5$ follows lavaan because dimensionality methods need
   interior estimates; $c=0$ gives the plain ML. **Smoothing**: psych's `cor.smooth` exactly
   (eigenvalues below $10^{-12}$ set to $10^{-10}$ when the smallest is below machine epsilon,
   rescaled to sum to $p$, rebuilt, rescaled to unit diagonal), `NotPositiveDefiniteWarning`
   (new in `errors`). Not reported: standard errors of $\hat\rho$ (not validated; the
   dimensionality methods do not use them).
   **Validation (V24)**: `flexpyctt/validation/r/m5_polychoric_reference.R` (lavaan 0.7-3, psych 2.6.9):
   simulated tetrachoric (8 items), mixed 2–5 categories with two factors, the same with 10% MCAR
   (pairwise), extreme binary items with one-empty-cell 2 x 2 tables, LSAT7 and Science. lavaan
   agrees to $\le 3.1\times10^{-8}$ (its `nlminb` tolerance; flexpyirt's pair gradients vanish to
   $10^{-7}n$), thresholds to $10^{-12}$; psych to $\le 2\times10^{-5}$ on complete data without
   corrected pairs (its `optimize()` tolerance); `cor.smooth` to $10^{-12}$.
10. **Parallel analysis, MAP and EKC (`parallel_analysis()`, `velicer_map()`,
    `empirical_kaiser()`, D2 of §16.8, V25)**: moved to flexpyctt's design document ([DESIGN.md §3](https://github.com/takuizum/flexpyctt/blob/develop/docs/DESIGN.md)) on 2026-11-27, when
    flexpyctt got its own repository (§16.24).

11. **Local dependence and model-based parallel analysis (`FitResult.local_dependence()`,
    `model_parallel_analysis()`, D3 of §16.8, V26)**: both need a single-group unidimensional
    model with a `Normal` latent distribution (`FitResult._require_unidimensional_normal`).
    `FitResult._traces(prob, nodes)` evaluates every item's category probabilities at arbitrary
    nodes by replacing `CompiledProblem.nodes` (the kernels only read the nodes), so the same
    code serves the fitted grid, EAP scores and simulated $\theta$. **Q3**: residuals
    $x_{ij}-\sum_k kP_{jk}(\hat\theta_i)$ with EAP $\hat\theta$ from `score()` (missing responses
    allowed), pairwise-complete Pearson correlations (mirt's `na.omit` per pair). **Q3\***: Q3 minus
    the mean off-diagonal Q3 (Christensen, Makransky & Horton, 2017), so `max_q3_star` is their
    $Q3_{\max}-\overline{Q3}$. **LD** (Chen & Thissen, 1997, as mirt's `residuals(type = "LD")`):
    per pair the full $K_i\times K_j$ observed table over respondents answering both, the expected
    table $n_{ij}\sum_q P_{ia}P_{jb}w_q$ with the fitted grid weights (identical to mirt's
    normalized normal density on its 61-point grid), $X^2$, $G^2$ (cells with $O>0$), $p$ from
    $\chi^2_{(K_i-1)(K_j-1)}$, and $V=\operatorname{sign}(\gamma_O-\gamma_E)\sqrt{X^2/(n
    \min(K_i-1,K_j-1))}$ with Goodman–Kruskal $\gamma$ (sign $+$ on a tie, $V$ NaN when a $\gamma$
    is undefined). **Model-based PA** (Drasgow & Lissak, 1983): statistic = second eigenvalue of the
    observed smoothed polychoric matrix; `_simulate_responses` draws $\theta\sim N(\hat\mu,
    \hat\sigma^2)$ and responses by inverting uniforms against cumulative category probabilities,
    and copies the data's missingness; $B$ replications through `polychoric()` (warnings
    silenced, unusable ones skipped with a `FlexpyirtWarning`); $p=(1+\#\{T_b\ge T\})/(B+1)$.
    `eigen_type="max"` (default) sets the whole diagonal to the largest off-diagonal correlation,
    as ltm's `unidimTest` does; `"smc"` and `"pca"` reuse §16.10. ltm draws $\theta$ from
    $N(\mathrm{EAP}_i,\mathrm{SE}_i^2)$ when given a fitted object; flexpyirt uses the fitted
    latent distribution (the reference generating model), which ltm does when given parameters.
    The parameters come from the same data, so the $p$-value is conservative under a correct
    model (30 simulated 2PL data sets, $B=50$: mean $p$ 0.66, 1 of 30 below 0.05); the docstring
    and the guide say so.
    **JSI** (Edwards, Houts & Cai, 2018): item 17 below.
    **Validation (V26)**: `validation/r/m5_local_dependence_reference.R` (mirt 1.46.1, ltm 1.2.0):
    LSAT7 2PL, Science GRM and a simulated 2PL with one locally dependent pair and 5% MCAR.
    flexpyirt refits the models (log-likelihoods agree to $10^{-9}$ relative) and agrees with
    `residuals()` to $10^{-5}$ (relative, $X^2$, $G^2$) and $10^{-6}$ ($V$, Q3; observed $\le
    4\times10^{-8}$). ltm's `unidimTest` on LSAT7 with mirt's estimates (`thetas = cbind(d, a1)`,
    $B=4000$): observed eigenvalues to $2\times10^{-4}$ (polycor's `optimise()` tolerance; observed
    $2.4\times10^{-5}$), the simulated second-eigenvalue mean within $|z|\le4.5$ (observed
    $|z|<1$ with 2000 replications on two keys) and its 95th percentile to 0.02.
    **Extension beyond single-group unidimensional Normal models (M7, issue #81, V26)**:
    `local_dependence()` takes `group=` (as `item_fit()`) and works on the compiled problem of
    the fitted model, so one code path serves every latent distribution and grid: the weights
    are `_latent_log_weights` (`(G, Q)`; the EH weights when the model has them), the traces
    `_item_log_probs` (`(G, J_f, Q, K)`), and the EAP `_core.eap` with each respondent's own
    group as the prior. (a) **Multiple groups**: every statistic is computed within a group,
    from that group's respondents, item parameters and latent weights, as mirt's
    `residuals()` does for a `multipleGroup` fit (it loops over the groups' single-group
    objects); `pairs` gets a leading `group` column, `q3` a `(group, item)` row index, `q3_mean`
    is a Series indexed by group, Q3\* subtracts the group's own mean and `max_q3_star` is the
    largest over all groups. Groups without respondents in `data` are skipped. The tables are
    always $K_i\times K_j$, also when a category is not observed in a group (mirt's
    `table()` drops it and fails there). (b) **`EmpiricalHistogram`, `DavidianCurve`,
    `NormalMixture`**: $E_{ab}$ uses the fitted grid weights and Q3 the EAP under the fitted
    distribution. mirt's default for `dentype = "EH"` / `"Davidian-k"` fits is different: it
    takes a $N(0,1)$ prior in both; the fitted density is used with
    `residuals(type = "LD", use_dentype_estimate = TRUE)` and, for Q3, with
    `Theta = fscores(m, use_dentype_estimate = TRUE)` (`type = "Q3", use_dentype_estimate =
    TRUE` evaluates the residuals at the grid nodes instead of the scores in mirt 1.48 and is
    not usable). flexpyirt follows the fitted density because the Normal prior contradicts the
    fitted model; the docstring states the mirt calls that agree. (c) **Confirmatory 2–3
    dimensional models**: $E_{ab}=n\sum_qP_{ia}(\boldsymbol\theta_q)P_{jb}(\boldsymbol\theta_q)
    w_q$ on the product grid with the fitted multivariate Normal weights, and
    $d_{ij}=x_{ij}-E(X_j\mid\hat{\boldsymbol\theta}_i)$ at the vector EAP; `_traces` evaluates
    the kernels at `(N, D)` nodes. The EAP uses the fitted grid, where mirt's `fscores()` uses
    its own default grid whatever the fit used (121 / 61 / 31 points per dimension for 1 / 2 /
    3 factors), so the two agree when the grids are the same. $df$ stays $(K_i-1)(K_j-1)$ in every case (mirt's), which
    ignores estimated parameters; the statistics are diagnostic (Chen & Thissen, 1997).
    **Not extended**: bifactor / two-tier models (after the bifactor PR), `jsi()`,
    `model_parallel_analysis()` and `dimensionality(fit=...)`, which keep
    `_require_unidimensional_normal`. mirt's JSI needs one factor, has no SE for Davidian
    curves (`"No standard error method currently supported"`), does not support mixtures, and
    for `multipleGroup` refits each group alone as a single-group $N(0,1)$ model while taking
    the slopes from the multiple-group fit, which is not the refit of the fitted model; there
    is no reference to validate an extension against. **Validation (V26, M7)**:
    `validation/r/m7_local_dependence_reference.R` (mirt 1.48), nine cases (two groups with one
    and two factors, EH, Davidian, mixture, two and three factors), with mirt's estimates put
    into a `FitResult` with every parameter fixed: $X^2$ / $G^2$ to $10^{-7}$ relative
    (observed $\le8\times10^{-9}$), $V$ / Q3 to $10^{-8}$ (observed $\le3\times10^{-15}$);
    details and mirt's differing defaults in VALIDATION.md.
12. **The `dimensionality()` ensemble (§16.8)**: one polychoric matrix (with `fit`, the data are
    first coerced to the fitted items) feeds question (A): `parallel_analysis()` (defaults),
    `velicer_map()` (power 4) and `empirical_kaiser()`; the key is split into one key for each
    simulation-based method. Question (B), only with `fit`: `model_parallel_analysis()` ($p\ge
    \alpha=0.05$), largest Q3\* $<0.2$ and `m2()` RMSEA $\le0.05$ (Maydeu-Olivares & Joe, 2014);
    an `m2()` `SpecificationError` (e.g. missing data) is reported as an unavailable row
    (`supports_unidimensionality=None`), not hidden. Consensus (A): mode (every value on a tie),
    median and number agreeing; (B): number of available methods supporting. No weights, and the
    two questions are never merged (§16.8). Thresholds are arguments with their sources in the
    docstring; the 0.2 rule for Q3\* is labelled as a rule of thumb. `DimensionalityResult.summary()`
    prints every method, its detail and both consensus lines. The module and the function share
    the name `dimensionality` (as `fit`), so `flexpyirt.dimensionality` is the function; tests
    reach the module with `importlib.import_module`. Checked in `tests/test_m5_ensemble.py` by
    recomputing each row with the individual functions and the same keys.
13. **DETECT (`detect()`, `exploratory_detect()`, D4 of §16.8, V27)**: moved to flexpyctt's design document ([DESIGN.md §4](https://github.com/takuizum/flexpyctt/blob/develop/docs/DESIGN.md)) on 2026-11-27, when
    flexpyctt got its own repository (§16.24).

14. **EFA and the Hull method (`efa()`, `hull()`, D5 of §16.8, V28)**: moved to flexpyctt's design document ([DESIGN.md §5](https://github.com/takuizum/flexpyctt/blob/develop/docs/DESIGN.md)) on 2026-11-27, when
    flexpyctt got its own repository (§16.24).

15. **Comparison data (`comparison_data()`, D5b of §16.8, V29; now in flexpyctt with `rng`
    instead of `key`, §16.18)**: moved to flexpyctt's design document ([DESIGN.md §6](https://github.com/takuizum/flexpyctt/blob/develop/docs/DESIGN.md)) on 2026-11-27, when
    flexpyctt got its own repository (§16.24).

16. **DIMTEST (`dimtest()`, D6 of §16.8, V30)**: moved to flexpyctt's design document ([DESIGN.md §7](https://github.com/takuizum/flexpyctt/blob/develop/docs/DESIGN.md)) on 2026-11-27, when
    flexpyctt got its own repository (§16.24).

17. **Jackknife slope index (`FitResult.jsi()`, V31)**: `_jsi.py`. **Definition** (Edwards, Houts
    & Cai, 2018, as mirt's `residuals(type = "JSI")`): the jackknife is over items, not
    respondents (an earlier version of item 11 said "subgroups"; corrected). For each item $j$ the
    model is re-estimated without item $j$ and $\mathrm{JSI}_{ji}=(\hat a_i-\hat a_i^{(-j)})/
    \mathrm{SE}(\hat a_i^{(-j)})$ for every other item $i$, the SE from the refit; the matrix is not
    symmetric, and mirt's `fold = TRUE` adds its transpose (the `folded` column of `pairs`). mirt
    gives no cutoff and neither does flexpyirt; the docstring says to look for values that stand
    out. **Removing an item = masking**: item $j$'s responses are set to missing (`y[:, j] = -1`,
    all-zero one-hot rows), so it drops out of $\ell$ while every array keeps its shape; the
    removed item index is a traced argument and one jit compilation serves every $j$ (§5). The
    parameters kept are the free ids used by any other row (other items and the latent
    distribution), so across-item equality constraints and priors carry over; item $j$'s own ids
    stay at their estimates and are ignored. Items without a free slope (Rasch, PCM, fixed
    slopes) give NaN columns. Single-group unidimensional `Normal` models only (mirt requires one
    factor); at least three items. **Methods**, all from the full estimates $\hat\eta$:
    `"refit"` (default): Newton–Raphson on $\ell_{(-j)}+\log\pi$ over the kept ids with step
    halving and a ridge when the information is not positive definite, until the largest step is
    below `tol` ($10^{-8}$; `ConvergenceWarning` after `max_iter`); the SE is from the observed
    information (`information_hessian`, equal to Oakes' at any point) of the last evaluation.
    Newton from a warm start converges in about five steps; EM would take tens. `"newton"`:
    `newton_steps` steps of the same iteration, the SE from the information of the last
    evaluation (the start for one step). `"one_step"` (the Julia sketch the owner proposed):
    $\hat\eta^{(-j)}\approx\hat\eta+V\nabla\ell_{(-j)}(\hat\eta)$ with the full model's $V$
    (`FitResult.vcov`) and the full model's SE in the denominator; the $J$ gradients come from one
    `vmap`, so it costs about $J$ E-steps. One EM step was rejected: it moves only the fraction
    $1-$(missing information) of the way (JSI shrunk by about a third in a pilot study).
    **Accuracy of the approximations** (largest absolute difference from the refit; 2PL / GRM
    with one locally dependent pair):

    | Data | $J$ | refit | `"newton"` 1 step | 2 steps | `"one_step"` |
    |---|---|---|---|---|---|
    | 2PL, $N=1000$ | 15 | 0.7 s | 0.012 (0.20 s) | 0.010 | 0.021 (0.02 s) |
    | 2PL, $N=2000$ | 30 | 4.6 s | 0.002 (1.2 s) | <0.001 | 0.002 (0.06 s) |
    | 2PL, $N=3000$ | 60 | 45 s | 0.001 (15 s) | <0.001 | <0.001 (0.2 s) |
    | GRM(4), $N=2000$ | 30 | 17 s | 0.002 (5.1 s) | <0.001 | 0.002 (0.06 s) |
    | LSAT7 2PL | 5 | | 2.0 | 0.88 | 1.3 |
    | Science GRM | 4 | | 2.7 | 2.9 | 2.5 |
    | GPCM(4), $N=800$ | 8 | | 0.11 | 0.45 | 0.39 |

    With few items removing one is not a small perturbation and the Taylor approximations fail
    (two steps can be worse than one before Newton's quadratic phase); with 15 or more items
    `"one_step"` is within 0.02 of the refit at a few hundredths of its cost. Below 10 items
    (`_JSI_APPROXIMATION_MIN_ITEMS`) the approximations warn and point to the refit.
    **Validation (V31)**: `validation/r/m5_jsi_reference.R` (mirt 1.46.1, TOL $=10^{-10}$ in the
    fits and the refits): LSAT7 2PL, Science GRM, a simulated 2PL with two dependent pairs and 5%
    MCAR, and a simulated GPCM with one dependent pair; the refit agrees to $10^{-5}$ (observed
    $\le1.2\times10^{-7}$). The tests also check the refit against `fit()` on the data without the
    item, the approximations against the refit on a 15-item data set (`"newton"` 1 step 0.03, 2
    steps 0.02, `"one_step"` 0.05) and the vmapped gradients against single ones.
    **Scope (decided 2026-11-26, #81)**: JSI is defined only for single-group unidimensional
    models (one slope per item; Edwards, Houts & Cai, 2018). Its multidimensional /
    multiple-group extension (including bifactor and two-tier models) and its use with non-Normal
    latent distributions have not been studied, and there is no reference implementation (mirt's
    `type = "JSI"` needs one factor; see also item 11 and §17.3), so it is not implemented:
    `jsi()` raises `SpecificationError` for multiple-group, multidimensional and non-`Normal`
    latent models, with a message saying why.
18. **Package split: `flexpyctt` and `flexpyequate` (decided 2026-11-25, issue #87)**: tools that need no fitted IRT
    model are released as separate, JAX-free distributions from this repository. flexpyirt keeps
    BA-EM estimation and everything that uses its result.

    > **Superseded in part (2026-11-27, §16.24).** The two packages now have their own
    > repositories and versions. The paragraphs on layout, the single version, tooling, the
    > documentation site and where tests and references are describe the state before that;
    > the rest still holds.

    | Distribution | Scope | Depends on |
    |---|---|---|
    | `flexpyirt` | estimation; tools that take a `FitResult` (`local_dependence()`, `jsi()`, `model_parallel_analysis()`, `link()`, IRT equating); the `dimensionality()` report | JAX, `flexpyctt` |
    | `flexpyctt` | model-free item and test analysis: `polychoric()`, `parallel_analysis()`, `velicer_map()`, `empirical_kaiser()`, `efa()`, `hull()`, `comparison_data()`, `detect()`, `exploratory_detect()`, `dimtest()`; observed-score DIF (`mantel_haenszel()`, `mantel()`, `generalized_mantel_haenszel()`, `logistic_dif()`, §16.20); classical item analysis (`score_responses()`, `item_analysis()`, `coefficient_alpha()`, `coefficient_omega()`, `distractor_analysis()`, §16.21) | NumPy, SciPy, pandas |
    | `flexpyequate` | equating of score distributions only: mean, linear and equipercentile equating, the anchor-test methods, log-linear presmoothing, kernel equating (its own design document: `packages/flexpyequate/docs/DESIGN.md`) | NumPy, SciPy, pandas |

    **Layout**: a uv workspace. flexpyirt stays at the repository root (`pyproject.toml`,
    `src/flexpyirt/`, `tests/`); the issue's `packages/flexpyirt/` is postponed, because moving
    the directory would conflict with every open branch. Members are `packages/*`:
    `packages/flexpyctt/` has its own `pyproject.toml`, `README.md` (the PyPI page, absolute
    links), `LICENSE`, `src/flexpyctt/`, `tests/` (with `tests/reference/`) and `validation/`.
    flexpyirt depends on flexpyctt (`[tool.uv.sources] flexpyctt = { workspace = true }`), so
    `pip install flexpyirt` still provides every tool of those two. `packages/flexpyequate/` has
    the same layout (plus `docs/DESIGN.md`; its R scripts are `validation/r/equate_*.R` at the
    root). **flexpyequate is independent**: it imports neither JAX, flexpyirt nor flexpyctt, and
    neither of them depends on it or re-exports it (`pip install flexpyirt` does not install it).
    The root lists it in the `dev` dependency group only, so that `uv sync` installs it for the
    tests; it is not in flexpyirt's sdist. Equating that needs item parameters stays in
    flexpyirt. **One version**: all three read the same
    `vX.Y.Z` tag through hatch-vcs (`raw-options.root = "../.."` in the members). The release
    workflow builds each with `uv build --package` and publishes flexpyctt before flexpyirt;
    flexpyequate has a PyPI job of its own that waits for neither.
    flexpyirt imports a few private helpers of flexpyctt (below), so the two are meant to be
    installed at the same version; the dependency carries no version bound yet (open point: pin
    `flexpyctt==<same version>` with a build hook).

    **flexpyctt never imports JAX**, and has no 64-bit requirement (NumPy is float64). A CI job
    installs it alone, asserts that `jax` is absent and runs its tests. A second job does the
    same for flexpyequate (`jax`, `flexpyirt` and `flexpyctt` absent).
    **Tooling**: ruff and mypy for flexpyirt and flexpyctt are configured in the root
    `pyproject.toml`. flexpyequate keeps its own `[tool.ruff]` and `[tool.mypy]` with the same
    rules (ruff picks them up for that directory when run from the root; mypy runs from
    `packages/flexpyequate/`), because its tests are a package named `tests`, like the root's,
    and one mypy run cannot hold two packages of that name. **Documentation site**: flexpyctt's
    tools are documented in the user guide and the API reference (flexpyirt re-exports them);
    flexpyequate has one page, `docs/equating.md`, into which `scripts/mkdocs_hooks.py` puts the
    package README (the PyPI page), so the text exists once.

    **Two polychoric implementations.** `flexpyctt.polychoric()` is a NumPy / SciPy
    implementation of the estimator of §16.9 (same definition, options, defaults, warnings and
    `PolychoricResult`); its algorithm is described in flexpyctt's design document
    ([DESIGN.md §2](https://github.com/takuizum/flexpyctt/blob/develop/docs/DESIGN.md)).

    `flexpyirt.polychoric()` stays the JAX version (`_polychoric.py`, `correlation.py`), public
    and unchanged in behaviour; it returns the same `PolychoricResult` class (defined in
    flexpyctt), so either result can be passed to `velicer_map()`, `efa()` etc. Every moved tool
    uses the NumPy version, as do `model_parallel_analysis()` and `dimensionality()`.
    **Validation**: the NumPy version passes V24 with the same tolerances (lavaan $10^{-6}$,
    thresholds $10^{-12}$, psych $10^{-3}$), its $\Phi_2$ agrees with Plackett's integral to
    $10^{-14}$, and a test in flexpyirt requires the two versions to agree to $10^{-9}$ on every
    V24 case, with equal flags.

    **Random numbers.** flexpyctt functions take `rng` (a `numpy.random.Generator` or an integer
    seed) where the JAX versions took `key`; `rng` is required where `key` was. The streams
    differ from the JAX ones, so results with reference data change within Monte Carlo error;
    the deterministic reference values (V24, V25, V27–V29) are unchanged. The functions that stay
    in flexpyirt keep `key`: `model_parallel_analysis()` simulates with it, and `dimensionality()`
    splits it into six keys as before and turns each into a generator for the flexpyctt call
    (`dimensionality._rng_from_key`: `numpy.random.default_rng` seeded with the key's data).

    **Errors and warnings.** flexpyctt defines `FlexpycttError`, `SpecificationError`,
    `FlexpycttWarning`, `ConvergenceWarning`, `HeywoodWarning` and `NotPositiveDefiniteWarning`
    (`flexpyctt.errors`). `flexpyirt.errors` re-exports the same class objects, and
    `FlexpyirtError` / `FlexpyirtWarning` are aliases of the flexpyctt base classes, so
    `except flexpyirt.errors.SpecificationError` (or `FlexpyirtError`) also catches what a
    flexpyctt function raises. `IdentificationError` and `PrecisionError` stay in flexpyirt.

    **Re-exports (decided: yes).** `flexpyirt` re-exports every moved function and result class
    (`flexpyirt.parallel_analysis is flexpyctt.parallel_analysis`), so code written against
    `develop` keeps its imports; the only API change is `key=` → `rng=`. The exception is
    `polychoric`: `flexpyirt.polychoric` is the JAX version. Documentation presents the moved
    tools under flexpyctt.

    **Where things are.** `flexpyctt.correlation` (`polychoric`, `PolychoricResult`,
    `smooth_correlation`), `flexpyctt._polychoric` (kernels), `flexpyctt.dimensionality` (the
    nine functions and their result classes), `flexpyctt._efa`, `_detect`, `_dimtest`,
    `_comparison_data` (moved unchanged). `flexpyirt.dimensionality` keeps `dimensionality()`,
    `model_parallel_analysis()`, `LocalDependenceResult`, `JSIResult`,
    `ModelParallelAnalysisResult`, `DimensionalityResult` and imports flexpyctt's private
    helpers `_coerce_ordinal`, `_observed_correlation`, `_eigenvalues` and
    `_descending_eigenvalues`. **Tests and references**: the tests of the moved tools and
    `v24`, `v25`, `v27`, `v28`, `v29` are in `packages/flexpyctt/tests/` (no JAX), their R
    scripts and the DIMTEST study in `packages/flexpyctt/validation/`. flexpyirt's tests keep
    the JAX polychoric tests (reading `v24` from the flexpyctt directory), the two-version
    agreement test, V26 and the ensemble tests.

19. **$M_2$ / $M_2^*$ and S-X2 for confirmatory multidimensional models (M6, #77, V39)**:
    `FitResult.m2()` (§16.3) and `FitResult.item_fit()` (§15.40) accept single-group models
    declared with `Model.with_factors()` ($D\in\{2,3\}$, product grid, §15.29–§15.30). Both
    statistics are integrals of products of item category probabilities over the latent density,
    so nothing in their definition depends on $D$: the node index $q$ runs over the
    $Q=n^D$ nodes $\boldsymbol\theta_q$ of the fitted product grid and the weights are the
    normalized multivariate-normal weights
    $w_q(\boldsymbol\rho)=\phi_D(\boldsymbol\theta_q;\mathbf 0,\mathbf R)/\sum_{q'}\phi_D(\boldsymbol\theta_{q'};\mathbf 0,\mathbf R)$
    of the fit (§15.30), with $P_{jk}(\boldsymbol\theta)$ from the same item kernels
    ($\boldsymbol a_j^\top\boldsymbol\theta$ in the linear predictor; unloaded slopes fixed at 0).
    **$M_2^*$.** With $m_{1,jq}=\sum_k kP_{jk}(\boldsymbol\theta_q)$ and
    $m_{2,jq}=\sum_k k^2P_{jk}(\boldsymbol\theta_q)$,
    $$\pi_j=\sum_q m_{1,jq}w_q,\qquad \pi_{ij}=\sum_q m_{1,iq}m_{1,jq}w_q\quad(i<j),$$
    and $\Xi_2$ is built from the same sums as in §16.3 (local independence holds given the
    whole vector $\boldsymbol\theta$, so $E[y_iy_j\mid\boldsymbol\theta]=m_{1,i}m_{1,j}$ for
    $i\ne j$ whether or not the two items load on the same factor). The Jacobian
    $\Delta_2=\partial\pi_2/\partial\eta^\top$ has, besides the item columns
    $$\frac{\partial\pi_j}{\partial\xi_j}=\sum_q\frac{\partial m_{1,jq}}{\partial\xi_j}w_q,\qquad
      \frac{\partial\pi_{ij}}{\partial\xi_i}=\sum_q\frac{\partial m_{1,iq}}{\partial\xi_i}m_{1,jq}w_q,$$
    one column per free factor correlation $\rho_{ab}$ ($a<b$):
    $$\frac{\partial\pi_{ij}}{\partial\rho_{ab}}=\sum_q m_{1,iq}m_{1,jq}\frac{\partial w_q}{\partial\rho_{ab}},\qquad
      \frac{\partial w_q}{\partial\rho_{ab}}=w_q\Big(g_{ab,q}-\sum_{q'}w_{q'}g_{ab,q'}\Big),\qquad
      g_{ab,q}=\big[\mathbf R^{-1}\boldsymbol\theta_q\boldsymbol\theta_q^\top\mathbf R^{-1}-\mathbf R^{-1}\big]_{ab}$$
    (and likewise for $\pi_j$). In the code all columns come from one `jax.jacfwd` of the
    margins with respect to $\eta$ (the latent parameters enter through `_latent_log_weights`),
    so no formula is written per parameter type; the expressions above are what the R reference
    recomputes independently. $df=J+\binom J2-q$ with $q$ = `n_params`, which includes the free
    correlations; RMSEA, its interval, SRMSR, and (dichotomous models) TLI / CFI against the
    independence model are unchanged, the null model having no latent structure. **Difference
    from mirt**: as for a free mean or variance (§16.3), mirt's `M2()` sets the `GroupPars`
    estimation flags to `FALSE` when it builds $\Delta_2$, so a free correlation has no column
    there although it is subtracted in $df$. flexpyirt keeps every free parameter in $\Delta_2$
    (Maydeu-Olivares & Joe, 2005, 2006); its $M_2$ is therefore slightly smaller than mirt's for
    a model with free correlations ($3\times10^{-7}$ to $7\times10^{-4}$ relative in V39). The
    private `_latent_in_delta=False` reproduces the value of mirt up to 1.48.5; mirt 1.49 includes the
    columns and agrees with the default. **Identification from the
    margins** is checked as before (rank of $\Delta_2$, $df>0$): for example a three-category
    GRM item has more free parameters than a small test has rows involving it, and a factor
    measured by a single item is not identified.
    **S-X2.** The summed score is the total over all items (not per factor), as in mirt. The
    Lord–Wingersky recursion is run at every node of the product grid,
    $$L_j(s\mid\boldsymbol\theta_q)=\sum_{k=0}^{K_j-1}L_{j-1}(s-k\mid\boldsymbol\theta_q)P_{jk}(\boldsymbol\theta_q),$$
    and the expected proportions integrate over all factors,
    $$E_j[s,k]=\frac{\sum_qP_{jk}(\boldsymbol\theta_q)L_{-j}(s-k\mid\boldsymbol\theta_q)w_q}{\sum_qL(s\mid\boldsymbol\theta_q)w_q}.$$
    `_itemfit.lord_wingersky` and `s_x2_expected_tables` take a list of `(Q, K_j)` arrays and a
    weight vector and never look at the node coordinates, so they are used unchanged with the
    flattened grid ($O(J^2SQ)$ work, about a second for $Q=15^3$ and nine items). Collapsing
    (`mirt:::collapseCells`) and $df_j$ = kept cells − rows − free parameters of item $j$ − free
    latent parameters (the free correlations; an item with a cross-loading has one more free
    slope) are as in §15.40. mirt's `itemfit(fit_stats = "S_X2")` does the same on
    `thetaComb(seq(-6, 6, length.out = quadpts), nfact)` with `mirt_dmvnorm` weights; its default
    `quadpts` (`select_quadpts(nfact)`: 31 for two factors, 15 for three) and limits are those of
    `mirt()` and of `Quadrature.default()`, but mirt's `itemfit()` and `M2()` do not read the
    grid of the fit, so a fit made with another `quadpts` or `theta_lim` must pass them again in
    R (flexpyirt always uses the grid of the fit).
    **Not supported** (each `SpecificationError`): bifactor and two-tier models (their
    reduced E-step has no joint grid; the statistics need the block structure of §17), and,
    for S-X2, multiple-group multidimensional models (not validated; $M_2$ handles them, §16.23).
    Unidimensional results are unchanged bit for bit (the same code path with $D=1$).
    **Validation (V39)**: mirt 1.48 on the four V14 models, see VALIDATION.md.
20. **Observed-score DIF in flexpyctt (`mantel_haenszel()`, `mantel()`,
    `generalized_mantel_haenszel()`, `logistic_dif()`, `DIFResult`; issue #102, V47)**: moved to flexpyctt's design document ([DESIGN.md §8](https://github.com/takuizum/flexpyctt/blob/develop/docs/DESIGN.md)) on 2026-11-27, when
    flexpyctt got its own repository (§16.24).

21. **Classical item analysis (flexpyctt, #101, V46)**: moved to flexpyctt's design document ([DESIGN.md §9](https://github.com/takuizum/flexpyctt/blob/develop/docs/DESIGN.md)) on 2026-11-27, when
    flexpyctt got its own repository (§16.24).

22. **DIF workflow: screening with anchor purification, Wald tests, effect sizes (#104, V49)**:
    post-fit orchestration in the Result layer (`dif.py`, `_dif.py`); only the refits run in
    `jit`. Scope: unidimensional multiple-group models (two or more groups, every item family,
    every latent family), MLE only (no priors), no sampling weights, no equality constraints
    across items in the specification. Each test is an omnibus test across all groups.
    - **Wald tests (`FitResult.dif(..., test="wald")`)**: for each tested item, with
      $\boldsymbol\eta$ the free parameters of the fit and $\mathbf V$ = `vcov`, the
      $r=\sum_p(m_p-1)$ contrasts $\eta_{p,u_1}-\eta_{p,u_k}$ ($k=2..m_p$) between the $m_p$
      distinct `free_id`s $u_k$ of parameter $p$ across groups form $\mathbf L$ and
      $W=(\mathbf L\boldsymbol\eta)^\top(\mathbf L\mathbf V\mathbf L^\top)^{-1}
      (\mathbf L\boldsymbol\eta)\sim\chi^2_r$ (Wald, 1943; Lord, 1980), as mirt's
      `DIF(Wald = TRUE)`. No refit; needs `se=` at fit time; only `scheme="add"` (the
      parameters must be free across groups). The contrasts are on flexpyirt's natural
      parameters, so for 3PL/4PL `g`/`u` (mirt tests them on the logit scale) the statistic
      differs from mirt's; 2PL, GRM, GPCM, Rasch and nominal parameters are the same as mirt's.
      The columns are `item`, `x2` (the statistic $W$), `df`, `p`, `adj_p`.
    - **`dif_screen(spec, data, *, group, items, anchor_items, strategy, test, params,
      p_adjust="BH", alpha=0.05, max_iter=10, method, quadrature, se, item_names)`** builds the
      models itself from `spec` (its `equal_across_groups()` calls are replaced): every
      parameter of an untested item (`anchor_items` and items not in `items`) and every
      parameter outside `params` is equal across groups; the `params` of a tested item are equal
      ("constrained") or free per group ("free") according to the state of the procedure. With
      $F$ the set of free tested items, the test of item $i$ in state $F$ compares
      $F\cup\{i\}$ with $F\setminus\{i\}$, i.e. item $i$ with every other item as in $F$:
      likelihood ratio $X^2=2(\ell_{F\cup\{i\}}-\ell_{F\setminus\{i\}})$,
      $df=k_{F\cup\{i\}}-k_{F\setminus\{i\}}$, or the Wald statistic of the fit of
      $F\cup\{i\}$. Fits are cached by $F$, and each refit starts at the estimates of the model
      of the current round. Each round adjusts the latest $p$ of every tested item over the
      tested items (`p_adjust`, default `"BH"` for screening) and flags $\tilde p<\alpha$.
      Strategies (Candell & Drasgow, 1988; Kopf, Zeileis & Strobl, 2015; mirt's `DIF()`
      schemes):
      - `"all_others"` (mirt `scheme = "drop"` from the fully invariant model): one round with
        $F=\varnothing$, each item tested with all others as anchors.
      - `"sequential_free"` (`"drop_sequential"`): round 1 as `"all_others"`; then, while the
        flags change and at most `max_iter` rounds, $F$ = flagged items and the unflagged items
        are retested against $F$ (flagged items keep their latest statistic).
      - `"sequential_constrain"` (`"add_sequential"`): needs at least one untested anchor item;
        round 1 tests every item with $F$ = all tested items (only the anchors constrained);
        then $F$ = flagged items and the flagged items are retested against $F$.
      The procedure has converged when a round reproduces the flags of the round before
      (round 1 is compared with the starting $F$); otherwise a `ConvergenceWarning` after
      `max_iter` rounds. mirt's `max_run = r` equals `max_iter = r - 1`.
      The result `DIFScreenResult` holds `table` (one row per tested item: `item`, `x2`, `df`,
      `p`, `adj_p`, `flagged`, `converged`), `flagged_items`, `anchor_items` (all items not
      flagged, in model order), `history` (one row per round and tested item: `round`, `item`,
      `retested`, `x2`, `df`, `p`, `adj_p`, `flagged`), `fit` (the final model, $F$ = flagged
      items, with `se=`), `n_rounds` and `converged`. For `"all_others"` the table is round 1;
      for the sequential strategies it is the test of every item against the final $F$ (each
      item against the purified anchors; for flagged items this is mirt's final output), with
      `adj_p` adjusted over the table; `flagged` is the decision of the procedure. A
      refit that does not converge is recorded in `converged` (no warning per refit).
    - **`dif_effect_sizes(result, *, data=None, group=None, focal=None, items=None,
      density="focal", item_names=None)`** (`result` a multiple-group `FitResult` or a
      `DIFScreenResult`): for each focal group $f$ (default every group after the first, the
      reference $r$) and item $j$, with expected item scores $E_{gj}(\theta)=\sum_kkP_{gjk}(\theta)$
      and $D_j(\theta)=E_{fj}(\theta)-E_{rj}(\theta)$ on the fitted grid $\theta_q$ with the
      normalized fitted latent weights $w_q$ of the focal (or, `density="reference"`, reference)
      group:
      $\text{signed}_j=\sum_qw_qD_j(\theta_q)$, $\text{unsigned}_j=\sum_qw_q|D_j(\theta_q)|$
      (Chalmers, 2018; mirt `DRF(DIF = TRUE, best_fitting = TRUE)` `sDIF` / `uDIF`). With
      `data`, also the expected-score standardized difference (Meade, 2010; mirt
      `empirical_ES()` `ESSD`) at the EAP scores $\hat\theta_i$ of the $n$ focal respondents:
      $\big(\overline{E_{f j}(\hat\theta)}-\overline{E_{r j}(\hat\theta)}\big)/
      \sqrt{(s^2_{f}+s^2_{r})/2}$ (sample variances, denominator $n-1$; the pooled SD of two
      samples of equal size), and the root mean squared deviation of each of the two groups
      $g$ (`rmsd_reference`, `rmsd_focal`): with the E-step expected counts $\bar r_{gjkq}$
      of the group, $\hat E_{gj}(\theta_q)=\sum_kk\bar r_{gjkq}/\sum_k\bar r_{gjkq}$ and
      $\mathrm{RMSD}_{gj}=\big(\sum_qw_{gq}(\hat E_{gj}(\theta_q)-E_{gj}(\theta_q))^2\big)^{1/2}$
      (expected-score form; for dichotomous items the category-1 RMSD of von Davier, 2005, and
      Köhler, Robitzsch & Hartig, 2020; mirt `RMSD_DIF(probfun = FALSE)`). The RMSD measures
      how well each group's parameters fit that group, so it detects DIF for items whose
      parameters are equal across groups (an invariant or partially invariant fit). One more
      row per focal group (`level="test"`, `item="test"`) sums $D_j$ over `items`
      (signed / unsigned DTF, mirt `DRF(DIF = FALSE)`; the expected test score standardized
      difference, mirt `ETSSD`; RMSD NaN). Columns: `group`, `level`, `item`,
      `signed_difference`, `unsigned_difference` and, with `data`,
      `expected_score_standardized_difference`, `rmsd_reference`, `rmsd_focal`. Signs are focal
      minus reference (mirt's). Not in scope: mirt's default DRF density (the posterior counts
      of the data), DRF's sampling-based tests and intervals, pairwise comparisons of focal
      groups, multidimensional models.
23. **$M_2$ / $M_2^*$ for multiple groups, missing data and MAP fits (M6, #76, V42)**:
    `FitResult.m2(data, *, group=None, item_names=None, ci=0.90)` extends §16.3 / §16.19 to
    multiple-group models (unidimensional or confirmatory multidimensional, `Normal` latent
    distributions), to responses with missing values, and to fits with priors. All three rest on
    one property of the statistic: with $\Delta_c$ an orthonormal basis of
    $\operatorname{col}(\Delta)^\perp$, $\Delta_c^\top\{\hat p-\pi(\hat\eta)\}
    =\Delta_c^\top\{\hat p-\pi(\eta_0)\}+O_p(N^{-1})$ for **any** $\sqrt N$-consistent
    $\hat\eta$, so the null distribution depends only on the asymptotic covariance of the sample
    margins $\hat p$, never on that of $\hat\eta$ (Maydeu-Olivares & Joe, 2005, 2006).
    **What mirt 1.46.1 does** (read from the source of `M2()`; mirt 1.49 agrees with the statistic above, V42): (i) on a `MultipleGroupClass` it
    computes margins, $\Xi_2$ and $\Delta$ per group, stacks the residuals
    $\sqrt{N_g}(\hat p_g-\pi_g)$, makes $\Xi$ and $\Delta$ block-diagonal over groups, sums the
    columns of parameters constrained equal across groups, and uses $df=G\,s-q$ and
    RMSEA with the total $N$; SRMSR is reported per group; (ii) the `impute` argument of earlier
    versions is gone (`impute <- 0` in the body): with missing values every margin is the mean
    over the respondents who answered the item (pair), $N_a$ of them, and the statistic is
    $\sum_{a,b}(N_a/\sqrt{N})\,d_a\,C_{ab}\,(N_b/\sqrt N)\,d_b$ with $d=\hat p-\pi$ and $C$ the
    complete-data $C_2$ (the `N.ratio` rescaling), which is not the inverse covariance of these
    residuals; (iii) priors are ignored: the statistic is evaluated at the MAP estimates with
    every free parameter counted in $df$.
    **Multiple groups.** With $N=\sum_gN_g$ and $\rho_g=N_g/N$, the stacked residual
    $r=(\sqrt{N_g}\{\hat p_g-\pi_g(\hat\eta)\})_g$ has
    $r\approx(\sqrt{N_g}\{\hat p_g-\pi_g(\eta_0)\})_g-\Delta^\ast\sqrt N(\hat\eta-\eta_0)$ with
    $\Delta^\ast=(\sqrt{\rho_g}\,\Delta_g)_g$, the rows of group $g$ scaled by $\sqrt{\rho_g}$,
    and covariance $\Gamma=\operatorname{blockdiag}(\Gamma_g)$ (groups independent). flexpyirt
    computes
    $$M_2=r^\top\Delta_c^\ast(\Delta_c^{\ast\top}\Gamma\Delta_c^\ast)^{-1}\Delta_c^{\ast\top}r,\qquad
      df=G\,s-q,$$
    with $\Delta_c^\ast$ the complement of $\operatorname{col}(\Delta^\ast)$ and the columns of
    $\Delta=\partial(\pi_1,\dots,\pi_G)/\partial\eta^\top$ from one `jax.jacfwd` over the shared
    free vector (a parameter equal across groups is one column, as for §16.1). This equals the
    usual form $N e^\top\Delta_c(\Delta_c^\top\Gamma_N\Delta_c)^{-1}\Delta_c^\top e$ with
    $\Gamma_N=\operatorname{blockdiag}(\Xi_g/\rho_g)$. The row scaling changes the column space
    only for a column shared by groups of different sizes: mirt omits it, so its value differs
    from flexpyirt's when parameters are equal across groups of unequal size (and, as in §16.3,
    when the latent mean / variance / correlation of a group is free, since mirt drops those
    columns). The private `_mirt_convention=True` of `_m2.m2_statistic` reproduces mirt's
    $\Delta$ (unscaled rows; no latent columns is `_latent_in_delta=False`) and its missing-data
    weighting, for validation only. RMSEA uses the total $N$; `srmsr` is reported per group (`srmsr_<group>` columns, as
    mirt's `SRMSR.<group>`); the independence model for TLI / CFI has its own intercepts in every
    group (mirt's `computeNullModel(group =)`), so $df_{\text{null}}=G\binom J2$ and, for complete
    data, $M_{2,\text{null}}=\sum_gN_g\sum_{i<j}r_{g,ij}^2$.
    **Missing data: pairwise-available margins with their exact covariance under MCAR.** With
    $o_{na}=1$ when respondent $n$ answered every item of margin $a$ (an item or a pair),
    $N_a=\sum_no_{na}$, $\hat p_a=N_a^{-1}\sum_no_{na}y_{na}$ and
    $N_{ab}=\sum_no_{na}o_{nb}$ (respondents who answered every item of $a\cup b$; the matrix
    $O^\top O$). If the responses are independent of the missingness pattern (MCAR), then
    conditionally on the patterns $\hat p$ is unbiased for $\pi$ and
    $$\operatorname{Cov}(\hat p_a,\hat p_b)=\frac{N_{ab}}{N_aN_b}\,\Xi_{ab},\qquad
      \Gamma_{ab}=N\,\frac{N_{ab}}{N_aN_b}\,\Xi_{ab}$$
    for $\sqrt N(\hat p-\pi)$, exactly (each respondent contributes $\Xi_{ab}$ to the
    covariance of the two sums when it observes both margins). The FIML estimate $\hat\eta$ is
    consistent under MAR $\supseteq$ MCAR, so by the property above
    $M_2=N e^\top\Delta_c(\Delta_c^\top\Gamma\Delta_c)^{-1}\Delta_c^\top e$ is asymptotically
    $\chi^2_{s-q}$ under MCAR; with complete data $N_{ab}=N_a=N$ and §16.3 is recovered. Under
    MAR that is not MCAR the available-case margins are biased for $\pi$ and the statistic has
    no reference distribution; this is documented, not detected. Alternatives considered: the
    multiple imputation of earlier mirt versions (imputed $\theta$ and responses, statistics
    averaged over draws) has no $\chi^2$ reference for the averaged statistic and adds Monte
    Carlo error; mirt 1.46.1's `N.ratio` weighting above is not the inverse covariance of the
    residuals; model-based expected margins (replacing missing responses by their conditional
    expectations) leave the covariance of the resulting $\hat p$ dependent on $\hat\eta$. A margin
    nobody observed ($N_a=0$, e.g. two items never given together in a booklet design) has no
    estimate, and `m2()` raises `SpecificationError` naming the pair: limited-information fit
    on second-order margins is not defined for such designs. SRMSR follows mirt: the
    pairwise-available covariance $\sum_no_{n,ij}y_{ni}y_{nj}/N_{ij}-\hat p_i\hat p_j$ (with
    $\hat p_i$ the item's available-case mean) converted to a correlation. The null model is
    the independence model with intercepts at the available-case means (its FIML estimate),
    and its $M_2$ uses the same $\Gamma$ (closed form no longer applies). RMSEA uses the number
    of rows $N$.
    **MAP fits.** Priors leave $\hat\eta$ $\sqrt N$-consistent (the log-prior is $O(1)$ against an
    $O(N)$ log-likelihood), so by the property above $M_2$ keeps its $\chi^2_{s-q}$ reference;
    flexpyirt evaluates it at the MAP estimates with $q=$ `n_params` (every free parameter,
    whether or not it has a prior), exactly what mirt does. In finite samples a strong prior
    that keeps a weakly identified parameter (for example a 3PL lower asymptote) near its prior
    mean removes less than one degree of freedom, so the test is then conservative; and a
    parameter identified only by its prior makes $\Delta$ rank-deficient, which gives the
    `NaN` + warning of §16.3. The docstring says both.
    **Still not supported** (`SpecificationError`): `EmpiricalHistogram` and `NormalMixture`
    latent distributions, multiple-group `DavidianCurve` models, bifactor / two-tier models,
    weighted fits (§17.4).
    **Validation (V42)**: mirt 1.46.1 `M2()` at mirt's estimates for two-group 2PL with unequal
    groups and anchor items, two-group GRM, two-group two-factor 2PL, single-group and
    two-group 2PL with MCAR missing values, and 2PL MAP fits; `_mirt_convention=True`
    reproduces mirt's raw output, and the default is compared with an independent R computation
    of the formulas above (see VALIDATION.md).

24. **One repository per package (decided 2026-11-27; replaces the layout, versioning and release
    parts of §16.18)**: flexpyctt and flexpyequate move out of this repository into
    `takuizum/flexpyctt` and `takuizum/flexpyequate` (history of `packages/<name>/` kept). The
    scope of each package, the two polychoric implementations, `rng`, the shared error classes
    and the re-exports of §16.18 are unchanged.

    **Why.** With one tag for three distributions, every release gave all three a new version
    whether they changed or not, none could be released on its own, and flexpyequate (which
    shares no code with the other two) lived in a repository named after another package. The
    cost of splitting is that a change spanning flexpyctt and flexpyirt takes two steps; it is
    accepted because such changes are rare now that the tools have moved.

    **Versions.** Each repository tags its own `vX.Y.Z` (hatch-vcs); flexpyctt and flexpyequate
    start at 0.1.0. The versions are unrelated: nothing requires flexpyirt 0.3 to go with
    flexpyctt 0.3.

    **The dependency.** flexpyirt requires a range, `flexpyctt>=0.X,<0.(X+1)` (now
    `>=0.1,<0.2`), not an exact version: an exact pin would force a flexpyirt release for every
    flexpyctt bug fix and would conflict with a user's own requirement on flexpyctt. Before 1.0
    the minor version of flexpyctt is the unit of compatibility:
    - a flexpyctt patch release (`0.x.Y`) keeps the public API, and also the four private helpers
      that `flexpyirt.dimensionality` imports (`_coerce_ordinal`, `_observed_correlation`,
      `_eigenvalues`, `_descending_eigenvalues`); a test in flexpyctt checks their signatures.
      This closes the open point of §16.18 (pinning the same version with a build hook);
    - a flexpyctt minor release may change them. flexpyirt then raises the range in a PR of its
      own, and its CI is the check that the two fit;
    - `tests/test_packaging.py` checks that the range has a lower bound and stays inside one
      minor version, and that flexpyctt is not taken from a workspace or a local path.

    **Re-exports.** `flexpyirt/__init__.py` lists the re-exported names explicitly, so a name
    added in a flexpyctt patch release does not appear in flexpyirt until it is added here.
    `tests/test_m5_ensemble.py` fails when flexpyctt exports a name that flexpyirt does not
    re-export, which is the reminder to add it.

    **Order of work for a change in both.** Change flexpyctt in its repository and release it;
    then change flexpyirt (and raise the range if the minor version went up). A flexpyirt release
    needs a flexpyctt version inside the range on PyPI: the `publish` job installs the built
    wheel with flexpyctt from PyPI.

    **Reference values.** flexpyirt's tests use two of flexpyctt's reference files (V24 for the
    JAX polychoric tests and the two-version agreement test, V27 for one ensemble test). They are
    copied unchanged to `tests/reference/flexpyctt/v24_polychoric.json` and `v27_detect.json`; the scripts
    that write them are in flexpyctt's `validation/r/`. Copy them again when they are regenerated
    there. In this document and in VALIDATION.md, a path that starts with `flexpyctt/` is a path
    in the flexpyctt repository.

    **Documents.** The design notes of flexpyctt's tools (§16.10, §16.13–§16.16, §16.20, §16.21,
    the NumPy polychoric algorithm of §16.18) and the notes on their validation cases moved to
    flexpyctt's [docs/DESIGN.md](https://github.com/takuizum/flexpyctt/blob/develop/docs/DESIGN.md); the items keep their numbers here and point
    there. What stays: the plan (§16.8), the polychoric estimator and its JAX implementation
    (§16.9), the tools that need a fitted model (§16.11, §16.12, §16.17) and the two decisions on
    packaging (§16.18, this item). flexpyequate has its own design document in its repository. On
    the documentation site flexpyctt's tools stay in the user guide and the API reference
    (flexpyirt re-exports them); the page for flexpyequate is removed, and the home page links to
    its repository.

    **CI and release here.** No workspace: `uv build` builds flexpyirt only, the release workflow
    has one `pypi` job, and the CI jobs that tested the other two without JAX moved to their
    repositories. flexpyequate stays in the `dev` dependency group (`flexpyequate>=0.1,<0.2`,
    from PyPI), because `tests/test_equating.py` compares the equipercentile kernel with it;
    it is not a runtime dependency.

25. **Benchmarks live in flexpyirt-tutorials; design studies in `studies/` (decided 2026-12-13)**:
    the comparisons of speed with other software and across devices move out of this repository
    into [flexpyirt-tutorials](https://github.com/takuizum/flexpyirt-tutorials).

    **What moved.** The benchmark scripts (`benchmarks/data.py`, `run_flexpyirt.py`,
    `run_mirt.R`, `report.py`, `run_batched.py`, `libraries/`, `mhrm.py`, `mhrm_mirt.R`,
    `colab/`) are replaced there by four notebooks, in English and Japanese, that run on Google
    Colab: `perf_cpu` (CPU, against R mirt, with many groups and batched fits), `perf_gpu` (a GPU
    against the CPU of the same machine), `perf_libraries` (other IRT libraries) and `perf_mhrm`
    (MH-RM against mirt). The recorded results (`benchmarks/results/`) moved unchanged; the
    performance and comparison pages of the documentation site link to them there.

    **Why.** The benchmarks need no access to the internals, are run by users as well as by
    developers (most usefully on a rented GPU), and brought R packages and other Python IRT
    libraries into this repository's instructions. As notebooks they install flexpyirt from PyPI
    like the tutorials, so they measure what users get; the cost is that a benchmark of an
    unreleased change runs there against a development install
    (`uv run --with "flexpyirt @ git+...@<branch>"`).

    **What stays.** Scripts that support a decision recorded in this document and reach into
    private modules or the test fixtures: `studies/sparse_grid.py`, `sparse_grid_study.py` and
    `sparse_grid_mirt.R` (§12), `studies/emm_3pl.py` (§15.49, results in `studies/results/`),
    `studies/adaptive_qmc_study.py` (§41.11) and `studies/gibbs_mixing.py` (§43). They are not
    part of the package; `tests/test_sparse_grid.py` keeps the sparse-grid generator in line with
    R `SparseGrid`. How to run on a GPU is documented on the performance page of the site.

    **Older items.** Measurements in this document that name `benchmarks/run_flexpyirt.py` or
    `benchmarks/run_batched.py` were made with the scripts as they were at the time; the last
    commit that has them is `bc3862e` on `develop`.
26. **DIF tests change whole equality classes (#288)**: a `free_id` is an equality class, and
    `_dif.set_shared` used to relabel only the tested rows. If the model ties a tested row to a
    row outside them (`equal_across_items`, or a table edited by hand), that relabelling removed
    the tie, and the two models of the likelihood-ratio test were not nested. The audit's case:
    Rasch items $i,j$ in groups A, B, C, $j$ fixed in A and B and $j_C$ tied to $i_C$;
    `scheme="add"` on $i$ gave a two-parameter "null" with $j_C$ free (LR 10.43617, 1 df).
    - **`add`.** For each parameter, the classes of the tested rows are merged. Equality is
      transitive, so the null of the example is $i_A=i_B=i_C=j_C$: one parameter, LR 14.429285
      on 2 df ($p=0.000736$; log-likelihoods −33.71966636 and −40.93430897, as in the audit's R
      calculations and an explicit fit of the null).
    - **`drop`.** Each class of a tested row is split by group: the rows of one group stay tied
      (an equality between items inside a group is kept), and no equality across groups is
      left in the class. This is the mirror of `add`: from the one-parameter model of the
      example it gives back the three-parameter model. Its consequence: if items are tied to
      each other inside every group, freeing one of them across groups frees all of them.
    - **Bounds.** Rows that `add` merges must have the same bounds; otherwise
      `SpecificationError` (no silent intersection: the compile step refuses a class with
      different bounds anyway, §16.1). Priors do not arise (`dif()` refuses MAP fits).
    - **df and criteria** come from the parameter counts of the two fits, so they follow.
    - **Wald.** `wald_statistic` builds contrasts between the distinct classes of the tested
      rows, which is the same hypothesis (2 df in the example); unchanged.
    - **`dif_screen()`** builds its own fully invariant table without cross-item equalities, so
      its results are unchanged. Ordinary anchor designs (an item tied to itself across groups
      only) are unchanged too.

## 17. Implementation decisions (M7)

1. **Bifactor models with Gibbons–Hedeker dimension reduction (`Model.with_bifactor`, V32)**:
   **Specification.** `Model.with_bifactor(*, specific, general="general")` declares one general
   factor on which every item loads and $S\ge1$ specific factors (`specific: Mapping[str,
   ItemSelector]`); each item loads on at most one specific factor, items listed under none load
   on the general factor only, and every specific factor needs at least two items (a one-item
   specific slope is not identified). The model reuses the confirmatory representation of §15.29:
   `factors = ((general, all items), (s_1, items), …)`, $D=1+S$ slopes `a1..aD` with `a1` general
   and unloaded slopes fixed at 0, matching the column order of mirt's `bfactor()`; a new field
   `Model.bifactor = True` selects the reduced E-step. Factors are orthogonal: the latent rows are
   `mean_1..D` (fixed 0) and `var_1..D` (fixed 1) with no `cor_ij` rows
   (`Model.latent_parameter_names()`). Item kernels accept up to `MAX_KERNEL_FACTORS = 32`
   dimensions (product grids stay limited to 3 by `with_factors()` and `Quadrature.grid()`).
   Not supported yet, each with `SpecificationError`: multiple groups, `with_latent()`, combining
   with `with_factors()`, Rasch / PCM items (the general and specific variances would have to be
   free) and free latent parameters in an edited table. Two-tier models (correlated primary
   factors) are item 2 below.
   **Likelihood** (Gibbons & Hedeker, 1992; Cai, 2010). Item $j$ depends on
   $(\theta_0,\theta_{s(j)})$ only, and the factors are independent, so with one-dimensional
   grids $\{\theta_g\}_{g=1}^{n}$ (general) and $\{\theta_t\}_{t=1}^{n}$ (each specific),
   $$L_p=\sum_g w^{(0)}_g\,\prod_{s=1}^{S}\Big[\sum_t w^{(s)}_t\prod_{j\in s}P_j(y_{pj}\mid\theta_g,\theta_t)\Big]
   \prod_{j\in s_\varnothing}P_j(y_{pj}\mid\theta_g),$$
   where $s_\varnothing$ is the set of general-only items and
   $w^{(m)}=\mathrm{softmax}(b+\log\phi(\cdot;\mu_m,\sigma^2_m))$ is the factor's normalized
   one-dimensional weight (§4.4, §15.44). The cost is $O(S\,n^2)$ per pattern instead of
   $O(n^{1+S})$. **Implementation.** General-only items are put in an extra block
   $s_\varnothing$ whose "specific" weights are uniform, so every block is handled alike (their
   log-probabilities do not depend on $\theta_t$, so the inner sum is exact). Block $s$ has an
   embedded node set of shape $(n^2, D)$ — column 0 is $\theta_g$, column $s$ is $\theta_t$, the
   rest 0 — so the existing kernels evaluate $P_j$ unchanged (the slopes on other specific factors
   are fixed at 0). With $\ell^{(s)}_{pgt}=\sum_{j\in s}\log P_j$,
   $L^{(s)}_{pg}=\operatorname{logsumexp}_t(\ell^{(s)}_{pgt}+\log w^{(s)}_t)$ and
   $\lambda_{pg}=\log w^{(0)}_g+\sum_s L^{(s)}_{pg}$, the marginal log-likelihood is
   $\sum_pc_p\operatorname{logsumexp}_g\lambda_{pg}$ and the posterior of block $s$ is
   $h^{(s)}_{pgt}=\exp(\lambda_{pg}-\log L_p)\exp(\ell^{(s)}_{pgt}+\log w^{(s)}_t-L^{(s)}_{pg})$.
   The expected counts of item $j$ are on its block's $(n^2)$ grid,
   $\bar r_{jkgt}=\sum_pc_ph^{(s(j))}_{pgt}\mathbf 1[y_{pj}=k]$, so the per-item Newton M-step
   (§4.3), across-item equalities (§16.1) and priors are unchanged apart from taking the item's
   block nodes; $\bar n$ stores the general marginal and each block's specific marginal
   $(G, 1+B, n)$ for a later latent M-step. `CompiledProblem.reduction` (a `BifactorBlock`:
   block nodes, the 1-D nodes and base weights, and each family's block index) switches the
   Core functions; `CompiledProblem.nodes` holds the general grid embedded in $D$ columns.
   **Standard errors.** `"hessian"` differentiates the reduced marginal log-likelihood
   (chunked forward-over-reverse, §15.20). `"oakes"` uses Oakes' identity in the form
   $I(\hat\eta)=-\,\mathrm d F(\eta)/\mathrm d\eta$ with
   $F(\eta)=\nabla_\eta Q_{\mathrm{post}}(\eta\mid\eta')\big|_{\eta'=\eta}$ (the complete-data
   gradient with the E-step weights computed at the same point; differentiating it in both
   arguments gives exactly the two Oakes terms), by chunked forward-mode autodiff through the
   reduced E-step. The structured cross term of §15.20 assumes one joint posterior over all
   nodes and is not used. **Scoring.** EAP is exact on the factorized posterior:
   $\hat\theta_{p0}=\sum_g\theta_g h_{pg}$ and
   $\hat\theta_{ps}=\sum_{g,t}\theta_t h^{(s)}_{pgt}$ (posterior SDs likewise). MAP, ML, WLE and
   PV, item fit, $M_2$, local dependence, JSI, DIF and linking raise `SpecificationError` for
   bifactor models (they are multidimensional). **Quadrature.** One `Quadrature` gives the
   one-dimensional grid for every factor; the default is mirt's
   `select_quadpts(2) = 31` points on $[-6, 6]$ (mirt's `bfactor()` uses
   `select_quadpts(nfact - nspec + 1)`). **JSON** (schema version 5): the model stores
   `"bifactor": true|false`; versions 1–4 must not contain it and load as `false`. On load a
   bifactor structure is rebuilt through `with_bifactor()`.

2. **Two-tier models (`Model.with_two_tier`, V33)** (Cai, 2010):
   **Specification.** `Model.with_two_tier(*, primary, specific, correlated=True)` declares
   $P\in\{1,2\}$ primary factors and $S\ge1$ specific factors (both `Mapping[str, ItemSelector]`).
   Every item loads on at least one primary factor (cross-loadings among primary factors are
   allowed) and on at most one specific factor; every specific factor needs at least two items.
   Factors are ordered primary first: slopes `a1..aP` are primary and `a(P+1)..aD` specific
   ($D=P+S$), the column order of mirt's `bfactor(data, model, model2 = )`. Primary factors may
   correlate with each other (`correlated=True` frees `cor_ij`, $i<j\le P$); specific factors are
   orthogonal to everything. The latent rows are `mean_1..D` (fixed 0), `var_1..D` (fixed 1) and
   `cor_ij` for primary pairs only. `Model.n_primary_factors = P` marks the structure (0 for every
   other model); a bifactor model is the case $P=1$ with the primary factor on every item, and
   both share the reduced Core path (`Model.is_reduced`, `Model.n_primary`). $P=3$ would need a
   four-dimensional grid per block and is rejected, in line with the three-dimension limit of
   product grids (§4.9). Not supported, each with `SpecificationError`: as for bifactor models
   (multiple groups, `with_latent()`, Rasch / PCM items, free means or variances), and combining
   with `with_factors()` / `with_bifactor()`.
   **Likelihood.** With the primary product grid $\{\boldsymbol\theta_g\}_{g=1}^{n^P}$ and its
   normalized multivariate-normal weights $w^{(0)}_g(\boldsymbol\rho)$ (§15.30),
   $$L_p=\sum_g w^{(0)}_g\,\prod_{s=1}^{S}\Big[\sum_t w^{(s)}_t\prod_{j\in s}P_j(y_{pj}\mid\boldsymbol\theta_g,\theta_t)\Big]
   \prod_{j\in s_\varnothing}P_j(y_{pj}\mid\boldsymbol\theta_g),$$
   which is §17.1 with the general node replaced by the primary node: cost $O(S\,n^{P+1})$ per
   pattern instead of $O(n^{P+S})$. **Implementation.** `BifactorBlock` is generalized: it holds
   the primary grid `(Q_p, P)` ($Q_p=n^P$) with its base weights, block nodes of shape
   $(B, Q_p n, D)$ (columns $0..P-1$ the primary node, column $P+b$ the specific node, primary
   index major) and the static `n_primary`. All formulas of §17.1 hold with $g$ running over the
   $Q_p$ primary nodes. $\bar n$ is stored flat, `(G, Q_p + B n)`: the primary marginal followed
   by each block's specific marginal. **Latent M-step.** The latent part of $Q$ is
   $Q^{\text{lat}}=\sum_g\bar n^{(0)}_g\log w^{(0)}_g(\boldsymbol\rho)+\sum_{s,t}\bar n^{(s)}_t\log w^{(s)}_t$;
   only the first term depends on the free correlations, and it is maximized by the masked Newton
   of §4.4 over the primary multivariate-normal parameters (exact for the discretized likelihood,
   so EM stays monotone; a non-positive-definite candidate gives NaN and is rejected by the line
   search). Bifactor models have no free latent parameter and skip it as before.
   **Identification.** The rules of §15.31 apply to the primary factors (a free correlation needs
   fixed slopes; the zero slopes of the factor structure count). **Standard errors, scoring.**
   As §17.1: Hessian of the reduced log-likelihood, Oakes as the total derivative through the
   E-step (now including the correlation), EAP from the factorized posterior with the primary
   means taken on the primary grid. **Quadrature.** `Quadrature.default(P+1)` points per
   dimension: 31 for $P=1$, 15 for $P=2$ (mirt's `select_quadpts(nfact - nspec + 1)`).
   **JSON** (schema version 6): the model stores `"n_primary_factors"` (0 unless two-tier);
   versions 1–5 must not contain it. On load a two-tier structure is rebuilt through
   `with_two_tier()`.
3. **Local dependence for bifactor and two-tier models (`FitResult.local_dependence`, V38,
   issue #81)**: the statistics of §16.11 on the reduced grids of items 1–2, without the
   $n^{P+S}$ product grid. Notation as above: primary nodes $\boldsymbol\theta_g$ with weights
   $w^{(0)}_g$ ($g=1..Q_p$, $Q_p=n^P$), specific nodes $\theta_t$ with weights $w^{(s)}_t$,
   $s(j)$ the specific factor of item $j$ ($\varnothing$ when it has none) and
   $P_{ja}(\boldsymbol\theta_g,\theta_t)$ its category probabilities on its block grid.
   **Expected tables.** Integrating the specific factor out of one item gives its trace given
   the primary factors,
   $$\bar P_{ja}(\boldsymbol\theta_g)=\sum_t w^{(s(j))}_t\,P_{ja}(\boldsymbol\theta_g,\theta_t)$$
   ($\bar P_{ja}=P_{ja}$ when $s(j)=\varnothing$; the uniform weights of that block give the same
   value). Because the specific factors are independent of each other and of the primary
   factors, the model-implied table of a pair answered by $n_{ij}$ respondents is
   $$E_{ab}=n_{ij}\sum_g w^{(0)}_g\sum_t w^{(s)}_t\,P_{ia}(\boldsymbol\theta_g,\theta_t)
   P_{jb}(\boldsymbol\theta_g,\theta_t)\qquad s(i)=s(j)=s,$$
   $$E_{ab}=n_{ij}\sum_g w^{(0)}_g\,\bar P_{ia}(\boldsymbol\theta_g)\,\bar P_{jb}(\boldsymbol\theta_g)
   \qquad s(i)\ne s(j)\ \text{or}\ s(i)=s(j)=\varnothing .$$
   Both are exact rearrangements of the sum over the full product grid with weights
   $w^{(0)}_g\prod_s w^{(s)}_{t_s}$ (every factor that neither item loads on sums to 1), so they
   equal mirt's `residuals(type = "LD")`, which builds that grid (`thetaComb(theta, nfact)`),
   when the one-dimensional grid is the same. Cost: $O(Q_p n K_iK_j)$ per pair instead of
   $O(n^{P+S}K_iK_j)$. $X^2$, $G^2$, $df=(K_i-1)(K_j-1)$, the $p$-values and the signed
   Cramér's $V$ follow from $O_{ab}$ and $E_{ab}$ as in §16.11.
   **Q3.** $d_{ij}=x_{ij}-E(X_j\mid\hat{\boldsymbol\theta}_i)$ at the vector EAP of all $D=P+S$
   factors from the factorized posterior (`_bifactor_eap`); the kernels are evaluated at the
   `(N, D)` scores with the reduction switched off (`CompiledProblem.reduction = None`, so
   `_family_nodes` returns the scores). Q3\* as in §16.11.
   **Implementation.** `_local_dependence.ld_pairs` is split: `ld_pairs_from_tables(y,
   pair_probabilities)` computes the statistics from a function returning the $K_i\times K_j$
   joint probabilities of a pair, `ld_pairs` (shared grid) and `reduced_pair_probabilities`
   (the two formulas above, from the traces on the block grids `(Q_p, n, K_j)`, the weights of
   `_bifactor_log_weights` and each item's block) supply that function. Bifactor and two-tier
   models are single-group (items 1–2), so there is no group loop here beyond the existing one.
   **Interpretation.** A pair within a specific factor is tested for dependence *beyond* that
   factor; a testlet left out of `specific` shows up as large positive $V$ within it (unit-tested on simulated data).
   **Validation (V38).** mirt's estimates of a bifactor 2PL (with general-only items and
   missing data), a bifactor GRM and a two-tier 2PL (`bfactor(model2 = )`) are put into a
   `FitResult` with every parameter fixed and compared with `residuals(type = "LD" / "LDG2" /
   "Q3")` (Q3 with `Theta = fscores(m, quadpts = <the fit's>)`, because `fscores()` otherwise
   uses its own grid); a unit test compares the factorized tables with the brute-force product
   grid. **Not extended.** `jsi()` keeps raising `SpecificationError` for these models: the
   statistic is defined for one slope per item (Edwards, Houts & Cai, 2018), an item here has a
   primary and a specific slope, and mirt's `type = "JSI"` requires one factor, so both the
   definition and a reference are missing.

4. **Sampling (survey) weights (`fit(..., weights=...)`, V34)**: with a weight $w_i\ge0$ for every
   respondent, `fit()` maximizes the weighted marginal log-likelihood (pseudo-likelihood; Skinner,
   1989; mirt's `survey.weights`)
   $$\ell_w(\eta)=\sum_i w_i\log L_i(\eta)=\sum_p c_p\log L_p(\eta),\qquad c_p=\sum_{i:\,y_i=p}w_i,$$
   plus the log prior for a MAP fit. This is the likelihood of §4.2 with the pattern frequency
   $c_p$ replaced by the sum of the weights of the rows with pattern $p$ (within a group), so the
   Core is unchanged: the E-step, the item and latent M-steps, SQUAREM, multiple groups, FIPC,
   every latent distribution and both information matrices already work on real-valued
   `CompiledProblem.counts`. Only the Compile layer changes (`coerce_weights`,
   `compress_patterns(..., weights)` summing with `np.bincount`).
   - **Argument**: `weights` is an array-like with one number per row of `data` (NumPy array,
     list, pandas / polars Series). A column name is **not** accepted: `data` must hold exactly
     the model's items, and `group=` is array-like only, so `weights=` follows the same rule.
     `SpecificationError` for a wrong length or shape, non-numeric, NaN / infinite or negative
     values, a zero total, and a declared group whose weights are all zero.
   - **No rescaling**: the weights are used as given (as in mirt). `loglik`, `log_posterior`, AIC
     and the information matrix are therefore on the scale of the weights; weights that sum to
     the number of rows keep them comparable with an unweighted fit. With priors, the prior has
     the same absolute weight whatever the scale of $w$, so rescaling the weights changes a MAP
     estimate (not an MLE).
   - **Zero weights**: rows with $w_i=0$ are dropped right after validation, before the starting
     values and the estimability check (§14.5), so they affect nothing (a category seen only in
     zero-weight rows is "never observed").
   - **Integer weights** are frequency weights: the fit equals the fit to the data with row $i$
     repeated $w_i$ times (same likelihood, estimates and information; unit-tested).
   - **What "N" means**: `n_obs` is the number of rows with a positive weight. BIC uses
     $\log W$ with $W=\sum_i w_i$ in place of $\log N$, as mirt does (its $N$ is the sum of the
     pattern frequencies), so BIC agrees with mirt and with row replication for integer weights.
     AIC does not use $N$. $W$ is kept as the private `FitResult._sum_weights` (`None` for an
     unweighted fit) and shown in `summary()`. The **starting values** (§4.10) are computed
     without weights from the rows with a positive weight: they change the path of EM, not its
     limit, and an unweighted moment is a good enough start. The identification checks and the
     Heywood / degenerate-solution warnings do not use $N$.
   - **Standard errors**: `se="oakes"` (default) and `se="hessian"` invert
     $-\nabla^2\ell_w(\hat\eta)$. For frequency weights that is the usual information. For
     sampling weights it is **not** a valid variance estimate: the design-consistent variance is
     the sandwich $H^{-1}\big(\sum_i w_i^2 s_i s_i^\top\big)H^{-1}$ (Binder, 1983), which comes
     with the robust standard errors (item 6). Decision: the default stays `"oakes"` (the values
     equal mirt's `SE.type = "Oakes"` with `survey.weights`, so they can be validated), and `fit()`
     emits a `FlexpyirtWarning` whenever `weights` is given and `se` is `"oakes"`, `"hessian"` or
     `"crossprod"`; the warning names `se="sandwich"` as the design-based alternative (item 6).
   - **After the fit**: scoring (`score()`) depends only on the estimates and is unchanged.
     `link()` uses the estimates and `vcov` (its SEs inherit the caveat above). The data-based
     diagnostics have no validated weighted form (their statistics and reference distributions
     assume unweighted counts), so `item_fit()`, `m2()`, `local_dependence()`, `jsi()`, `dif()`,
     `model_parallel_analysis()` and `dimensionality(fit=...)` raise `SpecificationError` for a
     weighted fit (`FitResult._require_unweighted`). The descriptive summaries of a data set
     (`reliability(res, data)`, `classification_accuracy(res, data=...)`,
     `empirical_item_curve()`, `wright_map_table()`) take no weights: they count each row of
     `data` once, whatever the fit was weighted with, and the documentation says so (#145).
   - **JSON**: `schema_version` 7 adds the optional top-level key `sum_weights` (present only
     for a weighted fit; a positive finite number); it is rejected in files of version $\le6$,
     which still load. The weights themselves are not stored (like the data).
   - **Validation (V34)**: `validation/r/m7_weights_reference.R` (mirt 1.48, `survey.weights`,
     TOL $=10^{-10}$, Oakes): a 2PL with non-integer weights that do not sum to $N$ and five zero
     weights, the Science GRM with weights normalized to $N$, two groups with anchors, a free
     focal latent distribution and 5% missing responses, FIPC with a free latent
     distribution, and a bifactor 2PL (`bfactor()`). Bifactor and two-tier models (§17.1, §17.2)
     need nothing special: their dimension-reduced E-step also works on `counts`; the two-tier
     case is checked against row replication only. Estimates, log-likelihood, AIC, BIC and Oakes SEs agree within the common
     tolerances (VALIDATION.md V34).
5. **Robust standard errors: cross-product and sandwich (`fit(se="crossprod" | "sandwich")`, V35, #85)**:
   **Definitions.** With $L_p(\eta)=\sum_q w_{g(p)q}(\eta)\prod_j P_j(y_{pj}\mid\theta_q;\eta)$ the
   marginal likelihood of response pattern $p$ (count $c_p$) and $s_p=\nabla_\eta\log L_p(\hat\eta)$
   its score,
   $$B=\sum_p c_p\,s_p s_p^\top,\qquad B_{\mathrm{post}}=B-\nabla^2_\eta\log\pi(\hat\eta),$$
   $$V_{\mathrm{crossprod}}=B_{\mathrm{post}}^{-1},\qquad
     V_{\mathrm{sandwich}}=H^{-1}B_{\mathrm{post}}H^{-1},$$
   where $H=-\nabla^2_\eta[\ell(\hat\eta)+\log\pi(\hat\eta)]$ is the observed (posterior)
   information of §4.8, computed by Oakes' identity (`information_oakes`; identical to
   `information_hessian`). $B$ is the outer-product-of-gradients estimate of the Fisher information
   (Berndt, Hall, Hall & Hausman, 1974); the sandwich is Huber's (1967) and White's (1982)
   covariance of a maximum-likelihood estimator under misspecification. The unit of independence
   is the person: a pattern observed $c_p$ times contributes $c_p$ identical terms, so compressed
   and row-replicated data give the same $B$. The scores are not centred ($\sum_p c_p s_p=0$ at
   the ML estimate, and mirt does not centre them either).
   **Priors.** The prior curvature is added to the cross-product, exactly as it is added to $H$
   (§15.17): both `oakes`/`hessian` and `crossprod` then estimate the same posterior information,
   and when the information equality $B=-\nabla^2\ell$ holds the sandwich reduces to
   $H^{-1}$, the existing MAP covariance. This is mirt's convention (`SE.simple`:
   `info <- Igrad + Iprior` for `"crossprod"`, the same matrix as the middle of `"sandwich"`), so
   it can be validated. The alternative $H^{-1}BH^{-1}$ with the likelihood scores only (the
   repeated-sampling variance of a penalized estimator, which for a log-concave prior is smaller than $H^{-1}$ even under
   a correct model) is not offered. A fixed parameter is not in $\eta$; a parameter shared across
   groups or items (one `free_id`) has one score coordinate that sums its occurrences.
   **Multiple groups and latent parameters.** $\eta$ holds every group's item and latent
   parameters; a pattern of group $g$ has a zero score for the parameters that enter only other
   groups, so $B$ is the sum of the groups' cross-products without any special handling.
   **Empirical histogram.** As for `oakes`/`hessian` (§15.35), the histogram weights are held at
   their estimates: $s_p$ and $H$ are derivatives with respect to the free item parameters only,
   and `vcov` keeps its `n_free_items × n_free_items` shape. The sandwich is therefore robust for
   the item parameters given the estimated histogram, not for the estimation of the histogram.
   **Not covered.** `DavidianCurve` and `NormalMixture` latent distributions raise
   `SpecificationError` for both options: mirt computes neither for them ("No standard error
   method currently supported for Davidian curves"; "Only Oakes and complete SE.types current
   supported for mixture models"), so there is no reference to validate against (principle 1).
   Bifactor and two-tier models (§17.1, §17.2) also raise `SpecificationError`: their likelihood
   is evaluated by dimension reduction (`CompiledProblem.reduction`), while the score kernel
   below works on the node tables of the full grid. mirt does compute both types for `bfactor()`,
   so this is an implementation gap that can be validated later, not a missing reference.
   Sampling weights and the cluster-robust version are item 6.
   **Computation** (`_robust_se.py`, a separate Core module so that `_core.py` is untouched).
   `_fold_pattern_scores` evaluates the node tables $\log P_{gjqk}(\eta)$ and $\log w_{gq}(\eta)$
   once and linearizes them with `jax.vjp`. Patterns are processed in chunks by `lax.scan`: for a
   chunk, `vmap(jax.grad)` differentiates each pattern's log-likelihood with respect to the
   tables and the stored pullback maps each cotangent to $\eta$, giving a `(B, n_free)` block of
   scores from which $\sum c_p s_p s_p^\top$ is accumulated. Neither `(P, n_free)` nor
   `(P, G, J, Q, K)` is materialized; the chunk size is the largest (at most 1024) that keeps
   `chunk × G × Q × (1 + Σ_f J_f K_f (P_f + 1))` under $8\times10^6$ elements (about 64 MB), and
   chunks of zero-count padding rows are skipped with `lax.cond`. Every derivative is autodiff;
   `score_sum` ($\sum_p c_p s_p$) is checked against `jax.grad(marginal_loglik)` and the
   cross-product against a dense `jax.jacfwd` of the pattern log-likelihoods in the unit tests.
   `fit()` builds the sandwich in NumPy from the inverse of $H$ (the existing positive-definiteness
   check: `FlexpyirtWarning` and NaN standard errors if $H$ is not positive definite; for
   `crossprod` the same check applies to $B_{\mathrm{post}}$, which is singular when there are
   fewer distinct patterns than free parameters).
   **Consumers of `vcov`.** `FitResult.vcov`, the `se` column, the delta-method display SEs
   (`b_se`, `bk_se`, latent `sd`/`cor` SEs; §15.18) and `link()` (§16.5) read `vcov` and so use the
   chosen covariance without change. `FitResult.jsi(method="one_step")` uses `vcov` as the inverse
   observed information of a Newton step, which $V_{\mathrm{sandwich}}$ and
   $V_{\mathrm{crossprod}}$ are not; it raises `SpecificationError` unless the fit used `oakes` or
   `hessian`.
   **Option names and JSON.** `se` takes `"sandwich"` and `"crossprod"` (mirt's `SE.type`
   spellings; `"cross_product"` would be the spelling of the naming rule of §15.46 and is left to
   the owner). `se_method` in the JSON file stores the same strings; the two values are additions,
   no stored name changes, and `schema_version` stays as it is (as when new latent kinds were
   added in §16.4 and §16.7). mirt's `"sandwich.Louis"` is the same estimator with $H$ computed by
   Louis' (1982) formula instead of Oakes'; both formulas give the observed information, so it is
   not a separate option here.

6. **Robust standard errors under sampling weights and clusters (`fit(..., weights=, cluster=, se="sandwich")`, V57, #84, #85)**:
   **Weighted sandwich.** The weighted estimator of item 4 solves $\sum_i w_i s_i(\hat\eta)=0$
   (plus the prior gradient for MAP), with $s_i=\nabla_\eta\log L_i(\hat\eta)$ the score of row
   $i$. Its design-based (linearization) covariance is (Binder, 1983; Skinner, 1989; Asparouhov,
   2005)
   $$V_{\mathrm{sandwich}}=H_w^{-1}B_wH_w^{-1},\qquad
     B_w=\sum_i w_i^2\,s_i s_i^\top-\nabla^2_\eta\log\pi(\hat\eta),\qquad
     H_w=-\nabla^2_\eta\big[\ell_w(\hat\eta)+\log\pi(\hat\eta)\big].$$
   Rows with the same pattern in the same group have the same score, so
   $B_w=\sum_p c^{(2)}_p s_p s_p^\top-\nabla^2\log\pi$ with $c^{(2)}_p=\sum_{i:\,y_i=p}w_i^2$; with
   $w_i=1$ this is item 5. Without priors, $V_{\mathrm{sandwich}}$ does not change when every
   weight is multiplied by the same constant ($H_w$ scales by $k$, $B_w$ by $k^2$). The prior
   curvature is added to the meat as in item 5 (mirt's convention; with priors the matrix depends
   on the scale of the weights, like the MAP estimate itself, item 4).
   **This is not mirt's weighted sandwich.** mirt 1.48 builds the middle matrix of
   `SE.type = "sandwich"` (and `"crossprod"`) from the pattern frequencies `Data$Freq`, which
   with `survey.weights` are the sums of the weights (`computeInfo` in `dpars.cpp`:
   `add2outer(Igrad, grad, rs(g, pat))`), so its meat is $\sum_i w_i s_i s_i^\top$. That is the
   frequency-weight cross-product: multiplying the weights by $k$ divides mirt's sandwich by $k$,
   so it is not a design-based variance (mirt's own `estfun.AllModelClass` documentation says the
   scores must be weighted by $\sqrt{w_i}$ to reproduce that matrix). Decision: follow Binder
   (1983). The validation (V57) therefore checks (a) the weighted scores against mirt's
   `SE.type = "crossprod"` with `survey.weights` (same definition as flexpyirt's, below) and
   (b) the design-based sandwich and the cluster version against an R computation from mirt's
   weighted Oakes covariance (the bread) and per-person scores by `numDeriv`.
   **`crossprod` with weights.** `se="crossprod"` inverts
   $\sum_p c_p s_p s_p^\top-\nabla^2\log\pi$ with $c_p=\sum_{i:\,y_i=p}w_i$ (mirt's definition).
   Through the information equality this estimates the information of the weighted
   log-likelihood, so, like `oakes` and `hessian`, it is a valid variance only for frequency
   weights; it is allowed and emits the same `FlexpyirtWarning`. ($B_w^{-1}$ would be no variance
   at all: it is the inverse of the variance of the weighted score, not the variance of
   $\hat\eta$.)
   **Cluster-robust sandwich.** `fit(..., cluster=labels)` takes one label per row (array-like
   like `group=`: NumPy array, list, pandas / polars Series; any hashable labels; a column name
   is not accepted; missing labels (NaN / None) raise `SpecificationError`). The scores of the
   rows of a cluster (for example a school) are summed before the outer product:
   $$u_c=\sum_{i\in c}w_i s_i,\qquad
     B_{\mathrm{cl}}=\frac{G}{G-1}\sum_{c=1}^{G}u_c u_c^\top-\nabla^2_\eta\log\pi(\hat\eta),\qquad
     V=H_w^{-1}B_{\mathrm{cl}}H_w^{-1},$$
   with $w_i=1$ when `weights` is not given. This treats the clusters as independent primary
   sampling units drawn with replacement in a single stratum (Binder, 1983; Williams, 2000).
   **Small-sample factor: decision $G/(G-1)$.** It is the factor of the with-replacement
   first-stage variance estimator (Binder, 1983; R's survey package, `svyrecvar`: $n_h/(n_h-1)$
   within a stratum, one stratum here) and of Stata's `vce(cluster)` for maximum-likelihood
   estimators; without it the estimator is biased downward by $(G-1)/G$, which matters with tens
   of schools. The extra $(N-1)/(N-K)$ of the linear-regression version is not used. The scores
   are not centred (as in item 5; $\sum_c u_c=0$ at an MLE). Consequence: with one row per
   cluster, $B_{\mathrm{cl}}$ is $N/(N-1)$ times the unclustered $B_w$ (unit-tested), not equal to
   it; the unclustered sandwich keeps no factor so that it stays equal to mirt's unweighted one.
   **Scope.** Strata, finite-population corrections and multi-stage designs are not supported
   (one stage, clusters as PSUs). Clusters may span the groups of a multiple-group model. At
   least two clusters (after dropping zero-weight rows with their labels) are required, else
   `SpecificationError`. `cluster=` without `weights=` is allowed. `cluster=` with any `se` other
   than `"sandwich"` raises `SpecificationError` (no other method uses it). Not covered, as in
   item 5: `DavidianCurve`, `NormalMixture`, bifactor and two-tier models (`SpecificationError`).
   **Computation** (`_robust_se.py`). Unclustered: the meat uses a copy of `CompiledProblem` with
   `counts` replaced by $c^{(2)}_p$ on the same patterns, and `score_cross_product`. Clustered:
   the rows are compressed by (group, cluster, pattern) (`compress_patterns(..., cluster=)`, at
   most $N$ rows, padded as in §4.1), the counts are weight sums, and
   `score_cluster_cross_product` accumulates the `(G, n_free)` matrix $U$ with
   `U.at[cluster].add(c_p s_p)` in the same pattern-chunked fold (`_fold_pattern_scores` now
   chunks a per-pattern integer label with the counts), then returns $U^\top U$. A pattern that
   occurs in several clusters is differentiated once per cluster, so the cost is at most that of
   an uncompressed data set. $G$ is static for `jit` (one compilation per number of clusters).
   **Default with weights: decision, still `"oakes"`.** `se` does not change its default
   depending on another argument; `"oakes"` is the method validated against mirt's
   `survey.weights` and the only one available for every latent distribution and bifactor /
   two-tier models. The `FlexpyirtWarning` of item 4 now recommends `se="sandwich"` and is not
   emitted for it. Left to the owner: default to `"sandwich"` whenever `weights` or `cluster` is
   given.
   **Result and JSON.** `FitResult._n_clusters` is the number of clusters (`None` without
   `cluster=`), shown by `summary()` as `sandwich (cluster-robust, G clusters)`.
   `schema_version` 9 adds the optional top-level key `n_clusters` (an integer $\ge2$, only with
   `se_method` `"sandwich"`); it is rejected in files of version $\le8$, which still load. The
   labels themselves are not stored (like the weights and the data). The consumers of `vcov`
   (the `se` column, the delta-method display SEs, `link()`) use the chosen covariance without
   change (item 5); `jsi(method="one_step")` still requires `oakes` or `hessian`.
   **Validation (V57)**: `validation/r/v57_weighted_cluster_se_reference.R` (GitHub mirt 1.48.5,
   `survey.weights`, TOL $=10^{-10}$): a 2PL with simulated schools (a school effect in $\theta$)
   and unequal weights, and a two-group 2PL with anchors and clusters that span the groups; the
   reference sandwiches are computed in R from mirt's Oakes covariance and per-person scores
   (`numDeriv::jacobian` of the per-person marginal log-likelihood on mirt's grid, checked
   against `estfun.AllModelClass`), summed by school for the cluster version.

## 18. Summed-score distribution kernel, information and reliability (M7)

1. **Lord–Wingersky recursion as a Poisson-binomial kernel (`summed_score_distribution`, V36)**:
   **What it computes.** Given $\theta$, the item scores $X_j\in\{0,\dots,K_j-1\}$ are independent
   with category probabilities $P_{jk}(\theta)$, and the kernel returns the distribution of the
   summed score $S=\sum_jX_j$, $s=0,\dots,S_{\max}=\sum_j(K_j-1)$. For dichotomous items $S$ is a
   sum of independent non-identical Bernoulli variables, i.e. the **Poisson-binomial
   distribution** with success probabilities $p_j(\theta)$ (González, Wiberg & von Davier, 2016);
   for polytomous items it is the distribution of a sum of independent categorical scores. The
   Lord–Wingersky (1984) recursion (Thissen, Pommerich, Billeaud & Williams, 1995, for
   polytomous items) is the direct convolution algorithm for this distribution, the same as the
   "RF" recursion of the Poisson-binomial literature (Hong, 2013).
   **API (Decision, owner 2026-11-25).** `summed_score_distribution(probs, *, method="recursion",
   log=False)`. `probs` has shape `(..., J, K)`: category probabilities of $J$ items, rows summing
   to 1, items with fewer than $K$ categories padded with zeros; leading axes (quadrature nodes,
   persons, ...) are batch axes. The result has shape `(..., J(K-1)+1)`; scores above an item
   set's own maximum have probability 0. The function is a pure JAX kernel: `jit`, `vmap` and
   autodiff work through every method, and values are not checked (a caller inside `jit` could
   not be checked). Only the shape and `method` are validated (`SpecificationError`).
   **Methods.**
   - `"recursion"` (default, exact): $L_j(s)=\sum_kL_{j-1}(s-k)P_{jk}$, $L_0(0)=1$, as a
     `lax.scan` over items on a fixed-length vector, $O(JKS_{\max})$ per batch element. Every
     term is non-negative, so there is no cancellation and the relative error of each
     probability is a few ulp times $J$, tails included. With `log=True` the recursion runs in
     log space, $\log L_j(s)=\operatorname{logsumexp}_k[\log L_{j-1}(s-k)+\log P_{jk}]$, which
     keeps tail probabilities below the smallest double ($\approx10^{-308}$) that the linear
     recursion underflows to 0 (long tests, extreme $\theta$).
   - `"fft"` (exact up to round-off): the DFT of the characteristic function (DFT-CF; Hong,
     2013), $\varphi(\omega_l)=\prod_j\sum_kP_{jk}e^{i\omega_lk}$ at
     $\omega_l=2\pi l/(S_{\max}+1)$ and $P(S=s)=\frac1{S_{\max}+1}\sum_l\varphi(\omega_l)e^{-i\omega_ls}$,
     one batched FFT. Its error is **absolute**, about $10^{-16}$, whatever the size of the
     probability: probabilities below $\sim10^{-15}$ have no correct digits (negative round-off
     is clipped at 0). It must not be used where tails matter (S-$X^2$, log-likelihoods of
     extreme scores); `log=True` only takes the logarithm of the result.
   - `"normal"`, `"refined_normal"`, `"poisson"` (approximations, dichotomous items only,
     $K=2$; other $K$ raise `SpecificationError` because only the dichotomous case has an R
     reference): with $\mu=\sum_jp_j$, $\sigma^2=\sum_jp_j(1-p_j)$ and
     $\gamma=\sigma^{-3}\sum_jp_j(1-p_j)(1-2p_j)$, the normal approximation with continuity
     correction is $P(S\le s)\approx\Phi(x)$, $x=(s+0.5-\mu)/\sigma$; the refined normal
     approximation is $P(S\le s)\approx G(x)$, $G(x)=\Phi(x)+\gamma(1-x^2)\phi(x)/6$ clipped to
     $[0,1]$ (Volkova, 1996; Hong, 2013); the probability of $s$ is the difference of
     consecutive values, so the result need not sum to exactly 1. The Poisson approximation is
     $P(S=s)\approx e^{-\mu}\mu^s/s!$ (Le Cam, 1960), with total-variation error at most
     $\sum_jp_j^2$; it is useful only when every $p_j$ is small. The approximations cost
     $O(J+S_{\max})$ and are meant as optional fast paths; nothing inside flexpyirt uses them.
   **Reuse.** `_itemfit.lord_wingersky` (S-$X^2$) now calls the same kernel; the V15 references
   are unchanged. Summed-score EAP and IRT observed-score equating will use it too (#82).
   **Measured accuracy and speed** are recorded in VALIDATION.md (V36).

2. **Information, expected score, reliability and summed-score EAP (#82, V37)**:
   **Scope.** Unidimensional models, single and multiple groups. The information matrix and
   directional information of multidimensional models are item 3; reliability and the
   summed-score functions raise `SpecificationError` for a multidimensional model.
   **API (Decision, owner 2026-11-25).** Module-level functions that take the fit first, like
   `link()` and `dimensionality()`:
   `item_information(res, theta, *, group=None)`, `test_information(res, theta, *, group=None)`,
   `expected_score(res, theta, *, group=None)`,
   `reliability(res, data=None, *, group=None, item_names=None)`, `summed_score_table(res)`, and
   `FitResult.score(data, method="EAPsum")`. The three functions of $\theta$ return a DataFrame
   indexed by `theta` (so `.plot()` draws the curves); in a multiple-group model `group=` (a
   group name) is required, because items may differ across groups. `reliability()` and
   `summed_score_table()` return one row (block) per group with a leading `group` column in a
   multiple-group model, as `item_fit()` does; in `reliability()` `group=` are the group labels
   of the rows of `data`, as in `score()`.
   **Item and test information.** For every item family, from JAX autodiff of the category
   log-probabilities of the item kernel (no hand-written derivatives, the same expression WLE
   scoring uses in §15.24):
   $$I_j(\theta)=\sum_{k=0}^{K_j-1}P_{jk}(\theta)\Big(\frac{\partial\log P_{jk}(\theta)}{\partial\theta}\Big)^2,\qquad
   I(\theta)=\sum_jI_j(\theta),\qquad \mathrm{SE}(\theta)=I(\theta)^{-1/2}$$
   (Birnbaum, 1968; Samejima, 1969). mirt's `iteminfo()` evaluates the algebraically equal
   $\sum_k[(P'_{jk})^2/P_{jk}-P''_{jk}]$ ($\sum_kP''_{jk}=0$) from hand-written derivatives.
   `item_information` has one column per item; `test_information` has the columns
   `information` and `se` (the conditional standard error of measurement of an efficient
   estimator of $\theta$).
   **Expected score.** $E_j(\theta)=\sum_kk\,P_{jk}(\theta)$ per item and the test
   characteristic curve $T(\theta)=\sum_jE_j(\theta)$ (column `total`; an item named `total`
   raises `SpecificationError`). Categories are scored $0,\dots,K_j-1$, the coding of the
   data, which is mirt's `expected.item()` / `expected.test()` when the lowest observed
   category is 0.
   **Marginal reliability.** For group $g$ with latent distribution $N(\mu_g,\sigma_g^2)$ and
   test information $I_g$,
   $$\bar\rho_g=\int\frac{\sigma_g^2I_g(\theta)}{\sigma_g^2I_g(\theta)+1}\,\phi(\theta;\mu_g,\sigma_g^2)\,d\theta ,$$
   the expectation over the latent distribution of the conditional reliability
   $\sigma^2/(\sigma^2+I(\theta)^{-1})$ of a score with error variance $1/I(\theta)$ (Green,
   Bock, Humphreys, Linn & Reckase, 1984; Thissen & Wainer, 2001). mirt's `marginal_rxx()`
   computes $\int\frac{I(\theta)}{I(\theta)+\sigma^2}\phi(\theta;0,1)\,d\theta$: the same
   number when $\mu=0$, $\sigma^2=1$ (every single-group model with the default
   identification), but for other $(\mu,\sigma^2)$ it neither integrates over the fitted
   density nor is invariant under a linear change of the latent scale. flexpyirt's definition
   is invariant: with $\theta^*=(\theta-\mu)/\sigma$ the information is
   $I^*(\theta^*)=\sigma^2I(\theta)$ and $\bar\rho$ becomes $\int I^*/(I^*+1)\,\phi(\theta^*)\,d\theta^*$.
   So for $\sigma^2\ne1$ or $\mu\ne0$ (a fixed non-standard `Normal`, the focal groups of a
   multiple-group model) the reference is mirt's `marginal_rxx()` on the *standardized
   equivalent model* ($a^*=a\sigma$, $d^*=d+a\mu$ with $N(0,1)$), together with a direct
   `integrate()` of the formula above with mirt's `testinfo()`. The integral is evaluated on a
   dedicated grid, not the fitted quadrature: 801 equispaced points on $\mu_g\pm8\sigma_g$ with
   weights $\propto\phi$ (rectangle rule). The integrand is analytic and the Gaussian weight
   vanishes at the ends, so the rule converges geometrically (truncation $2\Phi(-8)\approx10^{-15}$);
   the result does not depend on the quadrature the model was fitted with. mirt uses
   `integrate()` with R's default tolerance (`rel.tol` $\approx1.2\times10^{-4}$), so the
   reference also stores a recomputation with `rel.tol = 1e-12`.
   **Empirical reliability.** From the EAP scores $\hat\theta_i$ and posterior SDs
   $\mathrm{SE}_i$ of the respondents in `data` (`score(method="EAP")`, on the fitted grid),
   $$\hat\rho=\frac{s^2_{\hat\theta}}{s^2_{\hat\theta}+\overline{\mathrm{SE}^2}},\qquad
   s^2_{\hat\theta}=\frac1{N-1}\sum_i(\hat\theta_i-\bar{\hat\theta})^2,\quad
   \overline{\mathrm{SE}^2}=\frac1N\sum_i\mathrm{SE}_i^2 ,$$
   which is mirt's `empirical_rxx()` with its default `T_as_X = FALSE`: the variance of the EAP
   scores estimates the true-score variance and the mean posterior variance the error
   variance, their sum estimating $\sigma^2$ (Thissen & Wainer, 2001). In a multiple-group
   model it is computed within each group from that group's respondents (mirt pools all
   respondents of a `multipleGroup` fit; the per-group value is `empirical_rxx()` of that
   group's rows). Rows with incomplete responses are scored as usual and kept, as in mirt. A
   group with fewer than two respondents gives NaN. `reliability(res)` returns the column
   `marginal`; with `data` it adds `empirical`.
   **Summed-score EAP** (Thissen, Pommerich, Billeaud & Williams, 1995). With the fitted
   quadrature nodes $\theta_q$ and latent weights $w_{gq}$ (the weights the EM integrates
   with) and $L_g(s\mid\theta_q)$ from `summed_score_distribution` (item 1, exact recursion),
   $$P_g(s)=\sum_qL_g(s\mid\theta_q)w_{gq},\qquad
   \hat\theta_g(s)=\frac{\sum_q\theta_qL_g(s\mid\theta_q)w_{gq}}{P_g(s)},\qquad
   \mathrm{SD}_g(s)=\Big(\frac{\sum_q(\theta_q-\hat\theta_g(s))^2L_g(s\mid\theta_q)w_{gq}}{P_g(s)}\Big)^{1/2}.$$
   `summed_score_table(res)` returns `score`, `theta`, `se`, `probability` ($P_g(s)$, the
   model-implied summed-score distribution) for $s=0,\dots,\sum_j(K_j-1)$. mirt's
   `fscores(method = "EAPsum", full.scores = FALSE)` is the same table with
   `expected` $=N\,P(s)$; its observed counts and $X^2$ need data and are not reproduced. A
   score whose $P_g(s)$ underflows to 0 gets NaN `theta` and `se`.
   `score(data, method="EAPsum")` looks each respondent's summed score up in the table of
   the respondent's group. **Incomplete patterns**: a respondent with any missing response gets
   NaN `theta` and `se`, because the summed score over the observed items is not on the scale
   of the table; this is what mirt's `fscores(method = "EAPsum", full.scores = TRUE)` returns
   (`NA`). Scoring the sub-test of observed items instead (one table per missingness pattern)
   is left out.
   **Latent distributions.** Information and expected score do not involve the latent
   distribution and are available for every unidimensional model. Reliability, the
   summed-score table and EAPsum scoring are validated for `Normal` latent distributions only
   (any mean and variance, single and multiple groups); `EmpiricalHistogram`, `DavidianCurve`
   and `NormalMixture` raise `SpecificationError` (mirt's `marginal_rxx()` has no counterpart
   for a fitted non-Normal density, and mirt's EAPsum uses a normal prior by default).
   **Nothing new is stored** in `FitResult`; `schema_version` is unchanged.
   **Measured agreement** is recorded in VALIDATION.md (V37).

3. **Information matrix and directional information of multidimensional models (#82, V43)**:
   **Scope.** Confirmatory models from `with_factors` (2–3 factors, any loading pattern
   including cross-loadings), bifactor models (`with_bifactor`) and two-tier models
   (`with_two_tier`), single and multiple groups. `item_information`, `test_information` and
   `expected_score` accept them; the new `information_matrix` returns the matrix itself.
   `reliability`, `summed_score_table` and `score(method="EAPsum")` stay unidimensional (a
   multidimensional summed-score EAP and a marginal reliability of a composite are separate
   questions without a mirt reference).
   **Information matrix.** With $\boldsymbol\theta\in\mathbb R^D$, item $j$'s Fisher information
   matrix and the test information matrix are
   $$\mathbf I_j(\boldsymbol\theta)=\sum_{k=0}^{K_j-1}P_{jk}(\boldsymbol\theta)\,
     \nabla_{\boldsymbol\theta}\log P_{jk}(\boldsymbol\theta)\,
     \nabla_{\boldsymbol\theta}\log P_{jk}(\boldsymbol\theta)^\top,\qquad
     \mathbf I(\boldsymbol\theta)=\sum_j\mathbf I_j(\boldsymbol\theta)$$
   (Reckase, 2009, ch. 5), from the same forward-mode autodiff of the item kernel's category
   log-probabilities as item 2, now with respect to all $D$ coordinates (`jax.jacfwd` gives
   the $K_j\times D$ Jacobian). For every built-in family $P_{jk}$ depends on
   $\boldsymbol\theta$ only through $\mathbf a_j^\top\boldsymbol\theta$, so $\mathbf I_j=c_j(\boldsymbol\theta)\,\mathbf a_j\mathbf a_j^\top$
   has rank 1; the code does not use this (user-defined kernels need not have it). For a
   unidimensional model $D=1$ and the matrix is the scalar of item 2; there is one code path.
   In bifactor and two-tier models the kernels are evaluated at the full $D$-vector; the
   dimension reduction of §17 concerns only the integration over $\boldsymbol\theta$ and plays
   no role here.
   **Directional information.** Along a unit vector $\mathbf u$ ($\|\mathbf u\|=1$),
   $$I_{j,\mathbf u}(\boldsymbol\theta)=\mathbf u^\top\mathbf I_j(\boldsymbol\theta)\mathbf u,\qquad
     I_{\mathbf u}(\boldsymbol\theta)=\mathbf u^\top\mathbf I(\boldsymbol\theta)\mathbf u$$
   (Reckase & McKinley, 1991; Ackerman, 1994), the information about $\boldsymbol\theta$ when
   it moves along $\mathbf u$. mirt's `iteminfo(..., degrees = )` / `testinfo(..., degrees = )`
   take the angles $\alpha_m$ to the axes and use $u_m=\cos\alpha_m$ without normalizing;
   flexpyirt takes the direction vector and **normalizes it**, so the two agree whenever the
   angles are consistent ($\sum_m\cos^2\alpha_m=1$), and mirt's angles are
   `direction=np.cos(np.radians(degrees))`.
   **API (Decision, 2026-11-26).**
   - `theta` of a multidimensional model is a `(T, D)` array-like, or a DataFrame whose columns
     are exactly the factor names (in any order; reordered to the model's order); a 1-D array of
     length $D$ is a single point. Unidimensional models keep the 1-D `theta` of item 2. The
     result is indexed by a `MultiIndex` whose level names are the factor names (index name
     `theta` for unidimensional models, as before).
   - `item_information(res, theta, *, direction=None, group=None)` and
     `test_information(res, theta, *, direction=None, group=None)`: for a multidimensional model
     `direction` (1-D, length $D$, finite, non-zero; normalized) is **required**, because there
     is no natural default direction (mirt also requires `degrees`); one column per item,
     respectively the columns `information` and `se`. For a unidimensional model `direction`
     must be `None`. One direction per call; several directions are several calls.
   - `test_information`'s `se` is $\sqrt{\mathbf u^\top\mathbf I(\boldsymbol\theta)^{-1}\mathbf u}$,
     the asymptotic conditional standard error of the ML estimate of the composite
     $\mathbf u^\top\boldsymbol\theta$, which reduces to $I(\theta)^{-1/2}$ for $D=1$. It is not
     $I_{\mathbf u}^{-1/2}$, which would be the standard error if the coordinates orthogonal to
     $\mathbf u$ were known; the two coincide only when $\mathbf u$ is an eigenvector of
     $\mathbf I$. Where $\mathbf I(\boldsymbol\theta)$ is numerically singular (its smallest
     eigenvalue is at most $D\varepsilon$ times its largest, $\varepsilon$ the double-precision
     machine epsilon; e.g. fewer linearly independent slope vectors than factors), `se` is
     $+\infty$, as for $I=0$ in one dimension. The item matrices are symmetrized,
     $(\mathbf M+\mathbf M^\top)/2$, so that they are exactly symmetric. **This differs from
     mirt**: mirt has no SE in `testinfo()`, but its `plot(type = "SE")` / `type = "infoSE"` for
     two- and three-factor models draws $1/\sqrt{I_{\mathbf u}}$ (`1/sqrt(testinfo(x, Theta,
     degrees = ))`), the conditional-on-the-other-coordinates value above. flexpyirt reports the
     composite SE instead, because it is the standard error of an estimable quantity and equals
     the unidimensional SE when $D=1$; $1/\sqrt{I_{\mathbf u}}$ is `1 / np.sqrt(information)`
     of the same DataFrame. The reference inverts the sum of mirt's item information matrices
     in R.
   - `information_matrix(res, theta, *, item=None, group=None)` returns a NumPy array of shape
     `(T, D, D)`: the test information matrix, or with `item=` (an item name) that item's matrix.
     It is an array rather than a DataFrame because a $D\times D$ matrix per point has no flat
     layout that is not awkward to index; rows and columns follow the fitted model's `Model.factor_names`.
     Unidimensional models give `(T, 1, 1)`. This is mirt's
     `iteminfo(..., multidim_matrix = TRUE)` (per point), summed over items for the test.
   - `expected_score(res, theta, *, group=None)`: $E_j(\boldsymbol\theta)=\sum_kk\,P_{jk}(\boldsymbol\theta)$
     and `total`, as in item 2 with the multidimensional `theta`; mirt's `expected.item()` /
     `expected.test()` with a $D$-column `Theta`.
   **Nothing new is stored** in `FitResult`; `schema_version` is unchanged.
   **Measured agreement** is recorded in VALIDATION.md (V43).

4. **Classification accuracy and consistency for cut scores (#107, V52)**:
   **What it computes.** A test with cut scores $c_1<\dots<c_C$ sorts respondents into $H=C+1$
   ordered categories $h=0,\dots,C$; a value at or above $c_k$ is above that cut, so
   the category of a value $v$ is $h(v)=\#\{k: v\ge c_k\}$. From one administration and the
   fitted model, **classification accuracy** is the probability that the observed category
   equals the true category, and **classification consistency** the probability that two
   independent parallel administrations give the same category (Lee, 2010; Rudner, 2001, 2005).
   **Conditional category probabilities.** At a true value $\theta$:
   - **Lee (2010)** (`method="lee"`, cuts on the summed score). The observed category comes from
     the summed score $S$, whose conditional distribution is the Lord–Wingersky likelihood
     $L(s\mid\theta)$ of item 1 (exact recursion, every item family):
     $P_h(\theta)=\sum_{s:\,h(s)=h}L(s\mid\theta)$. The true category is that of the expected
     summed score (true score) $\tau(\theta)=\sum_j\sum_kk\,P_{jk}(\theta)$, i.e.
     $t(\theta)=h(\tau(\theta))$. A non-integer cut $c$ puts the scores $s\ge\lceil c\rceil$ above
     it (as cacIRT does).
   - **Rudner (2001, 2005)** (`method="rudner"`, cuts on $\theta$). The estimate is
     $\hat\theta\sim N(\theta,\mathrm{SE}(\theta)^2)$ with $\mathrm{SE}(\theta)=I(\theta)^{-1/2}$
     from the test information of item 2:
     $P_h(\theta)=\Phi\big((c_{h+1}-\theta)/\mathrm{SE}\big)-\Phi\big((c_h-\theta)/\mathrm{SE}\big)$
     with $c_0=-\infty$, $c_H=\infty$; the true category is $t(\theta)=h(\theta)$.
   **Integration over the true values.** With points $\theta_n$ and weights $w_n$
   ($\sum_nw_n=1$):
   - **D method** (`data=None`; Lathrop & Cheng, 2013): the fitted quadrature nodes and the
     fitted latent weights of the group (the weights the EM integrates with, so every latent
     distribution works; the R reference covers `Normal`).
   - **P method** (`data` given): the respondents' estimates $\hat\theta_i$ of the group
     (`score(data, method=score_method)`, default `"EAP"`) as if they were true values, each with
     weight $1/N_g$. For Rudner the SE is $I(\hat\theta_i)^{-1/2}$ from the information, not the
     scoring SE (as Rudner, 2005, and cacIRT). Non-finite estimates (ML on extreme patterns)
     raise `SpecificationError`.
   **Indices.** All of them come from two $H\times H$ tables,
   $$A_{tk}=\sum_nw_n\,[t(\theta_n)=t]\,P_k(\theta_n),\qquad
   B_{hk}=\sum_nw_nP_h(\theta_n)P_k(\theta_n),$$
   the joint distribution of (true, observed) category and of the categories of two independent
   administrations. Accuracy $\gamma=\sum_hA_{hh}$, consistency $\phi=\sum_hB_{hh}$, and
   Cohen's (1960) kappa for consistency $\kappa=(\phi-\phi_c)/(1-\phi_c)$,
   $\phi_c=\sum_hp_h^2$, $p_h=\sum_kB_{hk}$ (Lee, 2010). Conditional indices at $\theta_n$ are
   $\gamma(\theta_n)=P_{t(\theta_n)}(\theta_n)$ and $\phi(\theta_n)=\sum_hP_h(\theta_n)^2$.
   Per category $h$: `true_proportion` $\sum_kA_{hk}$, `proportion` $p_h$, `accuracy`
   $A_{hh}/\sum_kA_{hk}$ (observed $=h$ given true $=h$), `consistency` $B_{hh}/p_h$ (second
   $=h$ given first $=h$); NaN where the denominator is 0. Per cut $c_k$ (the two-category
   split "below $c_k$" / "at or above $c_k$"): accuracy, consistency and kappa of that
   dichotomy (sums of the blocks of $A$ and $B$), `false_positive`
   $\sum_{t<k\le h}A_{th}$ (true below, observed above) and `false_negative`
   $\sum_{h<k\le t}A_{th}$. With one cut, the per-cut and overall indices coincide. These are
   cacIRT's "Marginal" (per cut) and "Simultaneous" (overall) indices; kappa, false
   positive/negative rates and the per-category indices are not in cacIRT and are checked by an
   independent recomputation in R.
   **Scales.** `scale=None` uses the method's own scale. `method="lee", scale="theta"` maps each
   cut through the test characteristic curve, $c^S_k=\tau(c_k)$; `method="rudner",
   scale="summed_score"` inverts it, $c^\theta_k=\tau^{-1}(c_k)$ by bisection on $[-40, 40]$
   (requires $\tau$ to be increasing, which holds for every family except possibly nominal
   items, and $\tau(-40)<c_k<\tau(40)$). In a multiple-group model the converted cuts differ by
   group and are reported in `by_cut` (`summed_score_cut` / `theta_cut`).
   **Discretization (D approach).** The D approach integrates over the quadrature grid, i.e.
   over the discrete latent distribution the EM works with, as cacIRT does with the quadrature it
   is given. Consistency is smooth in $\theta$ and agrees with the continuous-latent integral to
   about $10^{-10}$ with 61 nodes; accuracy jumps where $t(\theta)$ changes, so it differs from
   the continuous integral by up to the order of the node spacing (measured up to 0.008 for a
   5-item test with 61 nodes on $[-6,6]$, VALIDATION V52). The value is reported on the fitted
   grid, not on a dedicated finer grid, so that every latent distribution (EH included) is
   handled the same way; a finer `Quadrature` or the P approach is the remedy.
   **Validation of cuts.** Finite, strictly increasing; on the summed score
   $0<c_k\le S_{\max}$ and the ceilings $\lceil c_k\rceil$ distinct (otherwise an observed
   category is empty). Otherwise `SpecificationError`.
   **API (Decision, owner approved the proposal in #107).**
   `classification_accuracy(res, *, cut_scores, method="lee", scale=None, data=None, group=None,
   item_names=None, score_method="EAP") -> ClassificationResult`, unidimensional models only.
   `ClassificationResult` holds DataFrames `summary` (`accuracy`, `consistency`, `kappa`; one
   row per group), `by_category`, `by_cut`, `conditional` (per node or respondent: `theta`,
   `weight`, `true_category`, `accuracy`, `consistency`, plus `true_score` for Lee or `se` for
   Rudner), `accuracy_table` ($A$, rows true, columns observed) and `consistency_table` ($B$);
   a multiple-group result has a leading `group` column (a `(group, category)` index for the
   tables). The float properties `accuracy`, `consistency` and `kappa` are for single-group
   results and raise `SpecificationError` otherwise. Multiple-group fits give one set of
   indices per group (the group's item parameters and latent distribution); with `data`, a group
   without respondents is left out.
   **Kernel.** `_classification.py` holds pure JAX functions (category probabilities for both
   methods, the tables $A$ and $B$); the shell computes the derived indices from the small
   $H\times H$ tables in NumPy.
   **Left out.** Model-free observed-score methods (Livingston & Lewis, 1995; Hanson & Brennan,
   1990), composite scores, standard errors of the indices, multidimensional models.
   **Nothing new is stored** in `FitResult`; `schema_version` is unchanged.
   **Measured agreement** is recorded in VALIDATION.md (V52).

## 19. Multidimensional scale linking (M6)

1. **Linking of confirmatory multidimensional models (`link(..., transformation=)`, V40, #78)**:
   `link()` (§16.5) also accepts two fits with the same number of factors $D \in \{2, 3\}$ declared
   with `Model.with_factors` (product grids; bifactor and two-tier fits are rejected). Factors are
   matched by position: source factor $m$ is mapped onto target factor $m$.
   **Transformation.** The source scale is mapped onto the target scale by
   $\boldsymbol\theta^* = \mathbf A\boldsymbol\theta + \boldsymbol\beta$ with a nonsingular
   $D \times D$ matrix $\mathbf A$ (Oshima, Davey & Lee, 2000; Li & Lissitz, 2000). Substituting
   $\boldsymbol\theta = \mathbf A^{-1}(\boldsymbol\theta^* - \boldsymbol\beta)$ into the linear
   predictor $\mathbf a^\top\boldsymbol\theta + d$ gives, for every kernel,
   $$\mathbf a^* = \mathbf A^{-\top}\mathbf a, \qquad d_k^* = d_k - m_k\,\mathbf a^{*\top}\boldsymbol\beta,$$
   where $m_k$ is the multiplier of the linear predictor in category $k$: 1 (2PL/Rasch, 3PL/4PL,
   GRM), $k$ (GPCM/PCM) or $\mathrm{ak}_k$ (nominal, $\mathrm{ak}_{K-1} = K-1$). Asymptotes and
   nominal scoring coefficients are unchanged, and $P_{jk}(\boldsymbol\theta^*; \xi^*) =
   P_{jk}(\mathbf A^{-1}(\boldsymbol\theta^* - \boldsymbol\beta); \xi)$. For $D = 1$ this is §16.5.
   A latent distribution $N(\boldsymbol\mu, \boldsymbol\Sigma)$ becomes
   $N(\mathbf A\boldsymbol\mu + \boldsymbol\beta, \mathbf A\boldsymbol\Sigma\mathbf A^\top)$.
   **Three families of $\mathbf A$** (`transformation`, a static argument; $p$ free parameters $c$):
   - `"diagonal"` (default; $p = 2D$): $\mathbf A = \operatorname{diag}(A_1, \dots, A_D)$,
     $A_m > 0$, $c = (A_1..A_D, \beta_1..\beta_D)$. Each factor is rescaled and shifted separately.
     This is the transformation between two calibrations of the *same* confirmatory structure
     (means 0, variances 1 in each): zero slopes stay zero and factor correlations are unchanged,
     so it is the only family under which the transformed items keep the source model's
     structure.
   - `"orthogonal"` ($p = 1 + D(D-1)/2 + D$; Li & Lissitz, 2000): $\mathbf A = k\,\mathbf R$ with a
     central dilation $k > 0$ and a rotation $\mathbf R = \exp(\mathbf S(\boldsymbol\phi))$, where
     $\mathbf S$ is skew-symmetric with $S_{ij} = -\phi_{ij}$, $S_{ji} = \phi_{ij}$ ($i < j$ in
     lexicographic order), $c = (k, \boldsymbol\phi, \boldsymbol\beta)$. For $D = 2$,
     $\mathbf R = \begin{pmatrix}\cos\phi & -\sin\phi\\ \sin\phi & \cos\phi\end{pmatrix}$. Only
     proper rotations ($\det\mathbf R = +1$) are reached: reflections are excluded.
   - `"oblique"` ($p = D^2 + D$; Oshima, Davey & Lee, 2000): any $\mathbf A$ with
     $\det\mathbf A > 0$, $c = (\operatorname{vec}(\mathbf A)$ row-major$, \boldsymbol\beta)$.
   Rotations and oblique transformations turn structural zero slopes of the source items into
   non-zero slopes; they are for forms whose factors were identified differently.
   **Criteria** on the target product grid $(\boldsymbol\theta_q^{(t)}, w_q^{(t)})$ (the fitted
   multivariate normal weights of §15.30, or user `nodes` of shape $(Q, D)$ and `weights`):
   $$H_{\mathrm{fwd}}(c) = \sum_q w_q^{(t)} \sum_{j\in\mathcal C}\sum_{k=0}^{K_j-1}\big[P_{jk}^{\mathrm{tgt}}(\boldsymbol\theta_q^{(t)}) - P_{jk}^{\mathrm{src}}(\mathbf A^{-1}(\boldsymbol\theta_q^{(t)} - \boldsymbol\beta))\big]^2,$$
   $$\mathrm{SL}_{\mathrm{fwd}}(c) = \sum_q w_q^{(t)} \big[\mathrm{TCC}^{\mathrm{tgt}}(\boldsymbol\theta_q^{(t)}) - \mathrm{TCC}^{\mathrm{src}}(\mathbf A^{-1}(\boldsymbol\theta_q^{(t)} - \boldsymbol\beta))\big]^2,$$
   the item and test characteristic function methods of Oshima, Davey & Lee (2000) in the
   category form of Kim & Lee (2006), with $\mathrm{TCC}(\boldsymbol\theta) = \sum_j\sum_k k\,P_{jk}(\boldsymbol\theta)$.
   `symmetric=True` adds the reverse term on the source grid (source curves at
   $\boldsymbol\theta_q^{(s)}$ against target curves at $\mathbf A\boldsymbol\theta_q^{(s)} + \boldsymbol\beta$).
   Stocking–Lord matches one scalar surface, so it identifies $\mathbf A$ only through the
   variety of slope directions among the common items; Haebara uses every item surface. A
   criterion Hessian that is not positive definite gives no standard errors.
   **Optimization.** `_linking.solve_multidim_linking` is the Newton iteration of §16.5 in $p$
   dimensions (exact step when the Hessian is positive definite, Levenberg–Marquardt otherwise,
   step norm capped at 1, 40 parallel step sizes, gradient polish). Parameters outside the valid
   region ($A_m \le 0$, $k \le 0$, $\det\mathbf A \le 0$) evaluate to NaN and are rejected by the
   step-size search, so the iterates stay in the connected component of the start. **Start**:
   with $X_s, X_t$ the $J_c \times D$ slope matrices of the common items, $\mathbf a_s =
   \mathbf A^\top\mathbf a_t$ gives the least-squares $\mathbf A_0 = (X_t^{+} X_s)$ (oblique; the
   "direct" estimate of Oshima, Davey & Lee, 2000); the orthogonal start is its polar factor
   ($\mathbf A_0 = U\Sigma V^\top \Rightarrow \mathbf R_0 = UV^\top$, $k_0 = \operatorname{mean}\Sigma$,
   $\boldsymbol\phi_0$ from the matrix logarithm; $\mathbf R_0 = I$ if $\det UV^\top < 0$); the
   diagonal start is $A_{m,0} = \sum_j |a^{\mathrm{src}}_{jm}| / \sum_j |a^{\mathrm{tgt}}_{jm}|$. An
   invalid $\mathbf A_0$ falls back to the diagonal start. $\boldsymbol\beta_0$ is the
   least-squares solution of $d^{\mathrm{tgt}}_{jk} - d^{\mathrm{src}}_{jk} = -m_k\,
   \mathbf a_j^{\mathrm{tgt}\top}\boldsymbol\beta$ over all intercepts of the common items.
   **Standard errors.** As in §16.5, $J_s = -H_{cc}^{-1}H_{c,\eta_s}$,
   $J_t = -H_{cc}^{-1}H_{c,\eta_t}$ and $\operatorname{Cov}(\hat c) = J_s\Sigma_sJ_s^\top +
   J_t\Sigma_tJ_t^\top (+ \text{cross terms for one joint fit})$. The reported constants
   $\kappa(c) = (\operatorname{vec}(\mathbf A)$ row-major$, \boldsymbol\beta)$ are a smooth
   function of $c$, so $\operatorname{Cov}(\hat\kappa) = G\operatorname{Cov}(\hat c)G^\top$ with
   $G = \partial\kappa/\partial c^\top$ by `jax.jacfwd`. This $(D^2 + D)$-square matrix has rank
   at most $p$: structural zeros of a diagonal $\mathbf A$ have zero variance, and the entries of
   an orthogonal $\mathbf A$ are linearly dependent to first order.
   **Result.** For $D > 1$, `LinkResult.A` is the $D \times D$ array $\mathbf A$, `B` the length-$D$
   array $\boldsymbol\beta$, `A_se` / `B_se` arrays of the same shapes, and `vcov` the
   $(D^2 + D)$-square covariance of $(\operatorname{vec}(\mathbf A), \boldsymbol\beta)$; for
   $D = 1$ they remain floats and a $2 \times 2$ matrix. `LinkResult.transformation` records the
   family (always `"diagonal"` for $D = 1$, where the three coincide). `items` holds the
   transformed slopes `a1..aD` and intercepts. `transform_theta` maps `theta_<factor>` columns,
   `pv<m>_<factor>` columns and arrays of shape $(\dots, D)$ by $\mathbf A\boldsymbol\theta +
   \boldsymbol\beta$; `se_<factor>` columns become $A_m\,\mathrm{se}_m$ under a diagonal
   $\mathbf A$ and NaN otherwise (a rotated standard error needs the posterior covariance, which
   the score table does not carry).

## 20. User-defined item models (#86)

1. **Public contract.** `flexpyirt.items.ItemModel` and `flexpyirt.items.ItemKernel` (§6) are the
   public extension point: an object that implements them can be put in a `Model` like a built-in
   item model, and every part of the library that only evaluates `log_prob` works with it.
   Instead of adding more built-in models, a model such as GGUM is written by the user.
   - **`ItemModel`** (Spec layer; all members required): the class attribute `name` (a non-empty
     string that is not a built-in name; shown in the `model` column and stored in JSON),
     `kernel` (the kernel with `n_factors == 1`), `default_free()`, `start_values(item, rest)`
     and `bounds()`. The last three describe the unidimensional parameter layout
     `kernel.param_names`; in a model with $D$ factors the slope entry is used for each of the $D$
     slopes. It should be a frozen dataclass (hashable, compared by value, like `Model`).
   - **`ItemKernel`** (Core layer), required: `n_factors`, `with_factors(n_factors)`,
     `param_names`, `n_categories` (≥ 2; categories are coded $0..K-1$), `slope_params`,
     `intercept_params` and `log_prob(theta, params)`. The kernel must be hashable and compare
     equal exactly when it describes the same function (a frozen dataclass does both): it is a
     static argument of jit, and items with equal kernels form one family (§4.3).
   - **Optional kernel members**: `irt_names`, `irt_dependency_indices` and
     `irt_thresholds(params)`. With them, `FitResult.items` adds display thresholds with
     delta-method SEs (§7, §15.18); without them it shows the internal parameters only. Internal
     code reads them through `items.irt_names(kernel)`, `items.irt_dependency_indices(kernel)` and
     `items.irt_thresholds(kernel, params)`, which return empty values for a kernel without them.
     `slope_params` and `intercept_params` stay required (they decide the parameter layout and
     the identification checks of §4.5; `intercept_params` may be empty).
   - **Parameter layout**: `param_names[:n_factors]` are the slopes and equal `slope_params`
     (every model has a slope: the multidimensional starting values, the scale of identification
     checks, the Heywood check and the ML/WLE extreme-pattern rule all read it). The other
     parameters follow in an order that does not depend on `n_factors`.
   - **`log_prob(theta, params)`** receives the nodes as a `(Q, D)` float64 array on every code
     path (the ML/WLE scoring helpers that passed a 1-D `theta` now reshape it to `(1, D)`) and
     `params` as a float64 vector in `param_names` order, and returns the `(Q, n_categories)`
     log-probabilities. It must be written with `jax.numpy` (traced by jit, differentiated
     twice by autodiff for the Newton M-step and the SEs) and must not branch in Python on
     parameter values. For parameters outside the model's domain it should return NaN, which the
     M-step line search rejects (§15.3).
2. **Checking the contract.** `Model.__post_init__` calls `items.check_item_model` for every item
   whose model is not built in: a non-empty, non-built-in `name`; a hashable kernel with
   `n_factors == 1`; unique `param_names`; exactly one slope, first; `intercept_params` among the
   non-slope parameters; `n_categories >= 2`; `default_free()` and both bounds of length
   `len(param_names)` with `lower < upper`. Errors are `SpecificationError` naming the item.
   `log_prob` itself is not checked (its shape and values are only known when traced).
3. **What works with a user-defined model.**

   | Feature | Status |
   |---|---|
   | `fit` (EM, MAP with priors, fixed parameters, equality constraints, groups, weights, latent distributions) | Yes |
   | Multidimensional, bifactor and two-tier models | Yes, through `kernel.with_factors` |
   | Standard errors (every `se=` method) | Yes |
   | `score`: EAP, MAP, PV, EAPsum | Yes |
   | `score`: ML, WLE | Yes, but the all-lowest / all-highest pattern rule (§15.24) assumes that category $0$ is the lowest and $K-1$ the highest response for a positive slope; it is not meaningful for a non-monotone model |
   | `item_fit`, `m2`, `local_dependence`, `jsi`, `dif`, information, expected score, reliability, summed scores | Yes (they evaluate `log_prob`; the item score is the category $0..K-1$) |
   | Display thresholds in `FitResult.items` | Only with the optional kernel members |
   | `Model.fix_from(parameterization="slope_intercept")` | Yes |
   | `Model.fix_from(parameterization="irt")` | No (`SpecificationError`): the conversion from $b$ is model-specific |
   | `link()` | No (`SpecificationError`): the scale transformation of the parameters (§16.5, §19) is model-specific |
   | Free latent variance by default (§4.5) | Only for built-in `Rasch` / `PCM`; for a fixed-slope custom model use `Model.with_latent(Normal(free_var=True))` |
   | `to_json` / `from_json` | After `register_item_model` (item 4) |

4. **JSON (`register_item_model(cls, *, to_dict=None, from_dict=None)`).** A user-defined item
   model is stored as `{"type": cls.name, **to_dict(model)}`, the same shape as the built-in
   entries (§15.28), and rebuilt with `from_dict(fields)` (the object without `"type"`). The
   defaults handle a dataclass whose `__init__` fields are `bool`, `int`, finite `float` or
   `str`. The registry is per Python session (never `eval` or `pickle`): `to_json` of an
   unregistered model and `from_json` of an unknown `"type"` raise `SpecificationError` naming
   `register_item_model`. Registering a built-in name, or another class under a name already
   taken (with a different `__qualname__`), is an error; a class with the same `__qualname__`
   replaces the earlier registration (a re-run notebook cell). `from_dict` must return an
   instance of the registered class with that `name`, and the rebuilt model is checked as in
   item 2. No stored name changes, so `schema_version` stays 7: a file with a user-defined model
   is read by a session that registered the class, and older flexpyirt versions report its
   `"type"` as unknown.
5. **Starting values in multidimensional models.** For a user-defined model, the non-slope
   starting values are `start_values(item, rest)[1:]` with the rest score on all items (the
   built-in effective-slope rule of §15.31 is model-specific). The slopes use the built-in rule
   (factor-specific item–rest correlations), or `start_values(...)[0]` on every loaded factor
   when the slope is fixed by default.
6. **Verification.** `tests/test_custom_items.py` re-implements the 2PL (without display members)
   and the GRM (with them) against the public protocol only. Fitted together in one mixed model,
   they reproduce the built-in fit to $10^{-12}$: log-likelihood, iteration count, estimates,
   Oakes SEs, display thresholds and their SEs, EAP/MAP/ML/WLE scores, S-X2, M2 and item
   information. The multidimensional case agrees to $10^{-5}$ (different starting values, item
   5). The tests also cover JSON registration, the contract checks and the unsupported features.
   A user-defined model is as correct as its `log_prob`: flexpyirt verifies the machinery, not the
   model. The guide's worked example is the 2PL re-implementation; a model not built in (such as
   GGUM, Roberts, Donoghue & Laughlin, 2000) would be presented as validated only with its own
   mirt comparison.

## 21. Plots and the numbers behind them (#103, V48)

1. **Where plotting lives (Decision, owner 2026-11-26: option A of #103).** A module
   `flexpyirt.plotting` with matplotlib as the optional extra `flexpyirt[plot]`. matplotlib is
   imported inside each plot function, never by `import flexpyirt` or
   `import flexpyirt.plotting`; without it a plot function raises
   `errors.MissingDependencyError` (a `FlexpyirtError` and an `ImportError`) naming the extra.
   The numbers behind every figure come from public functions returning DataFrames, defined in
   `flexpyirt.curves` and exported from `flexpyirt`; only those numbers are validated (V48). The
   plot functions are thin: they call those functions, draw the columns, return matplotlib
   objects and never call `plt.show()`. They are smoke-tested on the Agg back end (objects
   created, plotted data equal to the DataFrames); there is no image comparison.
   **Scope.** Unidimensional models, every item family, single and multiple groups, any latent
   distribution. Interactive back ends, surfaces of multidimensional models, styling themes and
   figures for flexpyctt / flexpyequate are left out. Nothing is stored in `FitResult`;
   `schema_version` is unchanged.

2. **Trace lines: `item_probabilities(res, theta, *, items=None, group=None)`.** The category
   probabilities $P_{jk}(\theta)=\Pr(Y_j=k\mid\theta)$, $k=0,\dots,K_j-1$, from the item
   kernels (`_information.category_probabilities`, a jitted kernel returning
   $(G, T, J, K_{\max})$ padded with zeros). Long format: `item`, `category`, `theta`,
   `probability` (one row per item, category and $\theta$, in that order). `group` is a group
   name, as in `item_information()`; it is required for a multiple-group model. mirt:
   `probtrace()`.

3. **Empirical item curves: `empirical_item_curve(res, data, *, items=None, n_bins=5,
   leave_item_out=True, group=None, item_names=None)`.** For item $j$, the $n_j$ respondents who answered it are
   sorted by their EAP score $\hat\theta_i$ (`score(method="EAP")` on the fitted grid; ties in
   row order, a stable sort) and cut into $B$ consecutive bins: every bin gets
   $\lfloor n_j/B\rfloor$ respondents and, of the remainder $c=n_j\bmod B$,
   $\lfloor c/2\rfloor$ go to the first bin and $c-\lfloor c/2\rfloor$ to the last. This is
   mirt's `itemfit()` rule (`group.bins`), equal-count bins of EAP $\theta$, the rule proposed
   in #103. For bin $b$,
   $$\bar\theta_b=\frac1{n_b}\sum_{i\in\mathcal B_b}\hat\theta_i,\qquad
   O_{bk}=\frac1{n_b}\sum_{i\in\mathcal B_b}[y_{ij}=k],\qquad E_{bk}=P_{jk}(\bar\theta_b)$$
   (Bock, 1972; Yen, 1981): the columns `theta`, `observed` and `expected`, with `n` $=n_b$,
   `bin` $=1,\dots,B$ and `category`. $n_bO_{bk}$ and $n_bE_{bk}$ are the observed and expected
   tables of mirt's `itemfit(fit_stats = "X2", return.tables = TRUE)` before its cell collapsing
   (`mincell.X2`), and $(\bar\theta_b,O_{bk})$ the points of `itemfit(empirical.plot = )`.
   Missing responses: a respondent enters the bins of the items they answered (mirt's `pick`).
   A multiple-group model is binned within each group with that group's parameters (mirt's
   per-group `itemfit()`); `group=` are the labels of the rows of `data`, as in `score()`, and
   the result has a leading `group` column. An item (in a group) with fewer than `n_bins`
   responses raises `SpecificationError` (mirt would form empty bins). Differences from mirt
   left out on purpose: no cell collapsing and no $X^2$ (a fit statistic is a separate issue),
   no Clopper–Pearson interval of `empirical.CI`, and `method` is EAP only (mirt's `method=`).
   **Leave the item out (Decision, owner 2026-12-05).** By default item $j$ is binned by
   $\hat\theta_{i(-j)}$, the EAP score with item $j$ treated as missing (one `score()` per chosen
   item), and $\bar\theta_b$ is the bin mean of $\hat\theta_{i(-j)}$. With the item's own answer
   in $\hat\theta_i$, respondents who got it right move up the bins, so the points are steeper
   than $P_{j1}(\theta)$ even when the model holds: on data simulated from a fitted 2PL
   ($J=16$, $N=1248$) the mean outward deviation $(O_{b1}-E_{b1})\operatorname{sign}(\bar\theta_b)$
   was $+0.022$ with 5 bins and $+0.026$ with 10, and $-0.008$ / $-0.002$ without the item. The
   bin mean stays (the median moved the points further off: EAP is a posterior mean, so the mean
   of the bin is the matching summary). The default number of bins became 5 (mirt: 10): wider
   bins put twice the respondents in each point, so its sampling standard deviation falls by
   about $\sqrt2$.
   `leave_item_out=False` is mirt's rule and is what V48 compares.

4. **Item locations of the Wright map: `wright_map_table(res, data, *, group=None,
   item_names=None, method="EAP")`.** Returns `WrightMapTable(persons, items)`, a named tuple of
   two DataFrames. `persons` has `theta` from `score(method=method)` (`"EAP"`, `"MAP"` or
   `"WLE"`, all finite) with `data`'s index. `items` has one row per item threshold: `item`,
   `category` $k=1,\dots,K_j-1$ and `location`, the Thurstonian threshold
   $$\tau_{jk}:\quad P(Y_j\ge k\mid\tau_{jk})=\sum_{c\ge k}P_{jc}(\tau_{jk})=\tfrac12$$
   (Wright & Masters, 1982; Wu, Adams, Wilson & Haldane, 2007; TAM's `tam.threshold()`). It is
   $b_j=-d_j/a_j$ for 2PL / Rasch and $b_{jk}$ for GRM items; for 3PL / 4PL items it is where
   $P=1/2$ (not $b$, where $P=(g+u)/2$) and for GPCM / PCM items it differs from the step
   difficulties. One definition for every family is why the issue's "`b` / Thurstonian
   threshold" became the threshold alone. **Root finding**: $P(Y_j\ge k\mid\theta)$ is
   evaluated on 4001 equispaced points of $[-20,20]$; the first sign change of
   $P(Y_j\ge k\mid\theta)-1/2$ is refined by 64 bisection steps, all thresholds at once (one
   kernel call per step). The function is increasing for every ordered family with $a>0$; for
   nominal items (unordered categories) it is the first crossing in the data's category order;
   without a crossing (e.g. a 3PL item with $g\ge1/2$) the location is NaN. In a
   multiple-group model `items` holds every group's thresholds from that group's parameters
   (a `group` column in both tables).

5. **Plot functions** (`flexpyirt.plotting`; default $\theta$ grid: 161 points on $[-4,4]$,
   `theta=` to change it).
   - `plot_item_curves(res, items=None, *, data=None, group=None, n_bins=10, theta=None,
     item_names=None, ax=None) -> Figure`: one panel per item (three per row). Dichotomous
     items show $P_{j1}$, polytomous items every category. With `data` the points of
     `empirical_item_curve()`. A multiple-group fit draws one curve per group in each panel
     (colour by group, line style by category): the **DIF plot**. `ax=` draws one item into an
     existing Axes (the figure of `ax` is returned). `group=` are row labels used with `data`;
     the curves always cover every group.
   - `plot_information(res, items=None, *, standard_error=False, group=None, theta=None,
     ax=None) -> Axes`: `test_information()` (default) or `item_information()` of the given
     items; `standard_error=True` adds `se` on `ax.twinx()`. `group` is a group name (default:
     every group).
   - `plot_expected_score(res, *, group=None, theta=None, ax=None) -> Axes`: column `total` of
     `expected_score()`, one line per group by default.
   - `plot_wright_map(res, data, *, group=None, item_names=None, method="EAP", n_bins=30) ->
     Figure`: two axes sharing the $\theta$ axis, a horizontal histogram of `persons` and the
     `items` thresholds as markers per item (overlaid per group).
   **Functions, not `FitResult.plot_*()` methods**, as `item_information()` and `link()`: the
   plotting dependency stays out of the result class.
   **`group=` means** a group name in the functions of $\theta$ (`item_probabilities`,
   `plot_information`, `plot_expected_score`, like `item_information`) and the labels of the
   rows of `data` where `data` is taken (`empirical_item_curve`, `wright_map_table`,
   `plot_item_curves`, `plot_wright_map`, like `reliability` and `score`).

6. **Joint sampling ellipses of two item parameters: `item_parameter_covariance(res, x="d",
   y="a", *, items=None, group=None)` and `plot_parameter_ellipses(res, x="d", y="a", *,
   items=None, group=None, radii=(1.0, 2.0), labels=True, ax=None) -> Axes`.** For item $j$ the
   table gives the estimates $\hat{\boldsymbol\xi}_j=(\hat x_j,\hat y_j)^\top$ of the two
   parameters named in `res.parameters["param"]` and their covariance
   $\hat{\boldsymbol\Sigma}_j$, the $2\times2$ block of `res.vcov` at the two `free_id`s (so it
   follows the fit's `se` method; parameters shared by an equality constraint read the shared
   rows). Columns `item`, `x`, `y`, `x_var`, `y_var`, `covariance`, `correlation` (a leading
   `group` column for a multiple-group fit, every group unless `group` names one). A fixed
   parameter has variance and covariance 0 and the correlation is NaN. The default items are
   those with both parameters (2PL / 3PL / 4PL / Rasch for `("d", "a")`); `items=` naming an item
   without them, `x == y`, or a fit without `vcov` (`se=None`) raise `SpecificationError`. The
   plot draws, per item, the regions
   $$\{\boldsymbol\xi:(\boldsymbol\xi-\hat{\boldsymbol\xi}_j)^\top\hat{\boldsymbol\Sigma}_j^{-1}
   (\boldsymbol\xi-\hat{\boldsymbol\xi}_j)\le r^2\},\quad r\in\texttt{radii},$$
   ellipses with axes along the eigenvectors of $\hat{\boldsymbol\Sigma}_j$ and half-lengths
   $r\sqrt{\lambda}$. **`radii` are Mahalanobis radii ("1σ, 2σ"), not coverage levels**: under
   asymptotic normality the region covers the true value with probability $1-e^{-r^2/2}$
   ($\chi^2_2$), 39% and 86% for $r=1,2$; the legend states it. The innermost ellipse is filled
   at opacity 0.18 and each outer one at 0.4 times the one inside it, so the inner region stays
   readable when the outer ones overlap. A fixed parameter flattens the ellipse to a segment.
   Groups get one colour each. Unlike the other figures of this section the two functions work
   for any model with item parameters (multidimensional ones too, e.g. `x="a1", y="a2"`):
   they only read `res.parameters` and `res.vcov`. The numbers are the covariance already
   checked against mirt (the SE cases of VALIDATION.md), so no new reference values; tests check the table against
   `res.vcov` and the drawn ellipses against the table. Left out: IRT parameterisations
   ($b=-d/a$, which needs the delta method, as `b_se` does), ellipses of latent parameters
   and the covariance across items.

## 22. Common-item screening and item parameter drift (#105)

1. **`screen_common_items()` (V50, #105)**: screens the common items of a unidimensional linking
   (§16.5) for item parameter drift and repeats the linking without the items that moved. It is a
   separate function, not an argument of `link()`: `link()` takes the anchor set as given, and the
   screening calls `link()` once per purification step. Models: one-factor fits with the item
   families `link()` accepts (2PL, Rasch, 3PL, 4PL, GRM, GPCM, PCM, nominal, mixed); multiple-group
   fits through `source_group` / `target_group`. Multidimensional fits raise
   `SpecificationError`.
   **Per-item quantities** under the current linking $(A, B)$, with the source item transformed
   to the target scale ($\xi_j^* $ of §16.5):
   - slope ratio $\ell_j = \log|a_j^{*}| - \log|a_j^{\mathrm{tgt}}|$ (`log_ratio_a`), with
     $a_j^* = a_j^{\mathrm{src}}/A$; NaN when a slope is 0;
   - location difference $\delta_j = b_j^{*} - b_j^{\mathrm{tgt}}$ (`difference_b`, source minus
     target), where the **location** $b_j$ of an item is its display difficulty $-d/a$ for 2PL /
     Rasch / 3PL / 4PL, the mean of its display thresholds $\bar b_j = \frac{1}{K_j-1}\sum_k b_{jk}$
     for GRM and GPCM / PCM (the step difficulties for GPCM), and $-d_{K-1}/((K-1)\,a)$ for the
     nominal model (the crossing point of its first and last category curves, as in the Mean/Mean
     start of §16.5). Every one of these transforms as $b^* = A\,b + B$, so
     $\delta_j = A\,b_j^{\mathrm{src}} + B - b_j^{\mathrm{tgt}}$ (decision for #105 open question 4:
     the mean threshold keeps one location per item, so a polytomous item is not counted
     $K_j - 1$ times in the median and IQR);
   - displacement $|\delta_j|$ (`displacement`);
   - $\mathrm{RMSD}_j = \big\{\sum_q w_q^{(t)}\,[E_j^{*}(\theta_q) - E_j^{\mathrm{tgt}}(\theta_q)]^2\big\}^{1/2}$
     (`rmsd`), the root mean squared difference of the expected item score curves
     $E_j(\theta) = \sum_{k=0}^{K_j-1} k\,P_{jk}(\theta)$ (category index as score, as in the
     Stocking–Lord TCC of §16.5) on the target group's fitted grid $(\theta_q^{(t)}, w_q^{(t)})$ (the
     default grid of `link()`). $E_j^*(\theta) = E_j^{\mathrm{src}}((\theta - B)/A)$. It compares two
     model curves; it is not the observed-versus-model RMSD of item fit. It is on the item's score
     scale ($0$ to $K_j - 1$) and is not divided by $K_j - 1$.
   **Robust z** (Huynh & Meyer, 2010): for $x \in \{\ell, \delta\}$ over the common items $\mathcal C$,
   $$z_j = \frac{x_j - \operatorname{median}_{i\in\mathcal C} x_i}{0.74\,\mathrm{IQR}_{i\in\mathcal C}(x_i)},$$
   with the IQR from linearly interpolated quantiles (R `quantile(type = 7)`, NumPy's default
   `linear`); $0.74 \approx 1/1.349$ makes $0.74\,\mathrm{IQR}$ a consistent estimate of a normal
   standard deviation. The median and IQR are taken over **all** common items, removed ones
   included, and only the differences are recomputed after each relinking: both are robust to the
   drifted items by construction, whereas re-estimating them on the shrinking anchor set shrinks
   the IQR and flags further items at every step (in the V50a simulation, with three planted
   drifts among 12 common items, it removed 10 items before `min_items` stopped it). When the IQR is not positive (below $10^{-12}$, e.g. the slope ratios of Rasch items, which
   are all $-\log A$), that z is NaN and does not flag. Huynh & Meyer compute the statistic on the
   two calibrations' raw parameters; here it is computed after the linking, on $b^*$ and $a^*$. The
   slope statistic is the same either way ($\log A$ shifts every $\ell_j$ equally), and the location
   statistic is the same when $A = 1$ (Rasch); otherwise the transformed version keeps both
   locations on the target scale, which is also the scale of the displacement.
   **Statistic and flag.** `statistic="robust_z"`: $s_j = \max(|z_{a,j}|, |z_{b,j}|)$ (NaN entries
   ignored), default threshold 1.645 (Huynh & Meyer, 2010); `"displacement"`: $s_j = |\delta_j|$,
   default 0.3 logits; `"rmsd"`: $s_j = \mathrm{RMSD}_j$, default 0.1. An item is flagged when
   $s_j > $ `threshold`. The defaults of displacement and RMSD are conventions agreed in #105, not
   derived values; programmes set their own.
   **Purification** (`purify=True`; iterative linking in the sense of Candell & Drasgow, 1988):
   step 0 links on all common items. At each step the statistics are recomputed under the current
   linking and anchor set; if no kept item is flagged the loop stops. Otherwise
   `removal="largest"` removes the flagged item with the largest $s_j$ (ties: the first in item
   order) and `removal="all"` removes every flagged item, in decreasing $s_j$; the linking is
   repeated on the remaining items. Removals never take the anchor set below `min_items` (default
   2): when no item can be removed the loop stops with a `ScreeningWarning`, and so it does when
   `max_iter` removal steps are used while kept items are still flagged. `purify=False` computes the
   statistics once, under the linking on all common items, and removes nothing.
   **Result** (`CommonItemScreeningResult`): `table` (one row per common item under the final
   linking: `item`, `target_item`, `model`, `a_source` / `b_source` (transformed), `a_target` /
   `b_target`, `log_ratio_a`, `difference_b`, `displacement`, `robust_z_a`, `robust_z_b`, `rmsd`,
   `statistic`, `flagged`, `kept`, `iteration_removed` (nullable integer)), `link` (final
   `LinkResult`), `initial_link`, `kept_items`, `removed_items` (in removal order), `history` (one row
   per step: `iteration`, `n_items`, `A`, `B`, `criterion`, `converged`, `removed`).
   `stack_screening_tables({administration: result, ...})` stacks the tables of several
   administrations screened against one base form, with an `administration` column first.
   **Not included**: likelihood-ratio or Wald DIF tests inside one multiple-group fit
   (`FitResult.dif()`, #104), robust linking criteria that down-weight instead of removing items,
   linking error over chains, multidimensional screening.

## 23. IRT true-score and observed-score equating, raw-to-scale tables (#106)

1. **Scope and API (Decision, owner 2026-11-26: the API and scope proposed in #106)**:
   unidimensional models, every item family, single- and multiple-group fits.
   - `irt_equate(new, old, *, method="true_score", new_items=None, old_items=None, link=None,
     new_group=None, old_group=None, population="new", synthetic_weight=None)` →
     `IRTEquatingResult` converts every summed score $x=0,\dots,X_{\max}$ of the new form $X$ to
     the scale of summed scores on the old form $Y$. `new` and `old` are `FitResult`s whose
     $\theta$ scales coincide (FIPC, a concurrent calibration, or the same fit with
     `new_items` / `old_items` naming the items of each form), or `link=` is a `LinkResult` that
     maps the scale of `new` onto that of `old`, $\theta_Y = A\theta_X + B$ (§16.5). The common
     scale is always the old form's. The source and target groups of `link` must be `new_group`
     and `old_group`. This section is written for one factor; observed-score equating for $D>1$ is
     in §35.17.
   - `score_distribution(res, *, items=None, group=None)` → DataFrame `score`, `probability`:
     the model-implied summed-score distribution of a form in the fitted population of a group.
   - `scale_table(res, *, slope, intercept, method="true_score", items=None, group=None,
     lowest=None, highest=None, n_digits=0)` → DataFrame `score`, `theta`, `theta_se`,
     `scale_score`, `scale_score_se`, `scale_score_rounded`.
   **Deviation from the #106 sketch.** `synthetic_weight` defaults to `None` and is allowed (and
   required) only with `population="synthetic"`; `population="new"` / `"old"` are the weights 1
   and 0. One argument then never silently overrides the other.
   **Left out** (follow-ups): standard errors of equated scores (delta method through `vcov`),
   kernel smoothing of the model-implied distributions, nonlinear scale transformations,
   multidimensional models.

2. **Form curves on the common scale**: each form is a set of items with kernel parameters
   $\xi_j$ of one group of one fit. With a link, the new form's items are evaluated on their own
   scale at $\theta_X=(\theta-B)/A$, so $P^{X}_{jk}(\theta)=P_{jk}((\theta-B)/A;\xi_j)$; this is
   exactly the transformed item of §16.5 for every kernel, without transforming parameters.
   The test characteristic curve (TCC) is
   $$\tau(\theta)=\sum_j\sum_{k=0}^{K_j-1}k\,P_{jk}(\theta),$$
   categories scored $0,\dots,K_j-1$ as in `expected_score()`. Its asymptotes
   $\tau_{\mathrm{lo}}=\lim_{\theta\to-\infty}\tau$ and $\tau_{\mathrm{hi}}=\lim_{\theta\to\infty}\tau$
   (the sums of the lower and upper asymptotes $g_j$, $u_j$ of 3PL/4PL items, 0 and $K_j-1$ for
   the others) are evaluated at $\theta_X=\mp10^{8}$, where every kernel has reached its limit in
   double precision unless a slope is below about $10^{-6}$. True-score methods need a
   non-decreasing TCC: it is checked on 801 points of $[-20,20]$ (own scale) and a decrease of
   more than $10^{-10}(1+X_{\max})$ raises `SpecificationError` (negative slopes, nominal items
   whose expected score is not monotone). Far in the tails the graded kernel returns NaN for a
   category whose two cumulative probabilities round to the same double (`log1mexp(0)`); there
   the probability has underflowed, and the form's category probabilities set NaN to 0. Curves
   are evaluated on θ arrays padded to a power of 2 of at least 1024 points, so a form compiles
   each curve once whatever the number of scores.

3. **True-score equating (Lord, 1980; Kolen & Brennan, 2014, §6.5)**: for
   $\tau^X_{\mathrm{lo}}<x<\tau^X_{\mathrm{hi}}$, solve $\tau^X(\theta_x)=x$ and set
   $e_Y(x)=\tau^Y(\theta_x)$. **Solver**: safeguarded Newton (Newton–bisection) on all scores at
   once inside one `jit`-ed `lax.while_loop`; the bracket starts at $[-10,10]$ on the form's own
   scale and is doubled (in Python, up to $|\theta|=10^{6}$) until it holds every root;
   $\tau'$ comes from `jax.jvp`. A Newton step that leaves the bracket, or a non-positive
   derivative, is replaced by bisection. Stop when every $|\tau^X(\theta)-x|\le10^{-13}(1+X_{\max})$
   or the bracket is narrower than $10^{-14}(1+|\theta|)$ (at most 300 iterations; not
   converging raises `ConvergenceWarning`).
   **Scores outside the range of the TCC** (Kolen & Brennan, 2014, §6.5, eq. 6.27 and the
   procedure for the highest score): no $\theta$ solves the equation, and the scores are
   equated by linear interpolation between the points $(0,0)$,
   $(\tau^X_{\mathrm{lo}},\tau^Y_{\mathrm{lo}})$ and, at the top,
   $(\tau^X_{\mathrm{hi}},\tau^Y_{\mathrm{hi}})$, $(X_{\max},Y_{\max})$:
   $$e_Y(x)=x\,\frac{\tau^Y_{\mathrm{lo}}}{\tau^X_{\mathrm{lo}}}\ (0\le x\le\tau^X_{\mathrm{lo}}),\qquad
   e_Y(x)=\tau^Y_{\mathrm{hi}}+(x-\tau^X_{\mathrm{hi}})\frac{Y_{\max}-\tau^Y_{\mathrm{hi}}}{X_{\max}-\tau^X_{\mathrm{hi}}}\ (\tau^X_{\mathrm{hi}}\le x\le X_{\max}).$$
   When $\tau^X_{\mathrm{lo}}=0$ (no lower asymptotes) only $x=0$ is in the first range and maps to
   0; when $\tau^X_{\mathrm{hi}}=X_{\max}$ only $x=X_{\max}$ maps to $Y_{\max}$. The `theta`
   column is $-\infty$ for $x\le\tau^X_{\mathrm{lo}}$ and $+\infty$ for $x\ge\tau^X_{\mathrm{hi}}$
   (the limits of $\theta_x$; for $x$ strictly beyond an asymptote there is no solution).

4. **Observed-score equating (Lord & Wingersky, 1984; Kolen & Brennan, 2014, §6.6)**:
   **Populations.** The new population is the fitted latent distribution of `new_group` in `new`
   (nodes and weights as `link()` uses them: Normal, EH, Davidian or mixture, `_fitted_grid`),
   with nodes mapped to the common scale by $A\theta+B$ when a link is given; the old population
   is that of `old_group` in `old`. The synthetic population is
   $w_1\cdot\text{new}+(1-w_1)\cdot\text{old}$ with $w_1$ = 1, 0 or `synthetic_weight`
   (Braun & Holland, 1982).
   **Distributions.** For each form and population, $f(x)=\sum_qL(x\mid\theta_q)w_q$ with the
   Lord–Wingersky likelihood of §18.1 (the existing kernel `summed_score_distribution`,
   `method="recursion"`); in the synthetic population
   $f_s(x)=w_1f_1(x)+(1-w_1)f_2(x)$, the same for $g_s(y)$.
   **Equipercentile step (Decision for #106 owner question 2: option (b))**: flexpyirt keeps
   its own percentile-rank functions for integer scores, tested against flexpyequate
   (`flexpyequate.equate(method="equipercentile")`, a development dependency only). With
   $F$, $G$ the cumulative distributions, $P(x)=F(x-1)+f(x)/2$, and
   $$e_Y(x)=Q^{-1}(P(x)),\quad Q^{-1}_U(p)=\frac{p-G(y_U-1)}{g(y_U)}+y_U-\tfrac12,\ y_U=\min\{y:G(y)>p\},$$
   $Q^{-1}_L(p)=\frac{p-G(y_L)}{g(y_L+1)}+y_L+\tfrac12$, $y_L=\max\{y:G(y)<p\}$, and
   $Q^{-1}=(Q^{-1}_U+Q^{-1}_L)/2$ (Kolen & Brennan, 2014, ch. 2; the two coincide unless some
   $g(y)=0$). This is what flexpyequate, `equate::equate(type = "equipercentile")` and
   equateIRT's OSE compute. A dependency on flexpyequate (option (a)) was not taken because
   flexpyirt would then pull in a second distribution for about 30 lines of NumPy, and
   flexpyequate's design forbids the reverse direction anyway.

5. **Raw-to-scale tables**: `method="true_score"`: $\theta(x)$ as in point 3 on the fit's own
   scale ($\pm\infty$ outside the TCC's range), `theta_se` $=I(\theta)^{-1/2}$ with the test
   information of the form's items (§18.2; NaN where $\theta$ is infinite).
   `method="EAPsum"`: the summed-score EAP and posterior SD of §18.2 computed for the form's items
   under the group's fitted latent distribution (any latent family; equals
   `summed_score_table()` for a whole Normal form). Then
   `scale_score` $=\mathrm{clip}(\text{slope}\cdot\theta+\text{intercept},\text{lowest},\text{highest})$
   (slope $>0$; a missing bound is not applied, so infinite $\theta$ gives $\pm\infty$),
   `scale_score_se` $=\text{slope}\cdot$`theta_se` (not clipped), and `scale_score_rounded` is
   NumPy's `round(scale_score, n_digits)` (half to even; ties do not occur in practice).

6. **Layers**: `_equating.py` (Core, pure JAX: form category probabilities, TCC and its
   derivative, information, the Newton–bisection solver, summed-score distributions and EAPs on
   a grid; NumPy: the equipercentile functions) and `equating.py` (shell: validation, forms from
   fits, the K&B boundary rules, DataFrames, `IRTEquatingResult`). Validated in V51.

## 24. Model comparison and simulation of responses (#109)

1. **Model-comparison table (`compare_fits()`, V54)**: `compare_fits(*results, names=None)` takes
   two or more `FitResult`s of the same responses, ordered from the most restricted model to the
   least restricted, and returns one row per fit: `model`, `n_params`, `loglik`, `aic`, `sabic`,
   `hq`, `bic`, and against the previous row `x2`, `df`, `p`. With $\ell$ the marginal
   log-likelihood, $k$ = `n_params` (EH weights included, §4.8) and $N$ the number of respondents
   (the sum of the weights for weighted fits, as `bic`; §17.4):
   $$\mathrm{AIC}=-2\ell+2k,\quad\mathrm{SABIC}=-2\ell+k\log\tfrac{N+2}{24},\quad
   \mathrm{HQ}=-2\ell+2k\log\log N,\quad\mathrm{BIC}=-2\ell+k\log N$$
   (Akaike, 1974; Sclove, 1987; Hannan & Quinn, 1979; Schwarz, 1978), and
   $X^2_m=2(\ell_m-\ell_{m-1})$, $\mathit{df}_m=k_m-k_{m-1}$, $p_m=\Pr(\chi^2_{\mathit{df}_m}>X^2_m)$
   (Wilks, 1938). This is mirt's `anova(mod1, mod2, ...)`; the criteria share
   `_dif.information_criteria` with `FitResult.dif()` (§16.2), and the column order follows
   `dif()` (`aic, sabic, hq, bic`). **Checks.** `SpecificationError` for fewer than two fits,
   non-`FitResult` arguments, `names` that are not one distinct label per fit, or fits with
   different $N$ (the data themselves are not compared). `FlexpyirtWarning` (not an error, as
   mirt) when $\mathit{df}\le0$ (then $p$ is NaN: the fits are not ordered from the most
   restricted model), when $X^2<0$ while parameters are added (a non-nested pair or a local
   maximum; $p$ is computed at $X^2=0$, i.e. 1), and when a fit has active priors (as
   `FitResult.aic`). **Not checked.** Nesting cannot be verified from two fits, and no boundary
   correction is made (a variance fixed at 0, fewer mixture components, `DavidianCurve` against
   `Normal`, §16.4): both are the caller's responsibility and are stated in the docstring.
   `df` is a nullable integer column (`Int64`), NaN in the first row.
2. **Simulation of responses (`simulate_responses()`, V54)**: `simulate_responses(source, *,
   n_obs=None, key, parameters=None, theta=None, group=None)` returns `SimulatedData`
   (`responses`: a DataFrame with the item names and `int64` codes $0..K-1$, accepted by `fit()`;
   `theta`: $(N,)$ or $(N,D)$; `group`: labels or `None`). Random numbers come from an explicit JAX
   PRNG key (as `score(method="PV")`): the key is split into one key for $\boldsymbol\theta$
   (split again per group) and one for the $N\times J$ uniforms, so a draw is reproducible from
   `key`. **Responses.** With the category probabilities $P_{jk}(\boldsymbol\theta_i)$ of the
   fitted kernels (`_core._item_log_probs`, jitted; `compile_problem(nodes=)` puts the drawn points
   in place of the grid and leaves out the bifactor / two-tier reduction, so no quadrature is
   built and its limits on the number of factors do not apply: up to 9 factors, and fits with
   `Quadrature.adaptive_qmc()`), each response
   is drawn by inversion of one uniform number,
   $$X_{ij}=\min\{k:\ u_{ij}\le F_{jk}(\boldsymbol\theta_i)\}=\#\{k<K_j-1:\ u_{ij}>F_{jk}\},\qquad
   F_{jk}=\textstyle\sum_{c\le k}P_{jc}$$
   (Devroye, 1986, §III.2); the last cumulative probability is never compared, so round-off in
   $\sum_cP_{jc}$ cannot give a category beyond $K_j-1$. **Latent draws** per group, from the
   fitted (or specified) distribution:
   - `Normal`: $\boldsymbol\mu+\mathbf L\mathbf z$, $\mathbf{LL}^\top=\boldsymbol\Sigma$ built
     from `mean_m`, `var_m` and `cor_ij` (correlations absent from the table are 0: bifactor
     factors, two-tier specific factors);
   - `NormalMixture`: component $c\sim\mathrm{Cat}(\boldsymbol\pi)$, then $N(\mu_c,\sigma_c^2)$
     with the standardized components of `mixture_components` (§16.7), so the draws have mean
     $\mu$ and variance $\sigma^2$ exactly in expectation;
   - `DavidianCurve`: the continuous density $f_k$ of §16.4. $z$ is drawn from
     $h_k(z)=P_k(z)^2\varphi(z)$ by inverting its CDF (trapezoidal rule on 24 001 points of
     $[-12,12]$, linear interpolation; the truncated mass is below $10^{-16}$ for $k\le10$), then
     $\theta=\mu+\sigma(z-\mu_Z)/\sigma_Z$;
   - `EmpiricalHistogram`: the quadrature nodes with the fitted weights. The fitted distribution
     *is* this discrete distribution (§4.4), so the draws take the grid values only; jittering
     within a bin would simulate from a distribution that was not fitted.
   The likelihood uses grid-normalized versions of the continuous densities (§4.4); on the
   default grids the difference is far below Monte Carlo error. **Sources.** A `FitResult` uses
   its estimates (`parameters["estimate"]`, `_eta`, `_eh_weights`). A `Model` needs
   `parameters`, an item bank as for `Model.fix_from()` in the slope–intercept parameterization
   with every item parameter (any item parameter left free raises `SpecificationError`); the
   table is built by `build_table` on dummy responses that contain every category, and the latent
   values are the specification's (`Normal` mean / var, factor correlations 0, `NormalMixture`
   starting shape). `EmpiricalHistogram` and `DavidianCurve` have no shape before fitting and
   raise unless `theta` is given. **Sizes.** `n_obs` is an integer (per group for a
   multiple-group model) or a mapping group → size (groups left out get none); rows are ordered
   by group. With `theta` ($(N,)$ / $(N,1)$ for one factor, $(N,D)$ otherwise), `n_obs` is
   omitted and a multiple-group model needs `group=` labels, one per row. **Left out** (#109):
   missing-data mechanisms and test designs (the user masks `responses`), recovery-study
   drivers, parametric bootstrap of fit statistics and adaptive testing.
   `FitResult._simulate_responses` (unidimensional `Normal`, used by model-based parallel
   analysis, §16.11) is kept as it is so that its random stream and validated results do not
   change.

## 25. Person fit and residual item fit (#108)

1. **Scope and API (V53, #108)**: `FitResult.person_fit(data, *, method="EAP", group=None,
   item_names=None, statistics=("lz", "infit", "outfit"))` returns one row per respondent with
   `theta`, the requested statistics (`lz`, `lz_star`, `infit`, `z_infit`, `outfit`, `z_outfit`)
   and `n_items` (answered items). `FitResult.item_fit(data, *, statistics=("s_x2",),
   method="EAP", ...)` gains `"infit"` and `"outfit"`; the default stays S-X2 (§15.40), so
   existing calls do not change, and the residual columns are merged onto the S-X2 table when
   both are requested. Unidimensional models (one or several groups, every item family, any
   latent distribution `score()` supports for the chosen estimator); missing responses are
   skipped. `method` is the ability estimator of `score()` restricted to the point estimators
   EAP, MAP, ML and WLE (PV and EAPsum raise). Every statistic is evaluated at the respondent's
   estimate $\hat\theta$ with the respondent's group's item parameters. Owner decisions taken
   in #108: a method on `FitResult` (as `item_fit()`), `statistics=` on `item_fit()` rather than
   a separate method, infit / outfit allowed for every item family (as mirt; their reference
   distribution is derived for Rasch-family models, so for other models they are descriptive
   and the guide says so), and $l_z^*$ validated by an R recomputation (item 5).
   Out of scope: nonparametric person fit (U3, $H^T$, caution indices), CUSUM, resampling
   p-values, TAM's marginal infit / outfit, multidimensional models.
   **Layers.** `_personfit.pattern_statistics` (jit, `vmap` over the unique patterns of the
   compiled problem) returns per pattern $l_z$, $l_z^*$, the number of answered items and the
   per-item residual moments $r_{pj}^2$, $W_{pj}$, $C_{pj}$ (NaN for unanswered items);
   derivatives in $\theta$ come from JAX autodiff (`jacfwd` of each kernel's `log_prob`).
   `_personfit.mean_square` forms the mean squares and $z$ values in NumPy along the item axis
   (persons) or the person axis (items, within each group).
2. **$l_z$ (Drasgow, Levine & Williams, 1985)**: with $A$ the answered items and
   $P_{jk}=P_{jk}(\hat\theta)$,
   $$l_0=\sum_{j\in A}\log P_{jy_j},\qquad
   \mathrm E(l_0)=\sum_{j\in A}\sum_k P_{jk}\log P_{jk},\qquad
   \mathrm{Var}(l_0)=\sum_{j\in A}\Big[\sum_k P_{jk}(\log P_{jk})^2-\Big(\sum_k P_{jk}\log
   P_{jk}\Big)^2\Big],$$
   $l_z=(l_0-\mathrm E(l_0))/\sqrt{\mathrm{Var}(l_0)}$, the polytomous form of mirt's `Zh`
   (mirt writes the variance as $\sum_{k\ne k'}P_kP_{k'}\log P_k\log(P_k/P_{k'})$, the same
   quantity). Terms with $P_{jk}=0$ contribute 0.
3. **$l_z^*$ (Snijders, 2001; polytomous items: Sinharay, 2016)**: $l_z$ evaluated at
   $\hat\theta$ instead of $\theta$ has variance below 1. Write
   $l_0-\mathrm E(l_0)=\sum_j a_j$ with $a_j=\log P_{jy_j}-\sum_k P_{jk}\log P_{jk}$ (mean 0) and
   let the estimator solve $\sum_j b_j(\theta)+r_0(\theta)=0$ with $b_j=\partial\log
   P_{jy_j}/\partial\theta$. A first-order expansion of $\sum_j a_j(\hat\theta)$ around $\theta$,
   with $\mathrm E[\partial a_j/\partial\theta]=-\mathrm{Cov}(a_j,b_j)=-\sum_k P'_{jk}\log P_{jk}$
   and $\hat\theta-\theta\approx(\sum_j b_j+r_0)/\sum_j I_j$, gives
   $$l_z^*=\frac{l_0-\mathrm E(l_0)+c\,r_0(\hat\theta)}{\tau},\quad
   c=\frac{\sum_j\sum_k P'_{jk}\log P_{jk}}{\sum_j I_j},\quad
   \tau^2=\sum_j\Big[\mathrm{Var}(a_j)-2c\sum_k P'_{jk}\log P_{jk}+c^2I_j\Big],$$
   all at $\hat\theta$, with $I_j=\sum_k P'^2_{jk}/P_{jk}$. For dichotomous items this is
   Snijders' $l_z^*$ with $w_j=\log(P_j/Q_j)$ and $r_j=P'_j/(P_jQ_j)$. The estimator's term is
   $r_0=0$ for ML, $r_0=-(\theta-\mu_g)/\sigma_g^2$ for MAP (the group's normal prior, §15.22)
   and $r_0=I'(\theta)/(2I(\theta))$ for WLE — flexpyirt's WLE maximizes $\log L+\tfrac12\log I$
   (§15.24), so its $r_0$ uses $I'=\partial I/\partial\theta$, which equals Warm's
   $\sum_jP'_jP''_j/(P_jQ_j)$ for 1PL / 2PL items but not for 3PL / 4PL. EAP has no estimating
   equation of this form, so `"lz_star"` with `method="EAP"` raises.
4. **Residuals, infit and outfit (Wright & Masters, 1982)**: with category scores
   $0,\dots,K_j-1$, $E_j=\sum_k kP_{jk}$, $r_j=y_j-E_j$, $W_j=\sum_k(k-E_j)^2P_{jk}$ and
   $C_j=\sum_k(k-E_j)^4P_{jk}$, over the $n$ answered items of a respondent (or the $N_j$
   respondents who answered item $j$):
   $$\mathrm{outfit}=\frac1n\sum\frac{r^2}{W},\quad
   q_{\mathrm{out}}^2=\frac1{n^2}\sum\frac{C}{W^2}-\frac1n,\qquad
   \mathrm{infit}=\frac{\sum r^2}{\sum W},\quad
   q_{\mathrm{in}}^2=\frac{\sum(C-W^2)}{(\sum W)^2},$$
   $q$ capped at 1.4142 and $z=(\mathrm{MS}^{1/3}-1)(3/q)+q/3$ (Wilson–Hilferty). Category
   scores $0,\dots,K_j-1$ are used for every family, nominal included (as mirt). $W_j$ is
   floored at $\sqrt{10^{-5}}$ whenever $W_j^2<10^{-5}$ (mirt's guard at extreme $\hat\theta$).
   Item statistics are computed within each group in a multiple-group model (as mirt's
   `itemfit()` on `multipleGroup` fits); weighted fits raise (as S-X2).
5. **Differences from mirt and validation**: (a) person `z_outfit` uses $n^2$ (answered items)
   under the square root; mirt's `personfit()` uses $J^2$ (all items) and takes an absolute
   value, which differs only for rows with missing responses. Item `z_outfit` uses each item's
   respondent count $N_j$; mirt's `itemfit()` writes `colSums((C / W^2) / N^2)` with `N` a
   length-$J$ vector, which R recycles down the rows instead of across the columns, so its
   `z.outfit` is off when the items have different counts (missing responses) and right
   otherwise. (b) A non-finite $\hat\theta$ (ML on an all-lowest or
   all-highest pattern, all-missing rows) gives NaN statistics and is skipped in item
   statistics; mirt replaces $\pm\infty$ by the most extreme finite estimate $\pm0.1$.
   (c) mirt sets a picked probability below machine epsilon to 1 in $l_0$; flexpyirt keeps the
   log-probability. V53 compares $l_z$ and person infit / outfit with mirt's `personfit()`,
   person and item $z_{\mathrm{out}}$ with the formulas above on mirt's own residual moments
   (and with mirt's values on complete data), item infit / outfit with
   `itemfit(fit_stats = "infit")`, lz, infit and outfit for a Rasch model
   with `sirt::personfit.stat()`, and $l_z^*$ with an R recomputation from the formulas of
   item 3 (`probtrace()` with central differences, `iteminfo()`; compared for
   $|\hat\theta|\le10$, beyond which the differences lose precision) and with a 2PL closed form
   and a simulation of its null distribution in the unit tests: no installed R package
   implements $l_z^*$ (`PerFit::lzstar` could not be installed, and it covers dichotomous items
   only). The $l_z^*$ entry is listed in the user documentation only if the owner accepts this
   validation (#108).

## 26. Many groups: the group-blocked E-step (#79)

1. **Problem.** Before #79 the E-step evaluated every pattern under every group: the log joint was
   `einsum("pjk,gjqk->pgq")` followed by selecting each pattern's own group, and the expected
   counts were `einsum("pg,pjk,pq->gjkq")` with the group one-hot. Both cost
   $O(P\,G\,J\,K\,Q)$ time and $O(P\,G\,Q)$ memory, $G$ times the work that is needed, and
   Oakes' cross term (§15.20) unrolled a Python loop over the groups inside jit, so its compile
   time and the number of pattern-chunk passes grew linearly in $G$. Each pattern belongs to
   exactly one group; the latent parameters were already stacked as `(G, L)` and the latent
   M-step was already one `vmap` over groups (§4.4, §14).
2. **Decision: group blocks.** `compile_problem` splits each group's (real) pattern rows into
   blocks of a common size $B$ and records them in a `GroupBlocks` pytree:
   `rows (N_B, B)` (indices into the flat pattern arrays; padding slots hold the sentinel $P$),
   `group (N_B,)` (the block's group) and `last (N_B,)` (whether the block is the last of its
   group). Blocks are ordered group-major. The flat `(P, J)` pattern layout of
   `CompiledProblem` is unchanged, so every caller outside the E-step (scoring, item fit,
   person fit, M2, JSI, robust SEs) keeps working; the block index is derived data and is built
   only in `compile_problem` (no code replaces `y`'s rows, `group` or `counts` of a compiled
   problem). Padding slots read a zero-count, all-missing row, so they contribute nothing.
   - **Block size**: $B\in\{8,16,\dots,1024\}$ minimizing
     $\sum_g\lceil P_g/B\rceil B + 64\,N_B(B)$ (padded rows plus a per-block overhead of 64
     rows), ties to the larger $B$. The total padding is at most $G(B-1)$ rows. (Padding $N_B$
     to a multiple of 8 was tried and dropped: with two groups it tripled the E-step work.)
   - **When**: every non-reduced model with $G\ge2$. Single-group models ($G=1$) and bifactor /
     two-tier models (§17.1, whose E-step is factorized over block grids) keep the flat path;
     `CompiledProblem.blocks` is `None` there.
3. **Blocked E-step.** For block $b$ with group $g=g(b)$ and rows $p\in b$,
   $$\lambda_{pq}=\log w_{gq}+\sum_f\sum_{j,k}\mathbf 1[y_{pj}=k]\log P^{(g)}_{jkq},\qquad
   h_{pq}=\mathrm{softmax}_q\lambda_{pq},$$
   $$\bar n_{gq}=\sum_{b:g(b)=g}\sum_{p\in b}c_ph_{pq},\qquad
   \bar r_{gjkq}=\sum_{b:g(b)=g}\sum_{p\in b}c_p h_{pq}\mathbf 1[y_{pj}=k].$$
   The item tables $\log P^{(g)}_{jkq}$ `(G, J_f, Q, K_f)` and latent log weights `(G, Q)` are
   computed once per E-step (unchanged); each block gathers its own group's slice and does one
   `(B, J_f K_f) x (J_f K_f, Q)` product per family. The blocks are folded with `lax.scan`
   ($M$ blocks per step under `vmap`, §26.10), accumulating $\bar n$ and $\bar r$ in place at
   the block's group (`.at[g].add`), so peak memory is $O(G J K Q + M B J K Q)$ independent of
   $N_B$; the per-block posteriors
   $h$ `(N_B, B, Q)` are scattered back to the flat `(P, Q)` rows (padding rows of the flat
   layout, which are in no block, get $\lambda_{pq}=0$ and count 0). The marginal
   log-likelihood, EAP, plausible values, the Hessian SE (autodiff through the scan) and the
   E-step all go through this path. Cost: $O(N_B B\,J K Q)$ instead of $O(P G J K Q)$.
   The sums run in a different order than the flat path, so results agree to rounding
   ($\sim10^{-12}$ relative), not bit for bit (regression test in `tests/test_many_groups.py`).
4. **Oakes' cross term** (§15.20) becomes one `lax.scan` over the blocks: each block adds its
   category co-occurrences to the running group's $C_{q}$ (upper triangle, `(Q, D(D+1)/2)`; §15.20) and its
   $\bar s_p\bar s_p^\top$ term to $T_2$; on the last block of a group (`last`) a `lax.cond`
   adds $\sum_q L_{gq}^\top C_q L_{gq}$ to $T_1$ and resets $C$. The group's score tables are
   gathered with the dynamic block group once per block (sub-chunks of a block reuse them, and
   sub-chunks of padding rows only are skipped by `lax.cond`), so the traced program no longer
   depends on $G$ (compile time constant in $G$).
5. **Latent distributions.** The latent parameters stay stacked `(G, L)` with `free_index`
   `(G, L)`; the latent M-step, Oakes' own Hessian and the latent score tables are `vmap`ped
   over groups. Every group shares one latent family and one static shape $L$ (§4.4, #75 for
   Davidian / mixture per group, §27); no Python loop over groups runs inside jit.
6. **API.** `Model.with_groups()` also accepts one positional mapping
   (`with_groups({"ref": Normal.standard()} | {s: Normal.free() for s in schools})`;
   insertion order defines the groups and the first is the reference), so non-identifier group
   labels and hundreds of groups need no `**` unpacking; anchors / invariance are declared once
   with `equal_across_groups()` as before, and `FitResult.latent` is already one DataFrame row
   per group.
7. **Out of scope / limits (follow-ups).** (a) Group-specific item parameters for many groups:
   each item's local vector has up to $G\,P_f$ slots and its Newton Hessian is dense
   (§14.2), so fully non-invariant items scale as $O(G^2)$ per item; anchored designs with
   invariant items are unaffected. (b) `se="crossprod"` / `"sandwich"` differentiate each
   pattern with respect to every group's tables (§17.5), so their chunk size shrinks as $1/G$.
   (c) Bifactor / two-tier multiple-group models keep the $G$-fold flat E-step. #153 left this
   out: both the factorized log joint (`_bifactor_parts`) and the count accumulation
   (`_bifactor_e_step`, an `einsum` over the group one-hot) are $G$-fold, so blocking them means
   a blocked rewrite of both plus the EAP and Oakes paths of reduced models, for designs that
   rarely have more than a few groups.
8. **Validation.** Regression: the blocked and flat paths agree on small $G$ (estimates,
   log-likelihood, Oakes and Hessian SEs, EAP) to $10^{-10}$. V55: a 2PL with $G=10$ groups and
   anchored invariant items against mirt `multipleGroup` (VALIDATION.md). Benchmarks for
   $G=10,50,200$ (flexpyirt-tutorials, §16.25; compile time, warm time, peak memory) against mirt.
9. **Invariant items are evaluated once (#153).** An item whose parameters are the same in every
   group (every group maps each parameter to the same local slot, and fixed parameters have the
   same value; anchors and fully invariant items) is flagged in `FamilyBlock.invariant` (a
   static tuple built by `compile_problem` for $G\ge2$; empty for one group). By the
   distributive law
   $$\sum_g\sum_{q,k}\bar r_{gjkq}\log P_{jk}(\theta_q;\xi_j)
   =\sum_{q,k}\Big(\sum_g\bar r_{gjkq}\Big)\log P_{jk}(\theta_q;\xi_j),$$
   the item M-step (§4.3, §14.2) and Oakes' own Hessian (§15.20) of such an item sum its expected
   counts over groups first and evaluate the item once, as one group (group axis of length 1),
   instead of $G$ times. A family with both kinds is split into two static subsets (invariant
   pooled, the rest per group), each `vmap`ped over its items. The E-step item tables, the
   Oakes score tables (which are centered per group) and $Q(\eta\mid\eta')$ are unchanged; they
   cost $O(GJKQ)$, small next to the Newton solves. Only the summation order changes: one Newton
   step agrees to rounding, and converged M-steps agree to about $\sqrt{\varepsilon}$, the
   resolution of the non-decreasing line search on a flat optimum (regression tests in
   `tests/test_many_groups.py`). At $G=200$ (`manygroups_2pl_g200`) one M-step drops from about
   340 ms to 30 ms.
10. **Super-batched blocked E-step (#153).** A sequential `lax.scan` over $N_B$ small blocks
    leaves each step a small matmul. The blocked E-step now takes $M$ blocks per scan step and
    evaluates them together with `vmap`; each block returns its $\bar n$ `(Q,)` and $\bar r$
    `(J_f, K_f, Q)` contributions, added at the blocks' groups with one scatter-add per step
    (repeated groups add). $M$ is the largest number of blocks whose working set (one-hots
    $B\sum_fJ_fK_f$, log joint and posterior $2BQ$, gathered tables and count contributions
    $2Q\sum_fJ_fK_f$, in floats) fits in `_E_STEP_BATCH_BYTES` (32 MiB), at most $N_B$; the
    block list is padded to a multiple of $M$ with blocks of sentinel rows (count 0). Peak memory
    stays bounded independent of $N_B$. Results again differ from the sequential fold only in
    summation order. The blocked log joint (`lax.map` with a batch size) already worked this way.
11. **Measured (#153).** Warm `fit()` time (s), `benchmarks/run_flexpyirt.py --quick`, against
    develop with #151/#152, back to back on 8 pinned cores of a shared machine (load 4–50, so
    indicative), plain EM / SQUAREM with `se=None`: `manygroups_2pl_g10` 1.78 → 0.83 / 0.40 → 0.26;
    `manygroups_2pl_g50` 15.0 → 4.96 / 4.01 → 1.92; `manygroups_2pl_g200` 142 → 35.8 / 42.4 → 14.6.
    With `se="oakes"` the G = 200 plain fit goes from 136 to 38.1 s. Single-group 2PL (5000×40) is
    unchanged (0.29 → 0.33 s plain, within the noise; no item is pooled and one block per step).
    Iteration counts are the same for plain EM; SQUAREM stops one to eight iterations apart on the
    flat G = 50 / 200 optima (log-likelihood within 1e-3).

## 27. Davidian curves and normal mixtures per group (#75)

1. **Scope.** `DavidianCurve` (§4.4, §16.4) and `NormalMixture` (§4.4, §16.7) become valid latent
   distributions of `with_groups()` models: each group has its own mean, variance and shape
   (Davidian angles $\boldsymbol\phi_g$; mixture raw means, raw variances and logits), with one set
   of item parameters linked by anchors (or fixed by `fix_from()` under FIPC). Unidimensional
   models on equispaced grids only (as for one group).
2. **One family per model (decision).** Every group uses the same class with the same `degree`
   (Davidian) or `n_components` (mixture); mixing families (e.g. a `Normal` reference group and
   `DavidianCurve` focal groups) or degrees raises `SpecificationError`. Reasons: the latent block
   is stacked `(G, L)` with one static kind (§26.5), so mixing would need per-group padding of
   $L$ and a `lax.switch` that evaluates every family in every group; and the main use is already
   covered without it, because a Davidian curve with $\boldsymbol\phi=\mathbf 0$ **is** the normal
   density: a group that should stay normal in a Davidian model gets its `phi_*` rows fixed at 0
   in the parameter table (`table=`), which gives exactly $N(\mu_g,\sigma^2_g)$ on the grid. A
   mixture has no such exact normal member (a component weight would have to be 0), so a normal
   group in a mixture model is not offered.
3. **Identification.** As for `Normal` (§4.5, §14.5): by default the reference group is
   standardized (`mean = 0`, `var = 1` fixed, shape free, as in one group), and each focal group
   frees `mean` / `var` through `DavidianCurve(k, free_mean=True, free_var=True)` /
   `NormalMixture(k, free_mean=True, free_var=True)`, checked by the same anchor graph (the latent
   rows are named `mean` and `var` for every family). Each group's shape is identified by its own
   data as in one group (the analytic standardization of §16.4 / §16.7 separates shape from
   location and scale). FIPC: `fix_from()` fixes the items and every group may free its mean and
   variance.
4. **Core.** Nothing new: `LatentBlock` already holds `(G, L)` parameters with a static
   `(davidian_degree, mixture_components)`; the log weights, the latent M-step (masked Newton on
   $\sum_q\bar n_{gq}\log w_{gq}$), Oakes' own Hessian and the latent score tables are `vmap`ped
   over groups, and the E-step is group-blocked for $G\ge2$ (§26). EM stays monotone and Oakes'
   identity exact per group.
5. **Outer layer.** `FitResult.latent` gives one row per group (mixtures with the standardized
   components per group); the degenerate-mixture warning (§16.7) runs per group and names it;
   EAP / ML / WLE / PV scoring use the respondent's group density (MAP stays unavailable, §16.4,
   §16.7); `item_fit()` (S-X2, Orlando & Thissen, 2000) uses each group's quadrature weights
   $w_{gq}$ in the Lord–Wingersky expected table, which only needs the weights, so it is enabled
   for Davidian and mixture models with one or several groups (the free latent parameters of the
   group, shape included, are subtracted from the degrees of freedom as for `Normal`); `link()`
   with default weights integrates over the chosen group's fitted density (unchanged);
   `simulate_responses()` draws from each group's density (unchanged); JSON stores each group's
   latent spec as for one group, so the format is unchanged (`schema_version` stays 8).
   SEs: `oakes` and `hessian`; `crossprod` / `sandwich` stay unavailable (§17.5). Still rejected
   for these families: `m2()`, `information()`, `EAPsum`.
6. **Validation (V56).** mirt `multipleGroup()` has no per-group Davidian with free mean and
   variance ("not currently supported") and its `dentype = "mixture-k"` is a latent-class model,
   not a per-group mixture density. As V19 and V22 do for one group, V56 fits the exact
   discretized model in mirt through `multipleGroup(customGroup = createGroup(...))` with the
   standardized density normalized on the grid (Davidian via `dcurver::ddc`; the mixture with each
   component normalized on the grid, then mixed), polishes mirt's solution by Newton steps on an
   independent R marginal log-likelihood, and records the R Richardson-Hessian SEs, mirt's Oakes
   SEs, EAPs computed in R from `probtrace()`, and S-X2 per group from `itemfit()` on single-group
   mirt objects with the same `customGroup` fixed at the group's estimates.

## 28. Cold start: compilation and preprocessing (#154)

Measured on a shared 16-core x86 Linux machine pinned to two cores (`taskset -c 8,9`), 61
quadrature points, `TOL = 1e-4`; each number is a fresh process. Cold fits there take 4–17 s,
almost all of it JAX tracing and XLA compilation; Python preprocessing is 0.05–0.1 s for one or
two groups.

1. **SQUAREM: one EM map per loop pass (adopted).** Before #154 the SQUAREM `while_loop` body
   contained three copies of the EM map $F$ (E-step and M-step): $\theta_1=F(\theta_0)$,
   $\theta_2=F(\theta_1)$ and the stabilizing $F(\theta')$, plus the log posterior of the
   safeguard. XLA compiles each copy separately, so SQUAREM compiled 2.9–4.5 s longer than plain
   EM. The loop now runs one EM map evaluation per pass and keeps a `phase`
   (0, 1, 2 = which of the three evaluations is next) in its state (`_SquaremState`):
   phase 0 stores $\theta_1$ and the log-likelihood and log posterior at $\theta_0$; phase 1 forms
   $r,s,v$, the step length and the backtracked candidate exactly as before (§4.6) and either
   sends $\theta'$ to phase 2 or accepts $\theta_2$ (fallback, 2 evaluations); phase 2 accepts
   $F(\theta')$ (3 evaluations). An iteration ends only in phase 1 (fallback) or 2, and only then
   are the iteration counter, the change and the histories updated (`mode="drop"` writes for the
   other passes) and the stopping rule checked. The arithmetic and its order are those of the
   three-copy body, so estimates, histories, iteration and evaluation counts are unchanged (the
   test suite's SQUAREM tests and mirt comparisons pass unchanged). The EH variant
   (`_squarem_eh`, §15.36) does the same on $(\eta,\sqrt w)$. Compile time (trace + lower + XLA,
   two repetitions):

   | case | plain EM | SQUAREM before | SQUAREM after |
   |---|---|---|---|
   | 2PL 1000 × 20 | 3.7–3.8 s | 6.6–7.0 s | 4.3–4.9 s |
   | GRM(4) 2000 × 20 | 4.9–5.7 s | 8.4–10.0 s | 4.3–4.6 s |
   | 2-group 2PL 6000 × 30 | 5.0–6.2 s | 8.6–10.7 s | 6.6–8.3 s |

   HLO text size drops from 2.4× to 1.2–1.3× that of plain EM. Warm time is unchanged within
   noise (the loop runs up to three times as many passes, each with a `lax.switch`).
   - **Rejected: the EM map as a nested `jax.jit` subroutine** (the proposal in #154). JAX traces
     and lowers the subroutine once (trace + lower 0.9–1.4 s shorter), but XLA's CPU pipeline
     inlines every call before optimizing, so XLA time did not change (2PL 4.8–5.2 s vs 4.9–5.2 s,
     2-group 8.0–10.6 s vs 6.2–7.8 s). Superseded by the phased loop, which needs no subroutine.
2. **`enable_compilation_cache(path=None, *, min_compile_time=0.0)` (adopted, opt-in).** Importing
   flexpyirt never touches the JAX configuration (CLAUDE.md principle 4); this public function is
   the explicit call that sets `jax_compilation_cache_dir` (default: the OS user cache directory
   plus `flexpyirt/jax`) and `jax_persistent_cache_min_compile_time_secs` (default 0, because
   JAX's 1 s threshold skips most of flexpyirt's programs). A later process with the same shapes
   loads the compiled executables; results are bit-identical (a test runs two processes and
   compares). The cache key includes the shapes, so a different padded pattern count (§4.1) or
   group count compiles again. JAX reads the directory when it first writes or reads an entry, so the
   call also works after other JAX code has compiled (tested); programs compiled before the call
   are not written. CI keeps its own `JAX_COMPILATION_CACHE_DIR` (CONTRIBUTING.md).
3. **Pattern compression on packed rows (adopted).** `compress_patterns` used
   `np.unique(np.column_stack([group, y]), axis=0)`, which sorts the $(N, J+1)$ rows as
   structured records. Each column is now shifted by its minimum and packed as a bit field of
   $b_c=\lceil\log_2(\max_c-\min_c+1)\rceil$ bits (at least 1) into `uint64` words, most
   significant first (`_pack_rows`): binary items with missing values take 2 bits, 32 items per
   word. The packing is injective and order preserving, so `np.unique` on one word (or `lexsort`
   on several) gives exactly the old unique rows, order, counts and inverse (no hashing, so no
   collisions to check). Hypothesis tests compare with the old implementation. The gain is
   10–40 ms on the benchmark data (N ≤ 40 000, J ≤ 40); it grows with $N$ and $J$.
4. **Preprocessing at many groups (adopted).** At $G=200$ (`manygroups_2pl_g200`, 40 000 rows)
   `prepare` + `compile_problem` took 1.2 s. The two hot spots were not the ones #154 named:
   `coerce_groups` rebuilt a set of all $N$ labels once per group (0.69 s; now one `np.unique`
   of the labels and a lookup of the distinct ones), and `_check_identification` filtered the
   table once per group and iterated a pandas `groupby` over the free ids (0.59 s; now NumPy
   arrays of group codes, one `np.unique` of the (free id, group) pairs for the union-find, and a
   `bincount` for the single-anchor warning). `build_table` now builds the item rows once and
   repeats them per group (they depend only on the item: fixed values, priors and starting values
   are keyed by item and parameter) as columns instead of one `dict` per row (0.16 s → 0.12 s).
   Total 1.2 s → 0.52 s; the parameter table, every compiled array, the identification errors and
   warnings are identical to before on 16 models (one and several groups, EH, Davidian, priors,
   equal-across-items, two factors). `compile_problem`'s per-(group, item, parameter) loop
   (0.1 s at $G=200$) was left as it is: the remaining costs are spread over many small checks,
   each at most 0.16 s, next to several seconds of compilation.

## 29. Optional float32 warmup and pattern-axis sharding (#156)

1. **Problem.** Consumer GPUs run `float64` at 1/32–1/64 of their `float32` rate, and `float32`
   halves memory traffic everywhere. The estimates and the information matrix need `float64`
   (principle 4 of CLAUDE.md): `float32` resolves about $10^{-7}$ relative, so a log-likelihood
   of $-4.5\times10^{5}$ is known only to about 0.03 and the Newton/SQUAREM safeguards compare
   values at that resolution.
2. **Decision: `BAEM(warmup_dtype="float32")`, off by default.** With the option,
   `fit()` (`_run_em`) first runs the same jitted `em` / `squarem` on
   `_core.cast_floats(problem, float32)` (every floating leaf of `CompiledProblem` cast; integer
   leaves, static fields and the pytree structure unchanged) from `eta0` cast to `float32`, until
   the largest change is below `warmup_tol` $=\max(10\,\mathtt{tol},10^{-3})$. The result is cast
   back to `float64`, clipped to the `float64` bounds (a bound rounded to `float32` may lie
   slightly outside), and EH weights are renormalized. Then the usual `float64` run on the
   **original** problem starts there and stops at `tol`; `loglik`, `log_posterior`, `history`,
   `n_iter`, the convergence warning and the SEs all come from it. If the warmup's
   log-likelihood, log posterior, estimates or EH weights are not finite, it is discarded with a
   `FlexpyirtWarning` and the `float64` run starts from `eta0` (then bit for bit the default).
   `FitResult.n_warmup_iter` counts the `float32` iterations; JSON schema 10 stores
   `method.warmup_dtype` and, when positive, `n_warmup_iter`. The `fit()` x64 check is unchanged
   (since §44 the option needs the flag) and no global config is touched; with `warmup_dtype=None` no `float32` code runs, so the
   default is bit for bit unchanged.
3. **Why the core needed no change.** The Core creates its arrays with the dtypes of its inputs
   (`dtype=prob.nodes.dtype`, `eta0.dtype`, Python scalars are weakly typed), so the whole EM
   traces in `float32` from a cast problem. One constant does not scale: the EH moment check of
   SQUAREM (`< 1e-10`, §15.34) always fails in `float32`, so the safeguard falls back to the EM
   step there; this only slows the warmup.
4. **Agreement.** Both runs follow one EM path but stop at different points, so they agree to
   about `tol` (to the distance between two stopping points of the same linear convergence), not
   bit for bit. V59: the V11 and V14 mirt comparisons pass with the warmup at their usual
   tolerances; against pure `float64` at `tol=1e-7` estimates agree within $10^{-5}$,
   log-likelihood $10^{-8}$ relative, Oakes SEs $10^{-4}$ relative. Caveats (docstring): with
   several maxima (`NormalMixture`, 3PL) a different start can reach a different maximum, and on
   a flat ridge (EH with SQUAREM) the stopping point moves by more than `tol` (0.018 against a
   0.19 gap between pure EM and pure SQUAREM).
5. **Warmup tolerance.** Measured on `2pl_n20000_j40` / `3pl_n5000_j30` (prototype, warm,
   plain EM): `warmup_tol` 1e-3 → 19+9 / 32+19 iterations, 3e-4 → 25+3 / 45+8, 1e-4 → 28+2 /
   54+2 (warmup + `float64`). Tighter warmups did not save more time (a `float32` iteration
   costs about 70% of a `float64` one on CPU) and stop on the `float32` noise floor; the issue's
   $\max(10\,\mathtt{tol},10^{-3})$ is kept and not exposed as an option.
6. **Benchmark (CPU, 2 cores of a shared 16-core Linux machine, `taskset -c 12,13`, 61 points,
   `tol=1e-4`, warm = median of 3).** Base = #153 WIP tip `738120b`; new = this branch with the
   default; warmup = this branch with `--warmup-dtype float32`.

   | case | SQUAREM | SE | base | new | warmup | iterations new → warmup + f64 |
   |---|---|---|---|---|---|---|
   | 2PL 1000×20 | no | none | 0.106 | 0.096 | 0.125 | 18 → 13+5 |
   | 2PL 5000×40 | no | none | 0.489 | 0.464 | 0.580 | 32 → 21+11 |
   | 2PL 20000×40 | no | none | 1.468 | 1.440 | 1.227 | 28 → 19+9 |
   | 2PL 20000×40 | yes | none | 1.219 | 1.109 | 1.101 | 5 → 4+2 |
   | 2PL 20000×40 | no | oakes | 1.972 | 2.034 | 1.810 | 28 → 19+9 |
   | GRM 2000×20 | no | oakes | 0.334 | 0.383 | 0.294 | 24 → 16+8 |
   | 3PL 5000×30 | no | none | 0.693 | 0.698 | 0.661 | 51 → 32+19 |
   | 3PL 5000×30 | yes | none | 0.533 | 0.474 | 0.513 | 8 → 7+3 |
   | 2-group 6000×30 | no | none | 0.889 | 0.955 | 0.777 | 105 → 61+44 |
   | 2-group 6000×30 | yes | none | 0.527 | 0.560 | 0.623 | 11 → 12+5 |

   Seconds. Base and new differ only by noise (the default path is unchanged; the machine was
   shared, run-to-run spread about ±10%). The warmup saves 15–19% warm on the largest plain-EM
   cases, nothing with SQUAREM (it already needs few iterations, and the `float64` stage restarts
   its acceleration), loses on small problems, and compiles a second program: cold time rose by
   5–15 s on every case. $|\Delta\log L|\le4.5\times10^{-5}$ at `tol=1e-4`. So on CPU the default
   stays `None`; the option is for GPUs, where it was not measured (no GPU here).
7. **Rejected: pattern-axis SPMD sharding.** Prototype: pad $P$ to a multiple of the devices
   (count 0, all missing) and `device_put` `y`, `counts`, `group` with
   `NamedSharding(Mesh(devices, ("p",)), PartitionSpec("p"))`; GSPMD partitions the flat E-step's
   einsums over $P$ and inserts the all-reduce. Correct: on 2 forced host devices
   (`--xla_force_host_platform_device_count=2`) the EM result equals the single-device one to
   $1.6\times10^{-15}$ relative in the log-likelihood and the Oakes information to
   $7\times10^{-10}$ relative. But on the same 2 cores, warm EM went 1.146 → 0.969 s on
   `2pl_n20000_j40` (−15%, near the noise) and 0.333 → 0.316 s on `2pl_n5000_j40`, while
   `information_oakes` went 0.52 → 0.99 s: its pattern chunks (`lax.map` over a reshaped $P$)
   force resharding. The group-blocked E-step (§26) gathers `y_pad[rows]` with arbitrary rows,
   which would all-gather `y`, and bifactor / two-tier paths were not checked. Adopting it would
   mean a sharding-aware chunk layout for Oakes, blocks laid out per device for many groups, and
   multi-device tests, with no CPU benefit to justify it. Left for a follow-up on multi-GPU
   hardware; the flat E-step needs only the padding and `device_put` above.

## 30. Batched estimation of many models (#157)

1. **Scope.** Workflows that fit many models of one design (same data, items, kernels and grid;
   different constraints, starting values or pattern counts) run them in one compiled kernel:
   the likelihood-ratio refits of `FitResult.dif()` and of each `dif_screen()` round, and
   multi-start estimation (`fit(n_starts=...)`). Resampled pattern counts (parametric or
   nonparametric bootstrap) are supported by the kernel (stacked `counts`, tested) but have no
   public API yet: a bootstrap SE would need its own validation (item 10).
2. **Core (`_batch.py`).** `stack_problems` takes the `CompiledProblem`s and starting values of
   $M$ models and makes their shapes common without changing any model's objective:
   (a) $\eta$ is zero-padded to the longest $n_{\max}$; no `free_index` reads the padding, so no
   M-step writes it, it adds 0 to the parameter change and to SQUAREM's norms, and the prior
   block is padded with "no prior"; (b) each family's local slots are padded to the largest slot
   count with unused slots (`slot_free_index = -1`, bounds $\pm\infty$), which the masked Newton
   step keeps fixed (§14.2); (c) an item is pooled over groups (§26.9, a static flag) only if it
   is invariant in every model, which changes the M-step only in summation order. Leaves equal in
   every model (responses, nodes, groups, blocks; all but the indices for DIF, all for
   multi-start) stay shared, unstacked (memory $1\times$); the others get a leading model axis.
   Models whose tree structures still differ (e.g. different components of equality constraints
   across items, §16.1) return `None` and the shell fits them one by one. `run_batch` runs
   `em` / `squarem` over the models inside one `jit`, keyed by the tree structure and the
   static settings, so a whole DIF analysis compiles once instead of once per item (each item
   has its own static `invariant` tuple, so the per-item `fit()` loop recompiled for every item).
3. **Per-model freeze (vmap).** `jax.vmap` of a `lax.while_loop` whose predicate depends on the
   batched carry runs the body while *any* model is unconverged and keeps each finished model's
   carry by a `select` on its own predicate. A finished model therefore keeps its parameters,
   iteration count and histories exactly as its own loop left them (test: a model started at
   its fixed point stops after its own 1–2 iterations while the other runs >10). Two costs come
   with it: every model is stepped until the slowest converges ($M\max_m T_m$ model-iterations
   instead of $\sum_m T_m$), and every `lax.cond` inside the body (SQUAREM's safeguard branches)
   becomes a `select` that evaluates both branches.
4. **CPU vs accelerators (decision).** `run_batch(parallel=None)` uses `vmap` on GPU / TPU,
   in chunks whose E-step working set stays near `BATCH_BYTES` (256 MiB; per model the flat
   $2PQ$ log joint and posterior plus $G\sum_fJ_fK_fQ$ counts, or the blocked E-step's own
   32 MiB, §26.10), balanced and with the last chunk padded by repeating a model so every chunk
   reuses the kernel. On CPU it uses `lax.map` over all models in the same kernel: one compile,
   and each model runs its own `while_loop` to its own convergence (no frozen work, no
   both-branch conds). The CPU has no idle lanes for `vmap` to fill (the cores already serve one
   model's matrix products), so lockstep stepping only adds work: measured below, `vmap` took
   0.94–1.28× the warm time of the per-model loop on CPU (1.28× for DIF), while `lax.map` keeps the loop's warm
   time (1.00–1.02×) and the single compile.
5. **Agreement with single fits.** Each model of a batch reaches the fixed point of its own
   `fit()` within the convergence tolerance, not bitwise: batched (or scanned) kernels round
   differently, and an item unpooled in the batch (2c) takes the per-group M-step path, whose
   converged Newton steps agree only to about $\sqrt\varepsilon$ (§26.9). EM amplifies these
   differences (by roughly $10^{10}$ over 25 iterations), so the stopping change can cross
   `tol` one iteration earlier or later (plain EM: $|\Delta T|\le1$ in the tests), and
   SQUAREM's safeguard, which compares log posteriors that differ by $\sim10^{-12}$ near
   convergence, can fire on different iterations (21 vs 17 iterations seen, $\eta$ equal to
   $10^{-8}$). Measured on six DIF refits (two-group 2PL, `tol=1e-6`): identical iteration counts,
   $\max|\Delta\eta|\le3\times10^{-10}$ and $|\Delta\ell|\le2\times10^{-12}$ for EM, and
   $\max|\Delta\eta|\le3\times10^{-7}$ for SQUAREM; Oakes SEs of a batched fit agree to
   $10^{-10}$ (EM). The issue's "$10^{-14}$ in every slice" is therefore not a property of the
   implementation; the tests check convergence-tolerance agreement (`tests/test_batched_fits.py`)
   and the existing mirt agreement tests of `dif()` / `dif_screen()` / mixtures still pass.
6. **Shell.** `fit._fit_tables(spec, data, tables=..., se=...)` is `[fit(..., table=t) ...]`
   with the estimation batched: each table is prepared and compiled as by `fit()`, and each run
   goes through the same `_finish` (warnings, SEs per model, tables) as `fit()`. Only
   `se in {"oakes", "hessian", None}` (the batch callers' needs). `dif_tests` (LRT) builds all
   tables first, then fits them in one batch; `dif_screen` prefetches every fit a round needs
   (`_Screen.prefetch`: $F\cup\{i\}$ and $F\setminus\{i\}$ for the LRT, $F\cup\{i\}$ with
   SEs for Wald) into its cache before the per-item tests, with the same tables and starting
   values as before.
7. **Multi-start API (decision).** `fit(..., n_starts=1, start_scale=0.5, key=None)`.
   Start 1 is the usual starting value; starts $m\ge2$ perturb every free parameter on the scale
   on which its bounds vanish (the transforms of §15.47: identity, $\log(x-l)$, $\log(u-x)$,
   $\operatorname{logit}((x-l)/(u-l))$), $z^{(m)}=z(\eta^{(0)})+s\,\varepsilon^{(m)}$ with
   $\varepsilon\sim N(0,I)$, so every start is strictly inside the bounds (EH weights are not
   perturbed). `key` (a JAX PRNG key) is required for $n_{\text{starts}}>1$, as for plausible
   values (§8), so results are reproducible by construction. The reported solution is the
   converged start with the largest log posterior (all starts if none converged); starts within
   $\max(10^{-6}, 10^{-10}|\ell|)$ of the best are ties and the earliest wins, so start 1 is kept
   unless another start is really better. SEs are computed for that start only.
   `FitResult.starts` (start, loglik, log_posterior, converged, n_iter, best) is not saved in
   JSON, so the format is unchanged (`schema_version` stays). Rejected: options in `BAEM` (it is
   serialized; starting values are not EM settings) and a separate function (`fit()` already
   owns validation, compilation and the result).
8. **Accelerations and the warmup.** The batch runs the runner of `BAEM`: `_core.em`,
   `_core.squarem` or `_core.anderson` (§15.50), with the `mixture` M-step of §15.49 passed
   through; each model keeps its own safeguards and stopping rule (tested for Anderson with
   `vmap` and `lax.map`). The `float32` warmup of §29 is a two-stage run per model and is not
   batched: `fit(n_starts > 1)` with `warmup_dtype` set is a `SpecificationError`, and
   `_fit_tables` (DIF refits) fits one by one when it is set.
9. **Measurements** (16-core Linux, `taskset -c 14,15`, CPU, `benchmarks/run_batched.py`; cold =
   fresh process including compilation, warm = median of 2 further calls; the machine was shared,
   so warm differences under ~10 % are noise):

   | workload | base (one by one) cold / warm | `vmap` batch cold / warm | `lax.map` batch (adopted on CPU) cold / warm |
   |---|---|---|---|
   | `dif30`: `dif(scheme="drop")`, 30 items, 2×2000, 2PL | 199.1 / 7.63 s | 16.7 / 9.74 s | 13.3 / 7.63 s |
   | `mix16`: 16 starts, `NormalMixture(2)` 2PL, 2000×20 | 12.9 / 4.53 s | 15.1 / 5.41 s | 13.2 / 4.59 s |

   A second run of `vmap` on `mix16` took 4.23 s warm: its warm time depends on the spread of the
   iteration counts and on the load, while `lax.map` always matches the loop. Single fits
   (`benchmarks/run_flexpyirt.py`, base vs this branch) are unchanged within noise:
   `twogroup_2pl_n6000_j30` warm 0.98 / 0.91 s (base, two runs) vs 0.91 / 0.90 s (new) for plain EM
   without SEs, `grm4_n2000_j20` 0.34 / 0.23 s vs 0.24 / 0.26 s; the other cases of the full suite
   differ by -29 % to +31 % in both directions with identical iteration counts and log-likelihoods,
   on a machine with load average 30–45 (the single-fit path itself is unchanged: `fit()` calls the
   same jitted `em` / `squarem`, then the result code moved into `_finish`).
10. **Rejected or deferred.** (a) `vmap` on CPU (item 4). (b) Compacting the batch (dropping
   converged models and re-batching the rest): it changes shapes during the run, so it needs a
   host round trip and a recompile per size, against the one-compile goal; `lax.map` already
   avoids the frozen work on CPU. (c) A dynamic pooling mask instead of the static `invariant`
   tuple: pooling is a static split of the items (§26.9); a dynamic mask would evaluate both
   paths. With two groups the unpooled M-step costs about twice the pooled one for the items
   freed in some model only. (d) A public bootstrap (resampled `counts`): the kernel supports it
   (test), but the SE estimator, the number of replications and the treatment of
   non-converged replications need a design and a validation target first. (e) Batching
   `se="sandwich"` / `"crossprod"`: the per-pattern score paths are not part of the batch; the
   callers that batch never use them.

## 31. Quasi-Monte Carlo quadrature and models with 4–6 factors (#164, #283)

1. **Scope.** `Quadrature.qmc(n_points=5000, *, mean=None, cov=None)` is a third kind of
   quadrature beside the equispaced and Gauss–Hermite product grids, for multidimensional `Normal`
   models with $D=2,\dots,6$ factors (`MAX_QMC_FACTORS = 6`; five until item 10). `with_factors()`
   accepted up to 5 factors here (nine since §41.11); product grids stay at $D\le3$, and `fit()` without a quadrature for $D\ge4$ raises
   `SpecificationError` pointing to `Quadrature.qmc()`. QMC is refused for one factor (and
   therefore for EH, Davidian curves and mixtures, which are unidimensional) and for bifactor and
   two-tier models, whose E-step uses low-dimensional product grids (§17.1, §17.2). It follows the
   Smolyak study (§12, item 6), which found positive-weight QMC the viable route beyond 3
   dimensions.
2. **Nodes.** Halton points (Halton, 1960): component $m$ of point $q=1,\dots,Q$ is the radical
   inverse of $q$ in the $m$-th prime (2, 3, 5, 7, 11); $q=0$, the origin of the cube, is skipped
   because it maps to $-\infty$. The standard nodes are $\mathbf z_q=\Phi^{-1}(\mathbf u_q)$
   (`scipy.special.ndtri`), fixed and deterministic. Halton rather than Sobol: no power-of-two
   sample sizes, and a construction that is a few lines and checked exactly by the tests. Plain
   Halton points degrade in high dimensions (correlated coordinates for large bases), one reason
   for the first cap at 5; at $D=6$ they were as accurate as scrambled sequences (item 10).
3. **Weights.** With a proposal $N(\mathbf m,\mathbf C)$, $\mathbf C=\mathbf L\mathbf L^\top$, the
   nodes are $\boldsymbol\theta_q=\mathbf m+\mathbf L\mathbf z_q$ and the fixed base log weight is
   $$b_q=-\log Q+\tfrac12\lVert\mathbf z_q\rVert^2+\log|\mathbf L|
   =-\log Q-\log\phi(\boldsymbol\theta_q;\mathbf m,\mathbf C)+\text{const},$$
   so group $g$'s latent weights are
   $w_{gq}=\operatorname{softmax}_q\big(b_q+\log\phi(\boldsymbol\theta_q;\boldsymbol\mu_g,\Sigma_g)\big)$:
   importance-reweighted QMC for $N(\boldsymbol\mu_g,\Sigma_g)$. This is the Gauss–Hermite
   construction of §15.44 with QMC points in place of the product rule, through the same
   `CompiledProblem.node_log_base`. The weights are positive, so the E-step, the exact latent
   M-step, EM monotonicity, SQUAREM and Oakes' identity are unchanged, and the Core is not
   touched. Without a proposal, $\mathbf m=\mathbf 0$ and $\mathbf C=\mathbf I$.
4. **Two stages (decision).** The importance ratio $\phi(\cdot;\boldsymbol\mu,\Sigma)/\phi(\cdot;
   \mathbf m,\mathbf C)$ has finite variance only when every eigenvalue of $\mathbf C^{-1}\Sigma$ is
   below 2. With the standard proposal and equicorrelated factors the largest eigenvalue is
   $1+(D-1)\rho$: exactly 2 for $\rho=0.5$ in 3-D, 2.5 in 4-D. Measured (3-D, $\rho=0.5$): a
   single stage on $N(\mathbf 0,\mathbf I)$ nodes is off by $5.3\times10^{-2}$ in the item
   parameters with 5,000 points and still $3.4\times10^{-2}$ with 20,000. So `fit()` with a qmc
   quadrature that has no proposal runs EM once on the standard nodes, sets the proposal to the
   fitted latent mean and covariance (the average over groups), recompiles and runs EM again from
   the first-stage estimates. Within each stage the nodes are fixed, so each stage is an exact EM
   for its own discretized likelihood; the reported estimates, SEs, log-likelihood and iteration
   history are those of the second stage. `FitResult` keeps the moved quadrature, so scoring and
   JSON (`{"type": "qmc", "sequence": "halton", "n_points": Q, "mean": [...], "cov": [[...]]}`)
   reuse the same nodes. A user proposal (`mean=`, `cov=`, or `with_proposal()`) skips the first
   stage. A latent distribution fixed at $N(\mathbf 0,\mathbf I)$ will skip it too (exploratory
   models, planned in §41.5). mirt's `QMCEM` instead moves its nodes to $\boldsymbol\mu+\operatorname{chol}(\Sigma)\mathbf z_q$
   every cycle, which keeps the ratio at 1 but leaves no fixed discretized likelihood for EM to
   ascend. With several groups whose covariances differ much from their average, accuracy drops
   for the outlying groups.
5. **Normal latents for $D\ge4$.** `latent_param_names` goes up to 5 factors ($2D+D(D-1)/2$
   parameters: 14 for $D=4$, 20 for $D=5$). Positive definiteness is checked by a Cholesky
   factorization of the correlation matrix (NumPy in the Compile layer; in `mvn_log_weights` a
   factorization of the stop-gradient matrix decides, and a double `where` substitutes the
   identity outside the PD set so derivatives stay finite and non-PD candidates return NaN, as for
   $D=2,3$). The $D=2,3$ code paths are unchanged.
6. **Features at $D=4,5$.** Fitting with Oakes / Hessian / sandwich SEs, EAP / MAP / ML / WLE
   scoring, `item_fit()` (S-X2), `m2()`, `local_dependence()`, `link()`, `information_matrix()`,
   `test_information(direction=)`, `simulate_responses()` and JSON run on the QMC nodes (checked
   to run on a 4-factor fit; their agreement with references is established for $D\le3$ only).
   Plausible values raise `SpecificationError` for $D>3$ (their per-pattern lattice grows as
   $n^D$; the PV grid range now uses the minimum and maximum node, which equals the first and last
   node on product grids). Features that were unidimensional only still raise.
7. **Accuracy (measured).** 2PL, 5 items per factor, $N=2{,}000$, `BAEM(tol=1e-8)`, 2 cores;
   maximum absolute differences in the item parameters (and correlations):

   | Case | Reference | Quadrature | max\|Δ item\| | max\|Δ cor\| | Time |
   |---|---|---|---|---|---|
   | 3-D, $\rho=0.5$ | Gauss–Hermite $21^3$ (64 s) | QMC 1,000 | 0.021 | 0.0065 | 32 s |
   | | | QMC 5,000 | 0.0051 | 0.0012 | 58 s |
   | | | QMC 5,000, one stage | 0.053 | 0.027 | 41 s |
   | | | equispaced $15^3$ (default) | 0.0036 | 0.0002 | 36 s |
   | 4-D, $\rho=0$ | separate 1-D fits (exact factorization) | QMC 1,000 | 0.013 | – | 11 s |
   | | | QMC 2,000 | 0.015 | – | 15 s |
   | | | QMC 5,000 | 0.0070 | – | 47 s |
   | | | QMC 10,000 | 0.0023 | – | 79 s |

   QMC error is not monotone in $Q$ at these sizes. The default of 5,000 points (as mirt's
   `QMCEM`) is within about $10^{-2}$ of the reference, comparable to the default 3-D product grid.
8. **Validation status.** Checked against exact identities, a fine product grid and the exact
   factorized likelihood (`tests/test_quadrature_qmc.py`), and against mirt (V60): a 4-factor
   confirmatory 2PL fitted with `Quadrature.qmc(10_000)` agrees with mirt's ordinary EM on a
   $13^4$ product grid within 5.3e-3 in the item parameters, 2.0e-3 in the correlations, 0.48 in
   the log-likelihood and 0.55% in the Oakes SEs. mirt's own `QMCEM` was the planned reference
   but fails on that case (it drifts to correlations of 0.91–0.97 with a decreasing
   log-likelihood; VALIDATION.md V60), which is one more reason for fixed nodes. QMC stays out of
   the README and the user guide until V60 has passed in the nightly CI (ROADMAP).
9. **Cost.** Each EM iteration is $O(PJKQ)$ as for product grids; 5,000 points cost 1.5× the
   default 3-D grid per E-step, and the first stage roughly doubles the work. For item models linear
   in $\boldsymbol\theta$ the products over items are gone (#152, #283; §4.2), which leaves
   $O(PQD)$ and the $PQ$ exponentials: 5-D with 50 2PL items and 2,000 patterns takes 0.14 s per
   iteration with 5,000 points and 0.48 s with 20,000, in 38 and 131 MiB of temporary memory.
10. **Six factors (#283, measured 2026-12-23; decision: `MAX_QMC_FACTORS = 6`, with at least 16,384
    points).** `studies/shared_qmc_six_factors.py`, 2PL, $N=1500$, $N(\mathbf 0,\mathbf I)$ latents.
    - *Log-likelihood at the exact estimates.* Independent clusters (the design of V78a with 4 to
      15 items per factor), where the exact value is a product of one-dimensional integrals. Error
      of the total for Halton points and (range over 3–5 seeds) scrambled Sobol points; median over
      persons of the effective number of nodes $1/\sum_qh_{pq}^2$:

      | Items | $Q$ | Halton | Sobol | RMS per person (Halton) | Effective nodes |
      |---|---|---|---|---|---|
      | 24 | 16,384 | −0.62 | −0.95 to +0.40 | 0.020 | 422 |
      | | 65,536 | −0.05 | −0.33 to +0.16 | 0.006 | 1,674 |
      | | 196,608 | −0.02 | ±0.07 | 0.003 | 5,055 |
      | 36 | 16,384 | −2.74 | −2.70 to +0.80 | 0.044 | |
      | | 65,536 | −0.73 | −1.56 to +1.24 | 0.015 | |
      | | 196,608 | −0.03 | −0.02 to +0.18 | 0.006 | |
      | 60 | 16,384 | −8.45 | −11.35 to −4.60 | 0.10 | 67 |
      | | 65,536 | −0.65 | −4.10 to −0.97 | 0.034 | 258 |
      | | 196,608 | +0.43 | −0.83 to +0.05 | 0.030 | 757 |
      | 90 | 16,384 | −20.9 | −35.5 to −23.4 | 0.21 | 27 |
      | | 65,536 | −3.1 | −7.3 to −1.0 | 0.08 | 98 |
      | | 196,608 | −1.9 | −3.0 to +0.2 | 0.046 | 287 |

      Scrambled Halton points were similar, so the plain sequence is kept. The error grows with the
      number of items, as §41.11 argues: with 90 items the least favourable person has 1.5 to 5.6
      effective nodes.
    - *Estimates*, against six separate unidimensional fits (the exact maximum); largest error in
      units of its standard error, Halton / Sobol (one seed), and the exact log-likelihood lost:

      | Items | $Q$ | Slopes | Intercepts | Log-likelihood lost |
      |---|---|---|---|---|
      | 24 | 4,096 | 0.34 / 0.23 | | |
      | | 16,384 | 0.07 / 0.05 | 0.04 / 0.06 | 0.01 / 0.01 |
      | | 65,536 | 0.02 / 0.02 | 0.02 / 0.01 | 0.00 / 0.00 |
      | 60 | 16,384 | 0.22 / 0.16 | 0.30 / 0.23 | 0.35 / 0.21 |
      | | 65,536 | 0.10 / 0.06 | 0.08 / 0.05 | 0.05 / 0.02 |
      | | 196,608 | 0.06 / 0.04 | 0.04 / 0.03 | 0.01 / 0.01 |
      | 90 | 16,384 | 0.40 / 0.24 | 0.41 / 0.60 | 0.83 / 0.90 |
      | | 65,536 | 0.15 / 0.12 | 0.19 / 0.22 | 0.20 / 0.14 |
      | | 196,608 | 0.06 / 0.04 | 0.09 / 0.11 | 0.05 / 0.04 |

    - *Exploratory model of V78c* (24 items, 153 free parameters) with 16,384 points, against
      mirt's MH-RM: intercepts 0.050 (Halton) and 0.045 (Sobol; tolerance 0.077), communalities
      0.037 and 0.035 (0.045), loadings 0.049 and 0.043 (0.060). The nodes did not let the
      parameters run away as fixed adaptive nodes did (§41.11, short stages): largest slope 1.9,
      and the adaptive log-likelihood at these estimates is within 5 of the one on the nodes. It
      took 426 to 573 EM maps.
    - *Whole fits* with Oakes SEs through `fit()`, on 24 items and 8 pinned cores of a shared machine
      (load 14 to 55, given with the times, which therefore only rank the methods):

      | Factors | Nodes | Largest item error | Correlations | SEs | Time | Peak memory |
      |---|---|---|---|---|---|---|
      | uncorrelated, against the exact fits | shared, 16,384 | 0.07 SE | – | 1.5% | 57 s (load 14) | 1.2 GiB |
      | | shared, 65,536 | 0.02 SE | – | 0.5% | 222 s (26) | 3.2 GiB |
      | | adaptive, 2,048 | 0.07 SE | – | 1.1% | 543 s (34) | 1.5 GiB |
      | correlated ($\rho=0.4$), against shared 65,536 (363 s, 3.2 GiB) | shared, 16,384 | 0.05 SE | 0.009 | 1.6% | 135 s (46) | 1.2 GiB |
      | | adaptive, 2,048 | 0.56 SE | 0.012 | 2.4% | 1,257 s (55) | 1.7 GiB |

      The correlated case has no exact reference; it shows that the two stages of item 4 work with
      six factors, not which nodes are closer to the truth. Oakes' information still holds
      patterns $\times$ nodes arrays, so memory grows with $PQ$ (3.2 GiB with 65,536 points and
      1,500 patterns).
    - *Decision.* With 16,384 points a 24-item six-factor model meets the tolerances that adaptive
      nodes are held to (V78a, V78c), so six factors are allowed (V105). Fewer points raise
      `SpecificationError`: the default 5,000 would silently miss them. No warning depends on the
      test length: 65,536 points keep the error near 0.1 SE at 60 items and 0.2 SE at 90, and
      adaptive nodes are the alternative (long tests make each posterior closer to normal, which
      should suit them; not measured here). Seven
      factors were not studied and stay on adaptive nodes; `MHRM` and `SOMALA` results keep
      adaptive nodes as their default from six factors on.

## 32. Projective IRT (`project()`)

1. **What it is.** Projective IRT (Ip, 2010) describes the items of a multidimensional model on one
   of its factors: the nuisance factors $\boldsymbol\theta_{-f}$ are integrated out of each item's
   response function,
   $$\bar P_j(y\mid\theta_f)=\int P_j(y\mid\theta_f,\boldsymbol\theta_{-f})\,
   g(\boldsymbol\theta_{-f}\mid\theta_f)\,d\boldsymbol\theta_{-f},$$
   and the marginal trace is approximated by a unidimensional item model of the same family,
   $P_j(y\mid\theta_f;\xi^*_j)$. The projected parameters $\xi^*_j$ stay on the metric of the
   target factor (for a bifactor model, the general factor) and absorb the local dependence the
   nuisance factors cause, so a unidimensional model with them scores $\theta_f$ without the
   multidimensional model (short forms, linking, CAT banks; Stucky, Thissen & Edelen, 2013).
   **Item models (decision, #173).** Which item models can be projected, and by which method,
   follows from what each method computes.
   - *Closed forms: 2PL, GRM, 3PL and 4PL.* The closed forms (item 4) approximate a marginal
     logistic curve $\bar\sigma_j(\theta_f)=\int\sigma(\mathbf a^\top\boldsymbol\theta+d)\,
     g(\boldsymbol\theta_{-f}\mid\theta_f)\,d\boldsymbol\theta_{-f}$ by a logistic curve. Ip
     (2010), Stucky et al. (2013) and Chalmers et al. (2026) derive and demonstrate this for
     M2PL to 2PL and MGRM to GRM (each cumulative curve $P(y\ge k)$ of the GRM is one such
     curve). It applies to any item whose response function is affine in such curves with
     coefficients that do not depend on $\boldsymbol\theta$, and the 3PL / 4PL is one.
   - *3PL / 4PL: the asymptotes are carried over exactly.* $P_j(1\mid\boldsymbol\theta)=g+(u-g)
     \sigma(\mathbf a^\top\boldsymbol\theta+d)$ is affine in the logistic, so the integral passes
     through it: $\bar P_j(1\mid\theta_f)=g+(u-g)\,\bar\sigma_j(\theta_f)$ exactly. When
     $\mathbf a^\top\boldsymbol\Phi_{\cdot f}>0$ the conditional mean of the linear predictor goes
     to $\mp\infty$ with $\theta_f$ while its variance $v$ stays fixed (item 4), so
     $\bar\sigma_j\to0$ and $\bar\sigma_j\to1$ at the two ends and the asymptotes of the marginal
     trace are $g$ and $u$ themselves. The lower and upper asymptotes keep their meaning (the
     probability of a correct response at the low and high ends of the target factor) and are not
     approximated; only the 2PL part is. Projecting a 3PL / 4PL item is projecting its 2PL part:
     $a^*$ and $d^*$ as in item 4, $g^*=g$, $u^*=u$. The cited papers do not treat asymptotes, but
     this needs no approximation beyond theirs: the identity above and the projection of
     $\bar\sigma_j$. mirt's `Ip2010()` / `FA.projection()` transform the same columns (`a1` and
     the columns named `d*`) and drop `g` and `u`.
   - *MML keeps $g$ and $u$ at the parent's values.* mirt's `pirt()` refits the 3PL with its
     default table, so $g$ is re-estimated. Here $g$ and $u$ are fixed rows of the projected
     table, at the parent's estimates, for every method, and MML estimates $a^*$ and $d^*$ only.
     Reasons: (i) the asymptotes of the marginal trace are known exactly (above), and a free $g$
     absorbs the approximation error of the logistic part instead. For $\theta_f\to-\infty$,
     $\bar\sigma_j(\theta_f)\approx\exp\big((\mathbf a^\top\boldsymbol\Phi_{\cdot f})\theta_f+d+v/2
     \big)$ decays at the rate $\mathbf a^\top\boldsymbol\Phi_{\cdot f}$, faster than the
     approximating logistic with $a^*<\mathbf a^\top\boldsymbol\Phi_{\cdot f}$, so the free fit
     moves $g$ away from the asymptote to absorb the difference (in a mirt check on a simulated bifactor 3PL
     the free $g$ differed from the parent's by up to 0.012). (ii) Without a prior (projection
     drops priors) $g$ is weakly identified, and not at all for an item with
     $\mathbf a^\top\boldsymbol\Phi_{\cdot f}\approx0$, whose marginal trace is flat. (iii) The
     closed forms and MML then report the same asymptotes, and a projected item bank keeps the
     parent's. Their standard errors are not reported (fixed rows); they are the parent's.
     mirt reproduces this with `pirt(m, pars = sv)`, where `sv` (from `pars = "values"`) has
     `g` / `u` at the parent's estimates with `est = FALSE`.
   - *GPCM, nominal and user-defined items: MML only.* Up to a constant, the MML-PIRT objective
     is $-\sum_q\bar n_j(\theta_q)\,\mathrm{KL}\big(\bar p_j(\cdot\mid\theta_q)\,\big\|\,
     P_j(\cdot\mid\theta_q;\xi^*_j)\big)$ with $\bar p_j=\bar r_j/\bar n_j$ the parent's
     marginal trace at node $q$: the projected item is the member of its own family closest to the
     marginal trace, weighted by where the examinees are. This is defined for any item model the
     M-step fits, which is why Chalmers et al. (2026) call MML-PIRT general and mirt's `pirt()`
     refits any `itemtype` (also `customItem`s); only how close the approximation is depends on the family, as it already
     does for the 2PL. The closed
     forms do not apply: the adjacent-category logits $\log P_k/P_{k-1}$ of the GPCM and the
     nominal model are logistic only given $y\in\{k-1,k\}$, an event whose probability depends on
     $\boldsymbol\theta$, so integrating out $\boldsymbol\theta_{-f}$ does not act on each logit
     separately as it does on the GRM's cumulative curves (mirt's `"LKA"` / `"FA"` rescale every
     column named `d*` anyway; that is not followed here). A user-defined kernel has no known form.
     These items raise `SpecificationError` for the closed forms.
   - *Rasch and PCM: rejected for every method.* Their slope is fixed at 1, while the projected
     slope $a^*$ is smaller than $\mathbf a^\top\boldsymbol\Phi_{\cdot f}$ (item 4): keeping it at
     1 is not a projection, and freeing it changes the item model (a 2PL / GPCM, which can be
     fitted as such).
2. **API.** `project(result, data, *, method="MML", factor=None, item_names=None, se="oakes") ->
   FitResult` in `flexpyirt.projection`, re-exported from `flexpyirt`. `method` is `"MML"`
   (Chalmers, Falk & Reise, 2026; mirt `pirt(estimator = "MML")`), `"logistic_kernel"` (Ip, 2010;
   mirt `"LKA"`) or `"normal_ogive"` (Stucky et al., 2013; mirt `"FA"`); `factor` is the target
   factor's name (mirt `project`; default the first factor). The result is an ordinary
   unidimensional `FitResult` ($N(0,1)$, the parent's one-dimensional `Quadrature`), so scoring,
   information, plots and `to_json()` work on it. `data` is required by every method: `"MML"`
   needs the E-step, and the projected table is laid out by `prepare()` (the closed forms could do
   without, but one signature is simpler and the log-likelihood of the projected model is reported
   for every method).
   **Parents.** Single-group multidimensional fits with a `Normal` latent: bifactor and two-tier
   models (target: a primary factor; a specific factor is rejected because the block grids of
   §17.1 hold it only for its own items) and confirmatory models on product grids
   (`with_factors()`, any factor). The target factor's mean must be 0 and its variance 1 (they are
   the projected metric). **Weighted parents** (`fit(..., weights=)`, #173): `project(...,
   weights=)` takes the same weights. They are required for a weighted parent and rejected for
   an unweighted one; only their sum is stored in the `FitResult`, and it must match to
   $10^{-10}$ relative. Both compiled problems carry the weights, so the parent's E-step, and with
   it the marginal table $\bar r$, is weighted, MML maximizes the weighted $Q^*$, and `loglik` is
   weighted (`_sum_weights` is set on the result). The closed forms take the weighted estimates
   and covariance as they are. The MML SEs invert the information of the weighted objective
   (item 3), which, as for `fit(..., weights=)` (§17.4), is a variance estimate for frequency
   weights only, so `se=` warns with `FlexpyirtWarning`; a design-based sandwich of the
   projection is not provided. This is what mirt does: `pirt()` takes the E-table of the weighted
   parent, and `pirt(m, survey.weights = w)` passes the weights on to its `mirt()` call (V61f).
   Rejected with `SpecificationError`: unidimensional, multiple-group and EH / Davidian /
   mixture fits, items with a fixed slope (Rasch, PCM), and for the closed forms items other
   than 2PL, 3PL, 4PL and GRM (item 1).
   **Projected table.** Same items and item models, `Normal()` fixed at $N(0,1)$. Every
   parameter but the 3PL / 4PL asymptotes (fixed at the parent's estimates, item 1) has the
   status of the projected model's default table, whether or not the parent fixed it: a parent whose parameters are all fixed (an item bank's bifactor
   calibration loaded with `fit(..., table=)`) is projected too, and an item without a loading
   on the target factor still gets a free slope (it relates to the target through a
   correlation). Parameters are not shared across items and priors are dropped. `loglik` is the
   marginal log-likelihood of the data under the projected model; it is not maximized, so
   likelihood-ratio tests against the parent do not apply (Chalmers et al., 2026, note 3). `se_method` is `"projection_oakes"`, `"projection_complete"`,
   `"projection_hessian"` (MML) or `"projection_delta"` (closed forms); these are new valid values
   in JSON (no schema change: no stored name is renamed). `se` takes `"oakes"` (default),
   `"complete"`, `"hessian"` or `None`; for the closed forms any value but `None` means the delta
   method.
3. **MML-PIRT** (Chalmers, Falk & Reise, 2026). The E-step of the parent at its estimates
   $\hat\eta$ (§4.2, §17.1) gives $\bar r_{jk}(\boldsymbol\theta_m;\hat\eta)$ on each item's
   grid (the shared product grid, or the item's block grid in a reduced model). Summing over the
   nodes whose target coordinate is $\theta_q$ gives the marginal expected table on the
   one-dimensional grid,
   $$\bar r_{jk}(\theta_q)=\sum_{m:\ \theta_{mf}=\theta_q}\bar r_{jk}(\boldsymbol\theta_m;\hat\eta)$$
   (in a bifactor model: the sum over the specific node $t$ of the item's block), and every item
   maximizes
   $$Q^*_j(\xi^*_j)=\sum_q\sum_k\bar r_{jk}(\theta_q)\log P_{jk}(\theta_q;\xi^*_j)$$
   once; the table is computed once and not updated. This is the item M-step of §4.3 with fixed
   counts, so `_core._m_step_items` is reused unchanged (the parent's per-family tables are
   reordered to the projected problem's families by item column) and repeated until the largest
   change is below $10^{-10}$ (5 Newton steps per call, at most 500 calls). Starting values: the
   logistic-kernel closed form. The target coordinate of a node is matched to the one-dimensional grid by the
   nearest node (`_projection.node_map`), which is exact because the block and product grids are
   built from that grid. **E-table at the estimates.** mirt keeps the table of its last E-step,
   computed at the parameters entering the last iteration; here the E-step is run at
   $\hat\eta$. The two differ by the convergence tolerance only (V61 uses `TOL = 1e-10`).
   **Covariance** (`se=`). Let $I_{\bar r}=-\nabla^2\sum_jQ^*_j$ at $\hat\xi^*$ (the marginal
   table held fixed; block diagonal across items), $I_c=-\nabla^2Q(\xi\mid\xi)$ the same on the
   projected model's own E-step, and $I_o$ the projected model's observed information (Oakes,
   1999; `_core.information_oakes`). `"complete"` inverts $I_{\bar r}$ (mirt
   `SE.type = "complete"`): it treats the table as known data and is the smallest. `"hessian"`
   inverts $I_o$ (mirt `"Richardson"`). `"oakes"` (default) inverts
   $I_{\bar r}-(I_c-I_o)$: Oakes' identity
   $-\partial^2Q/\partial\xi^2-\partial^2Q/\partial\xi\,\partial\xi'$ with the first term from the
   marginal table and the cross term (the missing information $I_c-I_o$) from the projected
   model's E-step. This is what mirt's `pirt()` computes by default: its `mirt()` call holds
   the table fixed (`technical = list(fixedEtable = )`) for the second-derivative term, while its
   Oakes cross term re-runs the E-step of the unidimensional model (and `"Louis"` gives the same
   value). Found by reproducing mirt's `"complete"`, `"Richardson"` and `"Oakes"` SEs to
   $10^{-6}$ relative on a bifactor 2PL; the paper states only $\Sigma=I^{-1}(\hat\xi^*)$. When
   the projected model fits the marginal table exactly, $I_{\bar r}=I_c$ and `"oakes"` equals
   `"hessian"`. None of them uses the parent's covariance, so the uncertainty of the table
   itself is not propagated.
4. **Closed forms** (Ip, 2010; Stucky et al., 2013). For
   $\boldsymbol\theta\sim N(\mathbf 0,\boldsymbol\Phi)$ with $\Phi_{ff}=1$, the nuisance part of
   the linear predictor given $\theta_f$ is normal:
   $\mathbf a^\top\boldsymbol\theta\mid\theta_f\sim N\big((\mathbf a^\top\boldsymbol\Phi_{\cdot f})
   \theta_f,\ v\big)$ with $v=\mathbf a^\top\boldsymbol\Phi\mathbf a-(\mathbf a^\top
   \boldsymbol\Phi_{\cdot f})^2$. Approximating the logistic by $\Phi(c\,x)$ and integrating gives
   $$a^*=s\,\mathbf a^\top\boldsymbol\Phi_{\cdot f},\qquad d^*_k=s\,d_k,\qquad s=(1+c^2v)^{-1/2},$$
   with $c=16\sqrt3/(15\pi)$ (Ip's logistic kernel) or $c=1/1.702$ (Stucky et al.'s normal ogive:
   their $a^*=1.702\,\lambda_f/\sqrt{1-\lambda_f^2}$ with the standardized loadings
   $\lambda=(\mathbf a/1.702)/\sqrt{1+\lVert\mathbf a/1.702\rVert^2}$ is this formula for
   orthogonal factors, and $d^*=d\,a^*/a_f$). **Correlated factors.** mirt's
   `"LKA"` (`Ip2010`) uses $\rho=0$ and the sum of the non-target slopes, and its `"FA"` the
   pattern loadings of `summary()`; both equal the formula above for bifactor models (one nuisance
   factor per item, orthogonal) and differ when factors correlate, where the conditional variance
   above is the correct one. **Covariance.** Delta method,
   $J\,\widehat{\mathrm{Cov}}(\hat\eta)\,J^\top$ with $J=\partial\xi^*/\partial\eta$ by
   `jax.jacfwd` through the closed form (the latent correlations included); `None` when the parent
   has no covariance (mirt `FA.projection_SE`).
5. **Not included (yet).** Rasch and PCM items, the closed forms for GPCM, nominal and
   user-defined items (item 1), projected item models of another family (mirt `itemtype`), projection
   onto several factors (mirt `model` > 1 with `project` of length > 1), multiple groups
   (mirt `invariance`), and the `shortform` option (fit `project()` and keep a subset of the
   items' rows instead).
6. **Validation (V61).** mirt `pirt()` on `bfactor()` fits: estimates and the three SE types of
   `"MML"`, and the `"LKA"` / `"FA"` estimates (and `FA` delta-method SEs), for a bifactor 2PL
   (Ip's 2010 Table 3 design, 3% missing) and a bifactor GRM with general-only items, both at
   mirt's parent estimates and end to end. Unit tests: a one-specific-factor bifactor model and the
   same model as an orthogonal two-factor confirmatory model give the same projection (block grid
   against product grid), the marginal table sums to the observed category counts, the closed
   forms are exact for a normal-ogive kernel with correlated factors (numerical integration),
   Ip's worked example ($a=2.63$, $a_s=3.07$, $d=-1.49$ gives $a^*=1.274$, $d^*=-0.721$), the
   two-tier path onto each primary factor, and the errors. **Other item models (V61c-e).** A
   bifactor 3PL (MML with `g` fixed through `pirt(pars = )`, `"LKA"`, `"FA"`), a bifactor GPCM and
   a bifactor nominal model (MML), at mirt's parent estimates and end to end, with the V61
   tolerances. Unit tests: a 3PL / 4PL parent with $g=0$, $u=1$ projects to the 2PL projection
   of the same values (every method), the asymptotes are fixed rows equal to the parent's, a
   user-defined 2PL projects like the built-in one, and the closed forms reject GPCM and
   user-defined items, every method rejects Rasch.

## 33. Progress output (`progress=True`)

1. **Problem.** EM, the DIF refits and the replications of model-based parallel analysis can run
   for minutes, and nothing was printed until they returned. EM runs entirely inside
   `lax.while_loop` (§4.6), so a Python loop cannot report its iterations.
2. **Decision: a keyword `progress: bool`** on `fit()`, `dif()`, `dif_screen()`,
   `model_parallel_analysis()`, `dimensionality()`, `m2()`, `item_fit()`, `person_fit()`, `bootstrap()`, `jsi()`,
   `screen_common_items()`, `FitResult.score()` and the experimental Gibbs samplers (item 7). It
   defaulted to `False` until item 8 made it `True`. It is not a `BAEM` field: it changes
   only what is printed, not the estimate, and `BAEM` is stored in the result and its JSON.
   Output goes to `sys.stderr` (looked up at write time, so pytest's `capsys` and Jupyter's
   stream capture see it), one status line per task rewritten in place with `\r`, and ended by
   a summary line. Updates are throttled to one per 0.1 s; the last state is always written.
   No dependency (no tqdm).
3. **EM.** `em()`, `squarem()` and `anderson()` take a static `on_iteration` callable (default `None`). With
   `None` the traced program is the same as before, so `progress=False` costs nothing. With a
   callable, the body calls `jax.debug.callback(on_iteration, it, loglik, log_posterior,
   change, n_em_evaluations, ordered=True)` after each iteration; the values are those stored in
   the histories. The phased SQUAREM loop (§28.1) and Anderson's rejected candidates (§15.50)
   do not end an iteration on every pass; those passes repeat the last iteration number and the
   host reporter drops repeats. With a `float32` warmup (§29) each of the two runs gets its own
   status line. The callable must be a module-level function (`_progress.em_iteration`):
   `jax.jit` caches the compiled program by the static argument, so a per-call closure would
   be baked into the cache by the first call. The function forwards to the reporter that `fit()`
   registers for the duration of the call (a module-level stack, not a `ContextVar`: XLA runs
   host callbacks on its own thread). Without a registered reporter it does nothing.
4. **Callers that refit, and batched runs.** Batched estimation (§30) vmaps the EM loop and
   passes no callback, so `fit(n_starts > 1)` shows one line for all starts and its summary,
   `dif()` one line while its refits run together, and `dif_screen()` the round and the fits
   estimated together or one by one (and the item);
   `model_parallel_analysis()` reports the replication count; `dimensionality()` reports
   which diagnostic is running and passes `progress` on to `model_parallel_analysis()`.
   Inner `fit()` calls run with `progress=False`, so one task owns the line at a time.
5. **One-shot computations.** `m2()`, `item_fit()` and `person_fit()` have no loop to count, so the line names the
   stage: for `m2()` the margins and Jacobian, the covariance of the margins per group, the
   quadratic form and the null model; for `item_fit()` the expected tables, then S-X2 item by
   item (and group), then the scoring for infit / outfit; for `person_fit()` the scoring, then the statistics. `bootstrap()` names the stage (drawing or
   simulating each replicate, estimating them together or one by one, evaluating `statistic`)
   with its replicate count, `jsi()` the item left out, and `screen_common_items()` the removal
   step and the items kept. `bootstrap()` runs its body in `_bootstrap_impl` inside the status
   line, so the warnings it raises name one more stack level.
   `_m2.m2_statistic` takes the line (`None` prints nothing).
6. **Tests.** `tests/test_progress.py`: estimates are identical with and without progress, the
   status and summary lines are printed (plain EM, SQUAREM, EH SQUAREM, DIF, parallel analysis,
   scoring, Gibbs), a callback without a reporter is a no-op, every public function with
   `progress` defaults to `True`, the environment variable silences it, and off a terminal only
   the summary is written (item 8). The module undoes conftest's `FLEXPYIRT_PROGRESS=0` and
   treats pytest's capture as a terminal.
7. **Scoring and Gibbs sampling.** `FitResult.score()` has no loop to count: each method is one
   compiled call over the distinct response patterns (§8, §15.52), and splitting it into Python
   batches only to report would change its compilation and memory profile. So the line names the
   stage, as in item 5: coding the responses, then `"<method> on P response patterns (N
   respondents)"` (or `"with adaptive nodes"`, §41.11), then the summary `N respondents`. The
   computing half moved to `FitResult._score_compute(..., line)`. Internal callers of `score()`
   (`person_fit()`, `item_fit()` through it, `curves`, `classification`, `information`, `dif`)
   pass `progress=False`, so one task owns the line.
   The Gibbs samplers (§43) run all chains as one `jit` of a `vmap` of `lax.scan`s. Their four
   runners (`_gibbs`, `_gibbs_hierarchical`, `_gibbs_hmc`, `_gibbs_joint_hmc`) take a static
   `on_sweep` (default `None`) and run their warm-up and draw scans through
   `_gibbs.scan_reporting`: with `None` it is `lax.scan` itself, so `progress=False` traces the
   same program; otherwise the scan also runs over a counter and, about 100 times per phase (and
   after the last step), calls `jax.debug.callback(on_sweep, phase, done)` inside a `lax.cond`.
   The counter does not depend on the chain, so under `vmap` the condition stays a `cond` and
   the callback runs once per tick for all chains (the `debug_callback` batching rule unrolls
   only batched arguments). The HMC warm-up's two scans (§43.5, §43.23) report one phase with an
   offset. As for EM, `on_sweep` is the module-level `_progress.gibbs_sweep`, which forwards to
   the reporter that `gibbs.py`'s `_sampling_line` registers; the line shows
   `warm-up k/W sweeps` and then `draws k/D (thin t)` with the chain count, and the summary
   `C x (W warm-up + D*t sweeps), D draws kept per chain`. The draws are bit-identical with and
   without it (tested).
8. **On by default.** Long runs are the common case, and mirt's `verbose`
   is `TRUE` by default, so `progress` defaults to `True` everywhere it exists. Two rules keep this
   from being noisy:
   - **Off a terminal, the summary only.** A `ProgressLine` is *live* when `sys.stderr` is a
     terminal (`isatty()`) or a Jupyter stream (`ipykernel`) at its creation. A line that is not
     live (a log file, a CI job, pytest's capture) drops the status updates and writes only the
     summary of `close()`, without `\r`: one plain line per task. `fit()` and the Gibbs samplers
     then compile without the host callback (`on_iteration` / `on_sweep` stay `None`), so batch
     jobs pay nothing for it.
   - **A global off switch.** The environment variable `FLEXPYIRT_PROGRESS` set to `0`, `false`,
     `no` or `off` turns all output off, `progress=True` included (`_progress.active()`), like
     `TQDM_DISABLE`. The test suite sets it in `conftest.py`. A per-call `progress=False` still
     works without it.
   Library code that calls a public function with `progress` passes it explicitly (inner fits
   `progress=False`), so a default never leaks a second line; the private helpers (`_run_em`,
   `_finish`, `fit_mhrm`, `fit_somala`, `dif_tests`) keep `False` defaults.
9. **Verbose reports.** `verbose=` (§50) reuses the same callback for its per-iteration lines and
   writes its records with the status line taken off the screen (`_progress.suspended()`).

## 34. Latent regression (#179)

1. **Model.** $\theta_i\sim N(\mu+\mathbf x_i^\top\boldsymbol\beta,\ \sigma^2)$ with person
   covariates $\mathbf x_i\in\mathbb R^C$ (Mislevy, 1985; mirt `mirt(..., covdata =, formula =)`).
   The latent `mean` row is the intercept $\mu$ and `var` the residual variance $\sigma^2$; both
   keep their defaults (fixed at 0 and 1, or a free variance when every item is Rasch / PCM), as
   in mirt, whose intercept is fixed at 0 and `COV_11` at 1. Each covariate adds a parameter-table
   row `beta_<name>` (item `__latent__`, model `Normal`, free, start 0). Covariates are used as
   given: no centering, and no formula expansion (dummy and product columns are given
   explicitly).
2. **Scope.** `Normal` latent distribution, one or more groups (multiple groups since stage 2,
   item 11), one factor or 2–3 confirmatory factors on a product grid (stage 3, item 12;
   `Model._check_latent_regression`). Not supported: bifactor / two-tier / exploratory models,
   QMC grids, EH / Davidian / mixtures. The statistics after a fit are defined with the persons'
   priors in item 14; those that need one population distribution of $\theta$
   (`reliability()`, `summed_score_table()`, observed-score equating, `score_distribution()`,
   `scale_table()`), `project()` and `dif()` raise `SpecificationError` (item 14 says why).
   `compile_problem()` still refuses a latent-regression model without covariates; item-only
   computations compile `item_side()` (item 14).
3. **Compile.** `fit(..., covariates=)` and `FitResult.score(..., covariates=)` take a DataFrame
   (or mapping) with the declared columns, or an `(N, C)` array in their order
   (`coerce_covariates`: numeric, finite, one row per response row; rows with weight 0 are
   dropped with the responses). A constant covariate raises `IdentificationError` (its
   coefficient duplicates the intercept). Pattern compression (§4.1) keys on (group, covariate
   row code, responses), so rows merge only when their covariates are equal too; the
   `CompiledProblem` gains `covariates (P, C)` (padding rows 0) and `LatentBlock` the static
   `n_covariates`, the group's latent vector being `(mean, var, beta_1..C)`. The group-blocked
   path (§26, which assumes one prior per group) is never used with covariates.
4. **E-step.** Each pattern has its own prior, normalized on the grid like a group's (§15.44):
   $\log w_{pq}=\log\operatorname{softmax}_q(b_q+\log\phi(\theta_q;\mu+\mathbf x_p^\top
   \boldsymbol\beta,\sigma^2))$ (`_regression_log_weights`), added to the item part in
   `_log_joint`. So `marginal_loglik`, `eap`, the plausible values (on their fine grid) and the
   Hessian SEs need no other change. `ExpectedCounts.n` is then the `(P, Q)` matrix
   $c_ph_{pq}$ instead of the `(G, Q)` group sums; the item counts $\bar r$ are unchanged.
5. **M-step.** The items as before. The latent part
   $\sum_p\sum_qc_ph_{pq}\log w_{pq}(\mu,\sigma^2,\boldsymbol\beta)$ is maximized by the masked
   Newton of §13.1 over the distinct free latent slots of all groups jointly
   (`_m_step_regression`; `LatentBlock.regression_slots` with their bounds, built by
   `compile_problem`), so a coefficient shared by the groups is one coordinate (item 11). Without the grid
   normalization it is the weighted least-squares update of Mislevy (1985); with it, the
   objective is the exact latent part of $Q$, so EM stays monotone, and the fixed point is the
   maximizer of the discretized marginal likelihood that the log-likelihood reports.
6. **Standard errors.** `information_hessian` differentiates `marginal_loglik` directly.
   `information_oakes` takes the total-derivative form of Oakes' identity
   (`_information_oakes_total`, §17.1), because the structured cross term
   (`_oakes_cross_hessian`) assumes one prior per group. The two agree to rounding (tested).
7. **Scoring.** EAP and PV use each respondent's prior through `_log_joint`; MAP uses
   $N(\mu+\mathbf x_i^\top\boldsymbol\beta,\sigma^2)$ as its continuous prior
   (`latent_means`); ML and WLE ignore the prior. So the plausible values are conditioned on
   the covariates, which is what keeps group means and regression coefficients computed from
   them unbiased (Mislevy, 1991; von Davier, Gonzalez & Mislevy, 2009). `EAPsum` raises.
8. **JSON.** Schema version 13 adds the model key `latent_regression` (list of covariate names;
   older files load without one). The covariate values are not stored: scoring takes them again.
9. **mirt's standard errors (V62).** The estimates, the log-likelihood and the EAP / MAP scores
   agree with mirt; mirt's latent-regression SEs do not. On the V62 2PL case mirt's
   `SE.type = "Oakes"` gives 0.0262 and 0.0378 for $\beta_1,\beta_2$ ("complete" similar),
   `"Richardson"` and `"forward"` give 0.0357 and 0.0677, and the inverse Hessian of the
   log-likelihood gives 0.0371 and 0.0681. flexpyirt's log-likelihood equals mirt's (within
   $4\times10^{-12}$) at parameter vectors around the estimates, so it is the same function, and
   flexpyirt's SEs equal those from its finite-difference Hessian. V62 therefore checks the SEs
   through the function (log-likelihood at perturbed points from mirt, finite-difference
   Hessian) rather than against mirt's SEs.
10. **Rubin's rules (`pool_plausible_values()`, stage 2).** An analysis repeated on $M$ sets of
    plausible values gives estimates $\hat Q_m$ and sampling covariances $U_m$;
    `flexpyirt.plausible.pool_plausible_values(estimates, variances, *, df_complete=None)` returns a
    `PooledEstimate` with $\bar Q$, $\bar U$, $B$ (covariance of the $\hat Q_m$, divisor $M-1$),
    $T=\bar U+(1+1/M)B$, the relative increase in variance $r=(1+1/M)B_{kk}/\bar U_{kk}$ and the
    fraction of missing information $\gamma=(r+2/(\nu+3))/(r+1)$ (Rubin, 1987, §3.1).
    `variances` are squared SEs (`(M,)`, `(M, K)`) or full covariance matrices (`(M, K, K)`).
    **Degrees of freedom (decision):** Rubin's $\nu_{\mathrm{old}}=(M-1)/\lambda^2$,
    $\lambda=(1+1/M)B_{kk}/T_{kk}$, by default; with `df_complete` $=\nu_{\mathrm{com}}$, the
    Barnard–Rubin (1999) $\nu=(1/\nu_{\mathrm{old}}+1/\nu_{\mathrm{obs}})^{-1}$,
    $\nu_{\mathrm{obs}}=\frac{\nu_{\mathrm{com}}+1}{\nu_{\mathrm{com}}+3}\nu_{\mathrm{com}}(1-\lambda)$.
    The default stays the large-sample rule because the usual PV analyses (group means,
    percentages, regressions on thousands of persons) have $\nu_{\mathrm{com}}$ in the hundreds or
    more, where the two agree, and $\nu_{\mathrm{com}}$ depends on the analysis (and, for survey
    designs, on the replication scheme), which the helper cannot know; with few persons the user
    passes it. $B_{kk}=0$ gives $\nu=\infty$ ($\nu_{\mathrm{obs}}$ with `df_complete`) and
    $\gamma=0$. `PooledEstimate.summary(level=)` adds $t$ tests and intervals on $t_\nu$. The
    module is NumPy / SciPy only (no `FitResult`), but stays in flexpyirt next to the PVs it pools.
    mitools' `MIcombine(df.complete =)` uses $\bar U/(\bar U+B)$ where Barnard and Rubin have
    $1-\lambda=\bar U/(\bar U+(1+1/M)B)$, so only mice's `pool.scalar(dfcom =)` is the reference
    for the small-sample df (V69a). The multivariate $D_1$ / $D_2$ tests are not provided.
11. **Multiple groups (stage 2).** With `with_groups()`, each group $g$ has
    $\theta_i\sim N(\mu_g+\mathbf x_i^\top\boldsymbol\beta_g,\sigma^2_g)$; the intercept and
    residual variance are the group's `mean` and `var`, set by its `Normal` exactly as without
    covariates (reference group fixed at 0 and 1, `Normal.free()` frees them), so the
    identification rules of the multiple-group model (§14) carry over. Every group must be
    `Normal` (EH / Davidian / mixtures raise). **Sharing.** `build_table` merges each
    `beta_<name>` row across groups into one `free_id` (the same union-find as
    `equal_across_groups`), so $\boldsymbol\beta_g=\boldsymbol\beta$ by default: the usual
    conditioning model of large-scale assessments has common coefficients and group-specific
    means. Group-specific coefficients come from the parameter table (a distinct `free_id`, or
    `-1`, on a group's `beta_<name>` rows, passed with `fit(..., table=)`); no model flag is added,
    so the JSON schema is unchanged (the table, with its `free_id`, is what a saved fit stores).
    **Identification check.** `check_regression_identified` (in `prepare`, after the table is
    validated) builds the $N\times S$ matrix of $\partial m_i/\partial\eta_s$ for the free
    `mean` and `beta_*` slots ($m_i=\mu_{g(i)}+\mathbf x_i^\top\boldsymbol\beta_{g(i)}$: the
    group indicator, or the covariate within the slot's groups) and raises `IdentificationError`
    when its rank is below $S$, e.g. a covariate constant within every group next to free group
    means. **Core.** Nothing in the E-step changes (each pattern already takes its own group's
    `(mean, var, beta)`); the M-step solves the free latent slots jointly (item 5). Oakes SEs use
    the total-derivative form (item 6) and equal the Hessian (tested). **Validation (V69b).**
    mirt's `multipleGroup()` stops on `formula =` ("latent regression models not supported for
    multiple group yet"). With the focal variance fixed at 1, the two-group model with shared
    coefficients is the single-group model with the group dummy $g_B$ as a covariate (its
    coefficient is $\mu_B$), and group-specific coefficients add the interactions
    $g_B x_c$; both are compared with mirt. A free focal variance has no single-group form, so
    its reference is the maximizer of an R implementation of the marginal log-likelihood (with its
    analytic gradient, nlminb, then Newton steps), which itself equals mirt's log-likelihood
    within $2\times10^{-12}$ at mirt's estimates and at perturbed values of the dummy model. SEs
    are checked against a central-difference Hessian as in V62 (item 9).
12. **Factors (stage 3).** With 2 or 3 confirmatory factors,
    $\boldsymbol\theta_i\sim N(\boldsymbol\mu_g+B_g^\top\mathbf x_i,\ \Sigma_g)$ with
    $B_g\in\mathbb R^{C\times D}$. The `mean_m` rows are the intercepts, `var_m` and `cor_ij` the
    residual covariance $\Sigma_g$ (their defaults unchanged: means 0, variances 1, correlations
    free with `correlated=True`), and each covariate adds one row `beta_<name>_<m>` per factor
    (free, start 0), factor by factor, so the group's latent vector is
    `(mean_1..D, var_1..D, cor_ij..., beta_<c>_1..., beta_<c>_D...)` and its last $DC$ entries
    reshaped to $(D, C)$ are $B^\top$. The names keep the factor index last, like `mean_m`.
    Leaving a covariate out of one factor's regression (mirt's `formula = list(F1 = ~ x1, F2 =
    ~ x1 + x2)`) is a table edit: fix `beta_<name>_<m>` at 0. Sharing across groups is per row
    (item 11). **Core.** `latent_means` returns the `(P, D)` prior means
    $\boldsymbol\mu_{g(p)}+B_{g(p)}^\top\mathbf x_p$, and `_regression_log_weights` evaluates the
    grid-normalized $\log\phi_D(\boldsymbol\theta_q;\cdot,\Sigma_{g(p)})$ per pattern with
    `mvn_log_weights` (its positive-definiteness guard included). **M-step (decision).** The
    masked Newton of item 5 over all free latent slots, not the closed form
    $\hat B=(X^\top W X)^{-1}X^\top W\bar{\boldsymbol\theta}$,
    $\hat\Sigma=\frac1N\sum_i(\operatorname{E}[\boldsymbol\theta_i\boldsymbol\theta_i^\top]
    -\ldots)$: the closed form maximizes the continuous-normal version of the latent part of $Q$, not
    the grid-normalized one the log-likelihood uses, so it would converge to a slightly different
    point (by the grid's discretization error) and could not keep fixed variances or bounds on
    correlations. The Newton objective is exact, keeps EM monotone, and handles shared and fixed
    coefficients. **Identification.** `check_regression_identified` checks the rank factor by
    factor (the free `mean_m` and `beta_<name>_<m>` columns). The residual covariance is
    identified by the item side exactly as without covariates. **Scoring.** EAP and PV use the
    per-pattern weights; MAP uses $N(\boldsymbol\mu+B^\top\mathbf x_p,\Sigma)$ as the continuous
    prior (`_map_scores_multidim`). **Not supported:** `Quadrature.qmc()` (its nodes are moved to a
    fitted proposal, which a per-person prior does not have; `fit()` raises) and
    `adaptive_qmc()`, bifactor / two-tier (dimension reduction assumes one prior per group) and
    exploratory models. **JSON.** No change: the coefficient rows are in the saved table and the
    model key `latent_regression` already holds the names. **Validation (V85).** mirt
    `mirt(..., covdata =, formula = list(F1 = ~ x1 + x2, F2 = ~ x1 + x2))` on a 2-factor 2PL
    with a free factor correlation; estimates, log-likelihood, EAP / MAP, and the SEs against a
    central-difference Hessian of the log-likelihood (which matches mirt's at perturbed points),
    as in V62.
13. **Cross-product and sandwich SEs (stage 3).** `se="crossprod"` and `se="sandwich"` (with
    `weights=` and `cluster=` too) take the same formulas as without covariates (§17.5, §17.6):
    $B=\sum_p c_ps_ps_p^\top$, $H^{-1}MH^{-1}$ with $M=\sum_i w_i^2s_is_i^\top$ or
    $\frac{G}{G-1}\sum_cu_cu_c^\top$. Only the scores change: $s_p=\nabla_\eta\log\sum_q
    w_{pq}(\eta)\prod_jP_j(y_{pj}\mid\boldsymbol\theta_q)$ with the person's own prior. In the
    chunked score pass (`_robust_se._fold_pattern_scores`) the linearized latent table is the
    `(G, L)` matrix of the groups' latent vectors instead of the `(G, Q)` log weights, and each
    pattern computes $\log w_{pq}$ from its group's row and its covariates
    (`pattern_regression_log_weights`, shared with the E-step) inside the differentiated function,
    so the per-pattern cotangent stays `(G, L)` rather than `(P, Q)`. The bread is the
    total-derivative Oakes information (item 6), so `information_oakes_and_cross_product` takes
    the separate passes. With weights or clusters the meat maps the rows onto the compiled
    patterns (`_sandwich_meat_by_pattern`, keyed by (group, covariates, responses)) instead of
    compiling the rows again, which would drop the covariates. **Validation (V86).** mirt's SEs
    are not usable (item 9) and it has no weights or clusters with `covdata`, so the reference is an
    R implementation of the discretized marginal log-likelihood of item 4: estimates from nlminb and
    Newton steps, per-person scores from `numDeriv::jacobian`, the Hessian from
    `numDeriv::hessian`, and the crossprod, sandwich and cluster sandwich assembled from them, for
    two groups with shared coefficients (unweighted, and with weights and 40 clusters) and for two
    correlated factors.
14. **Statistics after the fit (stage 3).** A fitted latent regression has one prior
    $g_i(\boldsymbol\theta)=\phi(\boldsymbol\theta;\boldsymbol\mu_g+B_g^\top\mathbf x_i,\Sigma_g)$
    per person, not one population distribution. Each statistic is defined from these priors
    (decisions):
    - **Item-only quantities** (item and test information, `information_matrix()`,
      `expected_score()`, IRT true-score equating, `link()`) depend on the item parameters only,
      so they are unchanged. They compile `item_side(model, table)`: the model without its
      regression and the table without the `beta_*` rows (`free_id` kept, so the fit's `eta`
      indexes it). Its latent part is the residual distribution, never used by these functions;
      every function that integrates over $\theta$ refuses latent-regression fits or uses the
      persons' priors.
    - **Statistics at a point estimate** (`person_fit()`, infit / outfit of `item_fit()`) take
      `covariates=` and score each person with their own prior (EAP / MAP; ML and WLE ignore it,
      but the covariates are still needed so that patterns merge only with equal covariates).
    - **Statistics with model-implied tables** (S-X2, LD $X^2$ / $G^2$, M2): their expectations are
      sums over the persons, $\sum_i\int f(\boldsymbol\theta)g_i(\boldsymbol\theta)\,d\boldsymbol\theta$,
      which is $N_g\int f\,\bar g_g$ with the mixture of the group's priors over the persons in
      `data`, $\bar w_{gq}=\sum_{p\in g}c_pw_{pq}/\sum_{p\in g}c_p$
      (`_core.population_log_weights`; for any $f$ linear in the prior this is exact, not an
      approximation). So S-X2 (Orlando & Thissen, 2000) uses $\bar w$ for
      $E(\text{cell})=n_s\,P(y_j=k,S=s)/P(S=s)$ and LD (Chen & Thissen, 1997) for the pair tables.
      The S-X2 degrees of freedom do not subtract the coefficients, as in mirt (mirt keeps them in a
      separate `lrPars` object outside the group parameters it counts). With missing responses the
      LD expectation uses the whole sample's mixture, which is exact under MCAR independent of
      the covariates (the assumption the MCAR rescaling already makes).
    - **M2** (Maydeu-Olivares & Joe, 2005): $\bar\pi=N^{-1}\sum_i\pi_i$ is computed with $\bar w$,
      and $\Delta=\partial\bar\pi/\partial\eta$ by autodiff through $\bar w(\eta)$, so it has
      columns for the coefficients and $q$ counts them. The persons are independent but not
      identically distributed, so the covariance of $\sqrt N(\hat p-\bar\pi)$ given the
      covariates is $\Gamma=N^{-1}\sum_i\Xi_{2,i}=\Xi_2(\bar w)-N^{-1}\sum_i(\pi_i-\bar\pi)
      (\pi_i-\bar\pi)^\top$ (`_m2._between_person_covariance`), not $\Xi_2(\bar w)$, which would
      treat the covariates as random and make M2 conservative. $M_2$ stays asymptotically
      $\chi^2_{s-q}$ because the projection removes $\Delta$ for any $\sqrt N$-consistent
      estimator. With missing responses the expected margin of the respondents to an item depends on
      who they are, which the MCAR rescaling of $\Gamma$ (§16.23) does not cover, so `m2()` raises
      for a latent-regression fit with missing responses.
    - **JSI** (Edwards, Houts & Cai, 2018): the refit without item $j$ keeps the regression; `jsi()`
      takes `covariates=` and compiles the data with them. Single group as before.
    - **EAPsum**: there is no summed-score table (it would differ per person), so
      `score(method="EAPsum", covariates=)` returns each person's posterior given their summed score
      and their prior, $\hat\theta_i=\sum_q\theta_qL(s_i\mid\theta_q)w_{iq}/\sum_qL(s_i\mid\theta_q)
      w_{iq}$ (`summed_score_eap_by_pattern`). mirt's `fscores(method = "EAPsum")` instead uses the
      residual $N(\mu,\sigma^2)$ for everyone, ignoring the covariates (VALIDATION.md, known
      differences).
    - **Simulation**: `simulate_responses(fit, covariates=, group=, key=)` draws one person per row,
      $\boldsymbol\theta_i=\boldsymbol\mu_g+B_g^\top\mathbf x_i+L_g\mathbf z_i$, with the same key
      split as without covariates (so with $B=0$ the draws equal the plain model's). A `Model`
      source needs `theta=`.
    - **Kept as errors:** `reliability()` (marginal reliability integrates
      $\sigma^2I/(\sigma^2I+1)$ over one $N(\mu,\sigma^2)$; with person priors, neither the
      residual nor the mixture variance gives the usual meaning, and mirt's `marginal_rxx()` simply
      uses the residual $N(0,1)$, ignoring the covariates), `summed_score_table()` (one table per
      person), observed-score equating, `score_distribution()` and `scale_table()` (the population
      would be the covariate sample, which these functions do not take; a fit without covariates
      gives the usual population), `project()` (the projected item parameters integrate the
      nuisance factors over their conditional distribution given the target, which differs per
      person, so there is no single set of projected parameters) and `dif()` (refits multiple-group
      models without the regression).
    - **Validation (V87).** mirt's infit / outfit (`itemfit()`), `personfit()` and `testinfo()`
      use each person's prior and are compared directly. Its S-X2 and EAPsum ignore the
      covariates (they use the residual $N(0,1)$), and its `M2()` and `residuals(type = "LD")` stop
      on latent regressions, so S-X2 (expected tables by a Lord–Wingersky recursion in R, collapsed
      by mirt's own `collapseCells()`), EAPsum, LD $X^2$ / $G^2$ and M2 are recomputed in R from mirt's estimates with the definitions above (M2 with
      $\Gamma=N^{-1}\sum_i(E_i[\mathbf m\mathbf m^\top]-\pi_i\pi_i^\top)$ written directly, an
      independent form of the subtraction here, and $\Delta$ by `numDeriv`). JSI uses mirt refits
      without the item for the slopes and `numDeriv::hessian` of an R marginal likelihood (equal to
      mirt's) for their SEs. Simulation is checked exactly (same $\mathbf z$ as the plain model).
15. **Next.** Bifactor / two-tier and QMC grids with covariates, and combinations with copulas,
    item designs, adaptive QMC and MH-RM.

## 35. Standard errors of equated scores, chain, inverse and simultaneous links (#180)

1. **Problem.** `irt_equate()` (§23) gave no standard errors, and forms linked through
   intermediate forms had to be composed by hand without standard errors.
2. **Equated scores as functions of the parameters.** With the fits' free-parameter vectors
   $\eta_X$ (new form) and $\eta_Y$ (old form) and the link constants $c=(A,B)$, an equated
   score is $e(x)=e(x;\eta_X,\eta_Y,c)$, and $c=c(\eta_s,\eta_t)$ depends on the common-item
   parameters of the link's two fits through $\nabla_cF=0$ (§16.5; Ogasawara, 2001):
   $\partial c/\partial\eta=-H_{cc}^{-1}H_{c\eta}$ (`_linking.linking_jacobians`, split out of
   `linking_vcov`). `LinkResult._sensitivity` stores these derivatives as
   `(fit, free_ids, J)` triples (links with standard errors; for $D$ factors $J$ is the
   derivative of $\kappa=(\operatorname{vec}\mathbf A,\boldsymbol\beta)$, item 15), and
   `LinkResult._fits` the two fits.
3. **Delta method over fits.** `linking.delta_vcov(contributions, n)` adds every derivative on
   the same `FitResult` object (identity, not equality) into one gradient $G_f$ over that fit's
   whole $\eta$ and returns $\sum_fG_fV_fG_f^\top$ with $V_f$ = `fit.vcov`. So a concurrent
   calibration (`new is old`), a link between two groups of one fit, and a form that enters two
   links of a chain keep their correlations, and distinct fits are independent calibrations
   (as in `link()`, §16.5). It returns `None` when a fit with nonzero derivatives has no `vcov`.
4. **True-score equating** (Lord, 1982; Ogasawara, 2001). The forms are rebuilt as JAX functions
   of $\eta$ (`equating._form_maker`: free parameters read from $\eta$ by `free_id`). With the
   solution $\hat\theta_x$ held fixed, one Newton correction
   $\theta_x=\hat\theta_x-(\tau_X(\hat\theta_x)-x)/\tau_X'(\hat\theta_x)$ has the derivative of
   the implicit solution, and $e(x)=\tau_Y(\theta_x)$. The boundary scores (Kolen–Brennan
   interpolation between the asymptotes) are differentiated through the asymptotes (evaluated
   at $|\theta|=10^8$), so for forms without guessing the lowest score has SE 0, and the
   maximum score has SE 0.
5. **Observed-score equating** (Ogasawara, 2003). The synthetic distributions are
   differentiated through the Lord–Wingersky recursion. The new population's nodes move with
   the link ($A\theta+B$ of its own-scale nodes); its weights and the old population's grid are
   held fixed. The equipercentile step is `_equating.equipercentile_at`, the same formula with
   the intervals found at the estimates held fixed (`equipercentile_indices`), so within them
   the equated scores are rational functions of the distributions.
6. **Combination.** `irt_equate(..., se=True)` takes `jax.jacrev` of the equated scores with
   respect to $(\eta_X,\eta_Y,c)$, maps the $c$ part through the link's $J$'s, and calls
   `delta_vcov`; the table gains `equated_se`. With a link but no derivatives (a hand-made
   `LinkResult`, or a link without standard errors), or a fit without `vcov`,
   `SpecificationError`.
7. **Quadrature weights held fixed.** As in `link()`'s standard errors and in equateIRT, the
   populations' latent weights are treated as known. For a fitted latent mean or variance this
   leaves out their sampling variability (first-order exact for the link constants under a
   correct model, §16.5, but not for observed-score equating in general). A later version may
   differentiate the weights through the latent parameters.
8. **Chains** (`link_chain(links)`; Kolen & Brennan, 2014, §6.4; Battauz, 2013). The links must
   connect (the target fit object and group of one are the source of the next). The composed
   $(A,B)$ is `_linking.compose_constants` (a `lax.scan` of $(A,B)\leftarrow(A_kA,\,A_kB+B_k)$,
   written for $D$ factors, item 15), its derivative
   with respect to each link's constants comes from `jax.jacobian`, and the chain's
   `_sensitivity` is each link's $J$ premultiplied by it; `delta_vcov` gives `vcov`. The
   result is a `LinkResult` with `criterion` NaN, `converged` the conjunction, `n_iter` the sum,
   `grad_norm` the maximum, `items` the first form's items on the last scale and `_n_links` for
   the summaries.
9. **Inverse** (`LinkResult.inverse()`): $(1/A,-B/A)$ (`_linking.inverse_constants`) with the
   derivative $\begin{pmatrix}-1/A^2&0\\B/A^2&-1/A\end{pmatrix}$ (`jax.jacobian`) applied to
   `vcov` and to every $J$. This is
   the exact inverse, unlike `link(target, source)`, which minimizes the criterion in the other
   direction. Needed to compare with equateIRT, whose `score()` for the link `test1.test2`
   converts the scores of test2 into test1's (V63).
10. **Not done here.** Multidimensional links were left to #206; item 15 records what is done.
11. **Validation (V63).** equateIRT's `est2pl` forms test1–test3 with their covariance matrices:
    direct Haebara and Stocking–Lord links on the 30-point Gauss–Hermite grid, the chain
    test1 → test3, and `score(se = TRUE)` for TSE and OSE. Constants and covariances agree to
    $\sim10^{-9}$, equated scores to $\sim10^{-9}$, SEs to $\sim4\times10^{-9}$ relative (the
    maximum TSE score: 0 against equateIRT's $4\times10^{-15}$). Internally, the SEs equal
    central differences of the whole pipeline (fits → link → equating) to $10^{-4}$
    (`tests/test_equating_se.py`).
12. **Simultaneous linking** (`link_multiple(results, *, base=0, method="haebara", items=None,
    groups=None, nodes=None, weights=None, tol=1e-10, max_iter=200)`; Haberman, 2009; Battauz,
    2017). Constants $(A_t,B_t)$, $\theta_{\text{base}}=A_t\theta_t+B_t$, of every form are
    estimated together from every item in at least two forms (matched by name; any connected
    linkage plan, cycles included; a union–find check rejects disconnected forms). The methods
    are the four of `equateMultiple::multiec()` that fit separate calibrations with covariance
    matrices; its likelihood-based `lik` / `indlik` are item 18.
    - **Criterion methods** `"haebara"` / `"stocking_lord"` (equateMultiple `irf` / `trf`). The
      common-item parameters of each form, in the IRT form $a_{jt}$, $b_{jt}=-d_{jt}/a_{jt}$, go to
      the base scale and are averaged into synthetic parameters
      $a_j^*=\operatorname{mean}_t(a_{jt}/A_t)$, $b_j^*=\operatorname{mean}_t(A_tb_{jt}+B_t)$ over
      the forms that contain the item. Each form's curves are compared with the synthetic ones
      taken back to its scale ($a_j^*A_t$, $(b_j^*-B_t)/A_t$, its own asymptotes $g,u$) at its
      own nodes, and the sums over forms are minimized over $c=(A_{-\text{base}},B_{-\text{base}})$
      by `_linking.newton_minimize` (the Newton loop of §19, factored out of
      `solve_multidim_linking`) from the mean–geometric-mean solution. Haebara sums both
      categories as `link()` does (4 times equateMultiple's value), Stocking–Lord omits its ½.
      Default quadrature: each form's fitted latent distribution on its own scale; `nodes=` is used
      for every form. Derivatives: $\partial c/\partial\eta=-H_{cc}^{-1}H_{c\eta}$ (Ogasawara,
      2001) over the concatenated free common-item parameters of all forms.
    - **Moment methods** (`_linking.moment_constants`). `"mean_geometric_mean"` (Haberman, 2009):
      least squares of $\log|a_{jt}|=\log\alpha_j+\log A_t$; `"mean_mean"` (Battauz, 2017): the
      proportional-fitting equations $\sum_t\delta_{jt}(|a_{jt}|-\alpha_jA_t)=0$ (each item),
      $\sum_j\delta_{jt}(|a_{jt}|-\alpha_jA_t)=0$ (each form), solved to rounding by IPF
      (`proportional_fit`), differentiated by one Newton step of the equations from the solution.
      Then least squares of $A_tb_{jt}=b_j-B_t$ for both. Closed forms of `eta`, so `jax.jacrev`
      gives the derivatives directly. `criterion` and `grad_norm` are NaN.
    - **Common items** must be dichotomous (2PL, Rasch, 3PL, 4PL; one kernel per item). The
      synthetic parameters average $a$ and $b$ as equateMultiple does; for polytomous items
      several location parameterizations are possible and none is validated, so they are
      refused. Other items of a form may be of any built-in model.
    - **Result.** `MultipleLinkResult` (`forms`, `base`, `method`, `links`, `constants`, `vcov` of
      $(A_{-\text{base}},B_{-\text{base}})$ in equateMultiple's order, `criterion`, `converged`,
      `n_iter`, `grad_norm`, `common_items`, `between()`, summaries). `links[t]` is an ordinary
      `LinkResult` from form $t$ onto the base whose `_sensitivity` holds the rows
      $(A_t,B_t)$ of the derivatives over **every** form, so `irt_equate()`, `inverse()` and
      `link_chain()` work unchanged and keep the correlations between links of one result:
      `between(s, t)` is `link_chain([links[s], links[t].inverse()])`. `LinkResult.method` is
      widened to `MultipleLinkMethod`, and `_n_forms` labels its summaries.
13. **Standard errors of `scale_table()`** (`scale_table(..., link=None, se=False)`). With a link
    (its source is `res`), $\theta(x)$ is on the link's target scale: the form at
    $(\theta-B)/A$ and, for EAPsum, the population's nodes at $A\theta_q+B$ (weights fixed).
    `se=True` adds `theta_conversion_se` and `scale_score_conversion_se`
    ($\text{slope}\cdot$`theta_conversion_se`): the delta-method error of the conversion
    $\theta(x)$ from the item parameters (and the link), through the same Newton-correction
    device as item 4 for true scores and the EAP's dependence on the item parameters for
    EAPsum; NaN where $\theta$ is infinite. The existing `theta_se` / `scale_score_se` (a
    person's measurement error) keep their meaning: the two errors are of different kinds, so
    they are reported separately rather than combined into `scale_score_se`. This is preferred to
    passing `irt_equate()`'s `equated_se` through the old form's conversion: for true scores the
    old form's conversion of $e(x)=\tau_Y(\theta_x)$ is $\theta_x$ itself, and treating that
    conversion as fixed would drop its correlation with $e(x)$ (both depend on $\eta_Y$).
    Checked by central differences of the whole pipeline (fits → link → `scale_table()`); there
    is no R reference.
14. **Validation (V70).** equateIRT's `est2pl` and `est3pl` (five forms of 20 items, a cycle of
    common items), converted by `modIRT()`; `multiec()` (equateMultiple 1.2.0) with all four
    methods on base form 1 and `irf` on base form 3, and `score(se = TRUE)` (TSE, OSE) of the
    2PL `irf` result. Constants within $3\times10^{-10}$ and covariances within
    $3\times10^{-10}$ of their largest entry for the criterion and mean–geometric-mean methods;
    equated scores and SEs within $10^{-6}$. equateMultiple's mean–mean stops its proportional
    fitting at a change of $10^{-7}$ (constants off by $2.3\times10^{-7}$) and differentiates it
    numerically with a stopping rule of $10^{-5}$ (covariance off by $3.4\times10^{-4}$ of its
    largest entry); flexpyirt's mean–mean SEs equal central differences to $10^{-4}$
    (`tests/test_link_multiple.py`), as do those of every method.
15. **Multidimensional links in chains and inverses** (#206). A confirmatory link
    $\boldsymbol\theta^*=\mathbf A\boldsymbol\theta+\boldsymbol\beta$ (§19) is carried as
    $\kappa=(\operatorname{vec}\mathbf A\text{ row-major},\boldsymbol\beta)$, the layout of its
    `vcov`; for $D=1$ this is $(A,B)$, so one code path serves every $D$.
    - **Sensitivity.** `link()` stores $\partial\hat\kappa/\partial\eta=GJ$ with
      $J=-H_{cc}^{-1}H_{c\eta}$ over the transformation parameters $c$ (diagonal, orthogonal or
      oblique, §19) and $G=\partial\kappa/\partial c^\top$ (`_linking.multidim_linking_jacobians`;
      `multidim_linking_vcov` uses the same $J$), so `delta_vcov` reproduces `vcov`.
    - **Chain.** `compose_constants`: $(\mathbf A,\boldsymbol\beta)\leftarrow(\mathbf A_k\mathbf A,\,
      \mathbf A_k\boldsymbol\beta+\boldsymbol\beta_k)$ from $(\mathbf I,\mathbf 0)$, so
      $\mathbf A=\mathbf A_K\cdots\mathbf A_1$. The links must have the same $D$. The chain's
      `transformation` is the links' when they share one and `"oblique"` otherwise (a product of a
      diagonal and a rotation is neither); the factor names are the first source's.
    - **Inverse.** `inverse_constants`: $(\mathbf A^{-1},-\mathbf A^{-1}\boldsymbol\beta)$ (by
      `jnp.linalg.solve`), the same family as the link ($(k\mathbf R)^{-1}=k^{-1}\mathbf R^\top$);
      the factor names are the target's.
    - **Validation** (no R implementation of multidimensional chains is known; VALIDATION.md
      "Validation beyond agreement"). For $D=1$ the two closed forms and their derivatives equal the
      unidimensional formulas to $4\times10^{-16}$ relative, and V63 and V70 (chain, inverse,
      `between()`) run through them. For $D=2,3$ the `jax.jacobian` derivatives equal central
      differences of the closed forms. For two-factor 2PL forms, `link()`'s `vcov` (diagonal,
      orthogonal, oblique), a chain's and an inverse's equal the covariance from central differences
      of the whole pipeline (fits → links → chain) to $10^{-4}$ relative; a link chained with its
      inverse is the identity with zero covariance (`tests/test_link_multidim_chain.py`).
    - **Rest of #206**: `link_multiple()` for $D>1$ (item 16) and multidimensional observed-score
      `irt_equate()` (item 17). `scale_table()` refuses multidimensional fits.
16. **Simultaneous linking of multidimensional forms** (#206, stage 2;
    `link_multiple(..., transformation="diagonal")`). Every form other than the base gets
    $\boldsymbol\theta_{\text{base}}=\mathbf A_t\boldsymbol\theta_t+\boldsymbol\beta_t$ in one of the
    families of §19 ($\mathbf A_{\text{base}}=\mathbf I$, $\boldsymbol\beta_{\text{base}}=\mathbf 0$);
    the parameters are the forms' $c_t$ of `unpack_transformation`, concatenated.
    - **Reference search.** No R implementation of simultaneous multidimensional linking was found:
      equateMultiple and sirt's `linking.haberman()` are unidimensional, and plink's
      multidimensional methods (Oshima, Davey & Lee; Li & Lissitz; Min) link groups pairwise and
      chain them to the base group ("chain link all of the tests together"), which is
      `link_chain()` of pairwise `link()`s, not one criterion over all forms.
    - **Synthetic parameters.** Battauz's (2017) averages of $a_{jt}/A_t$ and $A_tb_{jt}+B_t$ need
      a multidimensional analogue of the difficulty. The slopes average on the base scale,
      $\mathbf a_j^*=\operatorname{mean}_t\mathbf A_t^{-\top}\mathbf a_{jt}$. For the location, the
      point of the hyperplane $\mathbf a_{jt}^\top\boldsymbol\theta+d_{jt}=0$ closest to the origin
      of form $t$'s scale, $\mathbf p_{jt}=-d_{jt}\mathbf a_{jt}/\|\mathbf a_{jt}\|^2$ (Reckase's
      multidimensional difficulty point), is mapped to the base scale,
      $\mathbf q_{jt}=\mathbf A_t\mathbf p_{jt}+\boldsymbol\beta_t$ (an affine map keeps the
      point on the item's transformed hyperplane), and averaged: $\mathbf q_j^*=\operatorname{mean}_t
      \mathbf q_{jt}$, $d_j^*=-\mathbf a_j^{*\top}\mathbf q_j^*$. Back on form $t$'s scale the
      synthetic item has slopes $\mathbf A_t^\top\mathbf a_j^*$ and intercept
      $d_j^*+\mathbf a_j^{*\top}\boldsymbol\beta_t$, with the form's own asymptotes. For $D=1$,
      $p=b$ and this is exactly Battauz's $a^*$, $b^*$, so the criteria reduce to the unidimensional
      ones. If the forms' items agree up to the transformations, every $\mathbf q_{jt}$ lies on one
      hyperplane and the synthetic item is that item (zero criterion). Common items must be
      dichotomous (2PL, 3PL, 4PL with $D$ slopes), as in the unidimensional case.
    - **Criteria and solver.** The Haebara and Stocking–Lord sums of item 12 over each form's own
      $(Q,D)$ grid (default its fitted latent distribution, or `nodes=` of shape $(Q,D)$ for every
      form), minimized by `newton_minimize`. Start: alternating least squares
      $\boldsymbol\alpha_j=\operatorname{mean}_t\mathbf A_t^{-\top}\mathbf a_{jt}$,
      $\mathbf A_t^\top=\arg\min\sum_j\|\mathbf a_{jt}-\mathbf A_t^\top\boldsymbol\alpha_j\|^2$
      (projected on the family: diagonal part, or polar factor with the mean singular value), then
      $\boldsymbol\beta_t$ by least squares of the intercepts. The moment methods (`"mean_mean"`,
      `"mean_geometric_mean"`) have no multidimensional counterpart here and are refused for $D>1$.
    - **Results.** `links[t]` are multidimensional `LinkResult`s whose `_sensitivity` holds the
      rows of $\kappa_t$ over every form's parameters, so `between()`, `inverse()` and
      `link_chain()` (item 15) work unchanged. `vcov` is the covariance of the stacked $\kappa_t$
      of the non-base forms (input order); `constants` has columns `form`, `constant` (`A[i,j]`,
      `B[i]`), `estimate`, `se`.
    - **Validation decision** (no reference implementation): (a) $D=1$ reduction: the
      multidimensional criterion written for general $D$, evaluated on the V70 forms with $D=1$,
      equals the unidimensional criterion and its gradient to rounding and its solution reproduces
      V70's equateMultiple constants; (b) exact recovery: noiseless two- and three-factor forms
      generated by known transformations (all three families, a cycle of common items) give the
      transformations to $10^{-8}$ with zero criterion; (c) base invariance: the criterion is
      equivariant under a change of base, so `between(s, t)` must agree for every base
      (the unidimensional method has the same property); (d) delta-method SEs equal the
      covariance from central differences of the whole pipeline (fits → `link_multiple()`) to
      $10^{-4}$ relative. A simulation of bias and coverage is left out: (a)–(d) check the
      formulas and derivatives, and the estimator's statistical properties are those of the
      published unidimensional method it reduces to.
17. **Multidimensional observed-score `irt_equate()`** (#206, stage 3;
    `irt_equate(..., method="observed_score")` and `score_distribution()` for $D>1$).
    - **True-score equating is not defined for $D>1$**: $\tau_X(\boldsymbol\theta)=x$ is a
      $(D-1)$-dimensional set, and $\tau_Y$ is not constant on it, so there is no single equated
      true score. `method="true_score"` (the default) refuses multidimensional fits and names
      `"observed_score"` in the error (a composite direction, e.g. Reckase's reference composite,
      would be a different, separately specified method).
    - **Observed-score equating** needs only the summed-score distributions
      $f_X(x)=\sum_qw_q\,P(X=x\mid\boldsymbol\theta_q)$: the Lord–Wingersky recursion at each node of
      the population's $(Q,D)$ grid (`_fitted_grid`). The synthetic population is as in item 5: the
      new population's grid moved to the old scale by $\mathbf A\boldsymbol\theta_q+\boldsymbol
      \beta$ (weights fixed), the old population's grid as is. The new form's items are evaluated
      at $\mathbf A^{-1}(\boldsymbol\theta-\boldsymbol\beta)$ (`_equating.form_probs`, by
      `jnp.linalg.solve`). The equipercentile step is unchanged.
    - **Representation.** `Form.slope` is a scalar for one factor and a $(D,D)$ matrix otherwise;
      its rank selects the code path. The scalar path is kept, so unidimensional results do not
      change. True-score equating and `scale_table()` use the scalar path only.
    - **Standard errors.** Item 6 with $c=\kappa=(\operatorname{vec}\mathbf A,\boldsymbol\beta)$:
      `jax.jacrev` with respect to $(\eta_X,\eta_Y,\kappa)$, the last part mapped through the
      link's stored $\partial\kappa/\partial\eta$ (item 15). So links from `link()`, `inverse()`,
      `link_chain()` and `link_multiple()` all work. The latent weights are held fixed (item 7),
      which for $D>1$ also leaves out the sampling variability of the estimated factor
      correlations.
    - **Checks.** Both fits need the same $D$. With a link, its factor names must be the new fit's
      (the old fit's may differ, since `link()` matches factors by position); without one the two
      fits' factor names must be equal, in the same order, because nothing else shows that the axes
      correspond. Bifactor and two-tier models are refused, as in `link()`: `_fitted_grid` builds
      the full product grid, not the reduced one. `new_range` / `old_range` are NaN, since the
      test characteristic curve is a surface and the method does not use its asymptotes.
    - **Rotated exploratory fits.** `rotate()` (§41.7) marks the slopes as fixed and drops them
      from `vcov`, so the delta method would silently leave out their error. `se=True` raises
      when either form, or a fit behind the link, is rotated; the unrotated fit gives the same
      distributions up to quadrature error.
    - **`scale_table()` stays unidimensional**: its $\theta(x)$ conversion has no multidimensional
      counterpart (EAPsum gives a $D$-vector per score).
    - **Validation (V103).** No R implementation of multidimensional IRT observed-score equating is
      known. (a) $D=1$ through the matrix path: the equated scores of V51 and the equated scores
      and SEs of V63, at those cases' tolerances; (b) the summed-score distributions, with an
      oblique link and a synthetic population, equal enumeration of all response patterns
      written in NumPy to $10^{-12}$; (c) forms loading on one of two independent factors equal the
      unidimensional computation on that factor to $10^{-11}$; (d) SEs equal central differences of
      the whole pipeline (fits → link → equating) to $10^{-4}$ relative, for a link and an inverse
      link (`tests/test_equating_multidim.py`).
18. **Likelihood-based simultaneous linking: weighting by the covariance of the estimates**
    (`link_multiple(method="likelihood" | "independent_likelihood")`; Battauz, 2017;
    equateMultiple `lik` / `indlik`).
    - **Problem.** The criterion and moment methods of item 12 give every common item the same
      weight, however precisely its parameters are estimated, and use the covariance matrices
      only afterwards, for the standard errors. An item with a large standard error (a
      difficulty far from the population, a slope near its bound, a form with few examinees)
      then moves the constants as much as a well-estimated one.
    - **Model.** For the common items of form $t$, in the IRT parameterization
      $\gamma_{jt}=(a_{jt},\,b_{jt}=-d_{jt}/a_{jt})$, the estimates are taken as normal around the
      values implied by item parameters $(\alpha_j,\beta_j)$ on the base scale,
      $$a_{jt}=A_t\alpha_j,\qquad b_{jt}=\frac{\beta_j-B_t}{A_t},\qquad
      \hat\gamma\sim N\big(\gamma(\alpha,\beta,c),\mathbf V\big),$$
      with $\mathbf V$ the estimates' covariance matrix, held fixed. Given
      $c=(A_{-\text{base}},B_{-\text{base}})$ the mean is linear in $(\alpha,\beta)$,
      $\gamma=\mathbf X(c)(\alpha,\beta)+\mathbf o(c)$ (rows of $a$: $A_t$ in column $\alpha_j$;
      rows of $b$: $1/A_t$ in column $\beta_j$ and offset $-B_t/A_t$), so they are profiled out by
      generalized least squares and the constants minimize
      $$F(c)=\mathbf r^\top\mathbf W\mathbf r,\qquad\mathbf r=\hat\gamma-\mathbf o-\mathbf X
      (\mathbf X^\top\mathbf W\mathbf X)^{-1}\mathbf X^\top\mathbf W(\hat\gamma-\mathbf o)$$
      (`_linking.likelihood_linking_criterion`). `"likelihood"`: $\mathbf W=\mathbf V^{-1}$, so
      $F$ is $-2$ times the profile log-likelihood up to a constant; correlated estimates of one
      form are not counted twice. `"independent_likelihood"`: $\mathbf W=
      \operatorname{diag}(\mathbf V)^{-1}$, the variances only (usable when $\mathbf V$ is
      singular). `criterion` is $F$ at the solution (equateMultiple's `indlik` objective; twice
      its `lik` objective up to the constant with $\log\det\mathbf V$).
    - **Weight matrix** (`linking._likelihood_precision`). $\mathbf V=\mathbf G\mathbf V_\eta
      \mathbf G^\top$ with $\mathbf G=\partial\gamma/\partial\eta^\top$ (`jax.jacfwd`) and
      $\mathbf V_\eta$ each fit's `vcov` over the free parameters of its common items. The
      asymptotes $g,u$ are free parameters with zero rows in $\mathbf G$, so they are integrated
      out, which is what equateMultiple does by deleting their rows. Items in one form only need
      no term: each has its own $(\alpha_j,\beta_j)$, and profiling them out of a normal
      likelihood leaves the marginal covariance of the common items (equateMultiple carries them
      in the design matrix; V100 confirms the two agree). $\mathbf V_\eta$ is zero between distinct
      fits (item 7's rule) and keeps the cross block of two groups of one fit.
    - **Requirements.** One factor; dichotomous common items (as item 12) with a free slope and a
      free intercept in every form, and a `vcov` for every form: `SpecificationError` otherwise
      (Rasch items with a fixed slope have no variance for $a$; equateMultiple fixes $A=1$ for
      such forms, which is not the link between two Rasch fits with free latent variances, so the
      case is refused rather than guessed). `"likelihood"` also needs $\mathbf V$ positive
      definite (Cholesky), which fails with equality constraints between common items.
    - **Optimization.** `newton_minimize` from the mean–geometric-mean constants, on
      $F/\max_i W_{ii}$ so that `tol` is on the scale of the other criteria (`grad_norm` is that
      of the scaled criterion). Quadrature is not used; `nodes` and `weights` are ignored.
    - **Standard errors.** $\partial c/\partial\eta=-H_{cc}^{-1}H_{c\eta}$ with $\mathbf W$ held
      fixed (`_linking.likelihood_linking_jacobian`), then `delta_vcov` and `_sensitivity` as for
      the other methods, so `between()`, `inverse()`, `link_chain()` and `irt_equate(se=True)`
      work unchanged. This is equateMultiple's `obsinf = FALSE`. $\mathbf W$ depends on
      $\hat\eta$ (through $\mathbf G$) and on the estimated $\mathbf V_\eta$; both effects are
      proportional to the residuals $\mathbf r$, which vanish in probability under the model, so
      holding $\mathbf W$ fixed is exact to first order, like the fixed quadrature weights of
      §16.5. In small samples it is not negligible: on the three 800-person forms of
      `tests/test_equating_se.py`, central differences that also move $\mathbf G$ differ from the
      reported SEs by up to 14%. equateMultiple's default (`obsinf = TRUE`), the inverse Hessian
      of the profile log-likelihood, is not offered: it is valid only for `"likelihood"` and does
      not give the derivatives the downstream SEs need; on V100's forms its SEs are 0.89–1.00
      times the delta method's.
    - **Not done.** Polytomous common items and $D>1$ (the restrictions of items 12 and 16); a
      `link(method="likelihood")` for two forms (use `link_multiple()` with two forms); the test
      of $F$ against $\chi^2$ as a check of the invariance of the common items; equateMultiple's
      penalized DIF effects (`multiDIF`).
    - **Validation (V100).** `multiec(method = "lik")` on base forms 1 and 3 and `"indlik"` on
      base form 1, on V70's forms. `multiec()` stops its BFGS at a relative change of $10^{-8}$ of
      the objective, so the reference also holds the minimum of the package's own objective
      functions found by `nlminb()` from its solution: constants within $3.2\times10^{-8}$ of
      that minimum and $5.9\times10^{-5}$ of `multiec()` itself; covariance within
      $3.6\times10^{-4}$ of its largest entry (equateMultiple differentiates by forward
      differences at its own solution); the `indlik` objective equals `criterion` to
      $10^{-9}$ relative. Internally: exact recovery, the same criterion and `between()` for every
      base, and SEs equal to central differences of the whole pipeline with $\mathbf W$ fixed to
      $10^{-4}$ (`tests/test_link_multiple.py`).

## 36. Parametric and nonparametric bootstrap (#181)

1. **Purpose.** Standard errors and intervals that do not rest on the asymptotic covariance,
   bootstrap distributions of derived quantities (effect sizes, classification indices), and
   $p$-values of fit statistics whose reference distribution is unknown or not implemented
   (M2 for bifactor, Davidian or mixture models, Q3, …).
2. **API.** `FitResult.bootstrap(data, *, n_replicates=200, key, kind="parametric", group=None,
   item_names=None, statistic=None, level=0.95, batch_size=None)` → `BootstrapResult`
   (`flexpyirt.bootstrap`). `data` must be the fitting data (same number of rows): it fixes
   the group sizes, the missing responses and, for the nonparametric kind, the rows to resample.
   `key` is required (no global random state, as for plausible values).
3. **Replicates.**
   - `"parametric"`: `simulate_responses(res, n_obs=<group sizes>, key=k_b)`; each group's draws
     fill that group's rows in their original order, and the original missing cells are set
     to NaN. So every latent family and multidimensional models work as they do in
     `simulate_responses`.
   - `"nonparametric"`: rows resampled with replacement within each group (the group sizes
     stay fixed, as in `boot.mirt()`'s stratified check that every group is present).
     The original data are compiled once; a replicate only changes the pattern counts
     (`counts[p] = #{resampled rows with pattern p}`), so all replicates share every other
     leaf of the `CompiledProblem`.
4. **Estimation.** The fit's parameter table with `value = estimate` (fixed values,
   equalities, priors and bounds kept; starting at the estimates) and its `BAEM`. The parametric
   replicates are compiled separately and padded to a common number of pattern rows with
   zero-count rows (`_pad_problem`, as `pad_patterns`, §4.1); then `_batch.stack_problems` and
   `run_batch` estimate them together (§30). If they cannot be stacked (group-blocked problems,
   §26, or a `float32` warmup) each is run by `_run_em`. A parametric replicate in which a
   category is never observed (or an item is all missing) raises `SpecificationError` in
   `prepare()`; it is recorded as not converged, as are runs that do not converge. A
   `FlexpyirtWarning` reports their number; they are left out of every summary.
5. **Statistic.** `statistic(fit, data)` with the replicate as a `FitResult` without standard
   errors (`fit._finish(..., se=None)`, its warnings suppressed) and the replicate's responses as
   a DataFrame (NaN for missing). The data argument is what makes data-based statistics (M2, Q3,
   S-X2, person fit) possible; `FitResult` does not keep the data.
6. **Summaries.** `replicates` (B × free parameters, labelled `item.param`, `latent.param`, with
   the group first for multiple groups), `parameters` (`estimate`, `se` of the fit, `boot_mean`,
   `boot_se` = SD with ddof 1 of the converged replicates, `bias`, percentile `lower` / `upper`),
   `interval(level)` and `p_value(alternative)`:
   $p=(1+\#\{T^*_b\ge T\})/(1+B)$ (Davison & Hinkley, 1997, eq. 4.11), `"less"`, and
   `"two_sided"` = $\min(1,2\min(p_\ge,p_\le))$.
7. **Not supported.** Bifactor and two-tier models (not yet), and the parametric bootstrap of a
   weighted or clustered design (item 8). Bias-corrected (BCa) intervals and a jackknife are
   possible additions.
8. **Sampling weights and clusters: the design-based bootstrap (#217, V91).**
   - **API.** `bootstrap(..., weights=None, cluster=None)`. A fit with `weights=` needs the same
     weights (their sum must equal `FitResult._sum_weights` to $10^{-10}$ relative, and the
     number of rows with a positive weight `n_obs`); an unweighted fit refuses `weights`.
     `cluster` gives the primary sampling units (PSUs); a fit with clusters checks their number
     against `_n_clusters`. Both require `kind="nonparametric"`: a parametric bootstrap draws
     from the model and has no sampling design to follow. A nonparametric bootstrap of a fit
     with clusters but without `cluster=` resamples respondents and warns
     (`FlexpyirtWarning`).
   - **Replicates: the rescaling bootstrap** (Rao & Wu, 1988; Rao, Wu & Yue, 1992). The PSUs are
     the clusters, or the respondents without `cluster`. The strata are the model's groups when
     every PSU lies in one group, and one stratum otherwise (clusters that span groups). In
     stratum $h$ with $n_h\ge2$ PSUs, draw $n_h-1$ PSUs with replacement; with $r^{(b)}_{hc}$ the
     number of times PSU $c$ is drawn, the replicate weight of respondent $i$ in PSU $c$ is
     $$w^{(b)}_i=w_i\,\frac{n_h}{n_h-1}\,r^{(b)}_{hc}.$$
     ($w_i=1$ for an unweighted fit with clusters.) The model is refitted to
     $\max_\eta\sum_iw_i^{(b)}\log L_i(\eta)$ (plus the prior). This is the "subbootstrap" of
     R's survey package (`as.svrepdesign(type = "subbootstrap")`, `subbootweights()`), with the
     rescaling factor $\lambda=1$ of Rao, Wu & Yue (sampling with replacement, or a negligible
     first-stage sampling fraction).
   - **Why $n_h-1$.** With $m_h=n_h-1$ draws the bootstrap variance of a linear statistic equals
     the with-replacement design-based variance estimator $\frac{n_h}{n_h-1}\sum_c(u_c-\bar u)^2$
     exactly, for any $n_h$ (Rao & Wu, 1988). The weighted estimator is a smooth function of
     the weighted score totals, so `boot_se` estimates the same variance as
     `fit(..., se="sandwich")` with the same `weights` / `cluster` (§17.6: $\frac{G}{G-1}
     \sum_cu_cu_c^\top$ with clusters), up to the centring of the scores within strata, which
     the sandwich does not do, and its missing $\frac{n}{n-1}$ without clusters. An unweighted, unclustered fit keeps the
     ordinary bootstrap of item 3 (all $n_g$ rows drawn): its results do not change.
   - **Computation.** The data are compiled once with the fit's weights; replicate $b$ changes
     only the pattern counts, $c^{(b)}_p=\sum_{i:\,y_i=p}w^{(b)}_i$, so the replicates stack
     for `run_batch` as in the unweighted case. Rows with weight 0 are dropped first, as in
     `fit()`.
   - **Summaries.** As in item 6: `boot_se` is the SD (ddof 1) of the converged replicates, which
     is survey's replicate variance with `scale` $=1/(B-1)$ centred at the replicate mean
     (`mse = FALSE`). With `statistic`, the replicate fit is weighted (its `_sum_weights` is the
     replicate total, so data-based fit statistics refuse it, §17.4), and `data` holds the drawn
     rows, each PSU's rows repeated $r^{(b)}_{hc}$ times; the replicate weights are not passed.
   - **Validation (V91).** (a) R recomputation (`validation/r/v91_weighted_bootstrap_reference.R`):
     30 replicate-weight vectors from survey's `subbootweights()`, a mirt refit with
     `survey.weights` for each; flexpyirt's replicates with survey's multipliers in place of its
     own draws (which also checks the strata and the factor $n_h/(n_h-1)$). A 2PL with 40
     schools (one stratum, PSU = school, 3% missing) and a two-group 2PL (strata = groups,
     PSU = respondent): replicate estimates within $10^{-6}$ (measured $1.0\times10^{-9}$ and
     $5.1\times10^{-7}$), bootstrap SEs $10^{-5}$ relative. In the two-group case the focal
     variance is fixed at 1: with it free, mirt's EM stopped $4\times10^{-4}$ to $6\times10^{-2}$
     below the weighted maximum in log-likelihood. (b) Repeated sampling
     (`validation/simulation/weighted_bootstrap.py`, 200 informative two-stage samples of 40
     schools from a population of 1000 schools, $B=200$): bootstrap SE over the empirical SD
     0.97–1.10 for 14 of the 16 parameters; the item with $d=2.7$ gets 1.78 and 1.93, because a
     few replicates have very large estimates (the SD is not robust to them; the sandwich gives
     0.92–0.94 there). Percentile coverage 0.932 on average (0.905–0.960; binomial SE 0.015),
     Wald coverage with the sandwich 0.950. (c) Unit tests: the draws, the strata, a replicate
     equals `fit()` with the replicate weights, the SEs against the cluster sandwich, errors.
9. **Validation (V64).** (a) mirt's `boot.mirt()` with 2000 replicates against flexpyirt's
   nonparametric bootstrap with 2000 (2PL with missing responses, GRM): random on both sides,
   so the tolerance comes from the Monte Carlo error. (b) A simulation study of the type I
   error of the parametric bootstrap M2 test (`validation/simulation/bootstrap_type1.py`).
   (c) Unit tests: the same key gives the same replicates, a nonparametric replicate equals
   `fit()` on its resampled data, the parametric replicates keep the missing cells, and the
   robust spread of the replicates matches the Oakes SEs. Results: (a) largest SE difference 6.3%
   and 4.7%, mean ratios 1.005 and 0.991; (b) rejection 0.050 at 0.05 and 0.065 at 0.10 (200 data
   sets), slightly conservative above 0.05 (VALIDATION.md V64).

## 37. General Wald tests and profile-likelihood intervals (#182)

1. **Names.** `FitResult.free_parameter_names` labels the free parameters in `free_id` order
   (`vcov` rows): `item.param`, `latent.param`, with the group first in a multiple-group model.
   A parameter shared by several rows is named by its first row, and every row's label is
   accepted (`inference.free_parameter_labels`).
2. **Wald** (`FitResult.wald(hypothesis, *, rhs=None)`; Wald, 1943; mirt `wald(object, L, C)`).
   $H_0:g(\boldsymbol\eta)=\mathbf c$, $W=(g-\mathbf c)^\top(\mathbf G\mathbf V\mathbf
   G^\top)^{-1}(g-\mathbf c)\sim\chi^2_r$.
   - A hypothesis is a mapping `{name: coefficient}` (one row), a list of mappings, an
     `(r, n_free)` matrix in `free_parameter_names` order, or a callable `g(params)` of a mapping
     from name to JAX scalar.
   - For a callable, $\mathbf G$ = `jax.jacobian` (the delta method); for the others
     $\mathbf G=\mathbf L$.
   - It returns a one-row DataFrame `W`, `df`, `p`.
   - It refuses a fit without `vcov`, unknown names, rows that are linearly dependent (rank of
     $\mathbf G\mathbf V\mathbf G^\top$ below $r$, rather than a pseudo-inverse) and non-finite
     values.
3. **Profile intervals** (`FitResult.profile_ci(data, *, params=None, level=0.95)`; Venzon &
   Moolgavkar, 1988; Chalmers, Pek & Liu, 2017; mirt `PLCI.mirt`).
   - **Profile.** $\{v:2[\ell(\hat\eta)-\ell_p(v)]\le\chi^2_{1,\text{level}}\}$, the log posterior
     with priors. $\ell_p(v)$ refits with the parameter fixed at $v$: its `free_id` rows
     become fixed and the later ids are renumbered (`_fixed_table`, so equality constraints
     fix every shared row). The fixed parameter's own log prior at $v$ is added back (item 9).
   - **Refits.** Each refit starts from the estimates with the fit's `BAEM` at `tol = 1e-9` (no
     `float32` warmup) and at least 2000 iterations. The maximum is first refitted to that
     tolerance from the estimates. A refit must converge (item 9).
   - **Search** (`_end_point`). Walk away from the estimate in steps of half the Wald half-width
     $\tfrac12\sqrt{\chi^2}\,\mathrm{SE}$, doubling after 8 steps, to the first point whose
     deviance reaches the cut-off. Then solve within that last step by Brent's method
     (`xtol = 1e-7`).
   - **First crossing.** The interval is the connected region around the estimate, so the
     first crossing is the end point. A profile can be non-monotone: V65's 3PL item t07 has a
     slope that grows without bound as its intercept moves away, and the deviance falls again
     (96 at $d=3$, 42 at $d=5$). A first step of the whole Wald half-width jumped past the
     crossing at 1.79 into that region.
4. **Bounds.** If the deviance stays below the cut-off up to a parameter bound (variance 0,
   asymptotes 0 / 1), the end is the bound and `lower_at_bound` / `upper_at_bound` are true. The
   search stops $10^{-8}(1+|b|)$ inside the bound.
5. **Refits above the maximum.**
   - **Small excess.** A restricted refit can beat the maximum when EM stopped short of a
     maximum on a bound. EM creeps there: a Rasch variance whose maximum is at 0 stops at 0.028
     with the default tolerance, and at 0.0009 with 1e-10. If the excess is at most 0.01 deviance
     units, the maximum moves to the refit and the search restarts (at most 5 times; later
     parameters use the new maximum).
   - **Larger excess.** This means another local maximum or numerical trouble at extreme values
     (#193: cancellation in the complete-family E-step at slopes around $10^{25}$). That end is
     NaN with a `ConvergenceWarning`.
6. **Not supported.** `EmpiricalHistogram` (no parametric latent to fix). Sampling weights: item 8.
   There is no batching across refits yet: one parameter costs about 20–40 refits.
7. **Validation (V65)** against mirt on LSAT7 2PL, LSAT7 Rasch with a free variance, and a
   simulated 3PL.
   - **Wald.** Three tests, including a two-row test and one with a nonzero C: within $10^{-7}$
     relative.
   - **2PL and Rasch PLCI.** Within $2\times10^{-5}$ (mirt's search tolerance).
   - **3PL PLCI.** mirt's `PLCI.mirt` fails on the guessing parameter: `search_bound = TRUE`
     stops with an error, and `FALSE` returns [0, 1], not converged. It does not converge on one
     upper end (t07.a: 30). It stops early on t04.a, whose guessing parameter is at its bound:
     the deviance at mirt's end is 0.59.
   - **3PL comparison.** flexpyirt's ends are compared within $10^{-2}$ where mirt converged
     (t04.a excluded). Each flexpyirt end point is checked directly: a refit with the parameter
     fixed there gives the cut-off within $2\times10^{-3}$.
8. **Sampling weights and clusters (#217, V92).** `profile_ci(..., weights=, cluster=)`; a
   weighted fit needs its own weights (same total and positive rows), an unweighted fit refuses
   them, and a clustered fit without `cluster=` warns.
   - **Pseudo-likelihood.** The profiled function is the weighted log pseudo-likelihood
     $\ell_w=\sum_iw_i\log L_i$ (with the prior), refitted with the weights. Under a sampling
     design its deviance is not $\chi^2_1$: for a scalar parameter,
     $D_w(\eta_{k0})\to\delta_k\chi^2_1$ with
     $$\delta_k=\frac{[\mathbf H_w^{-1}\mathbf B_w\mathbf H_w^{-1}]_{kk}}{[\mathbf H_w^{-1}]_{kk}},$$
     the design-based variance of `se="sandwich"` (§17.6, same weights and clusters) over the
     inverse weighted information. This is the first-order Rao–Scott correction (Rao & Scott,
     1984; Lumley & Scott, 2014), exact asymptotically for one parameter: $D_w(v)\approx
     (v-\hat\eta_k)^2/[\mathbf H_w^{-1}]_{kk}$ near the estimate, while
     $\operatorname{Var}\hat\eta_k=[\mathbf V]_{kk}$.
   - **Interval.** $\{v:D_w(v)\le\delta_k\chi^2_{1,\text{level}}\}$, found by the same search
     with the cut-off $\delta_k\chi^2$ and the step from $\sqrt{[\mathbf H_w^{-1}]_{kk}}$. To
     first order it is the Wald interval with the sandwich SE; away from the estimate it keeps
     the shape of the likelihood and the parameter's bounds. $\mathbf H_w$ (Oakes) and
     $\mathbf B_w$ are evaluated once at the tightly refitted maximum. The result has a column
     `design_effect` ($\delta_k$). Without weights and clusters nothing changes.
   - **Validation (V92).** Against an R recomputation: mirt with `survey.weights` for the fits
     and every restricted refit, $\delta_k$ from numDeriv person scores and a numDeriv Hessian of
     the weighted log-likelihood written in R, and `uniroot` on the scaled deviance: design
     effects (1.54–6.40) within $1.6\times10^{-7}$ relative, end points within
     $4.3\times10^{-8}$; the score statistics of item §38.8 within $1.1\times10^{-7}$.

9. **The profiled parameter's prior, and refits that do not converge (#286, #289).**
   - **Prior.** Fixing a parameter takes its coordinate, and with it its prior, out of the
     restricted problem, so the restricted log posterior lacked $\log\pi_k(v)$ and a prior on
     the profiled parameter had no effect on its interval. It is added back once per `free_id`
     (a shared parameter has one prior), evaluated by `eval_log_prior` with the unrestricted
     problem's prior codes, that is, in the coordinate of $\boldsymbol\eta$ in which the
     unrestricted log posterior has it. The comparison with the maximum (item 5) uses the same
     sum. With weights the term is not scaled: it is part of the profiled function
     $\ell_w+\log\pi$, and only the cut-off carries $\delta_k$ (item 8).
   - **Check.** Two items with unit slopes, three copies of each pattern, a normal prior with
     SD $1/\sqrt{2\pi}$ on one intercept (log density $-\pi v^2$): end points ±0.679053 (the
     audit's R calculations), against ±1.384804 without the prior, which is what was returned.
   - **Convergence** (`_converged_em`, #296). A refit that stops short of its maximum gives a
     log posterior that is too low: a restricted refit then inflates the deviance and narrows
     the interval. Refits run with `max_iter = max(the fit's, 2000)`, and a run that is not
     accepted is continued from where it stopped, up to 4 times. A run is accepted when all of
     these hold:
     - **Finite and not falling.** Its log posterior and parameters are finite, and the log
       posterior did not fall, inside the run or from the run it continues, by more than
       $64\,\varepsilon(1+|f|)$ (rounding). Otherwise the refit fails at once.
     - **Projected score.** At a maximum of $f=\ell+\log\pi$ over the box $l\le\eta\le u$,
       the score $g=\nabla f$ is 0 for a parameter inside its bounds, $\le0$ at a lower bound
       and $\ge0$ at an upper bound (Karush–Kuhn–Tucker; Bertsekas, 1982). With
       $s_i=1+|\eta_i|$, $x_i=\eta_i/s_i$, $v_i=s_ig_i/N$ and $N$ the total (weighted) count,
       the residual $r_i=\operatorname{clip}(x_i+v_i,\,l_i/s_i,\,u_i/s_i)-x_i$ is 0 exactly
       under those conditions; $\max_i|r_i|\le10^{-6}$ is required (`_projected_score`; $g$ by
       `jax.grad`). Dividing by $N$ gives the score per observation, so the condition does not
       depend on the scale of the weights. The tolerance is a numerical policy, separate from
       the EM tolerance.
     - **`tol` or a continuation.** The run met `tol`, or it continues an earlier run. EM
       creeping to a maximum on a bound (item 5) never meets `tol`, but a continuation reaches
       a point where the projected score vanishes (the Rasch variance of item 5: accepted, same
       end points to six decimals).
   - **What this replaced.** #292 accepted a continuation that raised the deviance by less
     than $10^{-4}$. That also accepted a log posterior that fell, did not look at non-finite
     values, and took an objective that had stopped rising as evidence of a maximum (review of
     #292 by M. T. Eser, whose patch this follows).
   - **Limits.** The projected score is a necessary first-order condition: it does not rule
     out a saddle point, a very flat point that is not a maximum, or another local maximum
     over the other parameters. The scale $s_i$ depends on the parameterization.
   - **Failure.** If a restricted refit is still not accepted, that end is NaN with a
     `ConvergenceWarning` that names the parameter and the end (as for a refit above the
     maximum). If the refit of the maximum is not accepted, every interval is NaN with one
     warning. No exception: the other parameters' intervals are still returned.
   - **Check.** The same two items with slopes 3, `tol = 1e-10`, `max_iter = 1`: the fit is at
     its maximum by symmetry, the refits are not. Returned ±2.275757 (deviance 3.60 there);
     now ±2.350978, the audit's R value.

## 38. Lagrange multiplier (score) tests (#183)

1. **Purpose.** Test whether releasing constraints would improve the fit, using only the
   restricted fit: DIF candidates in every item (equalities across groups), a free slope for
   Rasch items, a free guessing parameter. Asymptotically equivalent to the likelihood-ratio and
   Wald tests, but with no refit per candidate (Rao, 1948; Glas, 1998, 1999).
2. **API.** `FitResult.lagrange(data, free, *, group=None, item_names=None, p_adjust="none")`
   (`flexpyirt.lagrange`). `free` lists the tests; each is a row label or a list of labels
   tested jointly. Labels cover every parameter-table row, fixed or free: `item.param`,
   `latent.param`, with the group first in a multiple-group model (`parameter_row_labels`). It
   returns one row per test: `parameters`, `X2`, `df`, `p`, `p_adjusted` (Holm / BH, as for
   DIF). `data` must be the fitting data.
3. **Releasing** (`_release`). A fixed row becomes free with a new `free_id`. A free row whose
   `free_id` is shared with other rows (an equality across groups or items) gets a new
   `free_id` of its own. A row that is already free on its own is an error. The released
   parameters start at their current values, so the released model's parameter vector
   $\tilde{\boldsymbol\eta}$ equals the restricted estimates.
4. **Statistic.** With the score $\mathbf s=\nabla_\eta\log p(\mathbf y\mid\tilde\eta)$ (log
   posterior with priors; `jax.grad`) and the Oakes information $\mathbf I$ of the released
   model at $\tilde\eta$ (Oakes' identity holds at any point, so this is the observed
   information there),
   $$LM=\mathbf s^\top\mathbf I^{-1}\mathbf s\sim\chi^2_{df},\qquad df=\text{number released}.$$
   **The whole score is used.** Releasing a fixed parameter leaves the other scores at 0 (the
   restricted estimates maximize them), so then $LM=s_r^2[\mathbf I^{-1}]_{rr}$. Splitting an
   equality does not: the parameter that is still shared now carries only the other groups'
   contributions, and its score is minus the released one's (V66 DIF case: −13.77 and +13.77).
   The full form is invariant to reparameterization: it equals the released-only form in the
   parameterization $(d_A,\ \delta=d_B-d_A)$, where the score of $d_A$ is 0.
5. **Singular information.** If $\mathbf I$ is singular (a release that is not identified, such
   as a free latent mean without an anchor), `X2` is NaN.
6. **Not supported.** `EmpiricalHistogram` (`SpecificationError`). Sampling weights: item 8.
7. **mirt's `lagrange()` (V66).** It is wrong in two ways (the first is fixed in mirt 1.49).
   - **Information for the wrong model.** It refits `mirt(dat, model, sv = ...)` without the
     item type or the constraints, so for the LSAT7 Rasch case the matrix is that of a 2PL with
     a fixed latent variance: $[\mathbf I^{-1}]_{11}$ 0.0289 instead of 0.0366.
   - **Released-only score.** It uses only the released parameters' gradient,
     $g_r^\top[\mathbf I^{-1}]_{rr}g_r$.
   - **A copy it does not use.** It also sets `const = "none"` on a copy of the parameter
     values that it does not use for the refit.
   - **The reference used instead.** The statistic built correctly from mirt's own pieces: the
     Richardson gradient of mirt's log-likelihood over every free parameter of the released
     model (each constrained set moved together) and mirt's Oakes information of that model
     (item type kept, released rows estimated with `const = "none"`, single-member groups
     cleared).
8. **Sampling weights and clusters (#217, V92).** `lagrange(..., weights=, cluster=)`, with the
   checks of §37.8. The score of the weighted pseudo-likelihood has the design-based variance
   $\mathbf B_w$ (§17.6), not $\mathbf H_w$, so $LM$ is not $\chi^2$. The statistic is then the
   generalized (robust) score statistic (Boos, 1992; Rao, Scott & Skinner, 1998):
   $$X^2=\mathbf s^\top\mathbf H^{-1}\mathbf C^\top\big(\mathbf C\mathbf H^{-1}\mathbf B
   \mathbf H^{-1}\mathbf C^\top\big)^{-1}\mathbf C\mathbf H^{-1}\mathbf s\sim\chi^2_{df},$$
   with $\mathbf s$, $\mathbf H$ (Oakes) and $\mathbf B$ of the released model at the
   restricted estimates, and $\mathbf C$ the restriction in the released parameters: a row
   $\mathbf e_k$ for a released fixed parameter and $\mathbf e_k-\mathbf e_j$ for a parameter $k$
   split from the shared parameter $j$ (`_release`). $\mathbf C\mathbf H^{-1}\mathbf s$
   estimates $\mathbf C(\hat{\boldsymbol\eta}-\tilde{\boldsymbol\eta})$ (one Newton step
   from the restricted estimates), and $\mathbf C\mathbf V\mathbf C^\top$ is its design-based
   variance. When $\mathbf B=\mathbf H$ and the restricted score equations hold, $X^2$ equals
   item 4's $\mathbf s^\top\mathbf H^{-1}\mathbf s$. Validated in V92 (numDeriv scores and
   Hessian of an R log-likelihood at mirt's weighted restricted estimates).

## 39. Item designs: LLTM and structured item parameters (#184)

1. **Model.** $\xi_{j,p}=\mathbf q_{(j,p)}^\top\boldsymbol\beta$ for every structured item
   parameter $(j,p)$, one row of the design matrix $\mathbf Q$ each. This is the linear logistic
   test model for Rasch intercepts (Fischer, 1973), its 2PL form (Embretson, 1999), the linear
   partial credit model for the category intercepts $d_{jk}$ of PCM / GPCM items (Fischer &
   Ponocny, 1994; the same for GRM thresholds) and explanatory item models with item covariates
   (De Boeck & Wilson, 2004). One design may structure several parameters of an item (thresholds,
   or a slope and an intercept). Parameters outside $\mathbf Q$ keep their own value. There is no residual item effect (that random item
   model needs MHRM or a random-effects estimator).
2. **API.** `Model.with_item_design(design, *, param=None)`, with `design` a DataFrame with one
   column per feature, indexed either by item (every row is the parameter `param`, `"d"` when
   omitted) or by a two-level `(item, param)` index (each row names its parameter; `param` must
   then be omitted). Stored as `item_design` (rows `(item, param, values)`) and
   `design_features`; `design_params` lists the structured parameters. Checks in
   `_check_item_design`: no row twice, known items, the parameter exists, finite, no latent
   regression. `FitResult.item_design` holds `feature`, `estimate`, `se`.
   - *Stage 2 change.* Stage 1 (v0.2.0) stored rows `(item, values)` and a field
     `design_param`; both became the `(item, param, values)` rows. Calls of
     `with_item_design(design)` and `with_item_design(design, param="a")` are unchanged.
3. **Estimation without changing the core** (`flexpyirt.item_design`).
   - **Reparameterization.** The usual parameter vector $\boldsymbol\psi$ (one entry per
     `free_id`) is $\mathbf D\boldsymbol\eta$. Each structured row of $\mathbf D$ is
     $\mathbf q_j$ on the $\boldsymbol\beta$ columns, every other row is one unit column, and
     $\boldsymbol\eta=(\boldsymbol\psi_{\text{plain}},\boldsymbol\beta)$ (`_design_matrix`).
   - **EM** (`design_em`, jitted `lax.while_loop`). The E-step is `e_step(prob, Dη)`. The M-step
     is `n_newton` masked Newton steps on $Q(\mathbf D\boldsymbol\eta)+\log\pi(\mathbf
     D\boldsymbol\eta)$ over all of $\boldsymbol\eta$ jointly; the objective never decreases, so
     EM is monotone.
   - **Start and bounds.** $\boldsymbol\beta$ starts at the least-squares fit of the default
     starting values. Bounds are those of the plain coordinates, and $\boldsymbol\beta$ is
     unbounded. GRM thresholds must stay ordered: a Newton step that disorders them gives a NaN
     objective and is cut back by the line search, as in the unstructured M-step.
   - **Identification.** $\mathbf Q$ must have full column rank (`IdentificationError`). Each
     structured parameter must be free on its own and without a prior in the table.
4. **Standard errors.** $\mathbf I_\eta=\mathbf D^\top\mathbf I_\psi\mathbf D$ with
   $\mathbf I_\psi$ the Oakes or Hessian information of the usual problem at
   $\mathbf D\hat{\boldsymbol\eta}$ (exact, since $\mathbf D$ is linear).
5. **Results.**
   - The structured rows of `parameters` are derived values: `free` false, `estimate`
     $\mathbf q_j^\top\hat{\boldsymbol\beta}$, `se` from $\mathbf D\mathbf V_\eta\mathbf D^\top$.
   - The other free rows are renumbered in $\boldsymbol\eta$ order. `_eta` and `vcov` cover them
     only, and the full covariance is in `_design_vcov`. Downstream methods (scoring, fit,
     information, linking) therefore treat the derived parameters as fixed.
   - `n_params` counts $\boldsymbol\beta$.
   - **JSON (schema 14, §15.26).** The model keys `item_design` (a list of
     `{"item", "param", "values"}`) and `design_features` (both empty without a design), and a
     top-level `item_design` with `estimate`, `se` and `vcov` (the covariance of all of
     $\boldsymbol\eta$, `_design_vcov`), written only for a fit with a design. On load the
     derived rows may carry a non-NaN `se` (other fixed rows may not), their estimates must equal
     $\mathbf q^\top\hat{\boldsymbol\beta}$ ($10^{-10}$), and `vcov` must be the leading block
     of `item_design.vcov`. Schema 13 and older files read without a design.
6. **Not supported yet.** A latent regression in the same model (§34),
   the empirical histogram, Anderson acceleration and the `float32` warmup.
7. **Validation (V67)** against TAM (`tam.mml(A = )` for a Rasch LLTM with a free variance;
   `tam.mml.2pl(A = , irtmodel = "2PL")` for designed 2PL intercepts).
   - **Agreement.** Estimates, slopes, variance and log-likelihood agree to about $10^{-8}$.
   - **TAM's SEs.** TAM's `se.xsi` are not the inverse observed information: 0.017 against
     0.040, smaller than even $1/\sqrt{I_{kk}}$ = 0.034.
   - **flexpyirt's SEs** are checked against a central-difference Hessian of the marginal
     log-likelihood in $\boldsymbol\eta$ ($10^{-4}$).
   - **Identity design.** $\mathbf Q=\mathbf I$ reproduces the unstructured Rasch fit (log-likelihood
     $5\times10^{-12}$, estimates $4\times10^{-9}$, SEs $3\times10^{-11}$).
8. **Validation (V68)** against TAM, for the LPCM and designs on two parameters.
   - **Cases.** A PCM LPCM with a free variance (`tam.mml(A = )`, 4 categories; each
     $d_{jk}=k\,\mathbf q_j^\top\boldsymbol\beta_{\text{loc}}+\sum_{h=2}^k\tau_h$). GPCM items
     with free slopes and designed intercepts (`tam.mml.2pl(A = , irtmodel = "GPCM")`). A 2PL
     whose intercepts follow a design and whose slopes are shared in two groups, written as one
     design on `a` and `d` (`tam.mml.2pl(irtmodel = "2PL.groups", est.slopegroups = )`).
   - **Mapping.** TAM's $P(X=k)\propto\exp(b_{ik}\theta+\mathbf a_{ik}^\top\boldsymbol\xi)$ gives
     $d_{jk}=\mathbf a_{j,k+1}^\top\boldsymbol\xi$, so the row of $(j, d_k)$ is `A[j, k + 1, ]`.
   - **Checks.** Estimates, slopes, variance and log-likelihood against TAM; SEs against a
     central-difference Hessian, as in V67.
   - **GRM** (no TAM counterpart): a design of indicator columns on `d1`, or on `a` and `d1`,
     reproduces `equal_across_items()` (unit test), and $\mathbf Q=\mathbf I$ on all PCM
     thresholds reproduces the unstructured PCM fit.
9. **Multiple groups and factors (stage 3).**
   - **Groups.** $\boldsymbol\beta$ is common to the groups: a structured $(j,p)$ has one row per
     group, and the default table gives those rows one `free_id` (a union in `build_table`, as for
     latent-regression coefficients, §34.11). The structured parameters are therefore equal across
     groups and link the groups' scales like anchor items. Group-specific coefficients are not
     offered (no TAM or mirt counterpart; a user table that frees a structured row per group is an
     `IdentificationError`). Unstructured parameters follow the model's own equalities, and
     `equal_across_groups()` is still needed for them.
   - **Factors.** Nothing changes: $\mathbf Q$ acts on any item parameter (`d`, `d1`.., `a1`..),
     and the E-step, the joint M-step on $Q(\mathbf D\boldsymbol\eta)+\log\pi$ and the Oakes /
     Hessian information are those of the core, which already cover multidimensional, bifactor and
     two-tier problems (the reduced E-step, §17). Latent (co)variances are part of
     $\boldsymbol\eta_{\text{plain}}$.
   - **Identification** (`_design_fixes_location` in `_check_identification` and its
     multidimensional form). A shift $c$ of a factor moves each structured intercept row by
     $-v_rc$, $v_r=m_ra_j$ ($a_j$ the item's slope on the factor, 1 when free; $m_r=k$ for the
     $d_k$ of PCM / GPCM items, 1 otherwise). The common $\boldsymbol\beta$ absorbs it only if
     $\mathbf v\in\operatorname{col}(\mathbf Q_r)$; otherwise the design fixes the location of
     every group like a fixed intercept, and free latent means are allowed (for instance a design
     without an intercept column where some items have all-zero rows). Nominal and custom items
     answer "not fixed" (conservative). Designs on slopes never fix the scale ($s\mathbf
     Q\boldsymbol\beta=\mathbf Q(s\boldsymbol\beta)$).
   - **Validation (V79)** against TAM: a Rasch LLTM in two groups (`tam.mml(A = , group = )`), a
     2PL with designed intercepts in two groups (`tam.mml.2pl(A = , group = )`) and a
     between-item two-dimensional Rasch LLTM (`tam.mml(A = , Q = )`), every latent mean free and
     no intercept column: TAM's covariance update is not the maximum-likelihood one when a mean
     is fixed (VALIDATION.md V79). SEs against a central-difference Hessian, as in V67. Designs of indicator columns reproduce
     `equal_across_items()` (with `equal_across_groups()`) to machine precision in two groups, in
     two correlated factors and in a bifactor model (unit tests).
10. **Weights and robust SEs (stage 4).** Weights enter the compiled counts, so the design EM
    maximizes the weighted log-likelihood unchanged. A per-pattern score in
    $\boldsymbol\eta$ is $\mathbf D^\top\mathbf s_p$, so every matrix of §17.5–§17.6 maps as
    $\mathbf D^\top\mathbf M\mathbf D$ (`_design_information`): the cross-product information,
    the Oakes bread and the (weighted, cluster-robust) middle matrix of `se="sandwich"`.
    Validation (V80) against TAM `pweights` (a Rasch LLTM and a 2PL with designed intercepts;
    TAM rescales the weights to sum to $N$, which scales its log-likelihood by $N/\sum w$). The
    sandwich, cross-product and cluster SEs of indicator designs equal those of
    `equal_across_items()` to machine precision (unit tests).
11. **Several starts and SQUAREM (stage 5).**
    - **SQUAREM** (`design_squarem`): scheme S3 of Varadhan & Roland (2008) on the design EM map
      in $\boldsymbol\eta$, with the safeguard of §4.6 (backtrack $\alpha\leftarrow(\alpha-1)/2$
      at most 10 times while the candidate leaves the open bounds or its log posterior is below
      that of $\boldsymbol\eta_1$; one stabilizing EM step after an accepted candidate, else
      $\boldsymbol\eta_2$). Monotone; `history` records the EM evaluations (2 or 3) and the
      safeguard per iteration.
    - **Several starts.** The starts of the usual problem (`_batch.perturbed_starts`, start 1 the
      default) are mapped to $\boldsymbol\eta$ (plain coordinates; $\boldsymbol\beta$ by least
      squares), run together with `vmap` (plain EM or SQUAREM) and the best is chosen by the rule
      of `fit()` (converged first, ties to the earliest start); `FitResult.starts` as usual.
    - **Checks** (unit tests, no external reference: plain EM is validated in V67–V80). SQUAREM
      reaches the plain-EM optimum (log-likelihood $10^{-8}$, coefficients $10^{-6}$) in fewer
      iterations, monotonically; with several starts start 1 reproduces the single-start fit.
    - Anderson acceleration and the `float32` warmup stay unsupported.

## 40. Copula IRT: residual-dependence copulas and factor copulas

Two copula models are planned. They are independent of each other and are implemented on separate
branches.

- **A. Residual-dependence copulas** (Braeken, Tuerlinckx & De Boeck, 2007; Braeken, 2011). The
  marginal item response functions are unchanged; the local dependence inside a testlet is a
  copula conditional on $\theta$. Needs a new block in the core (§40.1–40.7).
- **B. Factor copulas** (Nikoloulopoulos & Joe, 2015). Local independence is kept; the function
  linking an item to the latent variable is the conditional distribution of a copula. A new item
  kernel only, no change to the core (§40.8).

### 40.1 Model A

Testlet $c$ has items $j=1..m$ with $K_j$ categories. With
$F_j(k\mid\theta)=\sum_{l\le k}P_{jl}(\theta)$, $F_j(-1)=0$, $F_j(K_j-1)=1$ and an $m$-dimensional
copula $C_c(\cdot;\delta_c)$,
$$P(\mathbf Y_c\le\mathbf y\mid\theta)=C_c\big(F_1(y_1\mid\theta),\dots,F_m(y_m\mid\theta);\delta_c\big).$$
The joint probability is the rectangle probability (a first difference along every axis):
$$P(\mathbf Y_c=\mathbf y\mid\theta)=\sum_{\mathbf s\in\{0,1\}^m}(-1)^{|\mathbf s|}\,
C_c\big(F_1(y_1-s_1\mid\theta),\dots,F_m(y_m-s_m\mid\theta);\delta_c\big).$$
- The margins stay $P_{jk}(\theta)$ (with $u_i=1$ a copula reduces to the copula one dimension
  lower). Item parameters mean what they mean under local independence and can be linked as they are.
- With discrete margins the copula is not unique, but the model (the joint probability) is.
- The copula is applied to the cumulative probabilities $F_j$ (the $y\le k$ direction), as in sirt's
  `rasch.copula2` ($F_j(0)=1-P_j$ for binary items). For an asymmetric copula (Cook–Johnson) the
  direction changes the result.
- A missing item gets $F_j=1$, which equals summing the joint table over that axis.
- Items outside testlets follow §4.2. An item belongs to at most one testlet; a testlet has at
  least two items.
- Nominal items (`Nominal`, $K>2$) cannot be in a testlet (`SpecificationError`): the copula is
  applied to cumulative probabilities, which need ordered categories. With unordered categories
  the likelihood would depend on how they are coded.

### 40.2 Copula families

| Class | $C(u_1..u_m;\delta)$ | Range | Independence |
|---|---|---|---|
| `Frank` | $-\frac1\delta\log\Big(1+\frac{\prod_i(e^{-\delta u_i}-1)}{(e^{-\delta}-1)^{m-1}}\Big)$ | $\delta>0$ | $\delta\to0$ |
| `CookJohnson` | $\big(\sum_iu_i^{-\delta}-m+1\big)^{-1/\delta}$ | $\delta>0$ | $\delta\to0$ |
| `BoundaryMixture` | $(1-\delta)\prod_iu_i+\delta\min_iu_i$ | $0\le\delta\le1$ | $\delta=0$ |
| `GumbelHougaard` | $\exp\{-(\sum_i(-\log u_i)^\delta)^{1/\delta}\}$ | $\delta\ge1$ | $\delta=1$ |

- For $m\ge3$ Frank is a copula only for $\delta>0$. Positive dependence only for $m=2$ as well
  (as in sirt).
- `Frank` is computed with `expm1` / `log1p`. The lower bound of $\delta$ is a small positive value
  (default $10^{-4}$), which avoids $0/0$.
- The joint probability of `BoundaryMixture` (Braeken, 2011) has the closed form
  $(1-\delta)\prod_jP_j(y_j)+\delta\,\big[\min_jF_j(y_j)-\max_jF_j(y_j-1)\big]_+$, $O(m)$. $\min$
  and $\max$ are not smooth, so autodiff gives a subgradient. If Newton is unstable, $\delta_c$ of
  this family alone is updated by a golden-section search (decided by measurement during the
  implementation).
- Kendall's $\tau$ is reported for display ($\delta/(\delta+2)$ for `CookJohnson`, $1-1/\delta$ for
  `GumbelHougaard`, the Debye function for `Frank`; delta-method SE). The docstring states that
  this is the value for $m=2$ and continuous margins, not the $\tau$ of the discrete data.

### 40.3 API of model A

```python
spec = Model.uniform(TwoPL(), items=df.columns).with_copula(
    testlets={"passage1": ["q01", "q02", "q03"], "passage2": ["q07", "q08"]},
    copula=Frank(),  # or {"passage1": Frank(), "passage2": BoundaryMixture()}
)
res = fit(spec, df)
res.copulas  # DataFrame: testlet, copula, delta, delta_se, kendall_tau, kendall_tau_se
```
- The copula classes live in a new module `flexpyirt.copulas` (frozen dataclasses with a pure
  function `cdf(u, delta)`).
- Parameter-table rows: `item = "__latent__"`, `param = "delta_<testlet>"`, `model` the name of the
  copula (`"frank"`, ...). Existing code splits the table as "every row that is not `__latent__` is
  an item", so no new reserved name (`__copula__`) is introduced. Value, fixing and bounds are
  edited like any other row. Priors are not supported (as for the latent-distribution rows).
- With multiple groups every group has its own `delta_<testlet>` row. To make them equal across
  groups, give the rows the same `free_id` in the parameter table (`equal_across_groups()` handles
  item rows only).
- **Latent distributions.** Every latent distribution is supported (`Normal`,
  `EmpiricalHistogram`, `DavidianCurve`, `NormalMixture`). The copula changes the item part
  $\ell_{pq}$ of the log joint only; the latent M-step sees the testlets through
  $\bar n_{gq}$ alone and is unchanged. Every latent distribution has the `delta_<testlet>` rows;
  with `EmpiricalHistogram` they are the only `__latent__` rows of the table (the histogram
  weights are not table rows).
- **Shared parameters.** `equal_across_items()` may include testlet items, and a `free_id` may be
  shared between the items of different testlets, between a testlet item and an item outside the
  testlets, and between the `delta` rows of different testlets (one common dependence
  parameter). A `delta` row can share a `free_id` with other `delta` rows only: sharing with a
  parameter of the latent distribution is a `SpecificationError` (as is sharing with an item
  row, which the table already rejects for every `__latent__` row). §40.5 gives the M-step.
- **Multidimensional models.** The copula is conditional on the whole vector
  $\boldsymbol\theta$: $F_j(k\mid\boldsymbol\theta)$ is the cumulative probability of the
  item's multidimensional response function, and §40.1 holds with $\theta$ replaced by
  $\boldsymbol\theta$.
  - `with_factors()`: no restriction. A testlet may hold items of different factors.
  - `with_bifactor()` / `with_two_tier()`: **a testlet must lie within one specific factor.**
    The dimension reduction (§17.1, §17.2) needs the likelihood given the primary factors to be
    a product over the specific factors,
    $L_p(\boldsymbol\theta_g)=\prod_s\sum_tw^{(s)}_t\prod_{j\in s}P_j(y_{pj}\mid\boldsymbol\theta_g,\theta_t)$.
    A testlet whose items load on the specific factors $s$ and $s'$ has a joint probability
    $P_c(\mathbf y\mid\boldsymbol\theta_g,\theta_s,\theta_{s'})$ that does not factor, so the
    reduction would be wrong. Such a testlet is a `SpecificationError` (the same model can be
    fitted without the reduction by `with_factors()`, up to three factors). Allowed: the items
    of a testlet load on at most one specific factor between them. Items without a specific
    factor may be in the testlet (they depend on the primary factors only, so the testlet's
    probability is a function of $(\boldsymbol\theta_g,\theta_s)$ and joins the product of
    block $s$); a testlet whose items all lack a specific factor joins the block of the items
    without a specific factor.
- Not supported (`SpecificationError`): latent regression, item designs, exploratory models
  (`with_exploratory_factors()`, §41.3).

### 40.4 E-step and expected counts of model A

A testlet is treated as one pseudo-item whose cells are the $\prod_jK_j$ joint responses.

1. At every node, $C_c$ is evaluated on the product grid $\prod_jK_j$ of the cumulative
   probabilities $F_j(0),\dots,F_j(K_j-1)=1$; a slab of zeros is put in front of every axis (the
   copula is 0 when an argument is $F_j(-1)=0$), and a first difference along every axis gives the
   probability table of all cells $\pi_c(\theta_q)$ (`(Q, cells)`) at once. Differences can come
   out negative by cancellation and are clipped at a small positive value.
2. At compile time the observed sub-patterns of testlet $c$ (missing responses included) are made
   unique, giving a 0/1 incidence matrix $\mathbf M_c$ (`(U_c, cells)`; a missing axis has 1 in
   every category) and an index from patterns to sub-patterns.
   $\log P_c(u\mid\theta_q)=\log(\pi_c(\theta_q)\mathbf M_c^\top)_u$ is gathered to the patterns
   and added to $\ell_{pq}$.
3. In the `y` seen by the families, the columns of testlet items are missing (`-1`). The items drop
   out of the family log-probabilities and expected counts, and the existing E-step is unchanged
   (the `complete` flag is not set).
4. The expected counts are per sub-pattern,
   $\bar r_{g,c,u,q}=\sum_pc_ph_{pq}\mathbf 1[u_c(p)=u]$.
5. With a bifactor or two-tier reduction (§17.1) a testlet lives on the grid of its block
   $b(c)$ (`CopulaBlock.grid_block`; §40.3). Its sub-pattern log-probabilities, evaluated on
   the block's $(Q_pn)$ nodes, are added to $\ell^{(b(c))}_{pgt}$, and its expected counts use
   the block posterior, $\bar r_{g,c,u,(g',t)}=\sum_pc_ph^{(b(c))}_{pg't}\mathbf 1[u_c(p)=u]$.
   Nothing else in the reduction changes. Without a reduction a multidimensional model uses the
   shared $(Q, D)$ grid and steps 1–4 as they are.

The number of cells is bounded (default $\prod_jK_j\le4096$: 12 binary items). `BoundaryMixture`
takes the same path with the same bound for now (using its closed form per sub-pattern to lift the
bound is a later stage). A testlet without missing responses uses every cell as a sub-pattern
($\mathbf M_c=\mathbf I$; a shape that depends on the model only). New pytree `CopulaBlock`
(`CompiledProblem.copulas`; static shapes per testlet) and `ExpectedCounts.c`.

### 40.5 M-step, standard errors and scoring of model A

- **M-step.** Per testlet, a masked Newton (the line search of §4.3, the bounds of §15.2) on
  $\sum_{g,q,u}\bar r_{g,c,u,q}\log P_c(u\mid\theta_q)+\log\pi$ over the free parameters of its
  items and $\delta_c$ together. Same shape as `CoupledBlock` (§16.1); the member items are removed
  from the per-item Newton of their family.
- **M-step with shared parameters.** $Q$ is a sum of terms, one per item outside the testlets
  and one per testlet, $Q_c=\sum_{g,q,u}\bar r_{g,c,u,q}\log P_c(u\mid\theta_q)$. Two terms that
  share a `free_id` cannot be maximized separately. Compilation builds a graph whose nodes are
  the items outside testlets and the testlets (a testlet is one node: its items and its
  $\delta$), with an edge for every shared `free_id`, and takes the connected components
  (§16.1 does the same for items). A component that is a single item, or a single testlet,
  keeps its own Newton. Every other component is a `CoupledBlock`: one masked Newton on the
  sum of its terms over the union of its free parameters,
  $Q_{\mathcal C}(u)=\sum_{j\in\mathcal C}Q_j(u)+\sum_{c\in\mathcal C}Q_c(u)+\sum_s\log\pi(u_s)$
  (`CoupledBlock.testlets` lists its testlets; every prior is counted once). The gradient and
  Hessian of a shared parameter are therefore the sums of the contributions of all the terms
  it appears in. Examples: a common slope for all items (`equal_across_items(items=None,
  params=["a"])`) is one component holding every item and every testlet; two testlets with
  the same `free_id` on their `delta` rows are one component of two testlets.
- **Standard errors with shared parameters.** `"hessian"`, `"oakes"` (total-derivative path) and
  the per-pattern scores of `"sandwich"` / `"crossprod"` differentiate the log-likelihood with
  respect to $\eta$, which has one entry per `free_id`, so the contributions are summed by
  construction; nothing depends on the components.
- **Standard errors.** `"hessian"` is the Hessian of the marginal log-likelihood. `"oakes"` takes
  the total-derivative path (`_information_oakes_total`, §17.1), not the structured cross term
  (§15.20).
- **Scoring.** EAP uses the same log joint. Responses inside a testlet are not independent
  information, so the SEs are larger than under local independence. MAP / ML / WLE / PV / EAPsum
  use per-item computations and are not supported (they raise).
- **Identification.** $\delta_c$ comes from the within-testlet association that $\theta$ does not
  explain. A model with every item in one testlet is an `IdentificationError` (dependence and
  latent variance cannot be separated). In a bifactor or two-tier model a specific factor and a
  copula on the same items explain the same residual association in two ways. The model is
  identified by the functional forms only, and $\delta_c$ of a testlet that holds most items of
  its specific factor is poorly determined (in a trial with a three-item specific factor and a
  testlet of two of them, $N=500$, the SE of $\delta_c$ was about 40 times its estimate). This is not
  rejected; the SE shows it. Use a copula for dependence beyond the specific factor (a pair
  inside a longer passage), or drop the specific factor.
- **Tests.** For the likelihood-ratio test against independence (no `with_copula`), $\delta$ is on
  the boundary and the null distribution is not $\chi^2_1$ (for one testlet,
  $\tfrac12\chi^2_0+\tfrac12\chi^2_1$). `compare_fits()` warns when consecutive models differ in their number of testlets (Self & Liang,
  1987).

### 40.6 Downstream features of model A

A testlet is treated as one pseudo-item that is independent of the other items and testlets given
$\theta$. Supported (unidimensional models, with every latent distribution the feature
supports without testlets; the multidimensional case is at the end of this section):

- **Scores.** EAP and PV use the log joint. MAP / ML / WLE add the testlets' sub-pattern terms
  $\log P_c(u\mid\theta)$ to the pattern log-likelihood. ML decides "all lowest / all highest"
  from the responses with the testlet items included.
- **Information.** The information of a testlet is the Fisher information of its joint response
  as one categorical observation,
  $I_c(\theta)=\sum_{\mathbf y}\pi_{c\mathbf y}(\theta)\,(\partial\log\pi_{c\mathbf y}/\partial\theta)^2$.
  `test_information()` and `reliability()` use it in place of the sum of the testlet items'
  informations. The $I(\theta)$ of WLE (Warm, 1989) uses the table with the missing items summed
  out. `item_information()` of an item inside a testlet is the information of its response
  taken alone, $I_j(\theta)=\sum_kP_{jk}(\partial\log P_{jk}/\partial\theta)^2$: the copula
  leaves the margin $P_{jk}(\theta)$ unchanged, and the marginal copula of a single item is that
  margin, so this is the information of the item in a form that holds no other item of its
  testlet. The items of a testlet do not add up, $I_c\ne\sum_{j\in c}I_j$ in general, so the
  sum of the columns of `item_information()` is not `test_information()` (it is under local
  independence only). `information_matrix(item=j)` is the same $1\times1$ value;
  `information_matrix()` without `item` is the test information with the testlets (the matrix of
  `test_information()`). For `BoundaryMixture`, $I_c$ is not defined at a $\theta$ where two
  cumulative probabilities of a testlet's items are equal (a kink of $\min$ / $\max$; the
  one-sided derivatives differ); autodiff returns one subgradient there.
- **Summed scores.** The Lord–Wingersky recursion replaces each testlet by a pseudo-item with the
  distribution of its summed score $P(\sum_{j\in c}Y_j=s\mid\theta)$ (`summed_score_table()`,
  `"EAPsum"`).
- **Simulation and bootstrap.** `simulate_responses()` works from a fit: the joint response of a
  testlet is one draw from its cell table (inversion of the uniform number of its first item).
  From a `Model` with an item bank the dependence parameters are given by `dependence=` (testlet
  name to $\delta_c$, the same in every group; required exactly when the model has testlets, and
  inside the family's bounds); the draws are then those of a fit with the same values. The
  bootstrap fits its replicates one by one (their sub-pattern tables differ, so they do not stack).
- **Fit.** S-X2: for item $j$ of a testlet the expected proportions convolve the joint distribution
  of the item response and the testlet's summed score $T_c$ with the recursion without the testlet,
  $E_j[s,k]\propto\sum_qw_q\sum_tP(Y_j=k,T_c=t\mid\theta_q)L_{-c}(s-t\mid\theta_q)$. In the
  degrees of freedom a dependence parameter counts for the items of its own testlet only. Item
  infit / outfit use the item's margin and are unchanged. For person fit, $l_z$ and $l_z^*$ take a
  testlet as one categorical observation (the joint response of the answered items) in the mean,
  variance, covariance and information. The $z$ values of person infit / outfit are an
  approximation that ignores the dependence inside testlets.
- **M2.** The expected cross-product of two items of one testlet, and every entry of the covariance
  matrix $\Xi_2$ of the margins whose product has two or more items of one testlet, are recomputed
  from the moments $E[\prod_jY_j^{p_j}\mid\theta]$ of the cell table.
- **Local dependence.** The expected tables of LD $X^2$ / $G^2$ are two-way margins of the cell
  table for pairs inside a testlet, so the statistics show the dependence the copula leaves
  unexplained. Q3 stays the correlation of EAP residuals.
- **Equating and classification.** A form carries its testlets (item positions, copula, $\delta$)
  and the score distributions use the recursion over the independent blocks
  (`score_distribution()`, `scale_table()`, `irt_equate()`, `classification_accuracy()`). When a
  form holds some items of a testlet only, they follow the marginal copula (the same family and
  $\delta$). Rudner's method uses the testlet information. Standard errors of equated scores
  (`se=True`, §35) take the dependence parameters into the delta method with the item
  parameters: the form is a function of the fit's free parameters, with $\delta_c$ of the form's
  group read from `eta` through its `free_id` (a testlet with fewer than two items in the form
  drops out, so its $\delta_c$ has derivative 0). IRT true-score equating uses the margins only,
  so its derivatives with respect to $\delta_c$ are 0; observed-score equating depends on
  $\delta_c$ through the score distributions.
- **JSI.** Removing item $j$ treats its responses as missing (§16.17), which for a testlet item
  marginalizes its axis of the cell table: the testlet becomes $c\setminus\{j\}$ with the same
  family and $\delta_c$ (an argument at 1 gives the same family in $m-1$ dimensions for all four
  families of §40.2). In the compiled problem this sets the item's axis of the incidence matrix
  $\mathbf M_c$ to every category (shape-preserving, so one compilation serves every removed
  item). When $c\setminus\{j\}$ has one item left, $\delta_c$ no longer enters the likelihood
  and is held at its estimate (left out of the Newton steps). JSI then shows dependence that the
  copula leaves unexplained, as LD $X^2$ does.
- **Tests and SEs.** Profile-likelihood intervals, Lagrange multiplier tests and the likelihood-ratio
  DIF tests work through the generic machinery. `se="sandwich"` / `"crossprod"` include the testlets'
  sub-pattern terms in the per-pattern scores. The sandwich with weights or clusters builds its
  middle matrix by mapping the rows to the compiled patterns (which keeps the sub-pattern tables;
  `_core.take_patterns`).
- **JSON.** The model key `copulas` (`name`, `items`, `family`) of schema version 15.
- `link()` and the common-item screening use the marginal parameters only and work unchanged. The
  simulation of the model-based parallel analysis draws from the cell tables.

Nothing in this section raises any more; copula models still raise with latent regression and
item designs (§40.3).

**Multidimensional models with testlets** (`with_factors`, `with_bifactor`, `with_two_tier`;
§40.3). Supported:

- Estimation, `"hessian"` / `"oakes"` SEs (and `"sandwich"` / `"crossprod"` for `with_factors()`;
  reduced models do not have them without testlets either), `FitResult.copulas`,
  JSON, `compare_fits()`, and what works through refits (the bootstrap, profile-likelihood
  intervals, Lagrange multiplier tests, likelihood-ratio DIF tests).
- **Scores.** EAP and its posterior SD use the log joint (for a reduced model, the block
  posteriors of §17.1). For `with_factors()` models, MAP / ML / WLE add
  $\sum_c\log P_c(u\mid\boldsymbol\theta)$ to the pattern log-likelihood, WLE adds the testlets'
  information matrices
  $\mathbf I_c(\boldsymbol\theta)=\sum_{\mathbf y}\pi_{c\mathbf y}\nabla\log\pi_{c\mathbf y}\nabla\log\pi_{c\mathbf y}^\top$
  (of the answered items) to $\mathbf I(\boldsymbol\theta)$, and PVs use the same log
  posterior on their lattice. Bifactor and two-tier models have EAP only, as without testlets.
- **Information.** `test_information(direction=)` uses
  $\mathbf I(\boldsymbol\theta)=\sum_{j\notin\text{testlets}}\mathbf I_j+\sum_c\mathbf I_c$.
- **Simulation** from a fit (the cell tables at each person's $\boldsymbol\theta$).

Raising `SpecificationError` for a multidimensional model with testlets, because their testlet
terms were written and checked for one factor only: S-X2 (`item_fit()`), `m2()`,
`local_dependence()`. (Person fit, the summed-score table and `"EAPsum"`, reliability,
equating and classification are unidimensional features without testlets as well.)

### 40.7 Stages of model A

1. Pure copula functions and the cell table (unit tests, R `copula::pCopula`).
2. Compilation (`CopulaBlock`) and the log-likelihood, against brute force at fixed parameters.
3. M-step and EM (single group, one factor, `Normal`, `Frank` / `CookJohnson` / `BoundaryMixture`,
   binary items).
4. SEs, scoring, `FitResult.copulas`.
5. Validation against sirt (V71).
6. Polytomous items, `GumbelHougaard`, multiple groups, JSON (bump `schema_version`), simulation
   (done; §40.9).
7. Scores other than EAP, the summed-score table, test information and reliability, the bootstrap
   (done; §40.9).
8. Fit statistics (S-X2, person fit, M2, local dependence), equating and classification from score
   distributions, profile-likelihood intervals, Lagrange multiplier tests, robust SEs (done; §40.9).
9. Item information, JSI, standard errors of equated scores, simulation from a `Model` (done;
   §40.9, V82).
10. Latent distributions other than `Normal`, parameters shared across items and testlets,
    multidimensional models (`with_factors`, `with_bifactor`, `with_two_tier`) (done; §40.9, V83).
11. Left: large testlets through the closed form of the boundary mixture, priors on $\delta$,
    latent regression, item designs, and for multidimensional models S-X2, M2 and local
    dependence.

### 40.8 B. Factor copulas

**Model** (Nikoloulopoulos & Joe, 2015). With a latent $V\sim U(0,1)$, the marginal cumulative
probabilities $a_{jk}$ of item $j$ ($0<a_{j0}<\dots<a_{j,K-2}<1$) and a bivariate copula
$C_j(\cdot,\cdot;\delta_j)$,
$$P(Y_j\le k\mid V=v)=C_{j|V}(a_{jk}\mid v;\delta_j)=\frac{\partial C_j(a_{jk},v;\delta_j)}{\partial v},$$
and the items are independent given $V$. In flexpyirt $\theta\sim N(0,1)$, $v=\Phi(\theta)$, on the
existing quadrature grid.
- **Classes.** `FactorCopula(n_categories, link=...)` and `FactorCopulaKernel` in
  `flexpyirt.factor_copula`. Parameters: `delta` (the dependence parameter; the slope position of
  the kernel contract) and the thresholds on the normal scale `tau1 < ... < tau{K-1}`
  ($\tau_k=\Phi^{-1}(a_{k-1})$). `log_prob` is a difference of conditional distributions. E-step,
  M-step, SEs, EAP and JSON work unchanged under the contracts of §6 and §20.
- **Links (`link`).** `"normal"` (bivariate normal, $\delta=\rho\in(-1,1)$), `"frank"`
  ($0<\delta\le50$), `"gumbel"` and `"survival_gumbel"` ($1\le\delta\le50$). The bivariate normal
  gives $\Phi\big((\tau_k-\rho\theta)/\sqrt{1-\rho^2}\big)$, the normal-ogive GRM (checked in a
  unit test). Gumbel puts the dependence in the upper tail (high categories and high $\theta$),
  survival Gumbel in the lower tail. `"t"` (bivariate $t_\nu$, $\delta=\rho\in(-1,1)$, $\nu$ fixed by the
  user in `nu`) is below. The BB families later.
- **Numerics.** Both the lower part $\log C_{1|2}$ and the upper part $\log(1-C_{1|2})$ are
  returned, and a middle category is the difference of the smaller pair of tails. For Frank the
  denominator is rewritten as a sum of three terms of one sign, which avoids cancellation
  ($D=e_1e^{-\delta}+e_1g_v+g_ue_v$, $e_x=e^{-\delta x}-1$, $g_x=e^{-\delta x}-e^{-\delta}$).
  Gumbel is computed in logs as $-y\,\mathrm{expm1}(t/\delta)-(1-1/\delta)t$ with
  $t=\log(1+(x/y)^\delta)$, $x=-\log u$, $y=-\log v$ (two non-positive terms; the textbook form
  loses probabilities below about $10^{-10}$), its upper part as the complement. Even with ordered thresholds two
  neighbouring tails can round to the same value at an extreme node, so the difference has a
  floor. Disordered thresholds give NaN (rejected by the line search).
- **Identification.** All links but `"normal"` are positive dependence only (Frank is restricted
  to $\delta>0$ too: the rewritten denominator uses it). Reverse-keyed items are recoded first.
  For `"normal"`, $\theta\to-\theta$ maps $\rho\to-\rho$; as for slopes, the start comes from the
  item–rest correlation and the sign is not fixed.
- **Meaning of the margins.** $a_{jk}$ is the population cumulative proportion of the categories
  ($\int_0^1C_{1|2}(a\mid v)\,dv=a$; checked in a unit test). FactorCopula's `mle1factor()` is a
  two-stage estimator: it fixes $a_{jk}$ at the sample proportions (`cuts()`) and maximizes over
  $\delta$ with `nlm()` (confirmed in the package). The flexpyirt default is joint maximum
  likelihood started at the sample proportions; fixing the `tau` rows in the parameter table gives
  the two-stage estimator.
- **Location.** A module of the package (`flexpyirt.factor_copula`), but written against the
  public extension contract (§20) only and registered with `register_item_model`. It is not in
  `BUILTIN_ITEM_MODELS` and the core is unchanged. Whether it is re-exported from the top level
  (`flexpyirt.`) and documented for users is the owner's decision once V72 passes in the nightly
  CI.
- **Two factors (stage 3 of #216).** Krupskii & Joe (2013): $V_1,V_2\sim U(0,1)$ independent, the items
  independent given $(V_1,V_2)$, and
  $$P(Y_j\le k\mid v_1,v_2)=C_{j|2;1}\big(C_{j|1}(a_{jk}\mid v_1;\delta_{j1})\mid v_2;\delta_{j2}\big),$$
  the conditional of the second copula applied to the value of the first. $V_1$ is the factor every item is
  linked to first and $V_2$ the second stage: the roles are not exchangeable, so for the non-normal links
  the model has no rotational indeterminacy (only the sign of a normal $\rho$, as in one factor). Decisions:
  (1) The kernel has `n_factors` $\in\{1,2\}$; `FactorCopulaKernel.with_factors(2)` is the contract's
  entry, so the model is built as `Model.with_factors({"f1": items, "f2": items}, correlated=False)` and the
  core's product grid and independent $N(0,1)$ factors are exactly $V_m=\Phi(\theta_m)$. The slopes are
  `a1`, `a2` (the names the core's multidimensional layout requires; `param_names = (a1, a2, tau1, ...)`;
  they are the dependence parameters $\delta_1,\delta_2$). The one change to the core: an optional kernel
  member `rotational_indeterminacy` (default `True`; here `False`), because `fit()`'s rotational
  identification checks (§15.31: two factors with identical free-loading patterns are rejected) assume a linear
  loading matrix; a model whose items all declare `False` skips them. The scale and location checks stay.
  (2) One `link` per item for both factors. The contract applies one bound pair to every slope, and the
  dependence parameters of different families have different ranges; FactorCopula's per-factor copulas
  (`copF1`, `copF2`) can differ and are not covered (an option for later: per-slope bounds in the contract).
  (3) Every item must load on both factors. A slope of an unloaded factor is fixed at 0 by `with_factors`,
  which is the independence of the *normal* link but outside the range of the others.
  (4) `log_prob` evaluates the first stage on $(Q,K-1)$ and feeds the result, on the log scale (lower and
  upper part), to the second stage, whose arguments are element-wise rather than a threshold grid. Each
  link's conditional is therefore written as an element-wise function of
  $(\log u,\log\bar u,\log v,\log\bar v)$ and a normal quantile $z_u=\Phi^{-1}(u)$ that is exact in the
  first stage (the threshold itself) and computed from the smaller tail in the second. The bivariate normal
  gives the ordered-probit model $\tau_k=\rho_1\theta_1+\sqrt{1-\rho_1^2}\big(\rho_2\theta_2+
  \sqrt{1-\rho_2^2}\,\varepsilon\big)$ (unit test). FactorCopula's `mle2factor()` has the same likelihood
  (`dfcopula_f2`: $V_1$ innermost, the same node set for both) and is the reference of V96.
- **The $t_\nu$ link (stage 3 of #216).** For $x=t_\nu^{-1}(v)$, $y=t_\nu^{-1}(u)$ and $\rho\in(-1,1)$,
  $$C_{1|2}(u\mid v;\rho)=T_{\nu+1}\!\left(\frac{y-\rho x}{\sqrt{(\nu+x^2)(1-\rho^2)/(\nu+1)}}\right)$$
  (Joe, 2014, §4.12; the same as `pcond.t<nu>` in FactorCopula). Decisions: (1) $\nu>0$ is a fixed attribute of the item
  model (`nu`, default 5), not estimated: FactorCopula offers $\nu=1,\dots,9$ only and $\nu$ is weakly
  identified; $\nu\to\infty$ is the normal link. (2) JAX has no $t$ quantile function. $t_\nu^{-1}(\Phi(z))$ is
  computed with SciPy `stdtrit` through `jax.pure_callback` (CPU, element-wise, from the smaller tail so no
  precision is lost) wrapped in `jax.custom_jvp` with the exact derivative
  $\phi(z)/f_\nu(y)$, which keeps second derivatives (Hessian SEs, Oakes) working. (3) The $t_{\nu+1}$
  distribution function is the incomplete beta function of `jax.scipy.special.betainc`, again with its own
  `custom_jvp` ($d\log T/dz=f/T$): the autodiff of `betainc` has an infinite derivative at $z=0$ times a zero
  chain-rule factor, which gives NaN. Both parts of the probability ($\log T(z)$ and $\log T(-z)$) come from
  the smaller tail. (4) $\rho$ has the bounds of the normal link, with the same sign convention. The
  $t_\nu$ copula has symmetric tail dependence (both tails), which the two Gumbel links split.
- **Not supported.** Different families for the two factors of one item, estimated $\nu$, three or more
  factors, `link()` (it accepts built-in item models only, §20), validation with multiple groups, and
  validation of information functions and other downstream features (they run under the contract but are
  not checked for this model).
- **Warnings.** `delta` is in the slope position, so the Heywood warning for slopes beyond 20 also
  fires for a Frank `delta` above 20 (Kendall's $\tau\approx0.82$), and a reverse-keyed item under
  Frank or Gumbel ends at the lower bound of `delta` with the generic boundary warning; the class
  docstring says to recode such items.
### 40.9 Validation (V71, V72, V82)

- **V71 (A).** (a) Copula values: R `copula::pCopula` (Frank, Clayton, 2–4 dimensions). (b) Person
  likelihoods at sirt's estimates on sirt's grid (`theta.k` with normalized normal-density
  weights): `IRT.likelihood(rasch.copula2(...))` for `copula.type = "bound.mixt" / "cook.johnson" /
  "frank"`, Rasch and slopes estimated with `est.a`. sirt clips negative differences at $10^{-14}$.
  (c) End to end: sirt uses Newton steps from numerical derivatives and a loose convergence
  criterion (`glob.conv = 1e-4`), so the checks are that the flexpyirt log-likelihood is at least
  sirt's and that the estimates agree loosely. Tolerances are set after measuring and recorded in
  VALIDATION. (d) Unit tests: tables sum to 1, margins, agreement with the independence model at
  the lower bound of $\delta$, SEs against a central-difference Hessian, a parameter-recovery
  simulation. Polytomous items have no R reference and are checked by (a) and brute force.
- **V72 (B).** FactorCopula (CRAN 0.9.3) `mle1factor()`: bivariate normal, Frank, Gumbel and
  survival Gumbel (`"bvn"`, `"frk"`, `"gum"`, `"rgum"`), $K=2$ and $K=4$. Thresholds fixed at the
  sample proportions; $\delta_j$ and the log-likelihood are compared. `mle1factor()` takes the
  quadrature nodes and weights in its argument `gl`, so flexpyirt's default grid is passed on the
  uniform scale (nodes $\Phi(\theta_q)$, weights the normalized $\phi(\theta_q)$). The two programs
  evaluate the same sum and no quadrature error enters the comparison.
- **V96 (B, stage 3 of #216).** FactorCopula 0.9.3 `mle1factor()` with `"bvt1"`, `"bvt3"`, `"bvt5"`,
  `"bvt9"` ($t_\nu$ for $\nu=1,3,5,9$) and `mle2factor()` with the same copula for both factors of every
  item (`"bvn"`, `"bvt3"`, `"frk"`, `"gum"`, `"rgum"`). `gl` is flexpyirt's default grid (61 points on $[-6,6]$ for
  one factor, 31 for two), the same node set for both factors, so no quadrature error enters. The reference
  JSON is in `tests/reference/factorcopula/` (no mirt: `meta` has no `mirt_version`, so the
  mirt-reference checks of `test_reference_meta.py` do not apply), written by
  `validation/r/v96_factor_copula_two_factors_reference.R` with R 4.5.2 (GitHub mirt could not be built on
  the machine this stage was developed on: no gfortran).
- **Result of V96 (2026-12-10).** $N=800$, 6 items, data from a two-factor normal model with all loadings
  positive. One factor, $t_\nu$: log-likelihood within $4\times10^{-8}$ and $\delta$ within $6\times10^{-6}$ of
  FactorCopula, both from flexpyirt's own start (41 to 62 EM iterations) and from FactorCopula's (11 to 18). Two
  factors: the likelihood of two factors has several maxima and boundary solutions for data of this size (a
  weak second factor; the stages are not exchangeable; FactorCopula's optima include a correlation of exactly 1
  and a Frank $\delta$ below 0, outside flexpyirt's bounds), and the EM started from the default values ended
  at a likelihood 23 below FactorCopula's in the first attempt. The test therefore starts at FactorCopula's
  estimates and requires the same likelihood and the same stationary point: the log-likelihood is
  within $10^{-6}$ below and $10^{-5}$ above FactorCopula's ($3\times10^{-8}$ to $1.4\times10^{-7}$ for
  normal, Frank, Gumbel and $t_3$; $2\times10^{-3}$ for survival Gumbel, whose likelihood is flat towards
  $\delta=1$), $\delta$ within $10^{-3}$ ($2\times10^{-2}$ for survival Gumbel). One case is left out: the $K=2$
  $t_3$ optimum has a correlation of exactly 1, which the bound of 0.999 clips (log-likelihood 0.075 lower).
  The first attempt also found that the normal link's two-stage form needs the first stage's normal quantile
  carried to the second (a probability below $10^{-308}$ cannot be turned back into a quantile): fixed and
  covered by a unit test. Cost: a two-factor EM iteration is about 0.4 s for $N=800$ on the 31×31 grid; the $t_3$
  case needs 1100 iterations (85 s).
- **Result of stage 1 (2026-12-01).** `flexpyirt.copulas` (`Frank`, `CookJohnson`,
  `BoundaryMixture`) and `_copula.cell_probabilities`. Part (b) was done first, at fixed
  parameters: the likelihoods of all $2^9$ patterns of 9 binary items (testlets of 3, 2 and 3
  items and one item on its own) against `IRT.likelihood()` of `rasch.copula2(mmliter = 1, est.b =
  est.a = est.delta = 0)`, at most $5\times10^{-15}$ absolute for the three families
  (`tests/reference/v71_copula.json`; tolerance $10^{-10}$ relative and $10^{-14}$ absolute). sirt
  shifts the difficulties by a constant at the end of its one iteration, but the stored likelihood
  is from before the shift (the `b.init` passed in); computed at the returned `m$item$b` it is off
  by 0.1. Part (a), `copula::pCopula`, is not done: the R `copula` package needs the system GSL
  through the `gsl` package, which the development machine lacks. Instead the Frank and
  Cook–Johnson values are compared with the defining formulas in 60-digit `decimal` arithmetic
  ($\delta$ from the lower to the upper bound, $10^{-11}$ relative).
- **Result of stages 2–4 (2026-12-01).** `Model.with_copula()`, `CopulaBlock`, the log-likelihood,
  E-step and joint Newton per testlet, Oakes / Hessian SEs, EAP, `FitResult.copulas` (single group,
  one factor, `Normal`). `tests/test_copula_fit.py` (8 binary items, testlets of 3 and 2 items,
  $N=1500$, with and without 8% MCAR): the log-likelihood agrees with a row-by-row direct
  computation to $10^{-11}$ relative, the gradient of $Q$ with the gradient of the marginal
  log-likelihood to $10^{-8}$ (Fisher's identity), EM is monotone, Oakes and Hessian SEs agree to
  $10^{-6}$ relative and with SEs from central differences of the gradient to $10^{-4}$. The three
  families recover the true $\delta$ within 3.5 SEs, and with $\delta$ fixed at its lower bound
  the fit is the independence model (log-likelihood within 0.05). `BoundaryMixture` converged with
  Newton as it is (no golden-section search for $\delta$ was needed).
- **Result of stage 5 (V71 (c), 2026-12-01).** Simulated data: 8 binary items, $N=2000$, testlets
  of 3 and 2 items. sirt: `rasch.copula2(theta.k = seq(-6, 6, len = 61), glob.conv = conv1 =
  dev.crit = 1e-9, numdiff.parm = 1e-5)`, six cases (three families, with $a=1$ fixed and with a
  slope per item). flexpyirt: `BAEM(tol=1e-10)`. The log-likelihoods differ by at most
  $8\times10^{-12}$ and $a$, $d=-ab$ and $\delta$ by at most $6\times10^{-9}$ (tolerances:
  $10^{-8}$ for the log-likelihood, $10^{-6}$ for the estimates). With tight convergence criteria
  sirt's numerical-derivative Newton reaches the same point, so the "loose agreement" expected at
  first was not needed.
- **Result of stage 6 (2026-12-01).** (1) `GumbelHougaard`: values agree with the defining formula
  in 60-digit `decimal` arithmetic to $10^{-11}$ relative and with independence at $\delta=1$.
  sirt has no counterpart, so estimation is checked by a direct computation and parameter
  recovery. (2) Polytomous items and testlets whose items belong to different families (GRM $K=3$
  and $K=4$ with a 2PL item, 24 cells, 6% MCAR): the log-likelihood agrees with a row-by-row
  direct computation to $10^{-11}$ relative, Fisher's identity holds to $10^{-8}$, and $\delta$ is
  recovered within 3.5 SEs. (3) Multiple groups: a `CopulaBlock` holds each group's $\delta$ and
  item parameters, and takes the flat multiple-group path rather than the group-blocked E-step
  (§26). A two-group fit without shared parameters agrees with the two single-group fits
  (log-likelihood to $10^{-11}$ relative, $\delta$ to $10^{-5}$). A model with items equal across
  groups recovers the latent mean and variance and each group's $\delta$; sharing a $\delta$
  through `free_id` removes one parameter. (4) JSON is schema version 15. (5) Refitting simulated
  data recovers $\delta$ and the slopes within 3.5 to 4 SEs, and the marginal proportions agree
  with the model's within 0.03. R references exist for binary items in one group only (V71);
  (1)–(3) are comparisons with our own computations.
- **Result of stage 7 (2026-12-01).** `tests/test_copula_scores.py` (8 binary items, Frank, 8%
  MCAR), against a direct computation that enumerates all $2^8$ patterns: the test information
  equals the Fisher information of all patterns to $10^{-6}$ relative (the accuracy of the
  numerical derivative); the probabilities, EAPs and SDs of the summed-score table agree to
  $10^{-9}$ relative or better and `"EAPsum"` returns the table. MAP and ML agree with a
  one-dimensional `scipy` optimization of the row log-likelihood to $10^{-5}$ and $10^{-4}$, the
  MAP SE with a numerical second derivative to $10^{-4}$ relative, and WLE with the maximum of
  $\log L+\tfrac12\log I$ ($I$ the Fisher information of all patterns of the observed items) to
  $2\times10^{-4}$. The mean and SD of the PVs agree with the EAP and its SE (4000 draws, 0.06 and
  8%). With 40 replicates of either bootstrap every replicate converges and the bootstrap SE of
  $\delta$ is 0.6 to 1.6 times the Oakes SE. These too have no R reference: they are comparisons
  with our own enumeration.
- **Result of stage 8 (2026-12-01).** All against the enumeration of all $2^8$ patterns or an
  independent computation (`tests/test_copula_scores.py`). S-X2 agrees with the statistic built
  from enumerated expected proportions to $10^{-8}$ relative. For M2 the mean and covariance matrix
  of the margins agree with the enumeration to $10^{-12}$ and the statistic with one assembled from
  the enumerated values to $10^{-8}$ relative (the $\Xi_2$ of local independence is off by more
  than $10^{-3}$). LD $X^2$ agrees with enumerated expected tables to $10^{-8}$ relative. $l_z$
  agrees with the enumeration of the answered items' patterns to $10^{-7}$ relative and $l_z^*$ to
  $10^{-5}$. Score distributions (all items, and a sub-form with part of a testlet) agree with the
  enumeration to $10^{-10}$ relative, equating a form to itself is the identity ($10^{-6}$), and
  Lee's classification accuracy agrees with the enumeration to $10^{-9}$ relative. At the endpoints
  of a profile-likelihood interval the refitted likelihood ratio equals $\chi^2_{1,0.95}$ within
  $5\times10^{-3}$. The Lagrange multiplier statistic agrees with one computed directly from the
  score and information at the restricted estimate to $10^{-4}$ relative. The per-pattern scores
  sum to the gradient, and their cross-product equals the sum of outer products of the scores of
  single-row problems to $10^{-8}$ relative. The likelihood ratio of a DIF test equals a manual
  refit. The weighted and cluster sandwich SEs reduce to the plain sandwich with unit weights (and
  with every weight 2), and to $\sqrt{N/(N-1)}$ times it with one row per cluster ($10^{-6}$
  relative).
- **Result of stage 9 (V83, 2026-12-02; #216).** Combinations of `with_copula()` (§40.3).
  (1) **R (V83).** No R package fits these models, so the reference is an independent
  implementation of §40.1 in R (`validation/r/v83_copula_combinations_reference.R`): category
  probabilities from `mirt::probtrace()` of an object with every parameter fixed, and the Frank
  copula, the inclusion–exclusion sum over the corners of the rectangle and the sum over the
  full product grid (weights the normalized multivariate normal density) written in the script.
  Log-likelihoods of every response pattern and of 40 patterns with missing responses: two
  correlated factors ($15^2$ nodes; a testlet inside a factor and one across the factors), a
  bifactor model ($11^3$ nodes; testlets inside a specific factor, of a specific-factor item
  with an item without one, and of items without a specific factor) and a two-tier model
  ($7^4$ nodes), each with a 3-category graded item in a testlet. flexpyirt, with the dimension
  reduction for the last two, agrees to $5\times10^{-15}$ relative (tolerance $10^{-10}$), and
  the probabilities of the complete patterns sum to 1 within $10^{-15}$ in R.
  (2) **Own computations** (`tests/test_copula_combinations.py`, `tests/test_copula_combinations_factors.py`, `tests/test_copula_combinations_bifactor.py`). The direct computation
  (`tests/_copula_direct.py`) evaluates the Frank formula and the inclusion–exclusion sum row
  by row in NumPy, without `flexpyirt._copula` and on the full grid. Latent distributions
  (8 binary items, testlets of 3 and 2 items, $N=1500$, a two-component trait, 6% MCAR;
  `EmpiricalHistogram`, `DavidianCurve(2)`, `NormalMixture(2)`): the log-likelihood agrees to
  $10^{-11}$ relative at the starting values and $10^{-10}$ at the estimates, Fisher's identity
  holds to $10^{-8}$, the SEs agree with central differences of the gradient to
  $2\times10^{-3}$ relative (for `EmpiricalHistogram` conditional on the weights, as without
  testlets), $\delta$ is recovered within 3.5 SEs, and JSON and simulation from the fit work.
  Shared parameters ($N=2000$, one slope for all eight items and one $\delta$ for both
  testlets, 10 free parameters in one component): log-likelihood $10^{-11}$, Fisher's identity,
  a gradient below $10^{-3}$ at the estimate (the joint M-step reaches a stationary point),
  Oakes against the Hessian $10^{-6}$ and against central differences $10^{-4}$ relative, the
  slope and $\delta$ within 3.5 SEs, and a likelihood-ratio statistic against the model without
  the constraints below the 0.9999 quantile of $\chi^2_8$; a testlet item sharing a slope with
  an outside item, and two groups with items equal across groups and across items, pass
  Fisher's identity and monotone EM steps. Two correlated factors ($N=2000$, 8 items, 31 points
  per dimension): log-likelihood $10^{-11}$, gradient below $10^{-3}$, SEs against central
  differences $10^{-4}$, both $\delta$ and the factor correlation within 3.5 SEs; EAP against
  the posterior mean of the direct likelihood ($10^{-8}$ relative), MAP and ML against a
  Nelder–Mead maximization of it ($10^{-4}$ and $10^{-3}$), the PV mean against the EAP (0.08),
  and the directional test information against central differences of the log cell
  probabilities ($10^{-6}$ relative). Bifactor ($N=2500$, 10 items, two specific factors of
  four items, a testlet inside a specific factor and one of a specific-factor item with an item
  without one, 11 points per dimension): log-likelihood against the full $11^3$ grid
  $10^{-11}$, SEs against central differences $10^{-4}$ and the Hessian $10^{-6}$, $\delta$
  within 3.5 SEs. In a trial with a three-item specific factor and a testlet of two of them the
  SE of $\delta$ was about 40 times its estimate (§40.5, identification).
- **Result for B (V72, 2026-12-01).** $N=1500$, 6 items, $K=4$ and $K=2$ data cut from a
  one-factor normal model. Eight cases with one of the four links for every item and one $K=4$
  case with mixed links. With the thresholds fixed, the log-likelihoods of flexpyirt
  (`BAEM(tol=1e-10)`) and `mle1factor()` differ by $-10^{-9}$ to $10^{-7}$ (flexpyirt is never
  lower: `nlm()` stops a little before the maximum) and $\delta_j$ by at most $6\times10^{-5}$
  (tolerances: $10^{-6}$ for the log-likelihood, $2\times10^{-4}$ for $\delta$). The agreement also
  confirms that `"rgum"` is the survival Gumbel copula. Joint maximum likelihood is 0.005 to 5.4
  higher in log-likelihood than the two-stage estimate. Oakes and Hessian SEs agree to $10^{-5}$
  relative, and saving to and loading from JSON leaves the estimates unchanged.
- **Result of stage 9 (V82, 2026-12-02).** (1) Item and test information at fixed parameters
  (`tests/reference/v82_copula_information.json`; seven items, 2PL and graded with $K=3,4$,
  testlets of three and two items; the four families): `item_information()` against mirt's
  `iteminfo()` to $4\times10^{-15}$ relative; `test_information()` against an independent R
  computation (inclusion–exclusion cell tables from `probtrace()`, Richardson-extrapolated
  central differences, $h=10^{-5}$) to $5\times10^{-10}$ relative (tolerance $10^{-8}$); the cell
  tables of graded items and `GumbelHougaard` against R to $10^{-12}$. The first grid hit two
  kinks of the boundary mixture ($F_{q5}(1)=F_{q6}(0)$ at $\theta=1$), where the two programs
  return different one-sided values ($5\times10^{-5}$); the grid is shifted by 0.1. (2) JSI: the
  refit for removing an item of a three-item testlet, of a two-item testlet (which dissolves) and
  of an item outside testlets agrees with a separate `fit()` of the reduced model with Hessian
  SEs to $2\times10^{-5}$ on the JSI scale. (3) Equated-score SEs (observed-score and true-score,
  two copula fits) agree with central differences of the public `irt_equate()` through the
  perturbed fits to $10^{-4}$ relative; the true-score derivatives in $\delta$ are below
  $10^{-8}$ and the observed-score ones above $10^{-3}$. (4) Simulation from a `Model` with
  `dependence=` gives the same data as from a fit with the same values and key, and the joint
  responses of a testlet at $\theta=0$ ($N=20000$) pass a $\chi^2$ test against its cell table.

## 41. Exploratory MIRT and analytic rotation

1. **Scope (decision, 2026-12-01).** Exploratory item factor analysis by BA-EM (Bock, Gibbons &
   Muraki, 1988): product grids for $D\le3$ (§4.9), fixed-node QMC for $D=4,5$ (§31), and
   adaptive QMC for $D\ge6$ (item 11), so the non-goal of §1 is lifted. Six or more factors do
   not need a stochastic algorithm such as MH-RM (Cai, 2010, *Psychometrika* 75(1)): what fails
   there is integrating every pattern on shared nodes, not EM. (MH-RM was added later as a second
   estimator for other reasons; §42.) Rotation is
   implemented in flexpyirt with JAX (not in flexpyctt, and not through a Python rotation
   library): statsmodels' `factor_rotation` lacks geomin and promax and cannot be differentiated,
   `factor_analyzer` is unmaintained (§16.8), and writing the criteria in JAX gives the GPA
   gradients by autodiff and the standard errors of rotated loadings by implicit differentiation
   (item 7). `flexpyctt.efa()` stays unrotated; its loadings can be passed to `flexpyirt.rotate()`.
2. **Model and identification.** $P_j(y\mid\boldsymbol\theta)$ is any item model with the linear
   predictor $\mathbf a_j^\top\boldsymbol\theta+d_{jk}$, $\boldsymbol\theta\sim N(\mathbf 0,\mathbf I_D)$
   with the latent means, variances and correlations fixed. The likelihood is invariant under
   $\mathbf A\mapsto\mathbf A\mathbf R$, $\mathbf R$ orthogonal, so $D(D-1)/2$ slopes are fixed at
   0 in echelon form: anchor item $i=1,\dots,D-1$ has $a_{im}=0$ for $m>i$. This is the
   identification of mirt's `mirt(data, D)`, whose anchors are the last items: item $J$ has
   $a_{Jm}=0$ for $m\ge2$, item $J-1$ has $a_{J-1,m}=0$ for $m\ge3$, and so on (checked with
   `mod2values()` on mirt 1.48, 2026-12-01). The echelon zeros are a
   parameterization, not a restriction: the log-likelihood, the rotated solution and its SEs do
   not depend on which items are the anchors (a unit test refits with other anchors). Reflections
   are fixed after the fit by making the column sums of $\hat{\mathbf A}$ positive. A warning is
   raised when an anchor's own slope $|\hat a_{ii}|$ is near 0, because the orientation is then
   weakly identified and EM is slow.
3. **API.** `Model.with_exploratory_factors(n_factors, *, anchors=None)`, with `anchors` the
   $D-1$ anchor items in order (default: the last item, then the one before it, …, as mirt). It
   returns a
   `with_factors`-type model (factors `F1`, …, `FD`, every item loading on every factor,
   `correlated_factors=False`) with the echelon zeros fixed and a flag `exploratory=True`, so the
   Compile layer, the E-step, the M-step and Oakes SEs are unchanged; the §4.5 / §15.31 rotational
   checks pass for the echelon pattern. Item models: 2PL, GRM and GPCM, and (second stage, #215,
   2026-12-02) 3PL, 4PL and nominal, whose asymptotes and scoring functions are estimated as in
   confirmatory models (their starts follow the confirmatory rules of §4.10 with the EFA slopes of
   item 4); validated in V88. Not with multiple groups, bifactor / two-tier, non-normal latent
   distributions, FIPC, item designs (§39) or latent regression (§34): each raises
   `SpecificationError`.
4. **Starting values.** Local maxima are common, so starts come from the data: polychoric
   correlations (`flexpyctt.polychoric`: the NumPy version, since the JAX `flexpyirt.polychoric`
   compiles for each data shape, about 10 s, measured 2026-12-01) →
   `flexpyctt.efa(n_factors=D, method="uls")` →
   loadings $\mathbf L$ ($J\times D$). The full QR factorization
   $\mathbf L_{\text{anchors}}^\top=\mathbf Q\mathbf R$ of the $D-1$ anchor rows gives
   $\mathbf L_{\text{anchors}}\mathbf Q=\mathbf R^\top$, lower triangular, so $\mathbf L\mathbf Q$
   is in echelon form (columns of $\mathbf Q$ reflected for a positive diagonal and, for the last
   column, a positive sum); then
   $a_{jm}=1.702\,\lambda_{jm}/\sqrt{1-h_j^2}$ with $h_j^2$ capped at 0.95 (Heywood cases), and the
   intercepts follow the confirmatory rule of §4.10 / §15.31 with these slopes. If the EFA fails
   (a non-positive-definite matrix), the confirmatory default starts are used with a warning.
   `fit(n_starts=...)` (§30.7) perturbs these starts as for any model.
5. **Quadrature.** $D\le3$: the default product grids. $D=4,5$: `Quadrature.qmc()`. $D\ge6$:
   `Quadrature.adaptive_qmc()` (item 11). Because the
   latent distribution is fixed at $N(\mathbf 0,\mathbf I)$, the standard QMC nodes already have
   importance ratio 1, so the first stage of §31.4 is skipped (the fit runs one EM on the
   standard nodes).
6. **Rotation.** The criteria act on the standardized loadings of the unrotated solution,
   $\boldsymbol\lambda_j=(\mathbf a_j/1.702)/\sqrt{1+\lVert\mathbf a_j/1.702\rVert^2}$ (as mirt's
   `summary()`), with communality $h_j^2=\lVert\boldsymbol\lambda_j\rVert^2$. For GPCM items with
   $K>2$ categories mirt's `Lambdas()` first multiplies the slopes by $\sqrt{(K-1)\,1.702}$ (its
   rescaling of the scoring function is 1 for GPCM's fixed scores), and flexpyirt does the same
   (found when V75 was run, 2026-12-02). For nominal items with $K>2$ the rescaling is mirt's
   `nominal_rescale_d`, $\max_k\mathrm{ak}_k/(K-1)$ over the scoring coefficients including the
   fixed $\mathrm{ak}_0=0$ and $\mathrm{ak}_{K-1}=K-1$, so the multiplier is
   $c_j=\sqrt{(K-1)\,1.702}\,\max_k\mathrm{ak}_k/(K-1)$ and depends on the estimates; the delta
   method of item 7 differentiates it through $\mathrm{ak}$ (read from `mirt:::Lambdas` on mirt
   1.48.5, 2026-12-02). 3PL and 4PL items use their slopes alone, as 2PL. mirt also reflects a GPCM
   or nominal item's row by the sign of its first slope; that changes only displayed signs (the
   criteria use squared loadings) and is not copied.
   - **GPA.** Orthogonal (Jennrich, 2001): $\boldsymbol\Lambda^*=\boldsymbol\Lambda\mathbf T$,
     $\mathbf T^\top\mathbf T=\mathbf I$. Oblique (Jennrich, 2002): $\boldsymbol\Lambda^*=
     \boldsymbol\Lambda\mathbf T^{-\top}$, $\boldsymbol\Phi=\mathbf T^\top\mathbf T$ with unit-length
     columns of $\mathbf T$. The gradient $\mathbf G=\partial f/\partial\mathbf T$ of
     $f(\mathbf T)=Q(\boldsymbol\Lambda^*(\mathbf T))$ comes from `jax.grad` (no hand-written
     gradient per criterion); it is projected onto the tangent space ($\mathbf G-\mathbf T
     \operatorname{sym}(\mathbf T^\top\mathbf G)$ orthogonal, $\mathbf G-\mathbf T
     \operatorname{diag}(\mathbf T^\top\mathbf G)$ oblique), and the step $\mathbf T-\alpha\mathbf G_p$
     is mapped back (polar factor; column normalization) with step halving until $f$ decreases
     (Bernaards & Jennrich, 2005). The loop is a jitted `lax.while_loop`.
   - **Newton finish (implemented 2026-12-01).** GPA's sufficient-decrease test stops making
     progress once the decrease is at rounding level: on Harman's 24 tests the projected gradient
     stalls at $2$–$3\times10^{-8}$ for varimax, quartimax and geomin, whatever the number of
     iterations. GPA therefore stops at $\lVert\mathbf G_p\rVert_F<10^{-7}$ and Newton steps in
     the local coordinates of item 7 (gradient and Hessian by JAX, kept only when they lower the
     projected gradient) finish to the requested `tol` (default $10^{-8}$; `max_iter=10_000`
     GPA iterations), otherwise a `ConvergenceWarning`. The rotated loadings then agree with
     GPArotation run to `eps = 1e-10` within $10^{-12}$.
   - **Criteria (decision).** Orthogonal: `"varimax"` (Kaiser, 1958), `"quartimax"`. Oblique:
     `"oblimin"` with `gamma=0` (= `"quartimin"`; Jennrich & Sampson, 1966), `"geomin"`
     with `delta=0.01` (Yates, 1987; also `oblique=False`), `"promax"` with power `kappa=4`
     (Hendrickson & White, 1964: varimax, then the closed-form Procrustes step of `stats::promax`),
     and `"target"` (`oblique=True/False`) with a target matrix whose NaN entries are unspecified
     (partially specified target; Browne, 1972). $Q$ for each is written as in GPArotation's
     `vgQ.*` (Bernaards & Jennrich, 2005), which is what mirt calls. Kaiser row normalization
     is off by default (`normalize=False`), as in mirt, which calls GPArotation with its
     defaults (also `GPArotation::Varimax` for varimax, not `stats::varimax`). Promax follows
     mirt's own `promax`: `stats::varimax` (Kaiser-normalized) and then the power-4 Procrustes
     step, with $\boldsymbol\Phi=\mathbf U^{-1}\mathbf U^{-\top}$ for its rotation matrix
     $\mathbf U$ (read from mirt's `Rotate()` on mirt 1.48). Bifactor rotation (Jennrich &
     Bentler, 2011) comes later.
   - **Local minima.** `n_starts=1` (identity start, as GPArotation); with `n_starts>1` the other
     starts are Haar-random orthogonal matrices from `key`, the lowest criterion wins and the
     number of distinct minima is reported. Geomin is known to have several minima, which the
     docstring says.
   - **Order and sign.** Factors are not reordered (the columns stay tied to $\mathbf T$); each
     rotated column is reflected so that its largest loading in absolute value is positive (with
     $\boldsymbol\Phi$ and $\mathbf T$ adjusted), as mirt's `Rotate()` does.
7. **Equivalent IRT model, scores and standard errors.** With $\boldsymbol\theta^*=\mathbf T^\top
   \boldsymbol\theta$ (orthogonal: $\mathbf T$ orthogonal, $\boldsymbol\Phi=\mathbf I$), the
   rotated model has slopes $\mathbf A^*=\mathbf A\mathbf T^{-\top}$, the same intercepts and
   asymptotes, and latent $N(\mathbf 0,\boldsymbol\Phi)$; it has the same likelihood, and its
   standardized loadings are $\boldsymbol\Lambda^*$ (the row scale
   $1+\mathbf a^{*\top}\boldsymbol\Phi\mathbf a^*/1.702^2$ is unchanged).
   - **Rotated fit (implemented).** `FitResult.rotate(method, *, se=True, ...)` returns a
     `FitResult` of this equivalent model with the rotation recorded (`_rotation`). Every item
     loads on every factor there, so $\mathbf A^*$ and $\boldsymbol\Phi$ would not be identified
     as free parameters: they are fixed in its parameter table (their `se` column holds the
     delta-method SEs), the intercepts keep their estimates and covariance, and `n_params`, AIC
     and BIC are those of the unrotated fit. Scores (EAP / MAP / ML / WLE and plausible values),
     information, local dependence, plots and simulation run on it unchanged; EAP equals
     $\mathbf T^\top$ times the unrotated EAP (a unit test). Methods that refit, need an
     identified parameterization or would save a table whose fixed rows carry SEs
     (`lagrange()`, `bootstrap()`, `profile_ci()`, `project()`, `to_json()`, `loadings()`,
     `rotate()`) raise `SpecificationError` on a rotated result: save and refit the unrotated fit
     and rotate after loading.
   - **Statistics that count the free parameters or differentiate with respect to them
     (decision, 2026-12-22, #351).** The table and `_eta` of a rotated fit have only the
     intercepts, so such a statistic is wrong if it reads them. S-X2 counted 1 free parameter per
     2PL item in place of $D+1$ (df 6 in place of 4, $p$ 0.51 in place of 0.26, for an 8-item
     two-factor 2PL with $N=600$), and the Jacobian of $M_2$ lacked the slope columns while its df
     counted them. The error of $M_2$ is not a quadrature error: in a second such data set it was
     20.681 in place of 20.663 with 31 and with 45 points per dimension. `item_fit()` and
     `m2()` now compute from the unrotated fit, which the rotation record keeps
     (`RotationRecord.unrotated`; `n_params` is read from it too), so the results are identical, on the grid of the fit. Neither statistic
     refers to the axes. The df of S-X2 does keep a trace of the identification: an anchor item has
     1 to $D-1$ slopes fixed at 0, which are not counted, so its df is larger by that number (the
     convention of §15.40, free parameters of the item); $M_2$ and its df do not depend on the
     anchors (a unit test). Raising with a pointer to the unrotated fit was rejected because
     there is one answer and it does not involve the rotation. Raising stays the rule where
     the answer depends on the parameterization (`lagrange()`, `profile_ci()`, `bootstrap()`). The other statistics:
     - `compare_fits()` had the right `n_params` but did not warn (§41.8) when a *rotated*
       exploratory fit was compared with one of another number of factors; it does now.
     - `project()` never worked on a rotated fit: its table fails the identification check of
       confirmatory models, with a message about fixed loadings. It now raises
       `SpecificationError` like the methods above. Projecting onto a rotated factor would need
       that check skipped and, for the closed forms, a delta method through the rotation.
     - `local_dependence()` counts no parameters; its values differ from the unrotated fit's by
       the quadrature error only (the rotated axes meet the same grid). `wald()` tests the
       intercepts, whose covariance is right. `person_fit()`, infit / outfit, `jsi()` and
       `dif()` do not support multidimensional or single-group models and raise for either fit.
   - **No delta method on a rotated fit's `vcov` (decision, 2026-12-22, #348).** The `vcov` of a
     rotated fit is the marginal covariance of the intercepts. A delta method that differentiates
     with respect to the free parameters only takes $\mathbf A^*$ as known: for an 8-item 2PL with
     $N=600$ linked to a copy of itself (`"oblique"`), `A_se` was 0.10–0.18 for the unrotated fit
     and 0.002–0.010 after oblimin. `link()`, `link_multiple()` and what is composed from them
     (`link_chain()`, `between()`, `inverse()`) therefore report NaN and `vcov=None` for a
     rotated fit, with a `FlexpyirtWarning` from the first two; `delta_vcov()` returns `None` for
     one. It is a warning and not an error because the standard errors are not asked for by an
     argument and the constants are correct. `item_parameter_covariance()` raises for a rotated
     slope (it returned variance 0). `wald()` is unaffected: only the intercepts are free
     parameters there, and their covariance is right. The alternative, $\mathbf J\,
     \widehat{\mathrm{Cov}}(\hat{\boldsymbol\eta})\mathbf J^\top$ of
     $(\mathbf A^*,\boldsymbol\Phi,\mathbf d)$ from the Jacobian below carried through the link, is
     possible but not implemented: it needs the full Jacobian on the rotated result, a second path in every user of `vcov`, and its own validation (no reference
     implementation exists), while linking the unrotated fits already gives standard errors on
     their axes.
   - **Loadings.** `FitResult.loadings(*, rotation="oblimin", se=False, **options)` returns the
     pattern and structure ($\boldsymbol\Lambda^*\boldsymbol\Phi$) loadings, $\boldsymbol\Phi$,
     communalities, sums of squared loadings, $\mathbf T$ and the criterion value; `rotation="none"`
     gives the unrotated standardized loadings. `summary(rotation=)` prints them for exploratory
     fits, with the same default as mirt's `summary()` (`"oblimin"`) and the rotation named in the
     header. Rotation of a confirmatory fit raises `SpecificationError`.
     `flexpyirt.rotate(loadings, *, method, ...)` is the same rotation on any loading matrix and
     returns a `Rotation` (loadings, $\boldsymbol\Phi$, $\mathbf T$, criterion, convergence,
     number of distinct local minima over the starts). mirt's `rotate = "geominQ"` /
     `"geominT"` are `"geomin"` with `oblique=True` / `False`, and `"targetQ"` / `"pstQ"` are
     `"target"`.
   - **Standard errors.** In local coordinates $\mathbf c$ of $\mathbf T$ ($\hat{\mathbf T}
     \exp(\mathbf S)$, $\mathbf S$ skew, $D(D-1)/2$ coordinates, orthogonal; each column moved on
     the unit sphere, $D(D-1)$ coordinates, oblique), $\hat{\mathbf c}$ minimizes
     $f(\mathbf c;\boldsymbol\eta)$, so $\partial\hat{\mathbf c}/\partial\boldsymbol\eta=
     -\mathbf H_{cc}^{-1}\mathbf H_{c\eta}$ with both blocks from `jax.hessian` (Jennrich, 1973,
     for the same delta method in factor analysis). The covariance of $(\boldsymbol\Lambda^*,
     \boldsymbol\Phi,\mathbf A^*)$ is $\mathbf J\,\widehat{\mathrm{Cov}}(\hat{\boldsymbol\eta})
     \mathbf J^\top$ with $\widehat{\mathrm{Cov}}$ the Oakes covariance of the unrotated fit.
     Promax differentiates through its closed form and the implicit varimax step. A singular
     $\mathbf H_{cc}$ (no strict local minimum) gives NaN SEs and a warning. mirt reports no SEs
     for rotated loadings. A unit test checks the SEs of oblimin, varimax, geomin and promax
     against central differences of the whole rotation (rerun from scratch at each perturbed
     estimate) times the Oakes covariance, within $10^{-4}$ relative.
8. **Number of factors.** Exploratory fits with $D$ and $D+1$ factors are nested, but the
   likelihood-ratio statistic is not $\chi^2$ when the smaller model is true (singular
   information at the boundary; Hayashi, Bentler & Yuan, 2007), so the existing model comparison
   warns for that pair and the user is pointed to AIC / BIC, $M_2$ / RMSEA and the dimensionality
   diagnostics of §16.8 (A). No helper that fits a range of $D$ is added until there is a need.
9. **Validation** (the plan; the cases as run and their results are in VALIDATION.md V75–V78:
   all pass, with the mirt differences found on the way listed there).
   - **V75 (estimation)** against mirt `mirt(data, D, itemtype = )` with the same quadrature:
     2PL with $D=2,3$, GRM and GPCM with $D=2$; unrotated slopes and intercepts, log-likelihood and
     Oakes SEs. $D=4$ with `Quadrature.qmc()` against mirt EM on a fine product grid, as V60.
   - **V76 (rotation)** `rotate()` against GPArotation (`GPForth` / `GPFoblq` with each criterion
     and a tight `eps`) and `stats::varimax` / `stats::promax` on fixed loading matrices, and
     against statsmodels' `factor_rotation` as a second, independent check in the tests (dev
     dependency only; dropped when implemented: GPArotation agrees within $10^{-12}$ on every
     criterion and statsmodels lacks geomin and promax); `loadings()`, `rotate()`,
     `summary(rotation=)` and rotated EAP scores
     against mirt `summary(rotate = )`, `coef(rotate = )` and `fscores(rotate = )`.
   - **V77 (rotated SEs)** against an R delta method: a central-difference Jacobian (numDeriv) of
     the GPArotation solution, started at the converged $\mathbf T$, with respect to the unrotated
     parameters, times mirt's Oakes covariance. Also a unit test that the SEs do not change with
     the anchors.
10. **Order of work.** (1) model spec, identification and starts; (2) unrotated fit and V75
    for $D=2,3$; (3) GPA kernels, criteria and `rotate()` with V76 on matrices; (4) `loadings()`,
    `FitResult.rotate()`, `summary(rotation=)` and the mirt part of V76; (5) $D=4,5$ with
    one-stage QMC; (6) rotated SEs and V77; (7) the adaptive QMC study of item 11; (8)
    `Quadrature.adaptive_qmc()` and V78. Each step is accepted when its comparison passes, as in
    ROADMAP.
11. **Six or more factors: adaptive QMC (implemented 2026-12-01).**
    - **Why shared nodes stop early.** The E-step integrates each pattern's posterior
      $L_p(\boldsymbol\theta)\,g(\boldsymbol\theta)$ on nodes shared by all patterns. Product grids
      grow as $q^D$, sparse grids have negative weights (§12.6), and fixed QMC nodes spread over
      the prior: with many items each posterior is concentrated, the share of shared nodes that
      fall where it has mass shrinks exponentially in $D$, and so the number of nodes for a given
      accuracy grows quickly (measured for $D=6$ in §31, item 10: shared nodes are accurate enough
      there with 16,384 points or more, which is why that cap is 6 and not 5).
    - **Nodes** (`flexpyirt._adaptive`). `Quadrature.adaptive_qmc(n_points=2048, *,
      sequence="sobol", max_stages=100, stage_tol=1e-2, stage_iterations=10,
      proposal_scale=1.2)` gives each pattern
      $p$ its own nodes $\boldsymbol\theta_{pq}=\hat{\boldsymbol\mu}_p+s\hat{\mathbf L}_p
      \mathbf z_q$, with scrambled Sobol points $\mathbf z_q=\Phi^{-1}(\mathbf u_q)$ (scipy,
      fixed seed, so a fit is deterministic), the scale $s$ and the importance weights
      $$\log w_{pq}=-\log Q+\tfrac D2\log2\pi+\tfrac12\lVert\mathbf z_q\rVert^2+\log|s\hat{\mathbf
      L}_p|+\log\phi(\boldsymbol\theta_{pq};\boldsymbol\mu,\Sigma),$$
      positive; $\tilde L_p=\sum_q w_{pq}L_p(\boldsymbol\theta_{pq})$ estimates the marginal
      likelihood of $p$ (Schilling & Bock, 2005, with QMC points instead of Gauss–Hermite
      products). The $\tfrac D2\log2\pi$ term cancels in the normalized weights of §31 but not
      here.
    - **Centers (decision, revised).** Every stage centers each pattern at its MAP estimate with
      the inverse negative Hessian (Laplace) under the current parameters (a Newton iteration per
      pattern, `lax.map`). The plan was to recenter at the importance-sampled posterior moments;
      the study (below) found them worse: their covariance is biased low with few points, which
      narrows the proposal. $s=1.2$ widens the proposal, whose tails are otherwise lighter than
      the logistic posterior's.
    - **Stages and maximization (decision, revised).** The nodes are fixed within a stage (as
      §31.4, unlike mirt's `QMCEM`), so each stage maximizes a fixed smooth discretized
      likelihood. It is maximized by L-BFGS (scipy) on JAX gradients, not EM: without shared
      nodes the item-wise M-step costs about 20 likelihood passes (measured with six factors, 24
      items, $N=1500$, 256 points: 1.7 s per EM iteration against 0.08 s per pass), and EM needs
      hundreds of iterations. Pattern blocks are `jax.checkpoint`ed so that reverse-mode memory
      is one block.
    - **Short stages (decision, 2026-12-02).** A stage takes at most `stage_iterations=10`
      L-BFGS iterations and the nodes are then recentered at the current estimate; the fit has
      settled when a stage gains less than `stage_tol` on the recentered nodes (L-BFGS alone
      converges slowly along the nearly flat rotation directions of exploratory models) (at most `max_stages=100` stages, otherwise a `ConvergenceWarning`).
      Newton steps with the Hessian then finish the last stage until every coordinate of the step
      is below `BAEM.tol`. Letting a stage run to convergence failed on the six-factor
      exploratory 2PL of V78c (24 items, 153 free parameters): far from the parameters the nodes
      were centered for, the importance weights degenerate (smallest effective number of points
      1.0 of 2048), and the fixed-node objective rose to $-28{,}215$, about 930 above mirt's
      MH-RM log-likelihood, with intercepts up to $\pm14$ — the optimizer fitted each pattern at
      a few of its nodes, a joint-ML-like solution. The confirmatory V78a case (48 parameters)
      did not show it.
    - **Standard errors.** The inverse negative Hessian of the last stage's discretized
      log-likelihood (the observed information; at its maximum it equals Oakes' identity for
      these fixed nodes), computed one column (a JVP of the gradient) at a time: `jax.hessian`
      pushes every tangent through at once and ran out of memory (43 GB with 1024 points). The
      adaptation itself is not differentiated (the objection of §12.6).
    - **Diagnostic.** The smallest effective number of points $(\sum_q w_{pq})^2/\sum_q w_{pq}^2$
      over patterns gives a warning below 5% of $Q$.
    - **Scope (first stage, 2026-12-01).** One group; a latent distribution without free
      parameters; no priors, no parameters shared across items, no weights or clusters, one
      start; `se` is `"oakes"`, `"hessian"` or `None`; EAP scoring only. Lifted in the second
      stage (below).
    - **Second stage (decision and implementation, 2026-12-02, #215; validated in V89).** Because each stage
      maximizes the discretized likelihood directly (L-BFGS, not EM), nothing needs a latent
      M-step:
      - *Groups and free latent moments.* Patterns are compressed per (group, pattern) and
        blocked so that each block holds one group's patterns; the stage stores only the
        proposal terms $-\log Q+\tfrac D2\log2\pi+\tfrac12\lVert\mathbf z_q\rVert^2+
        \log|s\hat{\mathbf L}_p|$, and $\log\phi(\boldsymbol\theta_{pq};\boldsymbol\mu_g,
        \boldsymbol\Sigma_g)$ is evaluated in the objective at the current latent parameters of
        the pattern's group, so free means, variances and correlations (any group) are
        estimated with the item parameters. A covariance that is not positive definite gives a
        non-finite value, which the line search rejects. The Laplace centers use the group's
        latent distribution.
      - *Proposal scale with free variances.* The score of a latent variance weights the
        posterior tails by $(\theta-\mu)^2$. On the two-group case of V89a, at the grid MLE,
        the fixed-node score of the focal `var_1` was 0.84 with $s=1.2$ and 2048 points (0.18
        with 8192), which moved the estimate by 0.15 SE and raised its SE by 17%; with $s=1.5$
        it was $-0.05$ and every latent SE was within 0.1% of the grid's (measured 2026-12-02).
        `proposal_scale=None` (the default) is therefore 1.2, or 1.5 when a latent variance or
        correlation is free; the fitted result stores the number.
      - *Priors, bounds and shared parameters.* The objective is the log posterior
        $\tilde\ell+\log\pi$ (§4.7); L-BFGS-B gets the table bounds (finite bounds moved
        inside by $10^{-8}(1+|b|)$, since $g=0$ or a variance of 0 has no finite likelihood) and
        Newton steps are halved until they stay inside. A free index shared by several items or
        groups maps to one value, so equality constraints need nothing else.
      - *Several starts.* The stages run from each start of §30.7 (perturbed on the bound-free
        scale, as BA-EM) in turn and the highest log posterior wins, with BA-EM's tie rule and
        `FitResult.starts`.
      - *Weights, clusters and covariances.* Pattern counts are sums of weights. `"crossprod"`
        and `"sandwich"` use per-pattern scores $\mathbf s_p=\nabla\log\tilde L_p$ on the last
        stage's nodes (forward mode per block), mapped back to rows, with BA-EM's meat
        (§17.5–§17.6: $\sum_iw_i^2\mathbf s_i\mathbf s_i^\top$, or the cluster sums with
        $G/(G-1)$) plus the prior curvature, and the inverse negative Hessian as the bread.
      - *Scores.* MAP, ML and WLE need no quadrature: they run the Newton iterations and SE
        rules of the fixed-node scorers (§15.39, §15.41) on the same objectives, started at the
        adaptive EAP. PV draws are sampling–importance resampling on each row's adaptive nodes
        (Rubin, 1987; Smith & Gelfand, 1992): node $q$ with probability $w_{pq}L_p/\tilde L_p$,
        so the draws follow the weighted-node posterior whose moments are the adaptive EAP and
        SD; with 2048 points ties are rare for a few draws. EAPsum stays unidimensional.
      - *Not yet.* Non-normal latent distributions, bifactor / two-tier models, testlet
        copulas, item designs and latent regressions still raise `SpecificationError`.
    - **Both stages:** $D=2,\dots,9$ (latent correlation names `cor_ij` use one digit per
      factor, so `with_factors()` and `with_exploratory_factors()` accept up to nine factors and
      `Quadrature.qmc()` stops at six, §31). Features that need nodes shared by all patterns
      (item fit, $M_2$, information on the grid) raise `SpecificationError`
      through `Quadrature.grid()`. Loadings, rotation and rotated SEs work (they need only the
      parameters and their covariance), and JSON saves the quadrature (schema 15).
    - **Study** (`studies/adaptive_qmc_study.py`, 2026-12-01). Error of the log-likelihood at
      the generating parameters (2PL, four items per factor, $N=1500$) against 32,768 points:
      | $D$ | rule | 256 | 512 | 1024 | 2048 |
      |---|---|---|---|---|---|
      | 2 | Sobol, $s=1.2$ | $-0.01$ | $+0.07$ | $-0.05$ | $+0.03$ |
      | 2 | Halton, $s=1.2$ | $-1.8$ | $-2.2$ | $-0.01$ | $+0.08$ |
      | 6 | Sobol, $s=1.2$, Laplace centers | $-0.8$ | $-3.3$ | $-1.3$ | $-0.6$ |
      | 6 | Sobol, $s=1.2$, two moment recenterings | $-6.4$ | $-7.6$ | $-2.4$ | $-0.7$ |
      | 6 | Sobol, $s=1.5$, Laplace centers | $+14.4$ | $-9.1$ | $-2.7$ | $-1.3$ |
      Scale 1.0 was worse (heavy tails missed: $-20$ at 256 points with six factors). Three
      alternatives did not help with six factors: antithetic points ($\mathbf z$ and
      $-\mathbf z$), a multivariate $t$ proposal ($\nu=4,8,16$) and adaptive Gauss–Hermite
      products with 2–4 points per dimension ($-46$ with 729 points, $-2.4$ with 4,096).
      Fits (V78a below): with 512 points the six-factor estimates were off by up to 0.07 and the
      stages did not settle; with 2048 points, by $8.9\times10^{-3}$ (6 minutes), hence the
      default. More points per pattern are needed than the "few hundred" first expected,
      because posteriors with four items per factor are wide and skewed.
    - **Validation (V78).** (a) Exact factorization: a confirmatory model with six uncorrelated
      factors of four items each against six separate unidimensional fits (Gauss–Hermite, 61
      points): estimates within $8.9\times10^{-3}$, SEs within 1.1%, log-likelihood $-1.09$
      (`tests/test_adaptive_qmc.py`). (b) A two-factor exploratory fit against a 41-point
      Gauss–Hermite product grid (log-likelihood, intercepts, oblimin loadings, EAP). (c) A
      six-factor exploratory 2PL against mirt `method = "MHRM"` with three seeds on
      rotation-invariant quantities: intercepts within 0.049 and communalities within 0.035 of
      the seed means (seed SDs 0.02 and 0.01), aligned oblimin loadings within 0.056; it is this case
      that showed the need for short stages. (d) Parameter recovery is covered by (a), whose data are
      simulated.
    - **MH-RM** is not needed for accuracy here; it was added later as a separate estimator (§42),
      which also covers confirmatory models with free correlations that adaptive QMC does not.

## 42. Metropolis–Hastings Robbins–Monro estimation (MH-RM)

1. **Scope (decision, 2026-12-02).** MH-RM (Cai, 2010, *Psychometrika* 75(1); confirmatory
   models: Cai, 2010, *JEBS* 35(3)) is added as a second estimator next to
   BA-EM, selected with `fit(..., method=MHRM(...))`. It does not replace the deterministic paths of
   §31 and §41.11; it is there because (a) it is a different algorithm that reaches the same maximum
   likelihood estimate, so it checks the quadrature paths independently; (b) its cost grows linearly
   in $N$, $J$ and $D$ with no nodes at all, so confirmatory models with many factors and *free*
   correlations, which adaptive QMC does not support (§41.11), can be fitted; (c) mirt users know
   it. First stage: one group, multidimensional ($D\ge2$) Normal latent distributions, exploratory
   (§41) and confirmatory (`with_factors`) models, with any latent mean, variance or correlation
   free or fixed; item models 2PL, GRM and GPCM; parameters shared across items allowed. Not with
   multiple groups, bifactor / two-tier models, non-normal latent distributions, weights, clusters,
   priors, item designs, latent regression or `n_starts > 1`: each raises `SpecificationError`.
   **Second stage (2026-12-02, #215; validated in V90): multiple groups.** Each group has its own item parameters
   (shared across groups through common free indices, as BA-EM's `equal_across_groups`) and its
   own Normal latent distribution, any of whose means, variances and correlations may be free.
   The per-person complete-data likelihood takes the person's group: the item terms are evaluated
   with every group's parameters and the person's are kept (one-hot over groups, a product rather
   than a gather), and the derivatives of item $j$ in group $g$ sum over that group's persons only
   (a membership mask), then map onto $\boldsymbol\eta$ by the group's one-hot selection, so a
   parameter shared across groups receives the sum. The cost grows by the factor $G$ in the item
   terms, which is small for the usual few groups. The result's log-likelihood on a QMC
   quadrature uses BA-EM's group-averaged proposal (§31). **Non-normal latent distributions stay
   out of scope:** mirt's MH-RM refuses `dentype = "EH"`, `"EHW"`, `"Davidian-k"` and
   `"mixture-k"` ("only applicable when method = 'EM'", checked on mirt 1.48.5, 2026-12-02), so
   there is no reference to validate them against; survey weights are refused too
   (`method %in% c("EM", "QMCEM", "MCEM")`).
2. **Complete-data likelihood.** With the person traits $\boldsymbol\Theta=(\boldsymbol\theta_1,
   \dots,\boldsymbol\theta_N)$ treated as missing data,
   $$\ell(\boldsymbol\eta;\mathbf Y,\boldsymbol\Theta)=\sum_{i=1}^N\Big[\sum_j\log P_j(y_{ij}\mid
   \boldsymbol\theta_i;\boldsymbol\eta)+\log\phi(\boldsymbol\theta_i;\boldsymbol\mu(\boldsymbol\eta),
   \boldsymbol\Sigma(\boldsymbol\eta))\Big],$$
   missing responses contributing nothing. Fisher's identity gives the observed-data score as
   $E[\nabla\ell\mid\mathbf Y]$, which MH-RM approximates stochastically. The gradient and the
   negative Hessian $\mathbf H=-\nabla^2\ell$ are taken per item: `jax.grad` / `jax.hessian` of
   $\sum_i\log P_j(y_{ij}\mid\boldsymbol\theta_i)$ with respect to the item's parameter row, `vmap`ped
   over the items of one kernel, then scatter-added onto $\boldsymbol\eta$ through the free-index map
   (so a parameter shared by several items receives the sum, and $\mathbf H$ is block diagonal over
   items otherwise); the latent block is the autodiff Hessian of $\sum_i\log\phi$. A unit test
   checks both against `jax.hessian` of the whole $\ell$.
3. **Algorithm (Cai, 2010, *Psychometrika*; with mirt's three stages and defaults).**
   - **Sampler.** Each cycle draws $\boldsymbol\Theta$ from $p(\boldsymbol\Theta\mid\mathbf Y,
     \boldsymbol\eta_k)$ by random-walk Metropolis (Metropolis et al., 1953; Hastings, 1970),
     independently per person (vectorized over persons): $\boldsymbol\theta^*=\boldsymbol\theta+c\,
     \boldsymbol\varepsilon$, $\boldsymbol\varepsilon\sim N(\mathbf 0,\mathbf I_D)$, accepted with
     probability $\min\{1,\exp(\ell_i(\boldsymbol\theta^*)-\ell_i(\boldsymbol\theta))\}$. The chain
     continues across cycles; each cycle takes `n_mh_steps` steps (default 5, mirt `MHDRAWS`) and uses
     the final state (one imputation per cycle, mirt `KDRAWS = 1`). The chains start at
     $\boldsymbol\theta_i=\mathbf 0$ and first run 50 steps at the starting values.
   - **Proposal scale.** $c$ starts at 1 and is tuned during the warm-up steps and stage I by
     $c\leftarrow c\exp(a-a^*)$, with $a$ the acceptance rate over persons of the last step or cycle
     and $a^*=$ `target_acceptance` (default 0.3; mirt keeps its rate between 0.3 and 0.4). It is
     frozen from stage II on, so stages II and III use a fixed Markov kernel.
   - **Stage I** (`n_burn_in`, default 150, mirt `BURNIN`): $\boldsymbol\eta_{k+1}=
     \boldsymbol\eta_k+\gamma_0\,\operatorname{clip}(\mathbf H_k^{-1}\mathbf s_k,\pm1)$ with
     $\gamma_0=0.2$, $\mathbf s_k=\nabla\ell$ and $\mathbf H_k$ at the current draws (one Newton step
     on the complete-data log-likelihood, clipped elementwise as mirt does). mirt takes a BFGS
     maximization of $\ell$ (15 iterations) instead; the fixed point is the same.
   - **Stage II** (`n_sem_cycles`, default 100, mirt `SEMCYCLES`): the same update; then
     $\boldsymbol\eta$ is set to the mean of the stage-II iterates and $\boldsymbol\Gamma_0$ to the
     mean of the stage-II $\mathbf H_k$.
   - **Stage III** (at most `max_cycles`, default 2000, mirt `NCYCLES`): with the gain
     $\gamma_k=(g_1/k)^{g_2}$, $(g_1,g_2)=$ `gain` $=(0.1,0.75)$ (mirt's `gain`; the exponent in
     $(\tfrac12,1]$ meets the Robbins–Monro conditions $\sum\gamma_k=\infty$, $\sum\gamma_k^2<\infty$;
     Robbins & Monro, 1951),
     $$\boldsymbol\Gamma_k=\boldsymbol\Gamma_{k-1}+\gamma_k(\mathbf H_k-\boldsymbol\Gamma_{k-1}),
     \qquad\boldsymbol\eta_k=\boldsymbol\eta_{k-1}+\gamma_k\boldsymbol\Gamma_k^{-1}\mathbf s_k.$$
     **Convergence** (mirt's rule): the largest absolute change of $\boldsymbol\eta$ is below `tol`
     (default $10^{-3}$, mirt's MH-RM `TOL`) on three consecutive cycles; otherwise a
     `ConvergenceWarning`.
   - **Feasibility.** A step that leaves the table bounds, makes $\boldsymbol\Sigma$ not positive
     definite or makes $\ell$ non-finite at the current draws (e.g. disordered GRM thresholds) is
     halved, up to 10 times, and the iterate is kept otherwise (mirt halves towards the bound).
   - **Determinism.** `fit(..., method=MHRM(), key=jax.random.key(s))` requires a JAX PRNG key; all
     random numbers come from splits of it, so a fit is a deterministic function of the data, the
     settings and the key (on one platform). Starting values are those of BA-EM (§4.10, §41.4).
   - **Implementation.** One jitted cycle kernel for stages I–III (sampler, derivatives, update)
     driven by a Python loop that checks convergence, as the adaptive stages of §41.11 are. The
     problem's structure (item blocks, one-hot maps, data, bounds) is passed as a pytree, so fits of
     problems with the same shapes compile once; no per-shape Python branching inside the kernel.
     The per-item derivatives are mapped onto $\boldsymbol\eta$ by products with constant one-hot
     matrices rather than scatters, which are slow on CPU.
4. **Standard errors (`se="louis"`, the default with MH-RM, or `None`).** After convergence the
   chain runs `n_se_cycles` (default 1000, mirt `MHRM_SE_draws` 2000) more cycles at the fixed
   estimate $\hat{\boldsymbol\eta}$, and the observed information is Louis' (1982) identity
   $\mathbf I=E[\mathbf H\mid\mathbf Y]-\operatorname{Cov}(\nabla\ell\mid\mathbf Y)$ with Monte
   Carlo averages. Persons are independent given $\mathbf Y$, so the covariance of the total score is
   the sum of the per-person covariances:
   $$\hat{\mathbf I}=\frac1K\sum_{k=1}^K\mathbf H_k-\sum_{i=1}^N\Big[\frac1K\sum_k\mathbf s_{ik}
   \mathbf s_{ik}^\top-\bar{\mathbf s}_i\bar{\mathbf s}_i^\top\Big],\qquad
   \bar{\mathbf s}_i=\frac1K\sum_k\mathbf s_{ik}.$$
   Cai (2010, both papers; after Gu & Kong, 1998) runs the same identity as a Robbins–Monro recursion during stage III (mirt
   `SE.type = "MHRM"` reruns it at the fixed estimate with the gain $(0.1/t)^{0.75}$); at a fixed
   $\boldsymbol\eta$ the plain average (gain $1/k$) is the efficient choice, and the per-person form
   drops the $N(N-1)$ cross-person products of the total score, which have expectation zero but add
   Monte Carlo noise. With $K$ autocorrelated draws the per-person covariances are biased low by
   about $\tau/K$ ($\tau$ the integrated autocorrelation time in cycles). A non-invertible
   $\hat{\mathbf I}$ gives NaN SEs and a warning. Oakes or Hessian SEs on a quadrature are not
   offered with MH-RM. The SEs are evaluated at the MH-RM estimate, so they inherit its Monte Carlo
   error (V74a).
5. **Log-likelihood and quadrature of the result.** MH-RM gives no marginal log-likelihood. The
   result carries a quadrature — the `quadrature` argument, by default the product grid for $D\le3$,
   `Quadrature.qmc()` for $D=4,5$ (moved to the estimated $N(\hat{\boldsymbol\mu},
   \hat{\boldsymbol\Sigma})$ as the second stage of §31 does, except for exploratory models) and
   `Quadrature.adaptive_qmc()` for $D\ge6$ — and `loglik` is the marginal log-likelihood at
   $\hat{\boldsymbol\eta}$ on it, one deterministic evaluation (adaptive: one stage centered at each
   pattern's Laplace approximation under $\hat{\boldsymbol\eta}$). AIC / BIC, model comparison,
   scores (EAP / MAP / ML / WLE / PV on fixed nodes, EAP on adaptive nodes), item fit, $M_2$,
   information, plots and simulation then run unchanged, with the restrictions of that quadrature.
   Adaptive scoring uses the estimated latent moments even when they were free. mirt's MH-RM
   log-likelihood is an importance-sampling estimate (`draws`), so it is itself random.
6. **Result.** `_method` is the `MHRM` object (saved in JSON with type `"MHRM"`; schema 17).
   `n_iter` counts the cycles of stages I–III (`n_em_evaluations` the same); `history` has the
   usual columns (`loglik` and `log_posterior` NaN, since no marginal likelihood is computed per
   cycle; `safeguard` marks a halved step) plus `stage`, `gain`, `acceptance`, `proposal_scale` and
   `complete_loglik` (not saved in JSON). Exploratory fits are reflected as in §41.2 before the SE
   stage (the chains with them), so `loadings()`, `rotate()` with rotated SEs from the Louis
   covariance (§41.7) and `summary(rotation=)` work. `summary()` names MH-RM on the convergence
   line. `bootstrap()` and `profile_ci()` work as described in item 9.
7. **Validation (V74).** (a) Agreement with BA-EM on product grids for $D=2$: a confirmatory 2PL
   with a free correlation, exploratory GRM ($K=4$) and GPCM ($K=3$); estimates within a tolerance
   set by the Monte Carlo spread over seeds, Louis SEs against Oakes SEs, and the log-likelihood at
   the MH-RM estimate against the BA-EM maximum. (b) Exact factorization: the six-factor
   independent-cluster 2PL of V78a against separate unidimensional fits. (c) mirt: the six-factor
   exploratory 2PL of V78c (`tests/reference/v78_mhrm.json`; intercepts, communalities, aligned
   oblimin loadings) and a new three-factor confirmatory GRM with correlated factors
   (`validation/r/v74_mhrm_reference.R`: mirt MH-RM with three seeds and `SE.type = "MHRM"`, and
   mirt EM with Oakes SEs). (d) Unit tests: the mapped derivatives against `jax.hessian`, the same
   key gives the same fit, and the specification errors.
   **Monte Carlo error at the defaults (measured 2026-12-02).** With mirt's gain and stopping rule
   stage III stops after 50–150 cycles, so the estimates keep a Monte Carlo error of about 0.1–0.3
   SE for well-determined parameters and up to about 0.9 SE for weakly determined ones (V74a/b);
   `tol=2e-4` lowers the RMS error of the V74a 2PL from 0.014 to 0.009 at twice the cycles.
   Cai's original gain $1/k$ (`gain=(1, 1)`) was not more accurate under the same stopping rule
   (V74b: largest error 0.13–0.29 against 0.16–0.35), so mirt's defaults stay. SEs are evaluated
   at the estimate and inherit its error.
8. **Order of work.** (1) kernels and the derivative check; (2) stages I–III and V74a estimates;
   (3) Louis SEs; (4) the result: log-likelihood on the quadrature, reflection, JSON, summary; (5)
   V74b and V74c.
9. **Bootstrap and profile intervals of MH-RM fits (#217, V93).**
   - **`bootstrap()`** refits every replicate by MH-RM: the replicate's data are drawn as for a
     BA-EM fit (rows resampled, or responses simulated with the data's missing cells), and
     `_mhrm.fit_mhrm` runs with the fit's `MHRM` settings, the estimates as starting values, no
     SEs, and its own key. Replicate $b$ uses `split(split(key, B)[b])`: the first half draws
     the data, the second runs MH-RM, so a key reproduces every replicate. The replicates are
     fitted one at a time (MH-RM has no batched path), and with `statistic` each replicate is
     the `FitResult` that `fit_mhrm` returns (its log-likelihood on the result's quadrature).
     The replicate estimates include MH-RM's Monte Carlo error, as the original estimate does,
     so `boot_se` is the SD of the MH-RM estimator. Refitting by BA-EM instead would bootstrap a
     different estimator and is only valid where BA-EM can fit the model (fixed nodes), which is
     not what MH-RM is for (§42.1).
   - **`profile_ci()`** profiles the marginal likelihood on the result's quadrature, the same
     function `loglik` reports, and maximizes it by BA-EM (`BAEM()` at `tol = 1e-9`, starting
     from the MH-RM estimates; the maximum is refitted first, §37.3). A profile needs
     deterministic restricted maxima, which stochastic MH-RM refits do not give. The interval
     is therefore the BA-EM fit's interval on that quadrature. With `Quadrature.adaptive_qmc()`
     (six or more factors) it raises `SpecificationError`: its nodes depend on the estimates.
   - **Validation (V93).** (a) `profile_ci()` of an MH-RM fit equals `profile_ci()` of the
     BA-EM fit on the same quadrature (confirmatory 2PL, two factors, three parameters including
     the correlation) within $10^{-6}$. (b) `validation/simulation/mhrm_bootstrap.py`: 200
     nonparametric MH-RM replicates, each also fitted by BA-EM on the same rows: replicate
     differences at most 0.21 bootstrap SE (RMS), MH-RM bootstrap SEs 0.992–1.042 of the BA-EM
     bootstrap SEs and 0.94–1.15 of the Oakes SEs. (c) Unit tests: a replicate is `fit_mhrm` on its rows with its key, the
     same key gives the same replicates, and a parametric bootstrap with a statistic runs.

## 43. Bayesian estimation by Gibbs sampling (experimental)

1. **Scope (decision, 2026-12-03).** A data-augmentation Gibbs sampler draws from the joint
   posterior of the person and item parameters. It is a third estimator next to BA-EM and MH-RM
   (§42), but its result is a posterior sample, not a point estimate with standard errors, so it has
   its own entry point and result type rather than `fit(..., method=)`. It starts in the
   **`flexpyirt.experimental`** namespace: the API may change without a deprecation period, it is not
   listed in the README or the user site, and calling it emits `flexpyirt.experimental.ExperimentalWarning` (a
   `FlexpyirtWarning`; not in `flexpyirt.errors`, so the user reference need not list it). It leaves `flexpyirt.experimental` only after the samplers pass the checks of
   item 9 and an external reference (V95) in CI. Why it is worth having: (a) full posterior
   uncertainty for the persons and the items together, which MAP (§4.7) and plausible values on a
   fixed item calibration do not give; (b) the conditional draws are elementwise or per item, so
   they vectorize over persons, items and chains and suit accelerators; (c) the augmentation
   schemes extend to models whose marginal likelihood is costly (many factors, as MH-RM does).
2. **Models, in order.**
   - **Stage A — probit 2PL** (normal ogive, slope–intercept, one factor, one group):
     $P(y_{ij}=1\mid\theta_i)=\Phi(a_j\theta_i+d_j)$, with Albert's (1992) augmentation
     $Z_{ij}\sim N(a_j\theta_i+d_j,1)$, $y_{ij}=\mathbf 1\{Z_{ij}>0\}$. Every full conditional is
     standard. This is the prototype: the sampler, the mixing devices of item 5, the diagnostics and
     the validation are built and checked here first.
   - **Stage B — logistic 2PL / Rasch**, the models of `TwoPL` / `Rasch`, with Pólya–Gamma
     augmentation (Polson, Scott & Windle, 2013): given $\omega_{ij}\sim\mathrm{PG}(1,\eta_{ij})$,
     $\eta_{ij}=a_j\theta_i+d_j$, the likelihood is Gaussian in $\eta_{ij}$ with
     $\kappa_{ij}=y_{ij}-\tfrac12$, so the person and item conditionals are again normal. PG(1, c)
     draws use Devroye's alternating-series rejection sampler as in Polson et al. (acceptance above
     0.999), written with `lax.while_loop`; no truncated-series approximation. The 2PL is
     implemented (`gibbs_logistic_2pl`, 2026-12-03; item 10), and so is Rasch
     (`gibbs_logistic_rasch`, 2026-12-04; item 11).
   - **Stage C** — several factors ($\boldsymbol\theta_i\sim N(\mathbf 0,\boldsymbol\Sigma)$,
     confirmatory patterns; correlations by an LKJ prior with a Metropolis step), several groups,
     3PL (Béguin & Glas, 2001: a latent indicator of guessing makes $g_j$ Beta-conjugate) and the
     graded model (Albert & Chib, 1993, with the thresholds drawn jointly by Cowles', 1996,
     Metropolis step, since Gibbs on the thresholds hardly moves). Planned in item 12; several
     groups (item 13), the graded model (item 14) and the 3PL (item 15) are implemented.
3. **Priors and identification (stage A).** $\theta_i\sim N(0,1)$ fixes the location and scale.
   $a_j\sim N(\mu_a,\sigma_a^2)$ truncated to $a_j>0$ (defaults $\mu_a=1$, $\sigma_a=1$) removes the
   reflection $(\theta,a)\to(-\theta,-a)$; $d_j\sim N(\mu_d,\sigma_d^2)$ (defaults $0$, $2$),
   independent. These are the sampler's own prior classes for now; reusing `priors.py` is part of
   leaving `experimental`.
4. **Full conditionals of one sweep (stage A).** With $m_{ij}=1$ for an observed response and $0$
   for a missing one (missing responses drop out of every sum; their $Z_{ij}$ are drawn and
   ignored, so no shape depends on the pattern):
   1. $Z_{ij}\mid\cdot\sim N(\eta_{ij},1)$ truncated to $(0,\infty)$ if $y_{ij}=1$ and to
      $(-\infty,0)$ if $y_{ij}=0$.
   2. $\theta_i\mid\cdot\sim N\!\big(v_i\sum_j m_{ij}a_j(Z_{ij}-d_j),\,v_i\big)$,
      $v_i=(1+\sum_j m_{ij}a_j^2)^{-1}$.
   3. $(a_j,d_j)\mid\cdot$: the Bayesian regression of $Z_{\cdot j}$ on $(\theta_i,1)$ over the
      observed persons gives the bivariate normal $N(\mathbf b_j,\mathbf V_j)$ with
      $\mathbf V_j^{-1}=\boldsymbol\Lambda_0+\sum_i m_{ij}\mathbf x_i\mathbf x_i^\top$,
      $\mathbf b_j=\mathbf V_j(\boldsymbol\Lambda_0\boldsymbol\beta_0+\sum_i m_{ij}\mathbf x_iZ_{ij})$,
      $\mathbf x_i=(\theta_i,1)^\top$; truncated to $a_j>0$. $a_j$ is drawn from its marginal
      truncated normal and then $d_j\mid a_j$ from the conditional normal, which is an exact draw
      of the pair (one block, not two Gibbs steps).
   4. The mixing moves of item 5.

   **Truncated normals.** `jax.random.truncated_normal` maps a uniform through $\Phi$ and loses
   all precision in the far tail. The sampler draws $X\sim N(0,1)\mid X>l$ by inversion on the side
   that keeps precision: $X=\Phi^{-1}(\Phi(l)+U\Phi(-l))$ for $l<0$ and
   $X=-\Phi^{-1}(U\Phi(-l))$ for $l\ge0$, with $U\sim\mathrm{U}(0,1)$; both are accurate in float64
   up to $|l|\approx37$, and $l$ is clipped there (a probit linear predictor beyond 37 has
   probability $1-10^{-300}$).
5. **Mixing (decision, 2026-12-03).** The plain sweep of item 4 mixes slowly for two reasons.
   (i) The likelihood depends on $(\theta,a,d)$ only through $a_j\theta_i+d_j$, so the location and
   scale of $\boldsymbol\theta$ trade off against $(\mathbf a,\mathbf d)$ and are pinned only by the
   prior $\theta_i\sim N(0,1)$: the sweep moves along that ridge by small steps (autocorrelations of
   the slopes near 1 for long tests). (ii) Given $Z$, the parameters are almost determined
   (high-information augmentation; van Dyk & Meng, 2001). The sampler therefore adds moves that
   leave the posterior invariant and travel along the ridge in one step:
   - **Group moves along the ridge** (parameter expansion; Liu & Wu, 1999; Liu & Sabatti, 2000).
     The transformations
     $$T_{\mu,s}:\ \theta_i\mapsto(\theta_i-\mu)/s,\quad a_j\mapsto a_js,\quad d_j\mapsto d_j+a_j\mu$$
     keep every $a_j\theta_i+d_j$, hence $Z$ and the likelihood, unchanged and keep $a_j>0$. By
     Liu & Sabatti (2000), drawing $g$ from $\pi(g)\propto p(T_g x)\,|J_g|\,H(dg)$ ($H$ the Haar
     measure) and moving to $T_gx$ leaves $p$ invariant. Two one-parameter subgroups are used,
     both abelian, so left and right Haar measures agree:
     - *Location* ($s=1$; $J=1$, $H=d\mu$):
       $\pi(\mu)\propto\prod_i\phi(\theta_i-\mu)\prod_j\phi\big((d_j+a_j\mu-\mu_d)/\sigma_d\big)$ is
       normal with precision $N+\sum_ja_j^2/\sigma_d^2$ and mean
       $\big(\sum_i\theta_i-\sum_ja_j(d_j-\mu_d)/\sigma_d^2\big)/\text{precision}$: an exact draw.
     - *Scale* ($\mu=0$; $|J|=s^{J-N}$, $H=ds/s$):
       $\pi(s)\propto s^{J-N-1}\exp\!\big(-\tfrac{S}{2s^2}\big)\prod_j\pi_a(a_js)$ with
       $S=\sum_i\theta_i^2$. Without the slope prior, $w=s^{-2}$ is
       $\mathrm{Gamma}\big((N-J)/2,\ S/2\big)$; that is the proposal of an independence Metropolis
       step whose acceptance ratio is the slope-prior ratio
       $\prod_j\pi_a(a_js')/\pi_a(a_js)$, close to 1 unless the slope prior is tight. The move
       needs $N>J$.
     The moves cost $O(N+J)$ (the likelihood cancels), so they are almost free next to the sweep.
   - **Partially collapsed item step** (van Dyk & Park, 2008), the default
     (`item_step="collapsed"`). Each $(a_j,d_j)$ is drawn from $p(a_j,d_j\mid\boldsymbol\theta,
     \mathbf y)$ with $Z$ integrated out, which removes cause (ii). The composite kernel is valid:
     "draw $Z$, draw $\boldsymbol\theta\mid Z$, discard $Z$" and "draw the items given
     $\boldsymbol\theta$ from the $Z$-marginal" each leave $p(\boldsymbol\theta,\mathbf a,\mathbf d
     \mid\mathbf y)$ invariant. The draw is an independence Metropolis step per item with the
     Laplace proposal $N(\hat{\mathbf b}_j,(-\nabla^2\ell_j)^{-1})$, $\ell_j=\sum_i m_{ij}
     \log\Phi(s_{ij}\eta_{ij})+\log\pi(a_j,d_j)$, $s_{ij}=2y_{ij}-1$; $\hat{\mathbf b}_j$ comes
     from 8 Newton steps (capped at length 1) started at the prior mean, never at the current
     value, so the proposal depends on $(\boldsymbol\theta,\mathbf y)$ only, as an independence
     proposal must. $\ell_j$ is concave (probit regression with a normal prior), and derivatives
     use $\lambda=s\phi(\eta)/\Phi(s\eta)$ on the log scale: $\partial_\eta=\lambda$,
     $\partial^2_\eta=-\lambda(\lambda+\eta)$. Proposals with $a_j\le0$ are rejected. Since
     2026-12-15 the proposal is a defensive mixture of this normal with a $t_4$ (item 24).
     `item_step="augmented"` keeps the exact draw of item 4.3.

     **Measured (2026-12-03, `studies/gibbs_mixing.py` with its defaults: $N=2000$, $J=10$,
     slopes 0.6–1.8, 4 chains × 2,000 draws after 1,000 warm-up sweeps, CPU, timed on a compiled
     run).** Smallest bulk ESS of the slopes / intercepts, largest $\hat R$, smallest ESS per
     second:

     | item step | location | scale | ESS $a$ | ESS $d$ | $\hat R$ | s | ESS/s |
     |---|---|---|---|---|---|---|---|
     | augmented | – | – | 54 | 51 | 1.067 | 14.2 | 3.6 |
     | augmented | ✓ | – | 53 | 54 | 1.068 | 13.9 | 3.8 |
     | augmented | – | ✓ | 56 | 51 | 1.065 | 14.0 | 3.7 |
     | augmented | ✓ | ✓ | 55 | 54 | 1.064 | 14.0 | 3.9 |
     | asis | – | – | 48 | 45 | 1.085 | 16.1 | 2.8 |
     | asis | ✓ | ✓ | 49 | 48 | 1.066 | 15.6 | 3.1 |
     | collapsed | – | – | 7 | 5 | 2.315 | 45.9 | 0.1 |
     | collapsed | ✓ | ✓ | 1,005 | 1,267 | 1.003 | 46.0 | 21.8 |

     With the augmented sweep the worst items (slopes near 1.7) stay near ESS 55 whatever the
     moves: cause (ii) dominates there (the location move does raise the median ESS of the
     intercepts about threefold). The collapsed item step *without* the group moves is far worse:
     once (ii) is gone the ridge (i) sets the pace, and an item draw given $\boldsymbol\theta$
     cannot move along it. Together they give about 20 times the ESS per draw and 6 times the
     ESS per second of the plain sweep (a sweep costs 3.2 times as much because of the Newton steps;
     item acceptance 0.98, scale acceptance 0.97). The two devices are complementary, so both are
     on by default.
   - **Interweaving (ASIS; Yu & Meng, 2011)**, `item_step="asis"` (implemented 2026-12-03). After
     the augmented item draw (sufficient augmentation $Z$), the items are drawn again given the
     ancillary augmentation $\varepsilon_{ij}=Z_{ij}-a_j\theta_i-d_j$, which is $N(0,1)$ whatever
     the item parameters. Given $\varepsilon$ and $\boldsymbol\theta$,
     $p(a_j,d_j\mid\varepsilon,\boldsymbol\theta,\mathbf y)\propto\pi(a_j,d_j)\prod_i
     \mathbf 1\{s_{ij}(a_j\theta_i+d_j+\varepsilon_{ij})>0\}$, the prior restricted to a convex
     polygon that contains the current value; one Gibbs pass draws $a_j\mid d_j$ and $d_j\mid a_j$
     from the prior truncated to the feasible interval (two-sided truncated normals by inversion on
     the precise side). Updating $(a_j,d_j)$ with $\varepsilon$ fixed leaves the joint posterior
     invariant because $(Z,\varepsilon)$ is a bijection given the items and $p(\varepsilon\mid
     a,d)$ does not depend on them; the joint-distribution test passes with and without the moves.
     **Expected limit, confirmed:** the polygon's width is set by the smallest margins
     $|a_j\theta_i+d_j+\varepsilon_{ij}|$ over the $N$ observed persons, $O(1/N)$, while the
     posterior's width is $O(1/\sqrt N)$, so the ancillary step moves less as $N$ grows. Measured
     with `studies/gibbs_mixing.py` (smallest ESS of the slopes; with both moves):

     | $N$ | augmented | asis | collapsed | ESS/s augmented / asis / collapsed |
     |---|---|---|---|---|
     | 50 | 221 | 518 | 1,359 | 176 / **382** / 302 |
     | 200 | 119 | 220 | 1,588 | 49 / 79 / **163** |
     | 2,000 | 55 | 49 | 1,005 | 3.9 / 3.1 / **21.8** |

     ASIS doubles the ESS of the slopes for small $N$ and is the fastest per second at $N=50$
     (a sweep costs about the same as the augmented one, a third of the collapsed one), but it is
     no help for large $N$. The default stays `"collapsed"`. The interweaving of the persons with
     the items along the location/scale ridge is what the group moves already do (Yu & Meng, 2011,
     relate ASIS with a group-generated ancillary augmentation to PX-DA and Liu & Sabatti's moves).
   - **HMC for the item block** (decision, 2026-12-04), `item_step="hmc"`, as a comparison. The
     persons keep their conjugate draw; each item pair is then updated by one Hamiltonian Monte
     Carlo transition (Neal, 2011) on the same conditional as the collapsed step. Only for the
     one-group, one-factor 2PL (`gibbs_probit_2pl`, `gibbs_logistic_2pl`); `group=` and `factors=`
     with `item_step="hmc"` raise `SpecificationError`.
     - *Target.* $p(a_j,d_j\mid\boldsymbol\theta,\mathbf y)\propto\exp\ell_j(a_j,d_j)$ with the
       augmentation ($Z$ or $\omega$) integrated out: $\ell_j=\sum_im_{ij}\log F(s_{ij}\eta_{ij})
       +\log\pi(a_j,d_j)$, $F=\Phi$ or the logistic function, the function the collapsed step
       already evaluates. As there, the kernel is valid because "draw the augmentation and
       $\boldsymbol\theta$, discard the augmentation" and "update the items from the
       augmentation-marginal given $\boldsymbol\theta$" each leave the posterior invariant.
     - *Transform.* HMC runs on $x_j=(u_j,d_j)$ with $u_j=\log a_j$, so the truncation $a_j>0$
       disappears; the target is $\ell_j(e^{u_j},d_j)+u_j$, the last term the log-Jacobian
       (the normalizing constant of the truncated slope prior does not depend on the parameters).
       Gradients come from autodiff of $\ell_j$ (`jax.grad` of $\sum_j$; the items are
       independent given $\boldsymbol\theta$, so one backward pass gives all $J$ gradients).
     - *Variant: static HMC, not NUTS.* Each item's target is two-dimensional and nearly Gaussian
       ($\ell_j$ is concave in $(a_j,d_j)$), so the trajectory length that decorrelates is known in
       advance: a quarter period, $\pi/2$ in whitened units. NUTS (Hoffman & Gelman, 2014) would
       spend its tree doubling on finding that length, and under `vmap` every item would wait for
       the deepest tree. The number of leapfrog steps is $L_j=\mathrm{clip}(\mathrm{round}(
       (\pi/2)/\epsilon_j),1,32)$, and each sweep jitters the step size by a factor
       $\mathrm U(0.9,1.1)$ drawn independently of the state, which breaks exact periodicities
       (Neal, 2011). One HMC transition per item per sweep, the items in lockstep
       (a `while_loop` up to $\max_jL_j$, items past their $L_j$ frozen by a mask); a non-finite
       energy rejects. This is written in JAX inside flexpyirt (BlackJAX and NumPyro are not
       runtime dependencies).
     - *Metric.* The kinetic energy uses a dense $2\times2$ metric per item, applied by
       whitening: $x_j=\mathbf L_jz_j$ with $\mathbf L_j\mathbf L_j^\top$ the inverse metric and
       momentum $N(0,\mathbf I)$. The step targets the *conditional* given $\boldsymbol\theta$,
       whereas the sample covariance of warm-up draws (Stan's choice; Betancourt, 2017) estimates
       the *marginal* posterior, which is wider along the location/scale ridge by an amount that
       depends on the moves. So the inverse metric is adapted from curvature instead: the mean
       over the slow window of $\mathbf P_j=\mathbf D_j(-\nabla^2\ell_j)\mathbf D_j$,
       $\mathbf D_j=\mathrm{diag}(a_j,1)$, at the current state (the Hessian in $(a,d)$ of the
       collapsed step, mapped to $(u,d)$ without the first-derivative term, so it is always
       positive definite), inverted.
     - *Adaptation, warm-up only.* Per item and per chain. Sweeps $[0,0.75W)$ ($W$ = `n_warmup`)
       whiten with $\mathbf P_j$ at the current state, recomputed every sweep; sweeps
       $[0.15W,0.75W)$ also accumulate it. At $0.75W$ the metric is fixed to the inverse of the
       accumulated mean, and dual averaging restarts. Throughout, the step size follows the dual
       averaging of Hoffman & Gelman (2014, Algorithm 5; target acceptance $\delta=0.8$,
       $\gamma=0.05$, $t_0=10$, $\kappa=0.75$, $\mu=\log(10\epsilon_0)$, $\epsilon_0=1$), on the
       acceptance probability $\min(1,e^{-\Delta H})$ (0 for a non-finite energy). After warm-up
       the step size is fixed to the averaged iterate $\exp\bar x$ and the metric to the
       accumulated one. **Adaptation must stop after warm-up**: a kernel whose step size or
       metric depends on the chain's history is not Markov, and need not leave the posterior
       invariant (in particular the per-sweep curvature metric of the warm-up depends on the
       current $(a_j,d_j)$ and is not a valid fixed metric). Only post-warm-up draws are kept, so
       the kept chain is a valid MCMC with fixed tuning. `GibbsResult.settings` reports the
       adapted step sizes (`hmc_step_size`, chains × items) and leapfrog steps
       (`hmc_leapfrog_steps`). Because adaptation needs a warm-up, `item_step="hmc"` requires
       `n_warmup >= 20`.
     - *Group moves.* As with the collapsed step: the item update given $\boldsymbol\theta$, then
       the location and scale moves. The moves change $(a_j,d_j)$ between HMC transitions, which is
       allowed (they leave the posterior invariant on their own); the tuning does not depend on them
       after warm-up.
     - *Expectation.* HMC targets the same conditional as the collapsed step, which is nearly
       Gaussian and which the Laplace independence proposal already draws with acceptance
       about 0.98. So HMC cannot mix better than the collapsed step per sweep: the ridge (i) is in
       $(\boldsymbol\theta,\mathbf a,\mathbf d)$ jointly and no update of the items given
       $\boldsymbol\theta$ crosses it. Without the group moves HMC should be as slow as the
       collapsed step without them; any ESS gain must come from the moves.
     - *Validation.* Joint-distribution test with fixed (post-adaptation-style) step size and
       metric, both links, with and without both moves (2026-12-04: largest $|z|$ 1.8); dropping
       the log-Jacobian fails it ($z=-104$ for the mean of $a$); posterior means and SDs agree
       with the collapsed step within 4 MCSE of the difference. Existing item steps give
       bit-identical draws for every link, item step and move set (the HMC sweep is a separate
       function in `_gibbs_hmc.py`).

     **Measured (2026-12-04, `studies/gibbs_mixing.py --item-steps collapsed,hmc`, defaults
     otherwise: $J=10$, 4 chains × 2,000 draws after 1,000 warm-up sweeps, CPU).** Timings on
     this shared VM vary by about ±20% from run to run, and these ran while other sessions'
     jobs held the load average at about 8 (probit $N=2000$), 17–23 (logit $N=2000$) and 9–17
     ($N=200$); ESS per draw does not depend on the load, seconds do. The logit $N=2000$
     seconds are not comparable between rows (the same HMC kernel took 274 s without the moves
     and 427 s with them).

     | link | $N$ | item step | location | scale | ESS $a$ | ESS $d$ | $\hat R$ | s | ESS/s |
     |---|---|---|---|---|---|---|---|---|---|
     | probit | 2,000 | collapsed | – | – | 7 | 5 | 2.315 | 52.0 | 0.1 |
     | probit | 2,000 | collapsed | ✓ | ✓ | 1,005 | 1,267 | 1.003 | 59.7 | 16.8 |
     | probit | 2,000 | hmc | – | – | 959 | 761 | 1.011 | 32.8 | 23.2 |
     | probit | 2,000 | hmc | ✓ | ✓ | 1,018 | 1,451 | 1.004 | 33.7 | 30.2 |
     | logit | 2,000 | collapsed | – | – | 1,479 | 1,018 | 1.007 | 256.7 | 4.0 |
     | logit | 2,000 | collapsed | ✓ | ✓ | 1,618 | 2,246 | 1.002 | 228.8 | 7.1 |
     | logit | 2,000 | hmc | – | – | 1,516 | 1,175 | 1.006 | 274.2 | 4.3 |
     | logit | 2,000 | hmc | ✓ | ✓ | 1,628 | 2,247 | 1.005 | 426.9 | 3.8 |
     | probit | 200 | collapsed | – | – | 1,278 | 445 | 1.012 | 18.5 | 24.0 |
     | probit | 200 | collapsed | ✓ | ✓ | 1,588 | 3,281 | 1.005 | 19.1 | 83.2 |
     | probit | 200 | hmc | – | – | 1,612 | 461 | 1.010 | 10.2 | 45.2 |
     | probit | 200 | hmc | ✓ | ✓ | 1,668 | 4,408 | 1.004 | 10.7 | 155.8 |
     | logit | 200 | collapsed | – | – | 2,180 | 975 | 1.005 | 40.1 | 24.3 |
     | logit | 200 | collapsed | ✓ | ✓ | 2,262 | 4,453 | 1.002 | 43.8 | 51.6 |
     | logit | 200 | hmc | – | – | 3,006 | 1,382 | 1.003 | 39.4 | 35.1 |
     | logit | 200 | hmc | ✓ | ✓ | 2,860 | 5,277 | 1.001 | 34.5 | 82.8 |

     Adapted tuning: step sizes about 0.9–1.0 in whitened units, 1–2 leapfrog steps per item,
     item acceptance 0.88. **The expectation above was wrong for the probit at $N=2000$:**
     without the group moves HMC reaches ESS 959 where the collapsed step is stuck at 7. Storing
     $\boldsymbol\theta$ shows that HMC moves along the ridge itself (bulk ESS of
     $\bar\theta$ 90 and of $\mathrm{sd}(\theta)$ 298 against 5 and 6; the collapsed chains
     disagree, chain means of $\bar\theta$ from $-0.25$ to $0.00$). Longer trajectories help
     (one leapfrog step, about 1.0 rad: ESS $a$ 546; 1.8 rad: 827; 2.4 rad: 1,029), which
     points to the anti-correlated proposal of a trajectory past a quarter period
     (overrelaxation; Neal, 1998), but even one step (positively correlated) is far
     better than the collapsed step, so that is not the whole explanation; it is not resolved
     here. For the logit, and for $N=200$, the collapsed step without moves is not stuck and
     the two steps are within the run-to-run spread. With both moves (the default) the two have
     about the same ESS per draw; HMC is cheaper per sweep for the probit (1–2 gradient
     evaluations against 8 Newton steps), so it has about 1.8 times the ESS per second at both
     $N$ for the probit. For the logit the sweep is dominated by the Pólya–Gamma draws and the
     timings above are inconclusive.

     **Verdict.** HMC is a valid alternative but not a replacement: with the default moves it
     gives the same ESS per draw as `"collapsed"`, and a gain in ESS per second only for the
     probit, where the item step is a large part of the sweep. The default stays
     `"collapsed"`; `"hmc"` is kept as an experimental option because it needs no Laplace
     approximation (so it extends to item models whose conditional is far from Gaussian) and
     because it is more robust without the moves. Why the collapsed probit step without the
     moves is stuck at $N=2000$ is left open.

   The gain is measured, not assumed: `studies/gibbs_mixing.py` reports bulk and tail ESS per
   second and per sweep of the slopes, intercepts and $\theta$ with and without each move. Every
   variant must pass the joint-distribution test of item 9 before its benchmark counts.
6. **JAX implementation.** One sweep is a pure function `(key, state, data, prior) -> state` with
   `state = (theta, a, d)` ($Z$ is drawn first in each sweep and is not carried). Warm-up and
   sampling are two `lax.scan`s; chains are `vmap`ped over split keys and dispersed starting values
   ($d_j$ from the observed proportions, $a_j=1$, $\theta_i=0$, each jittered per chain). The scan
   emits $(\mathbf a,\mathbf d)$ every `thin` sweeps; for $\boldsymbol\theta$ ($N\times$draws per
   chain) the carry keeps Welford running means and variances, and full draws only with
   `store_theta=True`. The data are the response matrix with missing entries masked, shapes fixed.
   A fit is a deterministic function of the data, the settings and the key on one platform.
7. **Result (`GibbsResult`).** Draws `a`, `d` of shape (chains, draws, items), posterior means
   and SDs of $\theta$, optional $\theta$ draws, acceptance rates of the scale move and the
   collapsed item step, the settings
   and the key. `summary()` gives a DataFrame per parameter with the mean, SD, 2.5/50/97.5%
   quantiles, MCSE of the mean, rank-normalized split-$\hat R$ and bulk/tail ESS.
   **ArviZ (decision, 2026-12-04).** `GibbsResult.to_inference_data()` converts the draws to ArviZ.
   - *Dependency.* ArviZ is the optional extra `flexpyirt[arviz]` (`arviz>=0.20`), next to
     `polars` and `plot`, and is in the `dev` group so that CI runs the tests; with uv,
     `uv add "flexpyirt[arviz]"`. It is imported inside the method only, so `import flexpyirt`
     never needs it; without it the method raises `MissingDependencyError` (the pattern of
     `flexpyirt.plotting`), naming the extra.
   - *Container.* ArviZ 1.0 replaced `az.InferenceData` by `xarray.DataTree` with the same groups.
     The method builds one `xarray.Dataset` per group itself (xarray comes with every ArviZ) and
     returns `az.InferenceData(...)` under ArviZ 0.x and `xarray.DataTree.from_dict(...)` under 1.x,
     so the only version-dependent line is the wrapping; `az.from_dict` is not used because its
     signature changed between the two. The name follows ArviZ's "InferenceData schema", which 1.x
     keeps.
   - *`posterior`*, every variable with leading dims `("chain", "draw")` (coords `0..`):
     `a` `("item",)`, or `("item", "factor")` with factors (omitted for the Rasch model, whose
     slopes are fixed at 1); `d` `("item",)`, or `("item", "threshold")` for the graded model;
     `g` `("item",)` for the 3PL (also with factors, §43.18); `latent_sd` `()` for the Rasch
     model; `group_mean`, `group_sd` `("group",)`, or `("group", "factor")` with factors;
     `factor_correlation` `("factor", "factor_other")`, or `("group", "factor", "factor_other")`
     with correlated factors and groups (§43.19); the exploratory model's `loadings`
     `("item", "factor")` and `communality` `("item",)` (§43.17); `theta` `("person",)` or `("person", "factor")`, only when it
     was stored (`store_theta=True`; $\theta$'s pooled means and SDs stay on the result, they are
     not draws). Coords: `item` the item names, `factor` and `factor_other` the factor names,
     `group` the group labels as strings (reference first, as in `summary()`), `threshold`
     `1..max K - 1` (mirt's `d1`, `d2`, ...), `person` `0..N-1` (rows of the response matrix).
     The conversion is driven by one table from field name to its possible trailing dims, one per
     number of axes (the matching one is used), so a new field of `GibbsResult` is one line; the
     exploratory model, factors with guessing and correlated factors with groups, which landed
     after this decision, needed only the `loadings`, `communality` and grouped
     `factor_correlation` entries.
   - *Padding and fixed values.* Thresholds beyond an item's last one are NaN, as in the result:
     they do not exist, and NaN keeps the rectangular `("item", "threshold")` variable (separate
     ragged variables `d1`, `d2`, ... would break per-item indexing), while ArviZ's summaries give
     NaN rows for them that a user drops with `dropna()`. Values fixed by the model are kept as
     their value, not NaN: slopes fixed at 0 by the confirmatory pattern and the reference group's
     mean 0 and SD 1, so that `a`·`theta` and the group parameters can be used as arrays; their
     $\hat R$ in ArviZ is NaN. The pattern and the categories are in `constant_data`:
     `slope_mask` `("item", "factor")` (bool) and `n_categories` `("item",)`.
   - *`sample_stats`.* Only per-chain values are stored (no per-draw statistic exists), so its
     variables have dims `("chain",)`, not `("chain", "draw")`: `scale_acceptance`,
     `item_acceptance`, and when present `group_sd_acceptance` and `correlation_acceptance`;
     with `item_step="hmc"` also `hmc_step_size` and `hmc_leapfrog_steps` `("chain", "item")`.
     ArviZ only reads named per-draw variables (`diverging`, `energy`) from this group, so the
     others do no harm.
   - *`attrs`* (of every group): `created_at` (UTC, ISO 8601), `inference_library`
     `"flexpyirt"`, `inference_library_version`, the scalar settings (`model`, `link`,
     `n_warmup`, `n_draws`, `thin`, `item_step`, `location_move`, `scale_move`, `n_groups`,
     `n_factors`, `correlated`, `guessing_step` when present; booleans as 0/1, as netCDF has no
     boolean attributes) and the priors as `prior_<field>` (`prior_slope_mean`, ...). The key is
     not stored (the result does not keep it).
   - *Checks.* The tests compare the round trip with the result's arrays for each variant and
     `az.rhat`, `az.ess` and `az.summary` with the diagnostics of item 8 (relative 1e-6); they are
     skipped without ArviZ (`pytest.importorskip`). Two differences in ArviZ's tail ESS, found
     here, are not bugs of either side: (a) ArviZ 1.x takes the tail quantiles from
     `rcParams["stats.ci_prob"]` (default 0.89, so the 11% and 89% quantiles), where Vehtari et al.
     (2021), R `posterior` 1.8, ArviZ 0.x and `summary()` use 5% and 95%; with `stats.ci_prob`
     0.95 (or `az.ess(..., method="tail", prob=(0.05, 0.95))`) they agree. (b) For the upper
     quantile ArviZ counts $x\le q$ and `posterior` (and item 8) $x\ge q$, which differ when
     draws repeat, i.e. after a rejected Metropolis step (the collapsed and HMC item steps, the
     scale move); the agreement test therefore uses a run without Metropolis steps on the items.
     Item 8 keeps `posterior`'s convention, the external reference.
8. **Diagnostics.** Rank-normalized split-$\hat R$ (the larger of the bulk and folded values) and
   bulk / tail ESS of Vehtari, Gelman, Simpson, Carpenter & Bürkner (2021), the ESS from
   autocorrelations by FFT with Geyer's (1992) initial monotone sequence, in NumPy outside jit.
   R reference: the `posterior` package (`rhat`, `ess_bulk`, `ess_tail`) on fixed arrays.
9. **Validation (V95).** There is no MCMC in mirt, so correctness is shown in three ways.
   - **Joint-distribution test** (Geweke, 2004, "getting it right"): alternate a draw of $\mathbf y$
     from the model given the parameters with one sweep given $\mathbf y$; the parameters must then
     be distributed as the prior. Means and variances of $a_1$, $d_1$ and $\theta_1$ are compared
     with the prior's within 4 Monte Carlo standard errors (from the ESS), and a Kolmogorov–Smirnov
     test on thinned draws. This catches a wrong conditional or a wrong Jacobian in a group move,
     which a recovery study does not. It runs for the plain sweep and for each mixing move.
   - **External posterior.** Stage A against `MCMCpack::MCMCirt1d` (Albert's sampler; its
     $z=-\alpha_j+\beta_j\theta_i+e$ maps to $a_j=\beta_j$, $d_j=-\alpha_j$, and its prior
     $N_2((0,1),\operatorname{diag}(4,1))$ is ours without the truncation $a_j>0$, which the data
     keep far away: smallest slope draw 0.27). 4 chains of 200,000 iterations in R against 4 × 5,000
     draws here: posterior means and SDs of every item within 4 MCSE of the difference, of every
     person within 4.5 (2026-12-03: largest 2.0 for items, 3.0 for 500 persons; mean $|z|$ 0.8, as
     for a standard normal). Stage B: Rasch against NUTS in NumPyro (V95g, item 11); the
     logistic 2PL against NUTS in NumPyro (V95i, item 10). The diagnostics of
     item 8 equal R `posterior` on fixed arrays (V95b).
   - **Recovery and sanity**: simulated data recover the generating parameters, and for large $N$
     the posterior means of the logistic model approach the MML estimates of `fit()` (item 20:
     means and SDs against the estimates and SEs of `fit()` for each model `fit()` has).
10. **Stage B: logistic 2PL (implemented 2026-12-03).** `gibbs_logistic_2pl(responses, *, key,
    ..., item_step="collapsed" | "augmented")` takes the arguments of `gibbs_probit_2pl` (no
    `"asis"`, see below) and returns a `GibbsResult` with `settings["link"] == "logit"`; the priors
    and identification are those of item 3 on the logit scale.
    - **One kernel for both links.** Both augmentations make the likelihood of $\eta_{ij}$ Gaussian
      with a weight $w_{ij}$ and a pseudo-response $u_{ij}$: probit $w=1$, $wu=Z$; logit
      $w=\omega_{ij}\sim\mathrm{PG}(1,\eta_{ij})$, $wu=\kappa_{ij}=y_{ij}-\tfrac12$. With
      $m_{ij}$ in every sum, $\theta_i\mid\cdot\sim N\big(v_i\sum_jm_{ij}a_j(\kappa_{ij}-
      \omega_{ij}d_j),v_i\big)$, $v_i=(1+\sum_jm_{ij}\omega_{ij}a_j^2)^{-1}$, and the item block is
      the weighted regression of item 4.3 with $\mathbf V_j^{-1}=\boldsymbol\Lambda_0+\sum_im_{ij}
      \omega_{ij}\mathbf x_i\mathbf x_i^\top$, $\mathbf b_j=\mathbf V_j(\boldsymbol\Lambda_0
      \boldsymbol\beta_0+\sum_im_{ij}\kappa_{ij}\mathbf x_i)$. The probit sampler is the case
      $w=1$; one sweep function serves both, switched by a static flag.
    - **Mixing devices.** The group moves of item 5 touch only the prior terms (the likelihood
      cancels), so they carry over unchanged. The collapsed item step uses the logistic
      log-likelihood $\ell_j=\sum_im_{ij}\log\sigma(s_{ij}\eta_{ij})+\log\pi(a_j,d_j)$ (concave),
      with $\partial_\eta=y-\sigma(\eta)$ and $\partial^2_\eta=-\sigma(\eta)(1-\sigma(\eta))$; the
      rest (Newton from the prior mean, independence Metropolis) is as in item 5. ASIS is not
      offered: $\omega$ has no ancillary counterpart that keeps the item update simple (the
      ancillary residual of the probit model has no analogue in the PG representation).
    - **PG(1, c) sampler** (`experimental/_polya_gamma.py`). Devroye's sampler as in BayesLogit
      (`draw_like_devroye`, `rtigauss`, `mass_texpon`, `a(n, x)`, $t=0.64$): with $z=|c|/2$,
      propose $X$ from the exponential tail on $(t,\infty)$ (probability `mass_texpon`) or from
      $\mathrm{IG}(1/z,1)$ truncated to $(0,t)$, accept by the alternating series, return $X/4$.
      A per-element loop is a poor fit for `vmap` (nested `while_loop`s run every branch until the
      slowest lane finishes), so the sampler is **one `lax.while_loop` over arrays with a phase per
      element** (propose / truncated-IG / series test / done). An iteration draws one block of
      uniforms for all elements; a proposing element picks the exponential tail or the truncated
      IG; the truncated IG makes 4 attempts at once and takes the first accepted one (selected by
      a mask, `ok & (cumsum(ok) == 1)`, cheaper than `argmax` and a gather); the series test
      evaluates 6 terms at once and stops at the first that decides. An element whose truncated-IG
      attempts all fail **stays in the truncated-IG phase**: the first version went back to the
      choice between the two proposals, which reweights the mixture toward the exponential tail and
      gave biased draws ($z=8.6$ for the mean at $c=2.5$); BayesLogit loops inside `rtigauss`.
      Two or three iterations finish all elements; 20,000 draws take 17 ms on 2 CPU cores
      (97 ms with nested loops under `vmap`).
    - **Validation.** The PG draws match BayesLogit 2.4 `rpg` (V95d: empirical CDFs at 11 quantiles
      of $10^6$ reference draws for $c\in\{0,0.5,1.5,3,6,15\}$, $|z|<4$; largest 2.8), the exact
      mean, variance and Laplace transform $E e^{-s\omega}=\cosh(c/2)/\cosh\sqrt{c^2/4+s/2}$
      within 4.5 MCSE for $c$ from 0 to 40. The joint-distribution test (item 9) passes for the
      plain logistic sweep and for the collapsed step with both moves; simulated data are recovered,
      and the two item steps agree on the posterior means. Posterior against NUTS in NumPyro
      (V95i, 2026-12-04; why NumPyro and not R: item 11): the same model and priors, 500 persons,
      8 items with generating slopes 0.8 to 2.5, 5% missing; NUTS with 4 chains of 25,000 draws
      (no divergences, largest $\hat R$ 1.0002, smallest bulk ESS 52,000; smallest slope draw
      0.04, so both samplers meet the truncation at 0) against 4 × 5,000 Gibbs draws (collapsed,
      both moves). Means and SDs of every $a_j$ and $d_j$ within 4 MCSE of the difference (largest
      2.4), every person within 4.5 (largest 3.5), mean squared $z$ of the persons 1.09.
    - **Measured** (`studies/gibbs_mixing.py --link logit`, the probit settings of item 5 with
      the generating slopes and intercepts times 1.7):

      Measured 2026-12-04 with $J=10$, 4 chains × 2,000 draws after 1,000 warm-up sweeps, timed on
      a compiled run, on the CPU of a Linux host (Intel Xeon 2.80 GHz, 16 vCPUs), not the machine
      of the probit table, so the seconds compare only within this table. The host is a shared VM:
      repeated runs of the same variant varied by about ±20% in seconds (ESS and $\hat R$ are fixed
      by the seed). Smallest bulk ESS of the
      slopes / intercepts, largest $\hat R$, smallest ESS per second; $N=2000$:

      | item step | location | scale | ESS $a$ | ESS $d$ | $\hat R$ | s | ESS/s |
      |---|---|---|---|---|---|---|---|
      | augmented | – | – | 242 | 243 | 1.020 | 216.8 | 1.1 |
      | augmented | ✓ | – | 244 | 269 | 1.021 | 226.1 | 1.1 |
      | augmented | – | ✓ | 254 | 244 | 1.020 | 266.1 | 0.9 |
      | augmented | ✓ | ✓ | 252 | 268 | 1.019 | 241.2 | 1.0 |
      | collapsed | – | – | 1,479 | 1,018 | 1.007 | 246.3 | 4.1 |
      | collapsed | ✓ | ✓ | 1,618 | 2,246 | 1.002 | 246.6 | 6.6 |

      $N=200$, same settings:

      | item step | location | scale | ESS $a$ | ESS $d$ | $\hat R$ | s | ESS/s |
      |---|---|---|---|---|---|---|---|
      | augmented | – | – | 734 | 955 | 1.006 | 28.0 | 26.2 |
      | augmented | ✓ | – | 718 | 1,640 | 1.007 | 28.3 | 25.4 |
      | augmented | – | ✓ | 825 | 956 | 1.007 | 28.4 | 29.1 |
      | augmented | ✓ | ✓ | 771 | 1,673 | 1.006 | 28.4 | 27.1 |
      | collapsed | – | – | 2,180 | 975 | 1.005 | 31.6 | 30.8 |
      | collapsed | ✓ | ✓ | 2,262 | 4,453 | 1.002 | 32.1 | 70.4 |

      Item acceptance of the collapsed step 0.973 ($N=2000$) and 0.928 ($N=200$), scale acceptance
      0.80 and 0.50. Against the probit sampler at $N=2000$ (item 5: collapsed with both moves,
      ESS 1,005 / 1,267, $\hat R$ 1.003, 21.8 ESS/s) the logistic one gets more ESS per draw
      (1,618 / 2,246, $\hat R$ 1.002) but fewer per second (6.6, on another host): the PG draws dominate the cost of
      a sweep, so the augmented and collapsed sweeps take about the same time here, where the
      probit collapsed sweep costs 3.2 times the augmented one. Two differences from the probit
      table: the plain augmented sweep mixes about 4.5 times better (ESS 242 against 54), and the
      collapsed step without the group moves converges ($\hat R$ 1.007 against 2.315); the moves
      still double the ESS of the intercepts at $N=2000$ and quadruple it at $N=200$, so the
      defaults are the same as for the probit sampler.

11. **Stage B: Rasch (decision and implementation, 2026-12-04).** `gibbs_logistic_rasch(responses,
    *, key, ..., item_step="collapsed" | "augmented")` takes the arguments of `gibbs_logistic_2pl`
    and returns a `GibbsResult` with `settings["model"] == "rasch"`.
    - **Parameterization (decision).** The model of `Rasch` with the identification of §4.5:
      $P(y_{ij}=1\mid\theta_i)=\sigma(\theta_i+d_j)$, slopes fixed at 1, $\theta_i\sim N(0,\tau^2)$
      with the latent SD $\tau$ free and the mean fixed at 0. Two Bayesian parameterizations give
      this model: (a) *centered*, $\theta_i\mid\tau\sim N(0,\tau^2)$ with $\tau^2$ drawn from its
      inverse-gamma conditional; (b) *non-centered, common slope*, $\theta_i=\tau z_i$ with
      $z_i\sim N(0,1)$, so that $P=\sigma(\tau z_i+d_j)$ is a 2PL whose slopes all equal $\tau$.
      With the same prior on $\tau$ they are the same posterior. **Chosen: (b).** The sampler runs
      a 2PL with one common slope $a=\tau$ and reports every draw in the Rasch parameterization:
      $\tau=a$, $\theta_i=a z_i$, $d_j$ unchanged ($a z_i+d_j=\theta_i+d_j$), so the reported draws
      are exact draws of the Rasch posterior. Reasons: (1) it maps onto the shared sweep: the state
      keeps the slope vector with $J$ equal entries, so the PG draw, $z_i\mid\cdot$ (item 10), the
      location move and the collapsed log-likelihood are the 2PL code unchanged, and only the item
      block and the Jacobian of the scale move change (below); (2) the scale move of item 5 keeps
      a meaning: along $T_s$ the product $\theta=az$ is fixed, so the move draws $\tau$ from its
      centered conditional $p(\tau\mid\boldsymbol\theta,\mathbf d,\mathbf y)$, while the item block
      draws $a$ given $\mathbf z$ (non-centered); the sweep thus alternates the two
      parameterizations, which removes the slow $\tau$–$\boldsymbol\theta$ coupling of the centered
      sampler when each person answers few items (Papaspiliopoulos, Roberts & Sköld, 2007; Yu &
      Meng, 2011), whereas with slopes fixed at 1 in (a) there is no scale transformation that
      keeps the likelihood; (3) the prior on $\tau$ is the slope prior of item 3,
      $N(\mu_a,\sigma_a^2)$ truncated to $\tau>0$ (default $N^+(1,1)$), a half-normal-type prior on
      an SD as Gelman (2006) recommends instead of the inverse-gamma on the variance, whose
      "vague" $\mathrm{IG}(\epsilon,\epsilon)$ is sensitive to $\epsilon$ when $\tau$ is small.
      `GibbsPriors.slope_mean` / `slope_sd` therefore mean $\mu_a$, $\sigma_a$ of the prior on $\tau$
      for this sampler.
    - **API (decision).** A separate function rather than an option of `gibbs_logistic_2pl`: the
      public samplers are one per model (as the item model classes), and the result means
      something else (no free slopes, a latent SD). `GibbsResult` gains `latent_sd` (draws of
      $\tau$, shape (chains, draws); `None` for the 2PL); `a` holds the fixed slopes (all 1) and
      `summary()` lists `d` per item and `latent_sd`. In the kernel, `Moves(common_slope=True)`
      is a static flag of the shared sweep (logistic only in the public API; ASIS is not offered,
      as in item 10).
    - **Item block given $\omega$ and $\mathbf z$ (`item_step="augmented"`, exact).** $(a,d_1,\dots,
      d_J)$ is jointly normal with an arrowhead precision: $P_{aa}=\lambda_a+\sum_{ij}m_{ij}
      \omega_{ij}z_i^2$, $P_{ad_j}=\sum_im_{ij}\omega_{ij}z_i$, $P_{d_jd_j}=\lambda_d+\sum_im_{ij}
      \omega_{ij}$, and $r_a=\lambda_a\mu_a+\sum_{ij}m_{ij}\kappa_{ij}z_i$, $r_{d_j}=\lambda_d\mu_d+
      \sum_im_{ij}\kappa_{ij}$ ($\lambda_a=\sigma_a^{-2}$, $\lambda_d=\sigma_d^{-2}$). The $d_j$ are
      independent given $a$, so integrating them out gives $a\sim N(\tilde r/\tilde P,1/\tilde P)$
      truncated to $a>0$, with $\tilde P=P_{aa}-\sum_jP_{ad_j}^2/P_{d_jd_j}$ and $\tilde r=r_a-
      \sum_jP_{ad_j}r_{d_j}/P_{d_jd_j}$; then $d_j\mid a\sim N\big((r_{d_j}-P_{ad_j}a)/P_{d_jd_j},
      1/P_{d_jd_j}\big)$. One exact block draw, as in item 4.3, from the same per-item sums.
    - **Collapsed item step (`item_step="collapsed"`, default).** With $\omega$ integrated out:
      first each $d_j\mid\mathbf z,a,\mathbf y$ by an independence Metropolis step with the 1-D
      Laplace proposal (Newton from $\mu_d$), then $a\mid\mathbf z,\mathbf d,\mathbf y$ likewise with
      $\ell(a)=\sum_{ij}m_{ij}\log\sigma(s_{ij}(az_i+d_j))+\log\pi_a(a)$ (Newton from $\mu_a$;
      proposals with $a\le0$ rejected). Both are conditionals of $p(\mathbf z,a,\mathbf d\mid
      \mathbf y)$, so the composite kernel is valid as in item 5 (van Dyk & Park, 2008). The
      reported acceptance is the mean of the $J$ intercept steps and the slope step.
    - **Group moves.** *Location*: $T_\mu: z_i\mapsto z_i-\mu$, $d_j\mapsto d_j+a\mu$, the exact draw
      of item 5 with $a_j=a$ (precision $N+Ja^2/\sigma_d^2$). *Scale*: $T_s: z_i\mapsto z_i/s$,
      $a\mapsto as$; one slope, so $|J_s|=s^{1-N}$ and $\pi(s)\propto s^{-N}\exp(-S/(2s^2))\,
      \pi_a(as)$, $S=\sum_iz_i^2$; proposal $s^{-2}\sim\mathrm{Gamma}((N-1)/2,\,S/2)$, acceptance
      ratio $\pi_a(as')/\pi_a(as)$. The move needs $N>1$ instead of $N>J$.
    - **Validation.** The joint-distribution test (item 9; $a$, $d_1$ and $z_1$ against the prior)
      for the plain sweep, each group move, the collapsed step and all together; recovery of
      $\mathbf d$ and $\tau$ on simulated data with both item steps; and, with generating slopes
      all 1 and $\tau=1$, posterior means of $d_j$ and $\tau$ close to those of $d_j$ and the mean
      slope from `gibbs_logistic_2pl` (a different model, so only a sanity check).
    - **External reference (V95g, decision 2026-12-04): NUTS in NumPyro.** No R package samples
      this model with a prior we can match: MCMCpack and sirt sample only the probit IRT model,
      and `MCMCpack::MCMChlogit` (random-intercept logit) puts an inverse-Wishart prior on the
      variance, which cannot match the prior on $\tau$. Stan would do, but is not installed and is
      costly to build. NumPyro (Phan, Pradhan & Jankowiak, 2019) writes the model and the priors
      exactly as here ($\tau\sim N^+(1,1)$, $d_j\sim N(0,2^2)$, $z_i\sim N(0,1)$, Bernoulli-logit
      over the observed cells) and samples them with NUTS (Hoffman & Gelman, 2014). It shares
      only JAX with the Gibbs sampler: no augmentation, no conditional draws, no group moves, so
      it is an independent check of all three, as MCMCirt1d is for stage A. This departs from
      the rule that references come from R; the reason is that no R package fits, and the same
      script pattern applies: `validation/numpyro/v95_nuts_references.py` (dependency group
      `validation`, not installed in CI) writes `tests/reference/gibbs/v95g_rasch_numpyro.json`,
      and the tests read only the JSON. Case: 500 persons, 8 items, $\tau=1.3$, 5% missing; NUTS
      with 4 chains of 25,000 draws (no divergences, largest $\hat R$ 1.0002, smallest bulk ESS
      33,000) against 4 × 5,000 Gibbs draws. Posterior means and SDs of $\tau$ and every $d_j$
      within 4 MCSE of the difference, of every person within 4.5, mean squared $z$ of the
      persons in $(0.75,1.3)$ (2026-12-04: largest 2.0 for $\tau$, 1.9 for the intercepts, 3.2
      for 500 persons, mean $z^2$ 1.05).

12. **Stage C: plan (decision, 2026-12-04).** Four pieces, each its own PR on top of the previous one,
    in this order: **(1) several groups, (2) the graded model, (3) the 3PL, (4) several factors.**
    Every piece keeps the shared sweep (`_gibbs.sweep`, static `Moves` flags) and passes the
    joint-distribution test of item 9 for the plain sweep and each move before anything else.
    1. **Several groups** (item 13; first). $\theta_i\sim N(\mu_{g(i)},\sigma_{g(i)}^2)$ with the
       reference group at $N(0,1)$, the identification of the BA-EM path (§4.5, `Model.with_groups`;
       Mislevy, 1984). The persons' conditional
       is that of item 4.2 with a person-specific prior mean and precision; $\mu_g\mid\cdot$ is
       normal and $\sigma_g\mid\cdot$ an independence Metropolis step whose proposal is exact
       without the prior on $\sigma_g$ (as the scale move of item 5; Fox & Glas, 2001, use the same
       conjugate structure for the population parameters of a multilevel IRT model). **Carries
       over:** the augmentation (both links), the three item steps (augmented, collapsed, ASIS;
       the items' conditional given $\boldsymbol\theta$ does not involve the groups) and both group
       moves, extended to move $\mu_g$ and $\sigma_g$ with the persons (item 13). With the
       common slope (Rasch) $\theta=\tau z$ and the groups' parameters live on the $z$ scale;
       that parameterization is decided in item 21.
    2. **Graded model** (probit; Albert & Chib, 1993). In the slope–intercept form of `GRM`,
       $P(y_{ij}\ge k\mid\theta_i)=\Phi(a_j\theta_i+d_{jk})$, $d_{j1}>\dots>d_{j,K_j-1}$: with
       $Z_{ij}\sim N(a_j\theta_i,1)$, $y_{ij}=k$ iff $-d_{jk}<Z_{ij}\le-d_{j,k+1}$
       ($d_{j0}=+\infty$, $d_{jK_j}=-\infty$). $Z$ is a two-sided truncated normal
       (`std_normal_between`), $\theta_i\mid Z$ is item 4.2 with $(wu)_{ij}=Z_{ij}$ and no
       intercept, and $a_j\mid Z,\boldsymbol\theta$ is a truncated normal. Gibbs on the thresholds
       given $Z$ (each uniform between the largest $Z$ below and the smallest above) hardly moves
       for large $N$ (Cowles, 1996): the interval shrinks as $O(1/N)$, the cause (ii) of item 5 in
       its extreme form. Cowles' remedy is to draw the thresholds with $Z$ integrated out by
       Metropolis and then $Z$ given them; ours is the collapsed item step of item 5 extended to the
       vector $(a_j,d_{j1},\dots,d_{j,K_j-1})$: an independence Metropolis step with the Laplace
       proposal of the ordinal-probit log-likelihood $\sum_im_{ij}\log\{\Phi(\eta_{ij}+d_{jy})-
       \Phi(\eta_{ij}+d_{j,y+1})\}$ (concave in $(a_j,\mathbf d_j)$ on the ordered set), proposals
       that are not ordered rejected. Categories vary by item, so the thresholds are padded to
       $K_{\max}-1$ with a mask (DESIGN §5). **Carries over:** both group moves, with the location
       move shifting every threshold, $d_{jk}\mapsto d_{jk}+a_j\mu$ (precision
       $N+\sum_j(K_j-1)a_j^2/\sigma_d^2$); several groups unchanged. Not offered: the logistic
       graded model (PG augmentation does not give the cumulative logit's thresholds a Gaussian
       conditional) and ASIS (its feasible set for thresholds is the same $O(1/N)$ interval).
    3. **3PL** (Béguin & Glas, 2001; Sahu, 2002). $P(y_{ij}=1)=g_j+(1-g_j)F(\eta_{ij})$. A latent
       indicator $W_{ij}$ (1: the person knows the answer, probability $F(\eta_{ij})$; 0: guesses,
       correct with probability $g_j$) gives $W_{ij}=0$ when $y_{ij}=0$ and
       $P(W_{ij}=1\mid y_{ij}=1,\cdot)=F(\eta_{ij})/\{g_j+(1-g_j)F(\eta_{ij})\}$. Given $W$, the 2PL
       sweep runs on $W$ in place of $y$ (Albert's $Z$ or PG's $\omega$), and
       $g_j\mid W,\mathbf y\sim\mathrm{Beta}(\alpha+\sum_im_{ij}(1-W_{ij})y_{ij},\
       \beta+\sum_im_{ij}(1-W_{ij})(1-y_{ij}))$ under a $\mathrm{Beta}(\alpha,\beta)$ prior.
       **Carries over:** the group moves ($g_j$ is not transformed and the likelihood is unchanged)
       and several groups. The collapsed item step would integrate out $W$ as well, which makes
       $\ell_j$ non-concave in $(a_j,d_j)$; whether its Laplace proposal still accepts well is to
       be measured at that stage, with the augmented step as the fallback. The prior on $g_j$ is
       decided there (the 3PL is weakly identified without one).
    4. **Several factors** (Béguin & Glas, 2001; Edwards, 2010). $\boldsymbol\theta_i\sim
       N(\mathbf 0,\boldsymbol\Sigma)$ with $\boldsymbol\Sigma$ a correlation matrix and a
       confirmatory pattern of free slopes (a mask on $\mathbf a_j$, shapes fixed).
       $\boldsymbol\theta_i\mid\cdot$ is multivariate normal with precision
       $\boldsymbol\Sigma^{-1}+\sum_jm_{ij}w_{ij}\mathbf a_j\mathbf a_j^\top$; $(\mathbf a_j,d_j)$
       is the regression of item 4.3 on the free coordinates; the sign of each factor is fixed by
       truncating one free slope per factor (or all, as now) to be positive;
       $\boldsymbol\Sigma\mid\boldsymbol\theta$ by Metropolis under an LKJ prior (Lewandowski,
       Kurowicka & Joe, 2009). **Carries over:** the augmentation and the item steps per item;
       the location move per factor (a vector $\boldsymbol\mu$). The scale move does **not** carry
       over as it is: rescaling one factor takes $\boldsymbol\Sigma$ off the set of correlation
       matrices, so it has to become a move on the covariance with a Jacobian for the
       correlation constraint, or a parameter expansion with a free covariance; this is the open
       design question of the stage and is decided there. The step for $\boldsymbol\Sigma$ is the
       multivariate form of the step for $(\mu_g,\sigma_g)$ of piece 1. Decided and implemented in item 16.

    **Why several groups first.** (a) It reuses the most: both links, all three item steps and both
    group moves run unchanged or with an added term, so the joint-distribution tests of stages A
    and B keep covering the shared code. (b) It is the multiple-group calibration of the BA-EM path
    (§4.5, `Model.with_groups`), used for linking, DIF and equating, so the Gibbs posterior can be set
    against the MML estimates of the focal groups' means and SDs. (c) Its population step is the
    one-dimensional case of piece 4's step for $\boldsymbol\Sigma$, and the extension of the scale
    move to population parameters (item 13) is the first half of piece 4's open question. The
    graded model is the second: it is the most used polytomous model, but it needs a new
    augmentation, a new item block and its own mixing device.
13. **Stage C: several groups (decision and implementation, 2026-12-04).** `gibbs_probit_2pl` and
    `gibbs_logistic_2pl` take `group=` (one label per person, as `fit(..., group=)`) and
    `reference_group=` (default: the first label in order of appearance).
    - **Model and priors.** Groups $g=1,\dots,G$, $g=1$ the reference:
      $\theta_i\sim N(\mu_{g(i)},\sigma_{g(i)}^2)$ with $\mu_1=0$, $\sigma_1=1$ (which fixes the
      location and scale, as in item 3 and §4.5); for $g\ge2$, $\mu_g\sim N(m_\mu,s_\mu^2)$ (defaults 0, 2)
      and $\sigma_g\sim N(m_\sigma,s_\sigma^2)$ truncated to $\sigma_g>0$ (defaults 1, 1; a
      half-normal-type prior on an SD, Gelman, 2006, as for $\tau$ in item 11), independent. The
      item priors are those of item 3. `GibbsPriors` gains `group_mean_mean`, `group_mean_sd`,
      `group_sd_mean`, `group_sd_sd`.
    - **Full conditionals.** With $n_g$ persons in group $g$:
      1. $\theta_i\mid\cdot\sim N\big(v_i(\mu_g/\sigma_g^2+\sum_jm_{ij}a_j((wu)_{ij}-w_{ij}d_j)),
         v_i\big)$, $v_i=(1/\sigma_g^2+\sum_jm_{ij}w_{ij}a_j^2)^{-1}$, $g=g(i)$ (item 10 with the
         person's own prior).
      2. Items: unchanged (augmented, collapsed or ASIS), since they depend on
         $\boldsymbol\theta$ only.
      3. $\mu_g\mid\boldsymbol\theta,\sigma_g\sim N\big((\sum_{i\in g}\theta_i/\sigma_g^2+
         m_\mu/s_\mu^2)/P,\ 1/P\big)$, $P=n_g/\sigma_g^2+1/s_\mu^2$, for $g\ge2$.
      4. $\sigma_g\mid\boldsymbol\theta,\mu_g$: the target is $\propto\sigma_g^{-n_g}
         \exp(-S_g/(2\sigma_g^2))\,\pi_\sigma(\sigma_g)$, $S_g=\sum_{i\in g}(\theta_i-\mu_g)^2$.
         Proposing $\sigma_g^{-2}\sim\mathrm{Gamma}((n_g-1)/2,\,S_g/2)$ reproduces the first two
         factors exactly (the change of variables $w=\sigma^{-2}$ contributes $w^{-3/2}$), so the
         independence Metropolis ratio is $\pi_\sigma(\sigma_g')/\pi_\sigma(\sigma_g)$, close to 1.
         Needs $n_g\ge2$. The reported `group_sd_acceptance` is the mean over the focal groups.
      Steps 3–4 come after the items and before the group moves; their random numbers come from
      `fold_in` of the persons' key, so the streams of the one-group sampler are unchanged and a
      one-group run gives bit-identical draws with and without the new code.
    - **Group moves with several groups.** The moves of item 5 must carry the population
      parameters along, or they would break the persons' priors in the focal groups. With
      $\mathbf x=(\boldsymbol\theta,\mathbf a,\mathbf d,\mu_{2..G},\sigma_{2..G})$:
      - *Location* $T_\mu$: $\theta_i\mapsto\theta_i-\mu$, $d_j\mapsto d_j+a_j\mu$,
        $\mu_g\mapsto\mu_g-\mu$ ($g\ge2$). The likelihood and the focal persons' priors
        ($\theta_i-\mu_g$) are unchanged and $J=1$, so $\pi(\mu)$ collects the reference persons,
        the intercept prior and the prior of the $\mu_g$: normal with precision
        $n_1+\sum_ja_j^2/\sigma_d^2+(G-1)/s_\mu^2$ and mean
        $\big(\sum_{i\in1}\theta_i-\sum_ja_j(d_j-\mu_d)/\sigma_d^2+\sum_{g\ge2}(\mu_g-m_\mu)/s_\mu^2
        \big)/\text{precision}$, an exact draw.
      - *Scale* $T_s$: $\theta_i\mapsto\theta_i/s$, $a_j\mapsto a_js$, $\mu_g\mapsto\mu_g/s$,
        $\sigma_g\mapsto\sigma_g/s$ ($g\ge2$). $|J_s|=s^{K-N-2(G-1)}$ ($K$ free slopes); each focal
        person's prior density gains a factor $s$ from its normalizing constant $1/\sigma_g$, which
        gives $s^{\sum_{g\ge2}n_g}$, so with $H=ds/s$
        $$\pi(s)\propto s^{K-n_1-2(G-1)-1}\exp\!\big(-\tfrac{S_1}{2s^2}\big)\prod_k\pi_a(a_ks)
        \prod_{g\ge2}\pi_\mu(\mu_g/s)\,\pi_\sigma(\sigma_g/s),$$
        $S_1=\sum_{i\in1}\theta_i^2$. The proposal $s^{-2}\sim\mathrm{Gamma}\big((n_1+2(G-1)-K)/2,\
        S_1/2\big)$ is exact without the priors of the slopes and the population parameters,
        which form the acceptance ratio. For $G=1$ this is item 5. The move needs
        $n_1+2(G-1)>K$ (reference persons, not all persons); the public functions check it.
      Only the reference group pins the scale, so the moves' gain is that of a single-group run
      with $n_1$ persons; the focal groups follow through their $(\mu_g,\sigma_g)$.
    - **Kernel.** `Data` gains `group` (person → group index, the reference first) and
      `group_size`; `State` gains `group_mean` and `group_sd` of shape $(G,)$ with entry 0 fixed
      at $(0,1)$; `Prior` gains the four population prior parameters. All default to `None`, and
      `None` selects the one-group code at trace time, so the Rasch sampler and every existing
      caller are unchanged. `Moves(common_slope=True)` with groups was refused
      here and is allowed since item 21 (Rasch). `run_chains` emits the draws of `group_mean` and `group_sd`.
    - **Result.** `GibbsResult` gains `group_names` (reference first), `group_mean` and
      `group_sd` (draws, shape (chains, draws, $G$), reference column fixed at 0 and 1) and
      `group_sd_acceptance`; `summary()` adds rows `("group_mean", g)` and `("group_sd", g)` for
      the focal groups. `theta_mean`/`theta_sd` stay per person, in the reference scale.
    - **Validation.** The joint-distribution test (item 9) with three groups — $\mu_g$, $\sigma_g$
      drawn from their priors and then the persons from their groups — for the plain sweep, each
      move, the collapsed step, ASIS and all together (probit; the logistic sweep with all moves,
      slow): means and variances of $a_1$, $d_1$, a reference and a focal $\theta$, $\mu_2$ and
      $\sigma_2$ within 4 MCSE of the prior's. A scale move with the one-group shape (offset
      $-(G-1)$) and a location move that leaves the $\mu_g$ in place must both fail it.
      Recovery of the focal means and SDs on simulated data with both links; one-group runs equal
      the code without groups draw for draw; determinism and missing responses as in stage A.
    - **External reference (V95h).** As for Rasch (item 11), no R package samples this model with
      matching priors (MCMCpack's `MCMCirt1d` has one $N(0,1)$ population;
      `MCMCirtHier1d` regresses $\theta$ on covariates with a common variance). NUTS in NumPyro
      with the same model and priors (probit 2PL, three groups): `validation/numpyro/
      v95h_groups_reference.py` → `tests/reference/gibbs/v95h_groups_numpyro.json`, compared as in
      V95g (means and SDs of every $a_j$, $d_j$, $\mu_g$, $\sigma_g$ within 4 MCSE of the difference).
14. **Stage C: graded model (decision and implementation, 2026-12-04).**
    `gibbs_probit_graded(responses, *, key, n_categories=None, ...)`, with the arguments of
    `gibbs_probit_2pl` (except `item_step="asis"`), including `group=` and `reference_group=`.
    - **Model.** Item $j$ has $K_j\ge2$ ordered categories $0,\dots,K_j-1$, as `GRM(n_categories)`
      and the slope–intercept form of `GradedKernel`, with the normal ogive in place of the
      logistic function: $P(y_{ij}\ge k\mid\theta_i)=\Phi(a_j\theta_i+d_{jk})$, $k=1,\dots,K_j-1$,
      $d_{j1}>\dots>d_{j,K_j-1}$, so
      $P(y_{ij}=k)=\Phi(a_j\theta_i+d_{jk})-\Phi(a_j\theta_i+d_{j,k+1})$ with $d_{j0}=+\infty$,
      $d_{jK_j}=-\infty$ (Samejima, 1969). For $K_j=2$ it is the probit 2PL with $d_j=d_{j1}$, so
      binary and graded items mix freely in one run (mixed formats). $K_j$ defaults to the
      item's largest observed code plus 1 (at least 2); `n_categories=` (an int, or one per item)
      sets it, for example when the top category happens not to be observed.
    - **Priors.** $a_j$ as in item 3; the thresholds of an item are independent
      $N(\mu_d,\sigma_d^2)$ restricted to the ordered set,
      $\pi(\mathbf d_j)\propto\prod_k\phi((d_{jk}-\mu_d)/\sigma_d)\,
      \mathbf 1\{d_{j1}>\dots>d_{j,K_j-1}\}$, the same `GibbsPriors` fields as the 2PL intercept.
      Its normalizing constant is $1/(K_j-1)!$ (the order statistics of iid normals), free of
      parameters, so the joint-distribution test can draw $\mathbf d_j$ by sorting iid normals.
      $\theta$ and the groups as in items 3 and 13.
    - **Augmentation (Albert & Chib, 1993).** $Z_{ij}=a_j\theta_i+\varepsilon_{ij}$,
      $\varepsilon_{ij}\sim N(0,1)$, and $y_{ij}=k$ iff $-d_{jk}<Z_{ij}\le-d_{j,k+1}$. The
      intercepts sit in the cut points $-d_{jk}$, not in the mean of $Z$, so the persons and the
      slopes see a regression without intercept.
    - **Full conditionals of the plain sweep** (`item_step="augmented"`).
      1. $Z_{ij}\mid\cdot$: $N(a_j\theta_i,1)$ truncated to $(-d_{j,y_{ij}},-d_{j,y_{ij}+1}]$, two-sided
         (`std_normal_between`); for a missing response it is drawn and not used.
      2. $\theta_i\mid Z,\mathbf a$: item 4.2 with $(wu)_{ij}=Z_{ij}$, $w=1$ and no intercept (with
         groups, the person's own prior, item 13).
      3. $a_j\mid Z,\boldsymbol\theta\sim N\big((\mu_a/\sigma_a^2+\sum_im_{ij}\theta_iZ_{ij})/P,\
         1/P\big)$, $P=1/\sigma_a^2+\sum_im_{ij}\theta_i^2$, truncated to $a_j>0$. The thresholds
         enter $p(Z,y\mid a,\theta,\mathbf d)$ only through the indicator, so $a_j$ and
         $\mathbf d_j$ are independent given $Z$.
      4. $d_{jk}\mid Z,d_{j,-k}$ for $k=1,\dots,K_j-1$ in turn: the prior $N(\mu_d,\sigma_d^2)$
         truncated to $(L,U)$, $L=\max(d_{j,k+1},\max_{i:y_{ij}\ge k}-Z_{ij})$,
         $U=\min(d_{j,k-1},\min_{i:y_{ij}<k}-Z_{ij})$ over observed responses (Albert & Chib,
         1993, with a proper prior).
      Step 4 is exact but the interval $(L,U)$ shrinks as $O(1/N)$: the thresholds hardly move for
      large $N$ (Cowles, 1996). It is kept as the reference sweep of the tests.
    - **Collapsed item step (default, `item_step="collapsed"`).** Cowles' (1996) remedy is to draw
      the thresholds with $Z$ integrated out by Metropolis–Hastings and then $Z$ given them. Ours
      draws $\mathbf b_j=(a_j,d_{j1},\dots,d_{j,K_j-1})$ jointly from $p(\mathbf b_j\mid
      \boldsymbol\theta,\mathbf y)$ with $Z$ integrated out, the collapsed step of item 5 extended to
      the vector (van Dyk & Park, 2008); $Z$ is redrawn at the start of the next sweep. The target
      $$\ell_j(\mathbf b_j)=\sum_im_{ij}\log\{\Phi(a_j\theta_i+d_{j,y_{ij}})-
      \Phi(a_j\theta_i+d_{j,y_{ij}+1})\}+\log\pi(\mathbf b_j)$$
      is concave on the ordered set (the ordinal-probit log-likelihood is concave in the slope and
      the cut points, Pratt, 1981; the prior is log-concave), so Newton's method is reliable. The
      proposal is the Laplace approximation $N(\hat{\mathbf b}_j,(-\nabla^2\ell_j)^{-1})$ after 8
      Newton steps from a start that depends on the data only: $a=\mu_a$ and
      $d_{jk}=\sqrt2\,\Phi^{-1}(\tilde p_{jk})$, $\tilde p_{jk}=(n_{j,\ge k}+(K_j-k)/K_j)/(n_j+1)$,
      which is strictly decreasing in $k$ even when a category is empty. Each Newton step is
      capped at length 1 and cut back to 0.95 of the step to the boundary of the ordered set
      (fraction to the boundary), so the iterates stay ordered and the log terms finite.
      Proposals that are not ordered, or with $a_j\le0$, are rejected (target zero); the
      independence Metropolis ratio is
      $\ell_j(\mathbf b')-\ell_j(\mathbf b)-\log q(\mathbf b')+\log q(\mathbf b)$.
      $\log\{\Phi(h)-\Phi(l)\}$ is computed as $\log\Phi(h)+\log(-\mathrm{expm1}(\log\Phi(l)-
      \log\Phi(h)))$, accurate in both tails; derivatives by JAX automatic differentiation,
      `vmap` over items.
    - **Shapes.** Thresholds are padded to $K_{\max}-1$ per item with a mask (§5); padded entries
      are 0 in the state, masked out of every sum, held at 0 by the proposal (their noise is
      masked), and reported as NaN. One compiled kernel serves any mix of $K_j$.
    - **Moves.** *Location* $T_\mu$: $\theta_i\mapsto\theta_i-\mu$, $d_{jk}\mapsto d_{jk}+a_j\mu$ for
      every threshold, which keeps the order and the likelihood; $\pi(\mu)$ is normal with precision
      $N+\sum_j(K_j-1)a_j^2/\sigma_d^2$ and mean
      $(\sum_i\theta_i-\sum_ja_j\sum_k(d_{jk}-\mu_d)/\sigma_d^2)/\text{precision}$ (with groups,
      item 13 with the same threshold sums). *Scale* $T_s$: unchanged from item 5 ($\theta/s$,
      $a s$; the thresholds do not move, $K=J$ slopes). *Several groups*: unchanged (item 13).
      **Not offered:** ASIS (the ancillary feasible set of a threshold is the same $O(1/N)$
      interval as step 4); the logistic graded model (Pólya–Gamma augmentation handles a product
      of logistic terms, but the cumulative logit's category probability is a difference
      $\sigma(\eta+d_k)-\sigma(\eta+d_{k+1})$, so $\theta_i$ would have no conditionally Gaussian
      draw; a sequential or adjacent-category logit is a different model); the Rasch
      (common-slope) form.
    - **Missing responses and empty categories.** Missing responses are masked out of every sum,
      as before. A category of item $j$ that is never observed (for example in a small sample)
      leaves its two thresholds identified by the prior and the order only: the posterior is
      proper, so the sampler runs; it is not refused as in the BA-EM path (§14.7), where
      maximum likelihood has no estimate. The data-only Newton start stays strictly ordered,
      and the collapsed step stays valid (its mode may then lie near the boundary, which lowers
      the acceptance only).
    - **Kernel.** `Data` gains `threshold_mask` (shape $(J,K_{\max}-1)$; `None` for the binary
      models); `State.d` has shape $(J,K_{\max}-1)$; `Moves(graded=True)` selects the graded sweep
      inside `_gibbs.sweep`, which shares the persons' draw, the population step and both moves
      with the 2PL. `Moves(graded=True)` with `logistic`, `interweave` or `common_slope` raises
      `SpecificationError`. Two test-only flags break the sweep on purpose:
      `threshold_proposal_ratio=False` drops $-\log q(\mathbf b')+\log q(\mathbf b)$ from the
      collapsed step's ratio, and `count_thresholds=False` makes the location move shift and count
      the first threshold of each item only, as for a 2PL intercept.
    - **Result.** `GibbsResult.d` has shape (chains, draws, items, $K_{\max}-1$), NaN where an item
      has fewer thresholds; `n_categories` holds $K_j$; `settings["model"]` is `"graded"`;
      `summary()` has rows `("a", item)` and `("d1", item)`, `("d2", item)`, ... (mirt's `d1`,
      `d2`, ...).
    - **Validation.** The joint-distribution test (item 9) with items of 2, 3 and 4 categories,
      $\mathbf d_j$ drawn by sorting, for the plain sweep, each move, the collapsed step, all
      together and with three groups: means and variances of $a_1$, each threshold of the
      4-category item (exact moments of normal order statistics: for three, $\pm\sigma_d\cdot
      3/(2\sqrt\pi)$ and $\sigma_d^2(1+\sqrt3/(2\pi)-9/(4\pi))$ at the ends, $0$ and
      $\sigma_d^2(1-\sqrt3/\pi)$ in the middle, shifted by $\mu_d$), the binary item's $d$ and a
      $\theta$ within 4 MCSE. Both broken flags must fail it (> 8 MCSE). Recovery on simulated
      data; with every item binary, the posterior equals that of `gibbs_probit_2pl`; missing
      responses, an empty category, determinism and specification errors.
    - **External reference (V95j).** No R package samples this model with these priors:
      MCMCpack's `MCMCordfactanal` (one factor) puts a flat prior on the cut points, fixes the
      first at 0 and adds an item intercept, and `MCMCoprobit` is a regression without latent
      persons. NUTS in NumPyro with the same model and priors (ordered thresholds by the
      `ordered_vector` constraint with the iid normal density as a factor), items with 2 to 5
      categories: `validation/numpyro/v95j_graded_reference.py` →
      `tests/reference/gibbs/v95j_graded_numpyro.json` (item summaries and a subset of persons),
      compared as in V95g.
15. **Stage C: 3PL (decision and implementation, 2026-12-04).** `gibbs_probit_3pl(responses, *,
    key, ...)` and `gibbs_logistic_3pl(responses, *, key, ...)`, with the arguments of the 2PL
    samplers (including `group=` and `reference_group=`) and `guessing_step="joint"` or
    `"conditional"`.
    - **Model.** $P(y_{ij}=1\mid\theta_i)=g_j+(1-g_j)F(a_j\theta_i+d_j)$ with $F=\Phi$ or the
      logistic function: the slope–intercept form and the name `g` of `ThreePL` (Birnbaum, 1968;
      the BA-EM 3PL is the logistic one, its upper asymptote fixed at 1).
    - **Priors.** $a_j$, $d_j$, $\theta$ and the groups as in items 3 and 13;
      $g_j\sim\mathrm{Beta}(\alpha_g,\beta_g)$, independent, the `BetaPrior(a, b)` of the BA-EM path
      on the natural scale (§4.7). `GibbsPriors` gains `guessing_alpha` and `guessing_beta`,
      default $\mathrm{Beta}(5,17)$: mean 0.23, central 95% about $(0.08,0.43)$, weakly
      informative around $1/4$ for four-option items. The 3PL is weakly identified without a prior
      on $g_j$ (an item whose low-ability responses are few cannot separate $g_j$ from $d_j$), so
      the prior is not optional.
    - **Augmentation (Béguin & Glas, 2001; Sahu, 2002).** A latent indicator $W_{ij}$: 1 if the
      person knows the answer (probability $F(\eta_{ij})$), 0 if the person guesses, then correct
      with probability $g_j$. So $y_{ij}=0\Rightarrow W_{ij}=0$ and
      $$P(W_{ij}=1\mid y_{ij}=1,\cdot)=\frac{F(\eta_{ij})}{g_j+(1-g_j)F(\eta_{ij})}.$$
      Given $W$, $P(W_{ij}\mid\eta_{ij})=F(\eta_{ij})^{W_{ij}}(1-F(\eta_{ij}))^{1-W_{ij}}$ is a 2PL
      with $W$ as the responses, and $g_j$ enters only through the guesses:
      $$g_j\mid W,y\sim\mathrm{Beta}\Big(\alpha_g+\sum_im_{ij}(1-W_{ij})y_{ij},\
      \beta_g+\sum_im_{ij}(1-W_{ij})(1-y_{ij})\Big).$$
    - **Links.** Both. Given $W$ the 2PL part is a Bernoulli with success probability
      $F(\eta)$, so Albert's $Z$ (probit) and Pólya–Gamma's $\omega$ (logit; Polson, Scott & Windle,
      2013) apply unchanged, with $W$ in place of $y$. The logistic 3PL is the model of the BA-EM
      path.
    - **Sweep.** $W\mid y,\eta,g$; then the 2PL sweep of item 4 (or item 10) on $W$: the
      augmentation, $\theta$, the items; then $g\mid W,y$; then the population step and the group
      moves. $W$ and $g$ take their random numbers from `fold_in` of the augmentation's key, so the
      streams of the other models are unchanged and their draws are bit-identical.
    - **Mixing devices.** Each step of the 2PL sweep conditions on $W$, so it carries over with
      $W$ as data: the collapsed item step (now $p(a_j,d_j\mid\theta,W)$, $Z$ or $\omega$
      integrated out and $W$ kept: still a concave probit/logit regression), ASIS (probit, the
      ancillary $\varepsilon$ given $W$) and several groups. The location and scale moves leave
      every $\eta_{ij}$ unchanged, so $P(y\mid\eta,g)$ is invariant and they target
      $p(\theta,\mathbf a,\mathbf d\mid g,y)$ as before; $g$ is not moved and its prior does not
      enter. $W$ is redrawn at the start of the next sweep, as $Z$ is.
    - **Mixing of $g_j$ (measured).** The $g_j$ update conditions on $W$: given $W$, $g_j$ sees only
      the guesses, and $W$ given $g_j$ and $d_j$ decides which correct responses are guesses, so
      $g_j$ and $d_j$ move together slowly (the augmentation coupling of item 5 in a new place).
      Measured on simulated data (1,000 persons, 20 items, $a\in[0.8,2]$, $d\sim N(0,1)$,
      $g\in[0.1,0.3]$; 4 chains × 1,000 draws after 1,000 warm-up; collapsed item step; both moves;
      bulk ESS of $g_j$ over the items, median / smallest, and the largest $\hat R$):

      | link | `guessing_step` | ESS of $g_j$ | $\hat R$ | time |
      |---|---|---|---|---|
      | logit | conditional | 83 / 32 | 1.10 | 190 s |
      | logit | joint | 674 / 389 | 1.013 | 255 s |
      | probit | conditional | 120 / 27 | 1.15 | 29 s |
      | probit | joint | 442 / 71 | 1.056 | 85 s |

      $a_j$ and $d_j$ follow the same pattern. The **joint step** draws $(a_j,d_j,\lambda_j)$,
      $\lambda_j=\mathrm{logit}\,g_j$, from $p(a_j,d_j,g_j\mid\boldsymbol\theta,\mathbf y)$ with
      $W$ and $Z$ (or $\omega$) integrated out, by independence Metropolis (van Dyk & Park, 2008):
      the target is the 3PL log-likelihood plus the normal priors and the Beta prior with the
      logit's Jacobian, $\alpha_g\log g+\beta_g\log(1-g)$. It is not concave, so the Newton steps
      (from a start that depends on the data only: $a=\mu_a$, $\lambda$ at the prior mean, $d$
      from the proportion correct with the prior mean guessing removed) and the proposal use the
      negative Hessian with its eigenvalues floored at $10^{-2}$. Used alone it sticks on some
      items (probit: smallest ESS 19, worse than the conditional draws), so it **follows** the
      conditional draws rather than replacing them: after the items given $W$ and $g_j\mid W$,
      the joint step, after which $W$ is stale and is redrawn at the next sweep. Acceptance is
      0.74 (logit) and 0.82 (probit). The joint step is the default; `"conditional"` keeps the
      draws given $W$ only.
    - **Not offered.** Graded items in the same run (a graded item has no lower asymptote; mixing
      would need per-item models in the sweep), the Rasch form with guessing, and the 4PL.
    - **Kernel.** `State` gains `g` (shape $(J,)$; `None` without guessing) and `Prior` gains
      `guessing_alpha`, `guessing_beta`; `None` selects the code without guessing at trace time.
      `Moves(joint_guessing=True)` adds the joint step. With `Moves(graded=True)` or
      `common_slope`, guessing raises `SpecificationError`. Two test-only flags break the sweep on
      purpose: `guessing_complement=False` draws $W$ with $F/(g+F)$, dropping the $(1-g_j)$ of the
      denominator, and `guessing_jacobian=False` drops the logit's Jacobian from the joint step's
      target.
    - **Result.** `GibbsResult.g` (draws, shape (chains, draws, items), `None` otherwise);
      `summary()` adds rows `("g", item)`; `settings["model"]` is `"3pl"` and
      `settings["guessing_step"]` records the step; with the joint step, `item_acceptance` is its
      acceptance.
    - **Validation.** The joint-distribution test (item 9), with $g_j$ drawn from its prior, for the
      plain sweep, each move, the collapsed step, ASIS, the joint step, all together, the logistic
      sweep with all moves, and three groups: means and variances of $a_1$, $d_1$, $g_1$ and a
      $\theta$ within 4 MCSE. Both broken flags must fail it (> 8 MCSE). Recovery with both links; with a
      prior that pins $g_j$ near 0 the posterior equals the 2PL's; missing responses, determinism
      and specification errors.
    - **External reference (V95k).** No R package samples the 3PL with these priors (MCMCpack has
      no 3PL; sirt's `mcmc.3pno.testlet` samples a probit 3PL with its own priors and testlet
      structure).
      NUTS in NumPyro with the same model and priors (logistic 3PL): `validation/numpyro/
      v95k_3pl_reference.py` → `tests/reference/gibbs/v95k_3pl_numpyro.json` (item summaries and
      every fifth person), compared as in V95g.
16. **Stage C: several factors (decision and implementation, 2026-12-04).** It follows the 3PL of
    item 15 (piece 3 of item 12). `gibbs_probit_2pl`, `gibbs_logistic_2pl` and
    `gibbs_probit_graded` take `factors=` (a mapping from factor names, in order, to the items that
    load on each, as `Model.with_factors`) and `correlated=` (default `True`, as
    `with_factors(correlated=)`).
    - **Model.** $K\ge1$ factors, $\boldsymbol\theta_i\sim N(\mathbf 0,\boldsymbol\Phi)$ with
      $\boldsymbol\Phi$ a correlation matrix (unit variances), and the linear predictor
      $\eta_{ij}=\mathbf a_j^\top\boldsymbol\theta_i+d_j$ (graded: $\mathbf a_j^\top
      \boldsymbol\theta_i+d_{jk}$), $P(y_{ij}=1)=F(\eta_{ij})$ with $F=\Phi$ or the logistic
      function. A fixed $J\times K$ mask $\mathbf Q$ says which slopes are free ($q_{jk}=1$:
      item $j$ loads on factor $k$); the others are 0. For $K=1$ with every item on the factor this
      is the one-factor model of items 3–14.
    - **Identification (decision).** The confirmatory identification of the BA-EM path (§15.29,
      §15.31): the location and scale of each factor are fixed by the prior (mean 0, variance 1);
      the rotation by the zeros of $\mathbf Q$, with the necessary conditions of `_compile`
      checked in the Python shell (every factor has an item and every item a factor; with
      `correlated=True` each factor has at least $K-1$ fixed zero slopes; no two factors have the
      same set of items), raising `IdentificationError`; and the reflection of each factor by
      truncating **every free slope** to be positive, as the one-factor prior of item 3 does.
      `correlated=False` fixes $\boldsymbol\Phi=\mathbf I$ (orthogonal factors, the
      `correlated=False` of `with_factors`, with no rotational condition beyond distinct item
      sets). Truncating every free slope rules out negative cross-loadings; that is a restriction
      of the model, accepted because it removes every reflection without post-processing and is
      what $K=1$ needs anyway. **Not offered first: exploratory models** (§41.2: $D(D-1)/2$
      echelon zeros, $\boldsymbol\Phi=\mathbf I$). There the positivity of all slopes would be a
      real restriction (a rotated solution has negative loadings), so slopes of either sign with
      only the anchors' diagonal positive, and an alignment of the draws by rotation and sign
      afterwards, would be needed: item 17.
    - **Priors.** Each free slope $a_{jk}\sim N(\mu_a,\sigma_a^2)$ truncated to $a_{jk}>0$, $d_j$
      (or each threshold) as in items 3 and 14, all independent; $\boldsymbol\Phi\sim\mathrm{LKJ}
      (\eta)$ (Lewandowski, Kurowicka & Joe, 2009), $p(\boldsymbol\Phi)\propto|\boldsymbol\Phi|
      ^{\eta-1}$, default $\eta=1$ (uniform over correlation matrices; each correlation then has
      $(\rho+1)/2\sim\mathrm{Beta}(\eta-1+K/2,\eta-1+K/2)$, so $\operatorname{Var}\rho=1/(2\eta+K-1)$).
      `GibbsPriors.correlation_concentration` is $\eta$.
    - **Persons.** With weights $w_{ij}$ and pseudo-responses $(wu)_{ij}$ of item 10,
      $\boldsymbol\theta_i\mid\cdot\sim N(\mathbf P_i^{-1}\mathbf r_i,\mathbf P_i^{-1})$,
      $\mathbf P_i=\boldsymbol\Phi^{-1}+\sum_jm_{ij}w_{ij}\mathbf a_j\mathbf a_j^\top$,
      $\mathbf r_i=\sum_jm_{ij}\mathbf a_j((wu)_{ij}-w_{ij}d_j)$ (graded: $(wu)_{ij}=Z_{ij}$, no
      intercept); drawn as $\mathbf P_i^{-1}\mathbf r_i+\mathbf L_i^{-\top}\boldsymbol\epsilon$,
      $\mathbf P_i=\mathbf L_i\mathbf L_i^\top$, one $K\times K$ Cholesky factor per person.
    - **Items, augmented** (`item_step="augmented"`). Given the augmentation, $(\mathbf a_j,d_j)$
      is the weighted Bayesian regression of item 4.3 on $\mathbf x_i=(\boldsymbol\theta_i,1)$,
      $K+1$ coefficients, truncated to the positive orthant in the free slopes. With one free slope
      item 4.3 draws it exactly (marginal truncated normal, then $d_j$); with several, the
      truncated multivariate normal has no direct draw, so the free slopes are drawn one at a time,
      each $a_{jk}\mid\mathbf a_{j,-k}$ with $d_j$ integrated out (a univariate truncated normal
      from the Schur complement $\mathbf P_{aa}-\mathbf p_{ad}\mathbf p_{ad}^\top/P_{dd}$), and then
      $d_j\mid\mathbf a_j$. The slope updates are a Gibbs scan of $p(\mathbf a_j\mid\cdot)$ with
      $d_j$ marginalized and the last draw is from $p(d_j\mid\mathbf a_j,\cdot)$, so the block
      leaves $p(\mathbf a_j,d_j\mid\cdot)$ invariant; for $K=1$ it is item 4.3. Fixed slopes stay
      0 (static loop over $k$, masked). Graded: $\mathbf a_j\mid Z,\boldsymbol\theta$ the same way
      without intercept, the thresholds as in item 14.
    - **Items, collapsed** (default). The independence Metropolis step of item 5 (binary) or item 14
      (graded) on $\mathbf b_j=(\mathbf a_j,d_j)$ or $(\mathbf a_j,d_{j1},\dots)$, with $\eta_{ij}=
      \mathbf a_j^\top\boldsymbol\theta_i+\dots$; the log posterior is still concave. Fixed slopes
      are padded coordinates as the padded thresholds of item 14: gradient 0 and Hessian
      $-\mathbf I$ in their rows (binary), or a standard normal stand-in term (graded), noise
      masked, so they stay 0 and cancel in the ratio. Newton starts at $\mu_a$ for every free
      slope and at the data-only start of items 5 and 14 for the intercepts.
    - **Correlation step (decision).** $p(\boldsymbol\Phi\mid\boldsymbol\theta)\propto
      |\boldsymbol\Phi|^{\eta-1-N/2}\exp(-\tfrac12\operatorname{tr}\boldsymbol\Phi^{-1}\mathbf S)$,
      $\mathbf S=\sum_i\boldsymbol\theta_i\boldsymbol\theta_i^\top$, after the items. It is drawn
      by an **independence Metropolis step with a Laplace proposal in unconstrained coordinates**:
      the $K(K-1)/2$ canonical partial correlations $z_{kl}\in(-1,1)$ of the C-vine (Joe, 2006;
      Lewandowski et al., 2009), $z_{kl}=\tanh y_{kl}$, map to the Cholesky factor of
      $\boldsymbol\Phi$ ($L_{l1}=z_{1l}$, $L_{lk}=z_{kl}(1-\sum_{m<k}L_{lm}^2)^{1/2}$,
      $L_{ll}=(1-\sum_{m<l}L_{lm}^2)^{1/2}$). In these coordinates
      $|\boldsymbol\Phi|=\prod_{k<l}(1-z_{kl}^2)$ and the Jacobian of $\mathbf z\mapsto
      \boldsymbol\Phi$ is $\prod_{k<l}(1-z_{kl}^2)^{(K-k-1)/2}$ (Joe, 2006), so with
      $dz=(1-z^2)dy$
      $$\log p(\mathbf y\mid\boldsymbol\theta)=\sum_{k<l}\big(\eta-\tfrac N2+\tfrac{K-k-1}2\big)
      \log(1-z_{kl}^2)-\tfrac12\operatorname{tr}(\boldsymbol\Phi^{-1}\mathbf S)+\text{const}.$$
      The proposal $N(\hat{\mathbf y},(-\nabla^2\log p)^{-1})$ comes from 8 Newton steps (length
      capped at 1) started at the transformed sample correlation of $\boldsymbol\theta$, a function
      of the conditioning variables only; the negative Hessian's eigenvalues are floored at
      $10^{-8}$ so the proposal always exists. Derivatives by JAX automatic differentiation.
      **Why this and not parameter expansion.** (a) The LKJ prior is proper, has one parameter,
      and is what NumPyro's NUTS uses (`LKJCholesky`), so V95l matches the prior exactly.
      (b) Parameter-expanded draws of a correlation matrix (Imai & van Dyk, 2005; Liu & Daniels,
      2006) are exact only for the prior induced by an inverse-Wishart on the expanded covariance
      (Barnard, McCulloch & Meng, 2000), need a Metropolis correction for any other prior, and
      rescale $\boldsymbol\theta$ and the slopes together, so the truncated slope prior enters
      the ratio as well. (c) It is the device of the collapsed item step, with no tuning: given
      $\boldsymbol\theta$, $\operatorname{atanh}\rho$ has posterior SD about $1/\sqrt N$ whatever
      $\rho$ (Fisher), so the Laplace proposal is accurate and the acceptance is reported
      (`correlation_acceptance`). A random-walk step would need a scale.
    - **Location move**, per factor at once: $T_{\boldsymbol\mu}:\boldsymbol\theta_i\mapsto
      \boldsymbol\theta_i-\boldsymbol\mu$, $d_j\mapsto d_j+\mathbf a_j^\top\boldsymbol\mu$ (every
      threshold for graded items), $\boldsymbol\mu_g\mapsto\boldsymbol\mu_g-\boldsymbol\mu$ with
      groups. $J=1$, and $\pi(\boldsymbol\mu)$ is normal with precision
      $n_1\boldsymbol\Phi^{-1}+\sum_jn_j\mathbf a_j\mathbf a_j^\top/\sigma_d^2+(G-1)\mathbf I/s_\mu^2$
      and linear term $\boldsymbol\Phi^{-1}\sum_{i\in1}\boldsymbol\theta_i-\sum_j\mathbf a_j
      \sum_k(d_{jk}-\mu_d)/\sigma_d^2+\sum_{g\ge2}(\boldsymbol\mu_g-m_\mu)/s_\mu^2$ ($n_j$ thresholds
      of item $j$; $n_1=N$ without groups): an exact draw. $K=1$ is items 5, 13 and 14.
    - **Scale moves (decision on the open question of item 12).** One per factor, in turn:
      $T_{s}^{(k)}:\theta_{ik}\mapsto\theta_{ik}/s$, $a_{jk}\mapsto a_{jk}s$, **with
      $\boldsymbol\Phi$ held fixed**. The likelihood is unchanged, the zeros of $\mathbf Q$ stay
      zeros, and $\boldsymbol\Phi$ is not transformed, so no Jacobian for the correlation
      constraint arises: the move acts on $(\boldsymbol\theta_{\cdot k},\mathbf a_{\cdot k})$ only
      and the persons' prior $N(\mathbf 0,\boldsymbol\Phi)$ is simply evaluated at the moved
      point. With $J_k$ free slopes on factor $k$, $|J|=s^{J_k-N}$, and in $v=-\log s$ (Haar
      measure $dv$), with $\mathbf P=\boldsymbol\Phi^{-1}$,
      $$\log\pi(v)=(N-J_k)v-\tfrac12A_ke^{2v}-B_ke^{v}+\sum_j\log\pi_a(a_{jk}e^{-v}),\quad
      A_k=P_{kk}\sum_i\theta_{ik}^2,\ B_k=\sum_i\theta_{ik}\sum_{l\ne k}P_{kl}\theta_{il}.$$
      For orthogonal factors (and $K=1$) $B_k=0$, and the move is that of item 5 for each factor:
      $e^{2v}=s^{-2}\sim\mathrm{Gamma}((N-J_k)/2,A_k/2)$ proposed, slope-prior ratio (with groups,
      item 13 per factor, the focal groups' $\mu_{gk}$, $\sigma_{gk}$ moving with factor $k$). For
      correlated factors $B_k$ is of order $\rho N$, which that proposal ignores (acceptance near 0),
      so the proposal is the Laplace approximation in $v$ of the first three terms: the mode is
      $e^{\hat v}=(-B_k+\sqrt{B_k^2+4A_k(N-J_k)})/(2A_k)$, the curvature
      $-e^{\hat v}\sqrt{B_k^2+4A_k(N-J_k)}$ (negative); the independence Metropolis step starts
      from $v=0$ (the identity) as in item 5. The moves need $N>J_k$ for every factor (with groups,
      reference persons plus $2(G-1)$).
    - **Several groups.** Carried over for orthogonal factors ($\boldsymbol\Phi=\mathbf I$, and so
      $K=1$): $\boldsymbol\theta_i\sim N(\boldsymbol\mu_g,\operatorname{diag}\boldsymbol\sigma_g^2)$,
      the reference group at $N(\mathbf 0,\mathbf I)$; the factors are independent given the
      population parameters, so the population step of item 13 runs per factor, as BA-EM's
      multiple-group models with `correlated=False` (§15.43). Correlated factors with several
      groups: item 19 (each focal group with its own means, SDs and correlation matrix).
    - **Carries over:** both links (Pólya–Gamma for the logit: the person precision and the item
      regression take the weights $\omega_{ij}$, and the collapsed step the logistic
      log-likelihood; nothing else changes, so it costs no new code), both item steps, the graded
      model (probit), the location move and the scale moves. **Not offered:** ASIS (its gain is for
      small $N$ only, item 5, and its feasible set becomes a $(K+1)$-dimensional polytope), the
      Rasch (common-slope) form (a multidimensional Rasch model has free factor variances with
      fixed slopes, another parameterization) and exploratory models (item 17). **Factors with
      guessing** (the 3PL of item 15) were refused at first, because the joint step on
      $(a_j,d_j,\operatorname{logit}g_j)$ that mixes the 3PL well becomes a step with masked slopes
      that needed its own joint-distribution tests and reference; item 18 adds them.
    - **Kernel.** `Moves(factors=True)` selects `_sweep_factors` inside `_gibbs.sweep`; `State.theta`
      is $(N,K)$, `State.a` is $(J,K)$, `State.correlation` is the $K\times K$ matrix
      (`None` for orthogonal factors), `Data.slope_mask` holds $\mathbf Q$, and
      `Prior.correlation_concentration` holds $\eta$. The random streams follow those of the
      one-factor sweep (the extra coordinates and the correlation step use `fold_in`), so **with
      $K=1$ the factor sweep gives the draws of the one-factor sweep** to rounding ($10^{-9}$
      relative over 2 chains × 60 sweeps), for every move set, with groups and with graded items.
      Two test-only flags break it: `correlation_jacobian=False` drops the Jacobian terms
      $\sum(\tfrac{K-k-1}2+1)\log(1-z^2)$ from the correlation step, and `scale_cross_term=False`
      makes the scale move ignore $B_k$ (it treats $\boldsymbol\Phi$ as $\mathbf I$).
    - **Result.** With `factors=`, `GibbsResult.a` has shape (chains, draws, items, $K$) (0 for
      fixed slopes), `theta_mean`/`theta_sd` have shape (persons, $K$) and `theta` (chains, draws,
      persons, $K$); `factor_names` and `slope_mask` record the pattern, `factor_correlation` holds
      the draws of $\boldsymbol\Phi$ (chains, draws, $K$, $K$; `None` when orthogonal) and
      `correlation_acceptance` the step's acceptance. `summary()` has rows `("a1", item)`,
      `("a2", item)`, ... for the free slopes (mirt's names) and `("cor", "F1~F2")` per pair; with
      groups (orthogonal factors) `group_mean`/`group_sd` gain a factor axis and the rows are
      `("group_mean", "g:F1")` per focal group and factor.
    - **Validation.** The joint-distribution test (item 9) with $K=2$ (two items per factor and a
      cross-loading item), $\boldsymbol\Phi$ drawn from the LKJ prior by the C-vine method
      ($(z_{kl}+1)/2\sim\mathrm{Beta}(\eta+(K-1-k)/2,\cdot)$; Lewandowski et al., 2009): the plain
      sweep, each move, the collapsed step, all together, the logistic link, graded items, and
      orthogonal factors with three groups; the correlation step alone with $K=3$. Means and
      variances of slopes, an intercept, a $\theta$ coordinate and the correlations within 4 MCSE.
      Both broken flags must fail it (> 8 MCSE). Recovery of loadings and correlations; $K=1$
      against the one-factor kernel draw for draw and against the public functions without
      `factors=`; the closed-form Jacobian against automatic differentiation; missing responses,
      determinism and specification errors.
    - **External reference (V95l).** No R package samples this model with these priors
      (MCMCpack's `MCMCirtKd` has independent normal factors with no correlation, and
      `MCMCordfactanal` the same; Edwards', 2010, sampler is not packaged). NUTS in NumPyro with
      the same model and priors (`LKJCholesky(K, η)`, $\boldsymbol\theta_i=\mathbf L\mathbf z_i$,
      free slopes `TruncatedNormal`): `validation/numpyro/v95l_factors_reference.py` →
      `tests/reference/gibbs/v95l_factors_numpyro.json` (item summaries, the correlation and a
      subset of persons), compared as in V95g.
17. **Stage C: exploratory models (decision and implementation, 2026-12-04).** It completes item 16,
    which left them out. `gibbs_probit_2pl`, `gibbs_logistic_2pl` and `gibbs_probit_graded` take
    `factors=K`, an integer $K\ge2$: every item loads on every factor and the draws are rotated
    afterwards (`rotation=`, `rotation_options=`).
    - **API (decision).** An integer for `factors=` mirrors BA-EM, where
      `Model.with_exploratory_factors(n_factors)` takes a count and `with_factors` a mapping: a
      mapping names a pattern, a count only a dimension, so the two cannot be confused and no new
      argument is needed for the model. The factors are named `F1`, …, `FK` as in BA-EM. As there,
      $K\ge2$ and at least $K+1$ items (§41.3). `correlated=False` with an integer raises
      `SpecificationError`: the sampling is always orthogonal, and whether the reported solution is
      oblique is decided by the rotation, as for `FitResult.loadings()`. `rotation=` takes the
      methods of `flexpyirt.rotate()` (`"varimax"`, `"quartimax"`, `"oblimin"`, `"quartimin"`,
      `"geomin"`, `"promax"`, `"target"`) or `"none"`, default `"oblimin"` (the default of
      `FitResult.loadings()` and `summary()`, and of mirt's `summary()`); `rotation_options` is
      passed to `rotate()` (for example `{"gamma": 0.5}`, `{"target": B}`) and raises with a
      confirmatory pattern or `factors=None`.
    - **Model and prior.** $\boldsymbol\theta_i\sim N(\mathbf 0,\mathbf I_K)$, $\eta_{ij}=
      \mathbf a_j^\top\boldsymbol\theta_i+d_j$ (graded: $+d_{jk}$), with
      $\mathbf a_j\sim N(\mathbf 0,\sigma_a^2\mathbf I_K)$ for every item (no truncation, mean 0;
      $\sigma_a$ is `GibbsPriors.slope_sd`, and `slope_mean` is not used), intercepts and
      thresholds as before. This prior and the likelihood are invariant under
      $\mathbf A\mapsto\mathbf A\mathbf R$, $\boldsymbol\theta_i\mapsto\mathbf R^\top
      \boldsymbol\theta_i$ for every orthogonal $\mathbf R$, so the posterior is too.
    - **Identification during sampling (decision): no constraint; rotate and align each draw
      afterwards** (option (b) of the task; Aßmann, Boysen-Hogrefe & Pape, 2016; Erosheva &
      Curtis, 2017; Papastamoulis & Ntzoufras, 2022). The alternative (a), a lower-triangular
      loading matrix with a positive diagonal (Geweke & Zhou, 1996; Lopes & West, 2004), is what
      the echelon zeros of BA-EM look like, but it is not equivalent here. In BA-EM the zeros are
      a parameterization: the maximum of the likelihood, and so the rotated solution, do not depend
      on which items are the anchors (§41.2; a unit test refits with other anchors). Under a prior
      they are not. The prior on the constrained loadings is not the image of a rotation-invariant
      prior, so the posterior of the rotated loadings depends on the anchors. When an anchor's
      own loading is near 0 the posterior is multimodal across the positivity boundary and mixes
      badly (Carvalho et al., 2008; the "choice of leaders"). Option (b) keeps the posterior
      invariant, so every rotated summary has a posterior that depends on the data and the
      criterion only, as the BA-EM rotation does. The sampler needs no constraint: the augmented
      slope step is an exact multivariate normal draw (simpler than the truncated scan of item 16),
      and the collapsed step drops its positivity rejection. The draws wander along the rotation
      orbit, which does not matter for the rotated summaries, because each is a function of the
      orbit.
    - **Rotation and alignment of the draws (decision).** Per draw $s$, the standardized loadings
      $\boldsymbol\lambda_{js}=(\mathbf a_{js}/c)/\sqrt{1+\lVert\mathbf a_{js}/c\rVert^2}$, with
      $c=1.702$ for the logit (§41.6, mirt's `summary()`) and $c=1$ for the probit and the graded
      model (the normal-ogive metric exactly); then:
      1. **Reference orientation.** $\bar{\mathbf M}=S^{-1}\sum_s\boldsymbol\Lambda_s
         \boldsymbol\Lambda_s^\top$ is invariant; its $K$ leading eigenvectors and eigenvalues give
         $\mathbf L_0=\mathbf V_K\mathbf E_K^{1/2}$ (principal axes).
      2. **Procrustes.** $\boldsymbol\Lambda_s\mathbf R_s$ with $\mathbf R_s=\mathbf U\mathbf V^\top$
         from the SVD $\boldsymbol\Lambda_s^\top\mathbf L_0=\mathbf U\mathbf D\mathbf V^\top$
         (Schönemann, 1966), which removes the drift along the orbit, so that every draw starts the
         rotation in the same basin. Without it, a criterion with several local minima (geomin)
         would land in different minima for different draws.
      3. **Rotation.** `flexpyirt.rotate(Λ_s R_s, method=rotation, **rotation_options)` from the
         identity start: the same code, criteria, defaults, Newton finish and reflection of
         columns as `FitResult.loadings()` (§41.6). This gives $\boldsymbol\Lambda_s^*$,
         $\boldsymbol\Phi_s$ and $\mathbf T_s$. One call per draw costs about 10 ms for oblimin
         and 40 ms for geomin (8 items, 2 factors; measured 2026-12-04). Vectorizing GPA over draws
         with `jax.vmap` was slower (a vectorized `while_loop` runs until the slowest draw stops)
         and, without the Newton finish, left some geomin draws unconverged, so it is not used.
      4. **Signs and order.** A rotation criterion is invariant under signed permutations of the
         columns, so each draw is matched to a reference by the column permutation $\mathbf P_s$
         and signs $\mathbf S_s$ maximizing $\operatorname{tr}(\mathbf S_s\mathbf P_s^\top
         \boldsymbol\Lambda_s^{*\top}\boldsymbol\Lambda_{\text{ref}})$. This is a linear
         assignment on $|\boldsymbol\Lambda_s^{*\top}\boldsymbol\Lambda_{\text{ref}}|$ (Kuhn, 1955;
         `scipy.optimize.linear_sum_assignment`) with the signs of the matched entries. The first
         reference is the rotation of $\mathbf L_0$; then the reference is the mean of the aligned
         draws, repeated until no draw changes (at most 20 passes). This is the
         sign-and-permutation step of Papastamoulis & Ntzoufras' (2022) rotation–sign–permutation
         algorithm.
      With $\mathbf G_s=\mathbf R_s\mathbf T_s^{-\top}\mathbf P_s\mathbf S_s$ (oblique;
      $\mathbf T_s$ for an orthogonal rotation), the reported slopes are $\mathbf A_s\mathbf G_s$
      (BA-EM's $\mathbf A^*$ of §41.7) and the persons are
      $\mathbf S_s\mathbf P_s^\top\mathbf T_s^\top\mathbf R_s^\top\boldsymbol\theta_{is}$, which
      keeps every $\eta_{ij}$. $\boldsymbol\Phi_s$ is permuted and reflected the same way.
      `rotation="none"` stops after step 2 and step 4 (principal-axis orientation). Unlike BA-EM's
      `"none"`, this does not depend on anchor items.
    - **Summaries.** $\hat R$, bulk and tail ESS, MCSE and quantiles are those of `summary()`
      computed on the aligned draws. The alignment uses all draws through the reference, as every
      relabelling method does (Papastamoulis & Ntzoufras, 2022). Communalities
      $h_{js}^2=\lVert\boldsymbol\lambda_{js}\rVert^2$, intercepts and thresholds are invariant
      and need no alignment (with $\boldsymbol\theta\sim N(\mathbf 0,\mathbf I)$, $d_j$ is unchanged
      by $\mathbf R$). `GibbsResult.loadings` holds $\boldsymbol\Lambda^*_s$ (chains, draws, items,
      $K$), `communality` $h^2_s$, `a` the rotated slopes $\mathbf A_s\mathbf G_s$, and
      `factor_correlation` $\boldsymbol\Phi_s$ (`None` for an orthogonal rotation). `summary()` has
      rows `("F1", item)`, … for the loadings, `("h2", item)`, `("a1", item)`, … and
      `("cor", "F1~F2")`. The running person moments of the kernel are in the sampling orientation,
      so `theta_mean`/`theta_sd` come from the rotated person draws and need `store_theta=True`
      (NaN otherwise).
    - **Moves.** Kept: both links, both item steps, the graded model, the location move (exact; the
      prior mean of $\mathbf a_j$ does not enter) and the per-factor scale moves of item 16 with
      $\boldsymbol\Phi=\mathbf I$. A scale move multiplies a column of $\mathbf A$ by $s>0$ and keeps
      every sign, so its Gamma proposal and slope-prior ratio are those of item 16 with $\mu_a=0$
      and no truncation. A uniformly random rotation of $(\mathbf A,\boldsymbol\theta)$ would be
      accepted with probability 1 and changes no rotated summary, so it is not added.
      **Not offered:** several groups (refused, as BA-EM refuses them for exploratory models,
      §41.3: focal-group means and SDs per factor are not invariant under rotation, so the
      posterior would lose the invariance that the post-processing needs), guessing (as in item 16),
      the Rasch form (no free slopes to rotate) and ASIS (as in item 16).
    - **Kernel.** One static flag, `Moves(unconstrained_slopes=True)`, used only with
      `factors=True`. In the augmented step (binary and graded) it draws $\mathbf a_j$ jointly from
      $N(\mathbf Q_j^{-1}\mathbf t_j,\mathbf Q_j^{-1})$ (Cholesky), and in both collapsed steps it
      drops the positivity rejection. The data carry an all-ones `slope_mask` and the prior
      $\mu_a=0$. Confirmatory and one-factor draws do not pass through the flag, so they are
      unchanged bit for bit. The rotation and alignment are NumPy and SciPy in the Python shell
      (`_gibbs_exploratory.py`), outside jit.
    - **Validation.** The joint-distribution test (item 9) with $K=2$ on rotation-invariant
      statistics: the entries of $\mathbf A\mathbf A^\top$, $\lVert\boldsymbol\theta_i\rVert^2$,
      $\mathbf a_j^\top\boldsymbol\theta_i$ and the intercepts or thresholds, for the plain sweep,
      each move, all moves, the logistic link and graded items, with a broken variant failing it
      (> 8 MCSE). Recovery of the loading matrix up to rotation: Tucker congruence above 0.95 per
      factor after Procrustes to the truth. Agreement of the posterior means of the rotated
      loadings with `fit()` of `with_exploratory_factors` and `loadings()` (logistic 2PL, moderate
      $N$). The alignment on synthetic draws with known permutations and sign flips. Determinism and
      specification errors.
    - **External reference (V95m).** NUTS in NumPyro with the same model and priors (unconstrained
      $\mathbf a_j\sim N(\mathbf 0,\sigma_a^2\mathbf I)$, $\boldsymbol\theta_i\sim N(\mathbf 0,
      \mathbf I)$): `validation/numpyro/v95m_exploratory_reference.py` →
      `tests/reference/gibbs/v95m_exploratory_numpyro.json`. Compared on rotation-invariant
      quantities: communalities, intercepts, the off-diagonal entries of
      $\boldsymbol\Lambda\boldsymbol\Lambda^\top$ and $\lVert\boldsymbol\theta_i\rVert^2$ for a
      subset of persons, as in V95g. The rotated loadings of both samplers, each aligned by the
      procedure above, are compared too.
18. **Stage C: several factors with guessing (decision and implementation, 2026-12-04).** Item 16
    refused the 3PL with `factors=`; this item adds it. `gibbs_probit_3pl` and `gibbs_logistic_3pl`
    take `factors=` and `correlated=` as the 2PL samplers of item 16 do.
    - **Model.** $P(y_{ij}=1\mid\boldsymbol\theta_i)=g_j+(1-g_j)F(\mathbf a_j^\top\boldsymbol\theta_i+
      d_j)$ with $F=\Phi$ or the logistic function, the pattern $\mathbf Q$, $\boldsymbol\theta_i\sim
      N(\mathbf 0,\boldsymbol\Phi)$ and the priors of item 16, and $g_j\sim\mathrm{Beta}(\alpha_g,
      \beta_g)$ of item 15. This is the compensatory multidimensional 3PL that Béguin & Glas (2001)
      sample with the same two augmentations ($W$ and Albert's $Z$, normal ogive).
    - **Given $W$ (decision).** $W_{ij}$ is drawn as in item 15 with the full predictor
      $\eta_{ij}=\mathbf a_j^\top\boldsymbol\theta_i+d_j$. Given $W$,
      $P(W\mid\boldsymbol\theta,\mathbf a,\mathbf d)=\prod F(\eta_{ij})^{W_{ij}}(1-F(\eta_{ij}))^{1-W_{ij}}$
      is the multidimensional 2PL of item 16 with $W$ as the responses, and $g$ enters only through
      its Beta conditional. So every step of item 16 applies unchanged with $W$ in place of $y$: the
      augmentation ($Z$ or $\omega$), the persons' multivariate normal, both item steps (the
      augmented step with its coordinatewise truncated slopes, and the collapsed step with $Z$ or
      $\omega$ integrated out and $W$ kept), and the correlation step, which depends on
      $\boldsymbol\theta$ only. Both links.
    - **Joint step with masked slopes (decision).** As in item 15, the draws given $W$ are followed
      by an independence Metropolis step on $p(\mathbf a_j,d_j,g_j\mid\boldsymbol\theta,\mathbf y)$
      with $W$ and the augmentation integrated out (van Dyk & Park, 2008), now in
      $\mathbf b_j=(\mathbf a_j,d_j,\lambda_j)$, $\lambda_j=\operatorname{logit}g_j$, $K+2$
      coordinates. The target is
      $\sum_im_{ij}\{y_{ij}\log(g_j+(1-g_j)F(\eta_{ij}))+(1-y_{ij})\log((1-g_j)F(-\eta_{ij}))\}$ with
      $\eta_{ij}=(\mathbf q_j\odot\mathbf a_j)^\top\boldsymbol\theta_i+d_j$, plus the normal priors of
      the free slopes and $d_j$, plus $\alpha_g\log g_j+\beta_g\log(1-g_j)$ (the Beta prior times the
      logit's Jacobian $g_j(1-g_j)$). The fixed slopes are padded coordinates, as in the collapsed
      step of item 16: $\eta$ sees $\mathbf q_j\odot\mathbf a_j$, so their gradient and Hessian
      entries are 0, and the Hessian gets $-1$ on their diagonal with no coupling. The eigenvalue
      floor ($10^{-2}$ on the negative Hessian of all $K+2$ coordinates) then leaves them alone
      (eigenvalue 1, an invariant subspace) and acts on the free block only, which is item 15's
      floor restricted to the free coordinates. The start (every free slope at $\mu_a$, $d_j$ from
      the proportion correct with the prior-mean guessing removed, $\sqrt2\,\Phi^{-1}(p_j)$ as in
      item 15, $\lambda_j$ at the prior mean), the Newton steps and the proposal noise are masked,
      so the fixed slopes are 0 at the start, the mode and the proposal and cancel in the ratio.
      Because the floored precision is block diagonal, the proposal on the free coordinates is
      the normal with the free block of the precision. There is **no Jacobian besides the logit's**:
      the mask selects a coordinate subspace, and the free coordinates are the parameters
      themselves. A proposal with any free slope $\le0$ is rejected (each free slope has a prior
      truncated to be positive). With $K=1$ and every item on the factor this is item 15's step.
    - **Moves (decision: unchanged).** The location move ($\boldsymbol\theta_i\mapsto
      \boldsymbol\theta_i-\boldsymbol\mu$, $d_j\mapsto d_j+\mathbf a_j^\top\boldsymbol\mu$) and each
      scale move ($\theta_{ik}\mapsto\theta_{ik}/s$, $a_{jk}\mapsto a_{jk}s$ with $\boldsymbol\Phi$
      fixed) leave every $\eta_{ij}$ unchanged. The cross term $B_k$ of the scale moves comes from the
      persons' prior $N(\mathbf 0,\boldsymbol\Phi)$, not from the likelihood. The correlation step
      changes only $\boldsymbol\Phi$, which is not in the likelihood. None of them moves $g$. So
      $P(\mathbf y\mid\boldsymbol\eta,\mathbf g)$ is invariant under each, and each targets
      $p(\boldsymbol\theta,\mathbf a,\mathbf d,\boldsymbol\Phi\mid\mathbf g,\mathbf y)$ with the
      ratios of item 16; the Beta prior does not enter. $W$ is stale after them and is redrawn at
      the next sweep, as in item 15.
    - **Sweep.** $W$; the augmentation; the persons; the items given $W$; $g\mid W$; the joint step
      (`guessing_step="joint"`, the default); the correlation step; the population step
      (orthogonal factors with groups); the location move; the scale moves. $W$, $g$ and the joint
      step take their random numbers from `fold_in` of the augmentation's key, as in item 15, so
      **with $K=1$ the factor sweep gives the 3PL draws of item 15** (largest relative difference
      $1.3\times10^{-11}$ over 2 chains × 60 sweeps, both links, both `guessing_step` values, both item
      steps, with groups).
    - **Identification (decision).** The conditions of item 16 still hold and are still checked:
      location and scale by the prior, rotation by the zeros of $\mathbf Q$, reflection by the
      positive slopes. Guessing adds no rotational freedom, since $g_j$ belongs to one item and the
      likelihood depends on $\boldsymbol\theta$ only through $\eta$. But $g_j$ is learned from the
      low end of item $j$'s curve along $\mathbf a_j^\top\boldsymbol\theta$, that is, from persons
      who are low on the factors the item loads on, and how well those persons are located depends
      on how many items measure each factor. With two items on a factor, both with lower
      asymptotes, $g_j$, $d_j$ and that factor's slopes trade off, and the factor is mostly
      located through $\boldsymbol\Phi$. **Decision:** with guessing and $K\ge2$, every factor
      needs at least three items with a free slope on it (the three-indicator rule; Bollen, 1989),
      otherwise `IdentificationError`. This is a conservative rule, not a necessary condition (the
      Beta prior keeps the posterior proper). It is not applied with $K=1$, which is item 15 and
      has no such check.
    - **Still refused.** Graded items with guessing and the Rasch form with guessing (item 15);
      correlated factors with several groups, ASIS and the HMC item step with factors (item 16);
      exploratory factors with guessing (item 17, developed in parallel; whichever of the two
      merges second refuses `Moves(unconstrained_slopes=True)` with a `State.g` in `sweep`); the
      4PL.
    - **Kernel.** No new fields. `_sweep_factors` with a `State.g` draws $W$ by
      `_draw_indicators` with the multi-factor predictor, runs the steps of item 16 on $W$, then
      `_draw_guessing` and the new `_joint_guessing_items_factors`. `sweep` no longer refuses
      `Moves(factors=True)` with a `State.g`, and still refuses graded items or `common_slope`
      with it. Two new test-only flags break the sweep on purpose:
      `guessing_all_factors=False` draws $W$ with the first factor's predictor
      $\theta_{i1}a_{j1}+d_j$ only, and `joint_guessing_all_slopes=False` checks only the first
      slope's sign in the joint step, as the one-factor step does.
    - **Result.** As item 16, plus `g` and the rows `("g", item)` of item 15;
      `settings["model"]` is `"3pl"` and `settings["n_factors"]` is $K$.
    - **Validation.** The joint-distribution test (item 9) with the two-factor pattern of item 16
      (two items per factor and a cross-loading item, so three items on each factor) and $g_j$
      from a Beta(2, 5) prior: the sweep given $W$ alone (`guessing_step="conditional"`), each move,
      the collapsed step, the joint step and everything together, probit and logit, correlated and
      orthogonal, and orthogonal factors with three groups. Means and variances of slopes
      (including the cross-loading), an intercept, two guessing parameters, both coordinates of a
      $\theta$ and the correlation within 4 MCSE. Both broken flags must fail it (> 8 MCSE). $K=1$
      against the 3PL kernel of item 15 draw for draw; recovery of loadings, the correlation and
      $g$; determinism and specification errors.
    - **External reference (V95n).** No R package samples this model with these priors (MCMCpack
      has no 3PL; sirt's `mcmc.3pno.testlet` is a probit testlet model with its own priors).
      NUTS in NumPyro with the same model and priors (logistic, two correlated factors with
      cross-loadings): `validation/numpyro/v95n_factors_3pl_reference.py` →
      `tests/reference/gibbs/v95n_factors_3pl_numpyro.json`, compared as in V95g. The ESS and
      $\hat R$ of $g$ and of the correlation are reported for both samplers.
    - **Mixing (measured on V95n).** 600 persons, 10 items, logistic, joint step, 4 chains × 5,000
      draws after 1,000 warm-up (292 s): bulk ESS of $g_j$ 2,393 to 4,322 (median 3,225), largest
      $\hat R$ 1.0020; the correlation 1,057, $\hat R$ 1.0025; slopes and intercepts 1,906 to 3,963.
      Acceptance: joint step 0.78, correlation step 0.98, scale moves 0.88. The correlation has the
      smallest ESS (not compared with the 2PL here); on simulated probit data
      with 4 × 500 draws $\hat R$ reached 1.11, so short probit runs need more draws.
19. **Stage C: correlated factors with several groups (decision and implementation, 2026-12-04).**
    Item 16 refused `factors=` with `correlated=True` together with `group=`. This item lifts that
    refusal for `gibbs_probit_2pl`, `gibbs_logistic_2pl` and `gibbs_probit_graded`. (Items 17 and
    18 are the exploratory models and the factors with guessing; this item does not depend on
    them. The three together, guessing with correlated factors and several groups, are refused
    for now (`SpecificationError` in `_run`): each pair is tested, not the triple.)
    - **What BA-EM does (§15.43, `Model.with_groups`).** Each group's `Normal` applies to every
      factor, the `cor_ij` follow `with_factors(correlated=...)` **in every group, the reference
      group included**, and `Normal.free()` frees a focal group's factor means and variances
      (mirt's `multipleGroup(..., invariance = c(anchors, "free_means", "free_var"))` with
      `COV = F1*F2`). The reference group's means are 0 and its variances 1, so it fixes the
      location and scale of each factor; its correlations stay free.
    - **Model and identification (decision).** The same, as a Bayesian model: the reference group
      ($g=1$) has $\boldsymbol\theta_i\sim N(\mathbf 0,\boldsymbol\Phi_1)$, and each focal group
      $g\ge2$ has $\boldsymbol\theta_i\sim N(\boldsymbol\mu_g,\boldsymbol\Sigma_g)$ with
      $\boldsymbol\Sigma_g=\mathbf D_g\boldsymbol\Phi_g\mathbf D_g$, $\mathbf D_g=
      \operatorname{diag}(\sigma_{g1},\dots,\sigma_{gK})$: its own mean vector, its own SD per factor
      and its own correlation matrix. The location and scale of every factor are fixed by the
      reference group (means 0, SDs 1; §4.5, Mislevy, 1984), the rotation by the zeros of
      $\mathbf Q$ and the reflections by the positive slopes, as in item 16. All item parameters
      are shared by the groups (every item an anchor), which links the focal groups' scales.
      Differences from BA-EM, and why: (a) every focal group's means and SDs are free, as in item
      13 (BA-EM lets a focal group be `Normal.standard()`; the Gibbs samplers have no per-group
      latent specification yet); (b) SDs rather than variances, so that the prior is the
      half-normal-type prior of item 13 on an SD (Gelman, 2006); (c) priors at all. The covariance
      is separated into SDs and a correlation matrix (Barnard, McCulloch & Meng, 2000) rather than
      given an inverse-Wishart prior, so that every group's correlations have the LKJ prior of
      item 16 and are drawn by the same partial-correlation step, the SDs keep the prior of item 13,
      and NumPyro can write the same prior (V95o).
    - **Priors.** $\mu_{gk}\sim N(m_\mu,s_\mu^2)$ and $\sigma_{gk}\sim N(m_\sigma,s_\sigma^2)$
      truncated to $\sigma_{gk}>0$ (the `GibbsPriors` fields of item 13, each factor alike),
      $\boldsymbol\Phi_g\sim\mathrm{LKJ}(\eta)$ for every group including the reference
      (`correlation_concentration`), the items as in item 16, all independent.
    - **Full conditionals.** With $n_g$ persons in group $g$, $\mathbf r_i=\boldsymbol\theta_i-
      \boldsymbol\mu_g$, $\mathbf u_i=\mathbf D_g^{-1}\mathbf r_i$ and $\boldsymbol\Psi_g=
      \boldsymbol\Phi_g^{-1}$:
      1. Persons: item 16 with the person's own prior, $\mathbf P_i=\boldsymbol\Sigma_g^{-1}+
         \sum_jm_{ij}w_{ij}\mathbf a_j\mathbf a_j^\top$ and $\boldsymbol\Sigma_g^{-1}\boldsymbol\mu_g$
         added to $\mathbf r_i$ of item 16 ($g=g(i)$).
      2. Items: unchanged (they depend on $\boldsymbol\theta$ only).
      3. For each focal group, $\boldsymbol\mu_g\mid\boldsymbol\Sigma_g,\boldsymbol\theta\sim
         N(\mathbf P^{-1}\mathbf t,\mathbf P^{-1})$, $\mathbf P=n_g\boldsymbol\Sigma_g^{-1}+
         \mathbf I/s_\mu^2$, $\mathbf t=\boldsymbol\Sigma_g^{-1}\sum_{i\in g}\boldsymbol\theta_i+
         m_\mu\mathbf 1/s_\mu^2$: an exact draw.
      4. For each focal group and $k=1,\dots,K$ in turn, $\sigma_{gk}$ given the rest. In
         $x=-\log\sigma_{gk}$ (the density of $\sigma$ is $\sigma^{-n_g}e^{-\frac12\sum_i\mathbf u_i^\top
         \boldsymbol\Psi_g\mathbf u_i}\pi_\sigma(\sigma)$ and $d\sigma=\sigma\,dx$)
         $$\log\pi(x)=(n_g-1)x-\tfrac12A_{gk}e^{2x}-B_{gk}e^{x}+\log\pi_\sigma(e^{-x}),\quad
         A_{gk}=\Psi_{g,kk}\sum_{i\in g}r_{ik}^2,\ B_{gk}=\sum_{i\in g}r_{ik}\sum_{l\ne k}\Psi_{g,kl}u_{il},$$
         the form of the correlated scale move of item 16 with $n_g-1$ in place of $N-J_k$. The
         proposal is centred and scaled by the Laplace approximation in $x$ of the first three
         terms (mode $e^{\hat x}=(-B+\sqrt{B^2+4A(n_g-1)})/(2A)$, curvature
         $-e^{\hat x}\sqrt{B^2+4A(n_g-1)}$), the independence Metropolis ratio adds the SD prior and
         the proposal densities. **The proposal is a defensive mixture** (Hesterberg, 1995),
         $0.9\,N(\hat x,s^2)+0.1\,t_4(\hat x,s^2)$, not the Laplace normal alone: below the mode the
         target decays like $e^{(n_g-1)x}$, exponentially, which is heavier than a normal tail, so
         an independence step from a current value far below the mode (a chain started at
         $\sigma=1$ when the posterior is near 0.7) has $q(x)$ tens of nats below $\pi(x)$ and
         rejects every proposal; found on simulated data, where all four chains stuck for hundreds
         of sweeps. The $t$ component bounds the importance ratio in that tail; near the mode the
         acceptance is about 0.98. For
         $\boldsymbol\Phi_g=\mathbf I$ the first three terms are the Gamma target of item 13
         ($e^{2x}=\sigma^{-2}\sim\mathrm{Gamma}((n_g-1)/2,A/2)$), approximated here by its Laplace
         proposal; the code of item 13 stays as it is for orthogonal factors.
      5. For every group, the reference included, $\boldsymbol\Phi_g\mid\boldsymbol\mu_g,
         \mathbf D_g,\boldsymbol\theta$: $p(\boldsymbol\theta_{g}\mid\cdot)\propto|\mathbf D_g|^{-n_g}
         |\boldsymbol\Phi_g|^{-n_g/2}\exp(-\frac12\operatorname{tr}\boldsymbol\Phi_g^{-1}\mathbf S_g)$
         with $\mathbf S_g=\sum_{i\in g}\mathbf u_i\mathbf u_i^\top$ ($\mathbf u_i=\boldsymbol\theta_i$
         in the reference group), the same function of $\boldsymbol\Phi_g$ as in item 16 with $N$
         replaced by $n_g$. So the partial-correlation step of item 16 runs per group on
         $(\mathbf S_g,n_g)$, `vmap`ped over the groups. With $n_g<K$ the scatter is singular but
         the posterior is proper (the LKJ prior is); the step's start already has a ridge. The
         focal groups propose from the same defensive mixture (multivariate $t_4$ with the Laplace
         location and scale as the 0.1 component): their correlations follow the focal SDs, and
         while an SD is far off the target in $\operatorname{atanh}z$ is not even concave, so the
         Laplace normal alone stuck there too. The reference group keeps item 16's step unchanged
         (its SDs are fixed at 1), which is what keeps $G=1$ equal to item 16.
      Steps 3–5 come after the items and replace the correlation step and population step of item
      16; they need $n_g\ge2$ (as item 13).
    - **Location move.** $T_{\boldsymbol\mu}$ of item 16 ($\boldsymbol\theta_i-\boldsymbol\mu$, the
      intercepts or thresholds $+\mathbf a_j^\top\boldsymbol\mu$, $\boldsymbol\mu_g-\boldsymbol\mu$).
      The focal persons' priors depend on $\boldsymbol\theta_i-\boldsymbol\mu_g$ only and the
      $\boldsymbol\Sigma_g$ are not moved, so $\pi(\boldsymbol\mu)$ is the normal of item 16 with
      $\boldsymbol\Phi=\boldsymbol\Phi_1$: precision $n_1\boldsymbol\Phi_1^{-1}+\sum_jn_j\mathbf a_j
      \mathbf a_j^\top/\sigma_d^2+(G-1)\mathbf I/s_\mu^2$, an exact draw.
    - **Scale moves**, one per factor: $\theta_{ik}/s$ (every person), $a_{jk}s$, and for the focal
      groups $\mu_{gk}/s$ and $\sigma_{gk}/s$, **every $\boldsymbol\Phi_g$ held fixed**. Then
      $\mathbf u_i$ of a focal person does not change, so its prior density changes only by the
      factor $s$ from $1/\sigma_{gk}$, which gives $s^{\sum_{g\ge2}n_g}$; with $|J|=
      s^{J_k-N-2(G-1)}$ and $v=-\log s$,
      $$\log\pi(v)=(n_1+2(G-1)-J_k)v-\tfrac12A_ke^{2v}-B_ke^{v}+\sum_j\log\pi_a(a_{jk}e^{-v})+
      \sum_{g\ge2}\big(\log\pi_\mu(\mu_{gk}e^{v})+\log\pi_\sigma(\sigma_{gk}e^{v})\big),$$
      $A_k$, $B_k$ those of item 16 over the reference persons with $\boldsymbol\Psi_1$. The proposal
      is item 16's Laplace approximation of the first three terms with $n_1+2(G-1)-J_k$ in place
      of $N-J_k$; the ratio adds the slope and population priors. For $G=1$ this is item 16, for
      $\boldsymbol\Phi_g=\mathbf I$ item 16's orthogonal move with groups. The move needs
      $n_1+2(G-1)>J_k$, checked as before.
    - **Kernel.** No new fields: with groups, `State.correlation` has shape $(G,K,K)$ (entry 0 the
      reference group), and `_sweep_factors` with both `State.group_mean` and `State.correlation`
      selects steps 3–5 (`_population_correlated`) and passes $\boldsymbol\Phi_1$ to the moves.
      That combination raised `SpecificationError` before, so **no existing configuration reaches
      the new code** and their draws are bit-identical. The streams: the population step takes
      `fold_in(key, 1)` of the persons' key, the correlation step `fold_in(key, 2)` as in item 16,
      the reference group's draw using that key itself and focal group $g$ its `fold_in(·, g)`, so
      a **one-group kernel run of the new code** ($G=1$, `State.correlation` of shape $(1,K,K)$)
      equals the correlated sampler of item 16 draw for draw (to rounding). One test-only flag
      breaks it: `population_cross_term=False` drops $B_{gk}$ from step 4 (treats
      $\boldsymbol\Phi_g$ as $\mathbf I$ there); the existing `scale_cross_term=False` and
      `scale_shape_offset` break the scale moves.
    - **Result.** With correlated factors and groups, `GibbsResult.factor_correlation` has shape
      (chains, draws, $G$, $K$, $K$), reference first; `group_mean`/`group_sd` have the factor axis
      of the orthogonal case; `correlation_acceptance` is the mean over the groups and
      `group_sd_acceptance` over the focal groups and factors. `summary()` adds
      `("cor", "g:F1~F2")` per group (the reference group included) and pair, besides the
      orthogonal case's `("group_mean", "g:F1")` and `("group_sd", "g:F1")`.
    - **Validation.** The joint-distribution test (item 9) with the two-factor pattern of item 16
      and three groups (8 reference persons, two focal groups of 4), every $\boldsymbol\Phi_g$ from
      the LKJ prior, focal $\boldsymbol\mu_g$, $\boldsymbol\sigma_g$ from theirs: the plain sweep,
      each move, the collapsed step, all together, the logistic link and graded items: means and
      variances of two slopes, a reference and a focal $\theta$ coordinate, a focal mean, a focal SD
      and the reference and a focal correlation within 4 MCSE. `population_cross_term=False` and a
      scale move with the one-group shape must fail it (> 8 MCSE). Recovery of focal means, SDs and
      correlations on simulated data; the $G=1$ kernel against item 16; determinism; summary rows.
      **Measured (2026-12-04):** all pass; plain sweep largest $|z|$ 1.5; the SD step without $B$
      fails at 17.2 MCSE (a focal SD, LKJ(0.5), 80,000 sweeps), the one-group scale shape at 26.0
      (the variance of a focal mean); existing configurations bit-identical to the code before.
    - **External reference (V95o).** No R package samples this model (item 16). NUTS in NumPyro
      with the same model and priors (a `LKJCholesky(K, η)` per group, focal means `Normal`, SDs
      `TruncatedNormal`, $\boldsymbol\theta_i=\boldsymbol\mu_g+\boldsymbol\sigma_g\circ
      \mathbf L_g\mathbf z_i$): `validation/numpyro/v95o_factors_groups_reference.py` →
      `tests/reference/gibbs/v95o_factors_groups_numpyro.json`, compared as in V95g (means and SDs
      of every free slope, intercept, focal mean and SD and every group's correlation within 4 MCSE
      of the difference, a subset of persons within 4.5). 2026-12-04: 300/150/150 persons, 10 items,
      correlations 0.4/0.7/0.0; NUTS 4 × 25,000, no divergences, largest $\hat R$ 1.0003; largest
      $|z|$ 2.8 (a correlation), persons 2.9, mean $z^2$ of the persons 1.09 / 1.02; acceptance of
      the focal SD and correlation steps 0.97, of the scale moves 0.94.
    - **Still not offered** with groups: everything item 16 does not offer (ASIS, the Rasch form,
      guessing), and per-group latent specifications (a focal group fixed at $N(\mathbf 0,
      \boldsymbol\Phi)$, or equal correlations across groups).
20. **Large-$N$ agreement with BA-EM `fit()` (decision, 2026-12-04).** The step still missing
    before the samplers leave `experimental` (item 1): items 9's joint-distribution tests and the
    NUTS references check each sampler against its own posterior at small $N$, but never against
    the MML estimator the rest of the library is validated by. By the Bernstein–von Mises theorem,
    with many persons and priors that are fixed as $N$ grows, the posterior of the item and
    population parameters is close to $N(\hat{\boldsymbol\xi},\hat{\mathbf V})$ around the MML
    estimate $\hat{\boldsymbol\xi}$ with the inverse observed information $\hat{\mathbf V}$; so the
    posterior mean of each parameter must be within a small fraction of an SE of `fit()`'s
    estimate and its posterior SD close to the SE. This adds tests and documentation only (no
    sampler code): `tests/test_experimental_gibbs_vs_fit.py`, one `slow` test per case.
    - **Cases.** Each simulates its own data (fixed NumPy seed) and runs one Gibbs fit with
      2 chains of 200 warm-up and 500 kept draws (default item step and moves, default priors
      of item 3 / 11 / 13 / 15 / 16 unless stated), and one `fit()` (BA-EM, default quadrature,
      Oakes SEs).

      | Case | Sampler | `fit()` model | $N$ | Items | Compared |
      |---|---|---|---|---|---|
      | logistic 2PL | `gibbs_logistic_2pl` | `TwoPL`, MLE | 5,000 | 10 | $a_j$, $d_j$ |
      | Rasch | `gibbs_logistic_rasch` | `Rasch` (latent variance free), MLE | 5,000 | 10, $\tau=1.3$ | $d_j$, $\tau$ |
      | logistic 3PL | `gibbs_logistic_3pl` | `ThreePL` with the sampler's priors, MAP | 5,000 | 10 | $a_j$, $d_j$, $g_j$ |
      | several groups | `gibbs_probit_2pl(group=)` | normal-ogive 2PL, 3 groups, items equal across groups, MLE | 4,000 + 3,000 + 3,000 | 10 | $a_j$, $d_j$, focal $\mu_g$, $\sigma_g$ |
      | correlated factors | `gibbs_probit_2pl(factors=)` | normal-ogive 2PL, `with_factors` (correlated), MLE | 5,000 | 6 + 6, one cross-loading | free $a_{jk}$, $d_j$, $\rho_{12}$ |
      | graded | `gibbs_probit_graded` | normal-ogive graded, MLE | 5,000 | 6 four-category, 2 binary | $a_j$, $d_{jk}$ |

      $N$ is 5,000–10,000 rather than the 20,000 the agreement would sharpen with, because the
      Pólya–Gamma sampler costs about 2–4 µs per response and sweep on this CPU (the probit about
      0.5 µs): 10,000 × 20 items × 6,000 chain-sweeps took over 15 minutes. Several groups have
      $10{,}000$ persons since the focal parameters are informed by their own groups only.
    - **Probit against logit (decision).** `fit()` has no normal-ogive model, and comparing a
      probit posterior with a logistic MLE through $D=1.702$ is no test: the two ogives differ by
      up to 0.01 in probability, which at these $N$ moves the estimates by several SEs. Instead the
      test file defines `NormalOgiveGraded`, a normal-ogive graded item model written against the
      public item-model contract (§20): its kernel is the built-in graded kernel with `log_ndtr` in
      place of `log_sigmoid`, and with two categories it is the probit 2PL ($d=d_1$). `fit()`'s
      EM, SEs, groups and factors are generic in the kernel (§20; the re-implemented 2PL and GRM of
      `test_custom_items.py` reproduce the built-ins to machine precision), and a unit test checks
      the kernel's category probabilities against $\Phi$ directly. So the several-groups,
      correlated-factor and graded cases run on the probit samplers, which are also 5–8 times
      cheaper; the logit link is covered by the 2PL, Rasch and 3PL cases. The logistic graded model
      has no sampler (item 14).
    - **Priors (decision).** MLE for all cases but the 3PL; the samplers keep their default priors
      ($a_j\sim N^+(1,1)$, $d_j\sim N(0,2^2)$, $\tau\sim N^+(1,1)$, $\mu_g\sim N(0,2^2)$,
      $\sigma_g\sim N^+(1,1)$, LKJ(1)). These are fixed as $N$ grows, so they move the posterior
      mean by $O(1/N)$, i.e. $O(N^{-1/2})$ SEs: to first order the shift is
      $\hat V\,\partial\log\pi(\hat\xi)$, which is $\mathrm{SE}\cdot|\partial\log\pi|$ in SE
      units. With SEs below 0.06 here, slopes in $(0.5,2.2)$ ($|\partial\log\pi|=|a-1|\le1.2$) and
      intercepts in $(-3,3)$ ($|d|/4\le0.75$), the shift is at most about 0.07 SE (0.03 for a
      typical item); for $\mu_g$, $\sigma_g$ and $\tau$ below 0.02 SE; LKJ(1) is flat. The 3PL is
      different: $g_j$ is weakly identified at any practical $N$ (its MLE often sits on the
      boundary or far off), so its prior is not weak, and `fit()` is given the sampler's priors
      (`NormalPrior(1, 1)` on $a$ — the truncation at 0 is a constant where $a>0$ —,
      `NormalPrior(0, 2)` on $d$, `BetaPrior(5, 17)` on $g$; `fit()` takes them on the natural
      scale without a Jacobian, §4.7, as the sampler's posterior). Then `fit()` is the posterior
      mode and its SEs come from the curvature of the log posterior, and BvM compares the
      posterior mean with the mode of the same posterior. No prior on latent parameters can be
      given to `fit()`, which is why the other cases are MLE: their latent priors could not be
      matched anyway.
    - **Tolerances (decision).** For each parameter $x$ with $\hat x$ and $\widehat{\mathrm{SE}}$
      from `fit()`, posterior mean $\bar x$ and SD $s_x$ over all draws:
      $$z=\frac{|\bar x-\hat x|}{\widehat{\mathrm{SE}}}<0.2+4\,
      \frac{\mathrm{MCSE}(\bar x)}{\widehat{\mathrm{SE}}},\qquad
      \Big|\frac{s_x}{\widehat{\mathrm{SE}}}-1\Big|<0.1+4\,\frac{\mathrm{MCSE}(s_x)}{s_x},$$
      MCSEs from the bulk ESS (item 8). The systematic budgets: the mean differs from the MLE by
      the prior shift above ($\le0.07$ SE) plus the mean–mode difference of a posterior whose
      skewness is $O(N^{-1/2})$ (about $\gamma/2$ SDs; $\le0.05$ SE at these $N$ for the 2PL-type
      parameters), plus quadrature error (61 nodes on $[-6,6]$, $31^2$ for two factors: negligible),
      so 0.2 is about twice their sum. For the SD, the posterior SD and the inverse observed
      information agree to $O(N^{-1/2})$ relative, a few percent here, and the prior curvature
      adds $O(1/N)$; 0.1 allows for it. The Monte Carlo term: with 2 × 500 draws and bulk ESS of
      roughly 300–1,000, $\mathrm{MCSE}/s\approx0.03$–$0.06$, so 4 MCSE stays above the largest of
      the 30–40 standardized errors per case (and covers the error of the MCSE itself), as in
      item 9. These are fixed before the results; a parameter outside them is reported as a
      finding, not absorbed by loosening.
    - **Not covered.** The probit 2PL and probit 3PL without groups or factors (the probit link is
      covered through the groups, factors and graded cases; the 3PL guessing step is covered by the
      logistic 3PL), `item_step="hmc"` and ASIS (other item steps of the same posterior), orthogonal
      factors with groups, and the open PRs' exploratory models (item 17), factors with guessing
      (item 18) and correlated factors with groups (item 19), which can add a case here when they
      land. The persons' posteriors are not compared: their posteriors stay wide at any $N$ (fixed
      test length), so BvM does not apply.
    - **ESS floor (decision after the first runs, 2026-12-04).** The Monte Carlo allowance is only as
      good as the MCSE, which needs a reasonable ESS. The first 3PL run (8,000 persons) had ESS
      11–112 per 1,000 draws, so its allowance reached 1.2 SE and the check was nearly empty. The
      test therefore also requires `ess_basic` (the ESS of `mcse_mean`) of at least 50 for every
      compared parameter (the allowance is then at most $4/\sqrt{50}=0.57$ SE); the other cases have
      89 or more. The 3PL cannot meet it at a test's cost (a 10-fold longer run), so its floor is 10
      and its check is weaker; this is reported as a finding below, not a tolerance. The 3PL case
      moved from 8,000 to 5,000 persons: the ESS was no better at 8,000 and the run cost 1.6 times as
      much.
    - **Results (2026-12-04).** 2 chains × 500 draws, on 4 cores of a shared, heavily loaded VM
      (times are wall clock there; the Gibbs run is nearly all of it, `fit()` takes 10–35 s). $z$ and
      the SD ratio as defined above; "limit" is the parameter's own allowance at the largest value;
      ESS is `ess_basic`. Every parameter is within its limits.

      | Case | Parameters | mean $z$ | max $z$ (limit) | SD ratio range | max $\lvert$ratio $-1\rvert$ (limit) | min ESS | Time |
      |---|---|---|---|---|---|---|---|
      | logistic 2PL | 20 | 0.035 | 0.10 (0.42) | 0.95–1.05 | 0.054 (0.21) | 246 | 6.5 min |
      | Rasch | 11 | 0.039 | 0.10 (0.32) | 0.97–1.02 | 0.027 (0.20) | 527 | 5.4 min |
      | logistic 3PL | 30 | 0.223 | 0.63 (0.84) | 0.92–1.17 | 0.171 (0.34) | 25 | 7.0 min |
      | several groups | 24 | 0.064 | 0.15 (0.42) | 0.95–1.07 | 0.065 (0.27) | 114 | 4.5–17 min |
      | correlated factors | 26 | 0.059 | 0.21 (0.52) | 0.90–1.06 | 0.096 (0.21) | 89 | 1.8 min |
      | probit graded | 28 | 0.049 | 0.17 (0.45) | 0.94–1.05 | 0.062 (0.19) | 281 | 3.4 min |

      The focal groups (several groups): $\mu_{\text{high}}$ 0.477 against 0.477 ($z=0.01$),
      $\sigma_{\text{high}}$ 1.191 against 1.193 (0.06), $\mu_{\text{low}}$ −0.330 against −0.333
      (0.09), $\sigma_{\text{low}}$ 0.799 against 0.801 (0.11); the factor correlation 0.398
      against 0.397 (0.07); Rasch's $\tau$ 1.318 against 1.317 (0.06). For the five 2PL-type cases
      the mean $z$ of 0.035–0.064 is what Monte Carlo error alone gives (MCSE 0.03–0.06 SE), so
      the systematic difference is far below the 0.2 budget, and the SD ratios scatter around 1
      within their MCSEs. The several-groups time varied fourfold with the load of the VM. On the
      same VM when it was quiet (all 16 cores), `pytest -n 0` runs the module in 8.5 minutes: 40–130 s
      per case (the logistic cases are the slowest), peak memory 1.8 GB.
    - **Findings (3PL).** (1) **The 3PL item block mixes slowly at large $N$**: ESS 25–120 per
      1,000 draws at 5,000 persons and 11–112 at 8,000 for the logistic link, 9–124 at 8,000 for the
      probit (`gibbs_probit_3pl`, same settings), and 256–811 per 8,000 draws in the long run below,
      that is 3–12% of the draws, against 9–90% for the other models. The cause is not investigated
      here (no sampler code in this item; the item steps are those of item 15); it makes the 3PL
      case the costliest and its test the weakest (allowance up to 0.97 SE).
      (2) **The 3PL posterior means sit systematically off the MAP, by up to a quarter of an SE.**
      The short test run gave $z$ up to 0.63 (item 9), within the limits only through the Monte
      Carlo allowance, so the same case was rerun offline with 2 chains × 4,000 draws after 500
      warm-up (ESS 256–811; 28 minutes on 8 cores): mean $z$ 0.14, max 0.25 (item 9's $a$, limit
      0.39), SD ratios 0.92–1.07, so the 0.63 was Monte Carlo error. What remains is not noise: for
      all 10 items the posterior mean of $a_j$ is above the MAP (by 0.12–0.26 SE) and that of $d_j$
      below (0.10–0.23 SE), while $g_j$ agrees (0.00–0.12 SE). Sign and size match the mean–mode
      shift of a skewed posterior, $\gamma s/2$ in SE units from the draws' marginal skewness
      $\gamma$: 0.15–0.31 for $a_j$ ($\gamma\approx0.3$–$0.6$) and −0.07 to −0.19 for $d_j$. (The
      heuristic does not fit $g_j$, whose marginal skewness of about −0.4 would predict a shift
      below the MAP; $g_j$ is bounded and enters with a Beta prior, and the joint mode is what
      `fit()` finds, so marginal skewness need not locate it.) The 3PL posterior at 5,000 persons
      is visibly non-normal, more than the 2PL-type models' (whose mean $z$ of 0.04–0.06 leaves no
      room for a systematic shift beyond Monte Carlo error), so its systematic difference slightly
      exceeds the 0.2 SE budget of the tolerance (0.25 for the worst parameter). That is a property of the posterior, not of the
      sampler: the posterior mean and the posterior mode are different estimates, and BvM only
      makes them meet as $N$ grows (the 8,000-person run's max of 0.37 at ESS ~50 does not resolve
      it). The tolerance is not changed; the short test passes within its Monte Carlo allowance,
      and the long-run values are recorded here.
    - **Re-measured after item 22 (2026-12-14).** The results and findings above were measured
      before the marginal person step of item 22 (#263), which changed the one-factor 3PL sweep.
      The same logistic 3PL case with the current sampler (same data, key and settings; 4.2 minutes
      on 16 cores with another job running): mean $z$ 0.160, max $z$ 0.44 (limit 0.65), SD ratios
      0.86–1.13, max $\lvert$ratio $-1\rvert$ 0.141 (limit 0.34), ESS 30–147 per 1,000 draws
      (25–120 before). Every parameter is within its limits. Finding (1) still holds at this $N$:
      the ESS is 3–15% of the draws, so the floor of 10 and the weaker check stay. The 8,000-person
      runs, the probit run and the long run of finding (2) were not repeated; finding (2) is a
      property of the posterior and does not depend on the sweep. The other five cases do not use
      the 3PL sweep.
21. **Stage C: several groups for Rasch (decision and implementation, 2026-12-04).**
    `gibbs_logistic_rasch` takes `group=` and `reference_group=` as the 2PL samplers do (item 13).
    This settles the open point of item 12, piece 1.
    - **Model (that of `fit()`).** The multiple-group Rasch model of the BA-EM path (§4.5):
      slopes fixed at 1, $\theta_i\sim N(\mu_{g(i)},\sigma_{g(i)}^2)$, the reference group with
      mean $\mu_1=0$ and **SD $\sigma_1=\tau$ free** (the slopes set the scale, as in item 11),
      every focal group's mean and SD free. In `fit()` this is
      `Model.uniform(Rasch()).with_groups(ref=Normal(free_var=True), focal=Normal.free())` with
      every item equal across groups (`equal_across_groups(items=None)`; the Gibbs samplers have no
      group-specific items). `fit()` has no priors, so for large $N$ the posterior means approach
      its estimates of $\tau^2$ (the reference group's `var`), $\mu_g$ and $\sigma_g^2$.
    - **Parameterization (decision): the groups' parameters on the $z$ scale.** Item 11 runs
      the Rasch model as a 2PL with one common slope, $\theta_i=\tau z_i$. With groups the persons
      are $z_i\sim N(m_{g(i)},s_{g(i)}^2)$ with $m_1=0$, $s_1=1$, so that $m_g=\mu_g/\tau$ (the
      focal group's mean difference in units of the reference SD, a standardized mean difference)
      and $s_g=\sigma_g/\tau$ (the ratio of the SDs). The priors are put on these:
      $m_g\sim N(m_\mu,s_\mu^2)$ and $s_g\sim N(m_\sigma,s_\sigma^2)$ truncated to $s_g>0$ (the
      `group_*` fields of `GibbsPriors`, defaults $N(0,2^2)$ and $N^+(1,1)$ as in item 13), and
      $\tau\sim N^+(\mu_a,\sigma_a^2)$ as in item 11, all independent. The alternative was to
      put the priors on the $\theta$ scale ($\mu_g$, $\sigma_g$ in logits, independent of
      $\tau$). It is rejected for three reasons. (1) In the sampler's coordinates $(m_g,s_g)$ a
      $\theta$-scale prior has density $\pi_\mu(\tau m_g)\,\pi_\sigma(\tau s_g)\,\tau^2$, so
      $\tau$ would enter the conditional of the item block. The exact block of item 11 would
      become a Metropolis step, and the collapsed slope step would gain $2(G-1)$ terms. With
      the $z$-scale priors the item block does not see the groups at all. (2) With the $z$-scale
      priors, every step is a step of item 13 with $a_j=\tau$ and $K=1$ free slope (below), so the
      joint-distribution tests of items 11 and 13 keep covering the shared code. (3) The scale of
      the Rasch model is itself a parameter ($\tau$). A prior relative to the reference group's
      SD is invariant to that scale, which is the usual way of writing a prior for a group
      difference (a standardized effect size). The cost is that the implied prior of $\mu_g$ in
      logits scales with $\tau$ (its SD is $s_\mu\tau$), which the docstring states.
    - **Full conditionals.** These are the steps of item 13 on the $z$ scale with the common
      slope of item 11:
      $z_i\mid\cdot$ is item 13.1 with $a_j=\tau$ and the prior $N(m_g,s_g^2)$, and the items are
      item 11 unchanged (augmented or collapsed; they condition on $\mathbf z$ only). $m_g$ and
      $s_g$ are drawn as $\mu_g$ and $\sigma_g$ in items 13.3–4 with $z$ in place of $\theta$:
      an exact normal draw, and an independence Metropolis step with the Gamma proposal, whose
      acceptance ratio is $\pi_\sigma(s_g')/\pi_\sigma(s_g)$.
    - **Group moves.** Both carry the $z$-scale population parameters along, as in item 13.
      *Location* $T_\mu$: $z_i\mapsto z_i-\mu$, $d_j\mapsto d_j+\tau\mu$, $m_g\mapsto m_g-\mu$.
      $\pi(\mu)$ is normal with precision $n_1+J\tau^2/\sigma_d^2+(G-1)/s_\mu^2$, an exact draw.
      *Scale* $T_s$: $z_i\mapsto z_i/s$, $\tau\mapsto\tau s$, $m_g\mapsto m_g/s$,
      $s_g\mapsto s_g/s$. With one slope, $|J_s|=s^{1-N-2(G-1)}$, and the focal persons'
      normalizing constants give $s^{\sum_{g\ge2}n_g}$, so
      $$\pi(s)\propto s^{-n_1-2(G-1)}\exp\!\big(-\tfrac{S_1}{2s^2}\big)\,\pi_a(\tau s)
      \prod_{g\ge2}\pi_\mu(m_g/s)\,\pi_\sigma(s_g/s),\qquad S_1=\sum_{i\in1}z_i^2.$$
      The proposal is $s^{-2}\sim\mathrm{Gamma}\big((n_1+2(G-1)-1)/2,\ S_1/2\big)$, and the
      acceptance ratio collects the priors of $\tau$, $m_g$ and $s_g$. This is item 13 with
      $K=1$, and item 11 for $G=1$. The move needs $n_1+2(G-1)>1$, which always holds with two
      groups. Along $T_s$ the quantities $\theta_i=\tau z_i$, $\mu_g=\tau m_g$ and
      $\sigma_g=\tau s_g$ do not change, so the move draws $\tau$ given the $\theta$-scale
      quantities, the centered half of item 11, reason (2). The item block draws $\tau$ given
      $\mathbf z$ and carries $\mu_g$ and $\sigma_g$ along with $\tau$.
    - **Reported quantities.** Every draw is mapped to the $\theta$ scale, as $\theta_i=\tau z_i$
      in item 11: `latent_sd` holds $\tau$ (the reference group's SD), and `group_mean` and
      `group_sd` hold $\mu_g=\tau m_g$ and $\sigma_g=\tau s_g$. The reference column is $0$ and
      $\tau$, so `group_sd[..., 0]` equals `latent_sd`, unlike the 2PL's fixed 1. These are
      exact draws of the $\theta$-scale posterior and correspond row for row to `fit()`'s latent
      parameters (`var` $=\tau^2$, $\sigma_g^2$). The $z$-scale ratios are `group_mean /
      latent_sd` and `group_sd / latent_sd`. `summary()` lists `d`, `latent_sd`, and `group_mean`
      and `group_sd` per focal group.
    - **Kernel.** `sweep` no longer refuses `Moves(common_slope=True)` with groups; the steps
      above are the existing functions with the common slope. `run_chains` multiplies
      `group_mean` and `group_sd` by $\tau$ when `common_slope` is set and groups are present, as
      it does for $\theta$. Both are trace-time branches on flags that no existing configuration
      sets together, so every existing configuration gives the same draws, bit for bit (checked
      against develop on fixed keys).
    - **Validation.** The joint-distribution test of item 9 with three groups (common slope,
      logistic), for the plain sweep, each move, the collapsed step and all together. It checks
      the means and variances of $\tau$, $d_1$, the $z$ of a reference and of a focal person,
      $m_2$ and $s_2$ against the prior within 4 MCSE. A scale move with the one-group shape
      (offset $-(G-1)$) and a location move that leaves the $m_g$ in place must both fail it
      (> 8 MCSE). Recovery of $\tau$, $\mu_g$ and $\sigma_g$ on simulated data with both item
      steps. One-group runs match draw for draw, and determinism and missing responses are
      checked as in item 13.
    - **External reference (V95p).** As for items 11 and 13, no R package samples this model
      with matching priors, so the reference is NUTS in NumPyro with the same model and priors:
      $\tau\sim N^+(1,1)$, $d_j\sim N(0,2^2)$, $m_g\sim N(0,2^2)$, $s_g\sim N^+(1,1)$,
      $z_i=m_g+s_ge_i$, $e_i\sim N(0,1)$, and Bernoulli-logit$(\tau z_i+d_j)$. The script
      `validation/numpyro/v95p_rasch_groups_reference.py` writes
      `tests/reference/gibbs/v95p_rasch_groups_numpyro.json`, compared as in V95g: the
      posterior means and SDs of $\tau$, every $d_j$, $\mu_g$ and $\sigma_g$ ($\theta$ scale)
      within 4 MCSE of the difference, every person within 4.5. Case: 250/150/100 persons, 8
      items, $\tau=1.3$, 5% missing; NUTS 4 × 20,000 draws thinned by 2 (no divergences, largest
      $\hat R$ 1.0004) against 4 × 5,000 Gibbs draws (2026-12-04: largest 1.2 for $\tau$, 2.5 for
      the intercepts, 1.8 for $\mu_g$ and $\sigma_g$, 3.6 for the persons, mean $z^2$ 1.12). The
      joint-distribution test: largest 1.9 for the correct sweeps, 26 and 69 MCSE for the broken
      location and scale moves.

22. **Mixing of the easy 3PL items: a marginal person step (decision and implementation, 2026-12-10; #263).**
    - **Problem (measured).** At the design of #263 (3,000 persons, 12 items, $g_j=0.2$, probit,
      4 chains × 1,500 draws after 1,500 warm-up, defaults) the worst item (item 4, $a=0.99$,
      $d=0.70$) has bulk ESS 28 for $d$ and $g$ and 57 for $a$ (largest $\hat R$ 1.10); hard items
      are fine. The joint step of item 15 is not the cause: given $\boldsymbol\theta$ it is an
      almost exact draw of $(a_j,d_j,g_j)$ (acceptance 0.87), so the chain is slow only through
      $\boldsymbol\theta$. The persons are drawn given $W$ (and $Z$), and $W$ given $\theta$ and the
      items. For an easy item most correct responses could be guesses or knowledge, and $W$ is
      what separates $d_j$ from $g_j$: a $W$ that is stale for several sweeps pins $\theta_i$ and
      so $(a_j,d_j,g_j)$, the augmentation coupling of item 5 for the third time. Acceptance rates
      cannot show it.
    - **Options.** (a) Reparameterise $(d_j,g_j)$: the ridge is not the slow direction, since the
      joint step already moves along it. (b) More joint steps per sweep: given the same
      $\boldsymbol\theta$ they only repeat the same near-independent draw. (c) **Draw $\theta_i$ with
      $W$ integrated out**, after the items. Chosen: it targets the cause, adds one vectorised
      step over persons and no new tuning parameter.
    - **Step.** For each person independently, with $(a,d,g)$ at their new values and
      $\pi_{ij}=g_j+(1-g_j)F(a_j\theta_i+d_j)$,
      $$p(\theta_i\mid\mathbf y_i,\cdot)\propto N(\theta_i;\mu_{g(i)},\sigma_{g(i)}^2)
      \prod_j\pi_{ij}^{m_{ij}y_{ij}}(1-\pi_{ij})^{m_{ij}(1-y_{ij})}.$$
      Independence Metropolis with a normal (Laplace) proposal: damped Newton steps (step length
      at most 1, `newton_steps` of them) from the prior mean to the mode, the negative curvature
      floored at the prior precision, the proposal $N(\text{mode},1/\text{curvature})$. The start
      depends on neither the current $\theta_i$ nor $W$, so the proposal is independent of the
      state and the step leaves the posterior invariant. With several groups the prior of the
      person's own group is used. It follows the joint step (so it uses the final $a,d,g$), and
      $W$, already stale, is redrawn at the next sweep. It runs on the one-factor 3PL, both links,
      and also in the factor sweep when there is exactly one factor (`factors=` with one factor),
      with the same key, so that sampler still gives the draws of the one without factors
      (fixed 2026-12-14; the step had been left out of the factor sweep). The several-factor 3PL
      (items 16 and 18) is unchanged.
    - **Kernel.** `Moves(marginal_theta=True)` (default); `theta_proposal_ratio=False` is a
      test-only flag that drops the proposal density from the ratio. The step takes its random
      numbers from `fold_in(key_z, 4)`, so draws of models without guessing are bit-identical.
    - **Result (measured).** Same design and key: minimum bulk ESS over all parameters 28 → 165,
      largest $\hat R$ 1.10 → 1.02; item 4: $d$ 29 → 185, $g$ 28 → 165, $a$ 57 → over 300. Time
      170 s → 290 s (+70%). Posterior means of item 4: $d$ 0.618 → 0.637, $g$ 0.228 → 0.216,
      within the old chain's uncertainty (the old chain's own MCSE is about 0.02).
    - **Validation.** The joint-distribution test of item 9 with the new step alone, with all
      moves, logistic and with three groups (means and variances within 4 MCSE); the step without
      its proposal density fails it (> 8 MCSE). A slow test on the design of #263 requires the
      minimum bulk ESS to be at least 3 times that without the step, the posterior means of $a$ and
      $d$ to agree with those of the old sampler within 4 combined MCSE, and the true values to lie
      in the 99% intervals.
    - **Not done.** The several-factor 3PL, whose ESS is checked in item 18 (> 200 on $g$ and the
      correlation) and has no measured problem. The step is experimental like the rest, not in the
      README.
23. **3PL mixing: diagnosis and a joint person–item HMC step (decision, 2026-12-04).** The
    large-$N$ check of item 20 found ESS of 3–12% of the draws for the 3PL item parameters, against
    9–90% for the other models. This item finds the cause and adds an opt-in step that removes most
    of it.
    - **Measured (diagnosis).** The data of item 20's 3PL case (10 items, $a\in[1.2,2.2]$ on the
      logistic scale, divided by 1.702 for the probit, $b\in[-0.5,1.5]$, $g\in[0.15,0.25]$,
      $\theta\sim N(0,1)$), `gibbs_probit_3pl` with its defaults (collapsed item step, joint
      guessing step, both moves), 2 chains × 1,000 draws after 500 warm-up sweeps, `store_theta`.
      Bulk ESS per draw (smallest / median over the 10 items), the median lag-1 autocorrelation of
      $a_j$, the joint step's acceptance, and the median over items of the posterior correlations
      of $d_j$ and $a_j$ with $\mathrm{logit}\,g_j$:

      | $N$ | `guessing_step` | ESS $a$ | ESS $d$ | ESS $g$ | lag-1 $a$ | acceptance | $r(d,g)$ | $r(a,g)$ |
      |---|---|---|---|---|---|---|---|---|
      | 1,000 | joint | 0.030 / 0.044 | 0.023 / 0.043 | 0.024 / 0.053 | 0.77 | 0.79 | −0.83 | 0.69 |
      | 3,000 | joint | 0.029 / 0.038 | 0.018 / 0.029 | 0.017 / 0.034 | 0.74 | 0.85 | −0.90 | 0.77 |
      | 8,000 | joint | 0.010 / 0.029 | 0.006 / 0.024 | 0.006 / 0.022 | 0.78 | 0.90 | −0.94 | 0.84 |
      | 1,000 | conditional | 0.005 / 0.013 | 0.004 / 0.011 | 0.005 / 0.013 | 0.91 | – | −0.84 | 0.67 |
      | 8,000 | conditional | 0.003 / 0.007 | 0.003 / 0.007 | 0.003 / 0.007 | 0.93 | – | −0.95 | 0.85 |

      The ESS per draw is already low at $N=1000$ and falls only slowly with $N$; the
      autocorrelation does not grow. The location and scale of $\boldsymbol\theta$ mix freely
      (ESS of $\bar\theta$ and $\mathrm{sd}(\theta)$ 0.8–1.0 per draw at every $N$), so the
      ridge of item 5 (i) is not the cause. Each person mixes slowly: ESS of single $\theta_i$
      0.06–0.17 per draw. Four isolating runs (prototypes on the same data and settings, $N=1000$
      unless stated) separate the candidate causes:
      1. *The item step alone.* With $\boldsymbol\theta$ fixed at its true value, the joint step
         is near-independent draws from $p(a_j,d_j,g_j\mid\boldsymbol\theta,\mathbf y)$: median
         ESS of $a_j$ 0.26 per draw at $N=1000$ and 0.69 at $N=8000$, acceptance 0.77 and 0.89
         (a few hard items stay lower at $N=1000$: smallest ESS 0.04). The Laplace proposal
         improves with $N$ (Bernstein–von Mises), so a poor proposal (candidate ii) is not what
         makes the large-$N$ chains slow.
      2. *$W$ integrated out of the person step.* Drawing each $\theta_i$ from
         $p(\theta_i\mid\mathbf y_i,\mathbf a,\mathbf d,\mathbf g)$ (a fine grid) in place of
         $\theta_i\mid W$, then the joint step and the moves: ESS of single $\theta_i$ rises from
         about 0.1 to 0.75–1.0 per draw, and that of the items from 0.027 / 0.042 to
         0.062 / 0.113, but the lag-1 autocorrelation of $a_j$ stays at 0.78. The indicators
         (candidate i) cost a factor of about 2.5 through the persons, not the rate.
      3. *Longer test.* 30 items of the same design, $N=1000$, default sweep: ESS of $a_j$
         0.074 / 0.108 per draw and lag-1 autocorrelation 0.51 (against 0.77 with 10 items).
      4. *Joint sampling of persons and items.* NUTS on $(\boldsymbol\theta,\mathbf a,\mathbf d,
         \mathrm{logit}\,\mathbf g)$ (V95k: 600 persons, 10 items) reaches ESS 0.28–0.62 per draw
         for every item parameter.

      **Cause.** Once the item step is near-exact given $\boldsymbol\theta$ and $W$ is integrated
      out, what is left is a two-block Gibbs sampler, $\boldsymbol\theta\mid\text{items}$ then
      $\text{items}\mid\boldsymbol\theta$. Its lag-1 autocorrelation is the fraction of the item
      parameters' information that is missing because $\boldsymbol\theta$ is latent (Liu, Wong &
      Kong, 1994). That fraction depends on how well a person's responses fix $\theta_i$, so on
      the number of items, not on $N$: it is about 0.77 with 10 3PL items and 0.51 with 30. The
      3PL is worse than the 2PL because guessing makes each response carry less information about
      $\theta_i$. The missing information lies along the $(a_j,d_j,g_j)$ ridge (candidate iii;
      $r(d,g)$ reaches −0.94 at $N=8000$): imputed persons whose low scores are explained by
      guessing fix a lower curve, and that fixes $g_j$. The affine group moves cannot travel this
      ridge because it is not an orbit of a transformation of $\boldsymbol\theta$. The latent
      indicators add a second, slower layer on the person side (point 2). No step that updates
      the items given $\boldsymbol\theta$ can beat point 2's numbers, whatever its proposal (a
      $t$ mixture, HMC on the items, a move along $(d_j,g_j)$ given $\boldsymbol\theta$). To beat
      them, the persons and the items have to move together.
    - **Decision: `guessing_step="hmc"`.** A static HMC transition (Neal, 2011) on the persons
      and the items jointly, with $W$ and $Z$ (or $\omega$) integrated out, followed by the
      location and scale moves. Opt-in for the one-group, one-factor 3PL, both links.
      - *Target.* $x=(\boldsymbol\theta,\mathbf u,\mathbf d,\boldsymbol\lambda)$, $u_j=\log a_j$,
        $\lambda_j=\mathrm{logit}\,g_j$, with log density
        $\sum_{ij}m_{ij}\log P(y_{ij}\mid\eta_{ij},g_j)-\tfrac12\sum_i\theta_i^2$ plus the item
        priors and Jacobians: $\log\pi_a(e^{u_j})+u_j$, the normal prior of $d_j$, and
        $\alpha_g\log g_j+\beta_g\log(1-g_j)$ (item 15's joint-step target, summed over items,
        plus the persons). Gradients come from autodiff, one backward pass for all $N+3J$
        coordinates.
      - *Metric.* Block-diagonal: one variance per person and a dense $3\times3$ covariance per
        item, applied by whitening ($\theta_i=s_iz_i$, $x_j=\mathbf L_jz_j$). Unlike the item-only
        HMC of item 5, this step targets the joint posterior itself, so the warm-up sample
        covariance is the right estimate (Stan's choice; Betancourt, 2017). It is regularized as
        in Stan, $\tfrac{n}{n+5}\hat{\boldsymbol\Sigma}+10^{-3}\tfrac{5}{n+5}\mathbf I$. Before the
        first estimate, it is the inverse of the current curvature (person: the diagonal of the
        Hessian; item: its $3\times3$ block; both with eigenvalues floored as in the joint step),
        recomputed every sweep. A metric from the averaged curvature instead was measured and does
        no better (step size 0.20 against 0.16). The step size is set by the local non-Gaussian
        shape of the 3PL conditionals: at a draw, the stiffest whitened direction was one item
        block with the covariance metric, and with the curvature metric one low-scoring person
        whose conditional of $\theta_i$ has a sharp edge.
      - *Trajectory.* The number of leapfrog steps is drawn each sweep uniformly from
        $\{1,\dots,2\bar L\}$, $\bar L=\mathrm{clip}(\mathrm{round}(\pi/\epsilon),1,64)$,
        independently of the state, so the integration time is uniform on about $(0,2\pi)$.
        Each fixed number of steps gives a reversible kernel that leaves the target invariant,
        so the random mixture of them does too (Neal, 2011; Bou-Rabee & Sanz-Serna, 2017). A
        fixed integration time is wrong here: nearly Gaussian $\theta_i$ of unit whitened scale
        return to their start after $2\pi$. Measured at $N=1000$ with a fixed $T=6.4$, single
        $\theta_i$ had ESS 0.09–0.25 per draw for four of the five persons tracked, against
        0.5–0.8 with the random number of steps.
      - *Adaptation, warm-up only* (as item 5's HMC). Dual averaging of one step size per chain
        (Hoffman & Gelman, 2014; target 0.8, $\epsilon_0=0.1$). Sweeps $[0.15W,0.75W)$ accumulate
        the sample moments of $\theta_i$ and $(u_j,d_j,\lambda_j)$ (Welford). At $0.75W$ the
        metric is fixed and dual averaging restarts. At $W$ the step size is fixed to the averaged
        iterate. Kept draws use fixed tuning, so the kept chain is a valid MCMC. Requires
        `n_warmup >= 20`.
      - *Group moves.* The location and scale moves of item 5 follow each transition. They leave
        every $\eta_{ij}$, hence the 3PL likelihood, unchanged and are valid on their own.
      - *Prototype (same data and settings, `ESS` smallest / median of $a_j$ per draw, seconds of
        a compiled run on this shared VM).*

        | link | $N$ | step | ESS $a$ | ESS $d$ | ESS $g$ | s | ESS/s $a$ smallest / median |
        |---|---|---|---|---|---|---|---|
        | probit | 1,000 | joint | 0.027 / 0.042 | 0.024 / 0.035 | 0.024 / 0.045 | 65.5 | 0.8 / 1.3 |
        | probit | 1,000 | hmc | 0.223 / 0.283 | 0.175 / 0.257 | 0.171 / 0.281 | 58.5 | 7.6 / 9.7 |
        | probit | 3,000 | joint | 0.008 / 0.035 | 0.010 / 0.031 | 0.018 / 0.032 | 46.5 | 0.34 / 1.5 |
        | probit | 3,000 | hmc | 0.188 / 0.258 | 0.142 / 0.239 | 0.142 / 0.260 | 152.4 | 2.5 / 3.4 |
        | probit | 8,000 | joint | 0.007 / 0.025 | 0.006 / 0.023 | 0.005 / 0.022 | 124.1 | 0.11 / 0.40 |
        | probit | 8,000 | hmc | 0.077 / 0.195 | 0.095 / 0.181 | 0.096 / 0.185 | 415.5 | 0.37 / 0.94 |
        | logit | 1,000 | joint | 0.084 / 0.128 | 0.062 / 0.102 | 0.061 / 0.109 | 54.0 | 3.1 / 4.7 |
        | logit | 1,000 | hmc | 0.265 / 0.380 | 0.233 / 0.333 | 0.217 / 0.354 | 49.7 | 10.7 / 15.3 |

        Step size about 0.155 at every $N$, 20 leapfrog steps on average, acceptance 0.86–0.89.
        HMC multiplies the ESS per draw by 3–20 and the ESS per second by 2–9. The cost of a sweep
        grows linearly in $N$ for both steps. The timings come from a loaded VM (load average
        3–30 during these runs), so the implementation's benchmark below is the reference.
      - *Default.* `"joint"` stays the default. `"hmc"` covers only one group and one factor
        (`group=` and `factors=` raise `SpecificationError`), and a default that changed with
        `group=` would make the same call mix differently. Existing settings are unchanged bit for
        bit: the step is a separate module, `_gibbs_joint_hmc.py`.
      - *Validation.* Joint-distribution test (item 9) of the HMC sweep with fixed step size and
        metric, both links, with and without the moves; dropping the log-Jacobian of $u_j$ or
        $\lambda_j$ must fail it (> 8 MCSE). Recovery with both links and missing responses;
        V95k: posterior means and SDs of the items and persons against NUTS within 4 MCSE (as for
        `"joint"`); determinism; specification errors.

    - **Re-measured against the marginal person step (2026-12-14).** The tables above were
      measured on 2026-12-04, before item 22 (#263) added the marginal person step to the default
      sweep. That step is point 2 of the diagnosis ($W$ integrated out of the person step), so the
      `"joint"` rows above describe the sweep before it. The comparison with the current default,
      `studies/gibbs_3pl_mixing.py` (the design of item 20; 4 chains × 1,000 draws after 500
      warm-up sweeps; bulk ESS per draw, smallest / median over the 10 items; seconds of a second,
      compiled run; ESS per second over all item parameters, smallest / median):

      | link | $N$ | step | ESS $a$ | ESS $d$ | ESS $g$ | s | ESS/s smallest / median |
      |---|---|---|---|---|---|---|---|
      | probit | 1,000 | joint | 0.053 / 0.092 | 0.050 / 0.085 | 0.050 / 0.089 | 65 | 3.1 / 5.4 |
      | probit | 1,000 | hmc | 0.148 / 0.261 | 0.128 / 0.259 | 0.141 / 0.341 | 100 | 5.1 / 10.5 |
      | logit | 1,000 | joint | 0.105 / 0.164 | 0.098 / 0.132 | 0.096 / 0.144 | 104 | 3.7 / 5.7 |
      | logit | 1,000 | hmc | 0.334 / 0.411 | 0.276 / 0.387 | 0.279 / 0.407 | 76 | 14.5 / 21.2 |
      | probit | 3,000 | joint | 0.068 / 0.085 | 0.055 / 0.079 | 0.055 / 0.077 | 160 | 1.4 / 2.1 |
      | probit | 3,000 | hmc | 0.218 / 0.274 | 0.182 / 0.256 | 0.177 / 0.259 | 250 | 2.8 / 4.3 |
      | logit | 5,000 | joint | 0.065 / 0.098 | 0.055 / 0.080 | 0.053 / 0.083 | 485 | 0.44 / 0.72 |
      | logit | 5,000 | hmc | 0.189 / 0.286 | 0.175 / 0.262 | 0.180 / 0.280 | 216 | 3.2 / 5.1 |
      | probit | 8,000 | joint | 0.037 / 0.072 | 0.029 / 0.065 | 0.028 / 0.068 | 303 | 0.37 / 0.90 |
      | probit | 8,000 | hmc | 0.165 / 0.244 | 0.145 / 0.240 | 0.147 / 0.257 | 606 | 0.96 / 1.6 |

      The default now reaches what point 2 predicted (0.05–0.10 per draw for the probit at
      $N=1000$, against 0.03–0.04 before). HMC still has 2.5–5 times its ESS per draw (smallest
      over the items), as the cause above implies: the persons and the items move together. Per
      second the gain is 1.7–2.6 times for the probit, where an HMC sweep costs 1.5–2 times a
      default sweep, and 4–7 times for the logit, where it costs less than one. The largest
      $\hat R$ is 1.006–1.011 with HMC and 1.013–1.034 with the default. The VM was shared (load
      average 5–12 on 16 cores), so the seconds are indicative. `"joint"` stays the default for
      the reasons under *Default*.

24. **Frozen items in the collapsed item step: diagnosis and a defensive proposal (decision and
    implementation, 2026-12-15).**
    - **Symptom.** In the consensus calibration study (§47.20, PR #321), the pooled multiple-group fit
      (`gibbs_logistic_2pl`, 3 groups of 1,000 persons, 30 items of which 12 anchors, each
      period's 6 unique items missing in the other groups; `studies/consensus_calibration.py`,
      seed 1, key 7, 4 chains) had one chain that disagreed with the other three, with the
      largest $\hat R$ 1.55 after 1,000 and after 3,000 warm-up sweeps (anchor A9: $a=1.135$
      against 0.82; period 3's group mean $-0.14$ against $-0.24$). Per-period fits with 300
      warm-up sweeps were reported to do the same; with the study's own keys this was not
      reproduced (the 12 period fits of seeds 1 and 101–103 at 300 warm-up sweeps all had the
      largest $\hat R$ at most 1.015).
    - **Not a posterior mode.** Reproduced with the same data and keys (1,000 warm-up sweeps,
      500 draws: largest $\hat R$ 1.554). At the last draw of the odd chain, given its own
      $\boldsymbol\theta$, the three worst items (A9, U2_2, U2_4) sit 137, 86 and 404 nats below
      the mode of their conditional $p(a_j,d_j\mid\boldsymbol\theta,\mathbf y)$. That conditional
      is log-concave (Newton from the prior mean reaches the mode in 2–4 steps), so there is no
      second mode for them to be in; the other chains agree with each other (largest $\hat R$
      1.011 without the odd chain).
    - **Mechanism.** Those items never accepted an item step: 0 of 1,000 warm-up sweeps (traced
      with the run's own keys) and 0 of 500 draws. Their draws take 392 distinct values out of
      500, which is the number of accepted scale moves (acceptance 0.784); the moves are the only
      thing that changes them. The collapsed step (item 5) is an independence Metropolis step
      with acceptance $\min(1,w(\mathbf b')/w(\mathbf b))$, $w=p/q$, and $q$ the Laplace normal.
      At the frozen values $w$ exceeded its value at the mode by $e^{13}$, $e^{13}$ and $e^{67}$,
      so a proposal near the mode is accepted with probability below $e^{-13}$. The cause is the
      tail of the conditional. For the logit the curvature per response,
      $\sigma(\eta)(1-\sigma(\eta))$, shrinks as $\eta$ moves toward extreme probabilities, so in
      that direction $\log p$ falls off more slowly than the quadratic of the normal and $w$
      grows without bound. Toward probability 0.5
      the curvature grows and the tail is lighter than the normal's, so an item started there is
      not trapped (the unit test checks both directions). The probit freezes in the same way
      (corrected 2026-12-16; an earlier draft of this item said it would not). The curvature of
      $-\log\Phi(s\eta)$ tends to 1 only for the responses whose probability goes to 0 (the
      minority ones); for the majority, whose probability goes to 1, it tends to 0 as for the
      logit. So toward extreme probabilities the curvature first dips below its value at the
      mode and then settles near the number of minority responses, which can stay below it. In
      the unit test, an intercept 1.0 probit units beyond its mode (17–21 posterior SDs) is never
      left by the normal alone in 100 draws, in all three steps. With the 2PL step on the test's
      three items started $k$ posterior SDs out, the items move in 200 draws 75, 4 and 28 times
      at $k=10$ for the probit (26, 2, 18 for the logit) and 6, 0, 0 at $k=15$ (0, 0, 0): the
      probit only freezes a little farther out.
    - **Start, not drift.** Chains start as in item 6: $a_j=e^{0.2z}$, $d_j=d_j^{(0)}+0.5z$
      ($d_j^{(0)}$ from the observed proportion), $\theta_i=0$, focal means $0.3z$ and SDs
      $e^{0.2z}$, with $z\sim N(0,1)$ per chain. The three items were frozen from the first sweep.
      Their jittered intercepts moved away from 0 (U2_2: $-1.87$ and U2_4: $-1.88$ against
      conditional modes near $-1.2$ and $-0.1$; A9: $1.21$ against $0.14$), and a jitter of 0.5
      logits is 5–10 posterior SDs at 1,000 responses per item. The trap is absorbing: the
      persons adapt a little to the frozen items, and the group moves change every item together,
      so they do not move a frozen item toward its own conditional.
    - **Fixes considered.**
      - *More warm-up*: no. The state is absorbing ($\hat R$ 1.55 after 1,000 and after 3,000
        sweeps); the reported success of 1,000 sweeps for the period fits was luck of the keys.
      - *The location and scale moves* (parameter expansion; already on): no. They act on all
        items at once along the ridge, and the frozen items moved only through them.
      - *Interweaving (ASIS)*: not available for the logit (item 10).
      - *Starting values from an EM fit, or without jitter*: would avoid this particular start,
        but dispersed starts are what make $\hat R$ meaningful, and an item can be left in the
        tail during warm-up while $\boldsymbol\theta$ settles. Not chosen.
      - *A warning*: `summary()` already reports $\hat R$ and `consensus_calibration()` the
        $\hat R$ of every item; a warning does not make the run usable.
      - **A defensive proposal (chosen).** The mixture $0.9\,N(\hat{\mathbf b}_j,\mathbf C_j)+
        0.1\,t_4(\hat{\mathbf b}_j,\mathbf C_j)$ with the Laplace location and scale (Hesterberg,
        1995), as for the focal SDs and correlations of item 19. The $t_4$ density decays
        polynomially and a log-concave $p$ at least exponentially, so $w$ is bounded and the
        acceptance from any current value is bounded away from 0. It applies to the collapsed
        binary item steps: the 2PL with one factor (with or without groups), with several factors
        (the $t$ in each item's own dimension), and the 1-D steps of the common-slope (Rasch)
        sampler; both links, since both can freeze. It applies also to the collapsed probit
        graded steps, with one factor and with several (the $t$ in each item's free block of
        slopes and thresholds; the graded target is log-concave on the ordered set, Pratt,
        1981), which freeze in the same way (see *Other steps* below).
        The $t$ component reuses the normal draw, scaled by $\sqrt{\nu/\chi^2_\nu}$; the choice
        and $\chi^2_\nu$ come from a `fold_in` of the proposal key. `Moves.defensive_items=False`
        keeps the Laplace normal alone, for the tests and studies.
    - **Measured (2026-12-15).** The pooled fit above (same data, keys and settings): largest
      $\hat R$ 1.554 → 1.009, all 4 chains agree (period 3's group mean $-0.241$ to $-0.243$).
      The odd chain's items leave their starts in the first sweep. Item acceptance per chain
      0.973–0.975 (0.874 in the odd chain) → 0.965–0.971. Cost per sweep unchanged (300 sweeps
      of one chain of the pooled fit: 26 s → 27 s on a shared VM). Mixing where nothing froze,
      `studies/gibbs_mixing.py --link logit --item-steps collapsed` (the settings of item 10;
      smallest bulk ESS of the slopes / intercepts with both moves, largest $\hat R$, item
      acceptance):

      | $N$ | proposal | ESS $a$ | ESS $d$ | $\hat R$ | item acceptance | s |
      |---|---|---|---|---|---|---|
      | 200 | normal | 2,262 | 4,453 | 1.002 | 0.928 | 30.5 |
      | 200 | mixture | 2,563 | 4,931 | 1.003 | 0.926 | 30.9 |
      | 2,000 | normal | 1,618 | 2,246 | 1.002 | 0.973 | 225.4 |
      | 2,000 | mixture | 1,622 | 2,236 | 1.002 | 0.968 | 221.6 |

      The "normal" rows equal those of item 10 (the run is a deterministic function of the seed).
      The mixture costs a little acceptance and nothing in ESS or time.
    - **Validation.** The joint-distribution tests of item 9 (both links, every item step and
      move set, the factor and Rasch samplers) pass with the defensive proposal, and so do the
      V95 posterior comparisons against NUTS, and the graded suites (joint-distribution tests
      with one factor and several). New tests: from an intercept 1.5 logits (1.0
      probit units) farther from 0 than its conditional mode, each of the three steps, with
      either link, never moves in 100 draws with the normal alone and moves in over 75 with the
      mixture; and end to end, a chain started with
      three intercepts 2.5 logits off freezes two items with the normal alone (largest $\hat R$
      1.86) and agrees with the other chain with the mixture (slow). For the two graded steps,
      thresholds started 1.0 beyond their modes never move in 100 draws with the normal alone and
      move in over 75 with the mixture.
    - **Other steps (investigated 2026-12-16).** Three more steps propose from a Laplace normal.
      - *Probit graded items* (item 14, with several factors item 16): **freeze**. They are the
        only update of the items, and the thresholds start with the same jitter $0.5z$. With
        1,000 persons and 4 categories, all thresholds 0.75–1.0 beyond their modes toward extreme
        probabilities (17–28 posterior SDs of a common shift) move in 0–26 of 200 draws with the
        normal alone. From the usual starts (1,000 persons, 20 items, 4 categories, 3 data sets
        × 3 keys, 4 chains of 300 warm-up sweeps and 300 draws) one run of nine froze: largest
        $\hat R$ 1.554, the odd chain's item acceptance 0.855 against 0.95, and in its last
        draw two items 237 and 356 nats below the mode of their conditional (0–7 nats for every
        other item and chain). Now defensive (above); the unit test below covers both steps.
        The same nine runs with the mixture: the frozen run's largest $\hat R$ 1.554 → 1.014 and
        smallest bulk ESS 7 → 434; over the other eight, largest $\hat R$ 1.007–1.016 →
        1.007–1.017, smallest bulk ESS 316–485 → 396–503, item acceptance 0.95–0.96 →
        0.94–0.95, time unchanged.
      - *3PL joint item step* (items 15 and 18): **does not freeze**. Each sweep first draws the
        items given $W$ with the collapsed binary step (defensive), and the joint step only
        follows it, so a rejected joint proposal leaves an item where that step put it. With one
        chain's three intercepts started 2.5 off, both links, the chains agree and their joint
        step acceptance is the same with the normal alone and with the mixture; from the usual
        starts (3 data sets × 3 keys per link) every chain has the same acceptance. Unchanged.
      - *Marginal person step* (item 22): **does not freeze**. Its target has the prior's tail
        toward low $\theta$ (the likelihood levels off at $g_j$), heavier than its proposal, but
        $\theta$ is drawn exactly given the augmentation at the start of every sweep, before
        this step. Unchanged.

## 44. Precision: float32 by the JAX flag, experimental 16-bit E-step, accelerator warning

1. **Decision (owner, 2026-12-13).** `float64` is no longer required. GPU benchmarks (T4, L4,
   `docs/performance.md` on its own branch) showed `float64` 2.5–12 times faster than the CPU on
   large problems, while consumer GPUs and TPUs run `float32` far faster than `float64`; the owner
   judged `float32` accurate enough in practice, with `float64` needed for the R mirt validation.
   Choices made with the owner:
   - **The precision follows JAX's flag.** flexpyirt computes in JAX's default float dtype:
     `float64` with `jax_enable_x64`, `float32` without (JAX's own default). There is no `dtype`
     argument; the library still never changes the flag (CLAUDE.md principle 4, reworded). So a
     user who never sets the flag now gets `float32` where `fit()` raised `PrecisionError` before.
     `PrecisionError` is no longer raised; the class stays importable.
   - **Everything in the chosen precision.** EM, the log-likelihood, the standard errors and every
     later tool (`score`, `m2`, `item_fit`, information, linking, simulation, bootstrap, JSON load)
     run in the dtype of the flag *at the time of the call*. `FitResult.dtype` records the dtype of
     the fit (JSON schema 18: top-level `dtype`, written only for `"float32"`, absent meaning
     `"float64"`, so `float64` files are unchanged).
   - **`PrecisionWarning`** (a `FlexpyirtWarning`) is emitted by `check_precision()`, which
     replaces `check_x64()` at every public entry, **once per process**: (a) in 32-bit mode, saying
     that the fit runs in `float32` and that the mirt validation applies to `float64`; (b) in
     64-bit mode on any backend other than the CPU (`jax.default_backend() != "cpu"`, so GPUs
     including A100/H100 and TPUs), recommending `float32`. Not filtered by device: the owner chose
     one warning for every accelerator.
   - **16-bit as an experimental option**, `BAEM(e_step_dtype="bfloat16" | "float16")` (item 4).
2. **What changed to make `float32` work.** The Core already takes its dtypes from its inputs
   (§29.3). The shell passed `dtype=jnp.float64` in 116 places (mostly `_compile.py`, `linking.py`);
   these are now `dtype=float` (JAX's default float dtype: `float64` with the flag, so `float64`
   results are bit for bit unchanged; `float32` without it, without JAX's truncation warning).
   Constants below the `float32` range or resolution are dtype-aware: the `1e-300` log guards
   (factor copulas, polychoric) use `_precision.tiny_floor(dtype)` (`1e-300` in `float64`, the
   smallest normal number otherwise), `1 - 1e-16` is `1 - epsneg`, and the EH dual Newton
   tolerance (`1e-13`, §15.34) and the post-fit EH moment check (`1e-8`) are raised to 100 and 1000
   machine epsilons of the dtype when that is larger (never in `float64`). The SQUAREM EH moment
   check (`< 1e-10`) still falls back to the EM step in `float32` (§29.3); other absolute
   tolerances inside jitted loops only cost iterations. `BAEM(warmup_dtype="float32")` needs the
   flag (in 32-bit mode both stages would be `float32`): `SpecificationError` otherwise.
3. **Agreement of `float32` with `float64`** (CPU, `tol=1e-4`, 1200–2000 respondents, scratch
   sweep): 2PL, 3PL with a prior, GRM, GPCM, two groups, EH, Davidian, SQUAREM and the sandwich
   stopped at the same iteration as `float64` and agreed within $2\times10^{-6}$ (estimates),
   $5\times10^{-6}$ relative (SEs) and $2\times10^{-7}$ relative (log-likelihood); a 2-factor
   model stopped one iteration apart (170 vs 169) and agreed within $10^{-4}$ and $3\times10^{-3}$
   relative SEs. `tests/test_precision.py` asserts estimates within $10^{-3}$, SEs within 1%
   relative and log-likelihood within $10^{-6}$ relative on six models, and the scores, JSI and
   polychoric correlations of the former `PrecisionError` tests within $10^{-4}$–$10^{-3}$.
   Log-likelihood totals keep about 7 significant digits ($\pm0.03$ at $-4.5\times10^5$, §29.1),
   enough for LR tests between models whose log-likelihoods differ by more than about 0.1; for
   smaller differences and for reproducing mirt to many digits use `float64`.
4. **16-bit E-step (experimental).** A whole-problem cast to `bfloat16` / `float16` fails: the
   Newton M-step's `jnp.linalg.solve` (LU) accepts only `float32`/`float64`, and `float16` sums
   overflow above 65504 (log-likelihoods are about $-10^5$). So only the pattern × item × node
   products, the bulk of the work, are reduced: `CompiledProblem.e_step_dtype` (static) makes
   `_core._contract` round the operands of the item part of the log joint (`_item_part`, both the
   general and the rank-$D$ path) and of the expected counts (`_e_step_details`, the blocked
   E-step) to the 16-bit dtype and accumulate in the problem's dtype
   (`preferred_element_type`). For `float16` an operand with largest magnitude $m>2^{10}$ (a
   pattern count) is divided by $m/2^{10}$ first and the result multiplied back. The M-step, the
   latent distribution, the softmax and every other part stay in the dtype of the fit. After EM,
   `loglik` and `log_posterior` are recomputed on the full-precision problem at the estimates
   (and EH weights); the standard errors are computed on it as usual (the owner's sketch said "no
   SEs", but they are full precision here, so they are kept). Measured on a 2PL, 5000 × 20, at
   `tol=1e-4`: `float16` 28 iterations (24 in `float64`), estimates within $1.3\times10^{-3}$, SEs
   within $5\times10^{-4}$ relative; `bfloat16` 77 iterations, within $1.7\times10^{-3}$ (with a
   `float32` base, 435 iterations and $6\times10^{-3}$). So no floor on `tol` (the sketch's
   $10^{-2}$) is imposed: EM converges at the default; the docstring states accuracy about
   $10^{-3}$ (`float16`) and $10^{-2}$ (`bfloat16`) whatever `tol` is, and a non-converged run gets
   the usual `ConvergenceWarning`. Emits `ExperimentalWarning`. Not with `warmup_dtype`,
   `n_starts > 1`, item designs, bifactor / two-tier models (their E-step has its own
   contractions) or adaptive QMC (`SpecificationError`); batched paths (`_fit_tables`, bootstrap
   stacks) fit such methods one by one, and profile likelihoods drop the option. JSON schema 18:
   method key `e_step_dtype`, written only when set. On a CPU it is slower; its value on
   GPUs/TPUs is unmeasured.
5. **Validation.** The mirt reference tests run in `float64` (the suite enables the flag in
   `conftest.py`) and are unchanged. The `float32` tests switch the flag off around a fit.
6. **Full-precision contractions (2026-12-13).** On Colab, `float32` fits were wrong on an NVIDIA
   L4 and a TPU v5e but right on a T4. Examples: a 2PL with 20,000 × 40 respondents ended 14–18
   (L4) and 38 (TPU) log-likelihood units from `float64`, against 0.03 on the T4. A 2PL fit took
   35–39 iterations instead of 6. 2- and 3-factor models hit `max_iter`. Repeated fits differed.
   The cause is JAX's default precision of `float32` `dot` / `matmul` / `einsum`. On Ampere and
   later GPUs it uses TF32, which has a 10-bit mantissa, and on TPUs it uses bfloat16 passes. That
   is an error of about $10^{-3}$ relative, far above the EM tolerance. The T4 (Turing) has no
   TF32, and the CPU always computes in full precision. The fix is
   `_precision.full_precision`, a decorator on every function that calls `check_precision()`. It
   runs the function under `jax.default_matmul_precision("highest")` (`MATMUL_PRECISION`). The
   setting is part of the jit cache key, so every kernel the call compiles or reuses uses
   `HIGHEST`, and the user's global setting is restored on return. It has no effect on `float64`
   or on the CPU, so the `float64` results are unchanged. With the 16-bit E-step the operands are
   already 16-bit, and `HIGHEST` only keeps the accumulation in the problem's dtype. One
   decorator is used, not `precision=` on each contraction, so that a new kernel cannot be
   missed. `tests/test_precision.py` checks three things, because CPU CI cannot reproduce TF32:
   every entry point carries the decorator; a `float32` kernel lowered under it has
   `precision = [HIGHEST, HIGHEST]`; and `fit()` runs its EM under it. A later re-run of the
   Colab benchmarks (L4, A100, TPU) confirms the fix on the hardware.

## 45. Translating the user documentation: PO files and machine drafts

1. **Goal.** `docs/` holds one language, English. The Japanese site is built from the English
   page and a translation memory, so no `X.ja.md` is committed for a translated page. A change to
   the English text re-translates only the paragraphs that changed, and a correction made by hand
   stays.
2. **Translation memory** (`locale/ja/<page>.po`, one per page, GNU gettext format). One entry
   per block of the page (a heading, a paragraph, a list item or a quoted paragraph) and per
   table cell. `msgid` is
   the English block with its line breaks folded to spaces (re-wrapping the English costs
   nothing), `msgstr` is the Japanese text exactly as it is rendered. Code fences, display math,
   HTML comments and blank lines are copied unchanged, and so are the cells that have no
   words (numbers, `✓`, code). Admonitions and front matter are not handled yet; the extractor
   raises (`UnsupportedConstructError`) rather than leave English text in the Japanese page.
   Limits of the format:
   - Comments inside code fences are copied unchanged, so they stay English.
   - A `msgid` has one translation per page. The same English text translated two ways in the
     existing Japanese pages (for example `optional`) becomes one: `import-ja` keeps the first
     and prints a warning for each.
   - A cell or display formula that is only math and punctuation is copied as written, so the
     Japanese comma between two formulas stays `, `.
   - A table cell is translated on its own, one line and without an unescaped `|`; a draft that
     breaks this is rejected like one that loses a placeholder.
   - Blank lines follow the English page.
3. **Protected spans.** Before a block goes to the translator, inline code, `$...$` math, link
   targets `](...)`, escaped pipes and bare URLs are replaced by placeholders `<xN/>` and restored afterwards.
   A translation whose placeholders differ from the source's is rejected and the entry stays
   untranslated. Links to another page of the site (for example to `theory.md`) are rewritten to the Japanese
   page (`theory.ja.md`) when the page is built.
4. **Machine drafts** (`scripts/docs_i18n.py translate`). Entries without a translation are sent
   to the Gemini API (free tier) in batches, with the glossary (`locale/glossary.ja.toml`: fixed
   terms and words to keep in English), the neighbouring blocks for context and, when a similar
   old entry exists, its previous translation so that a small English edit gives a small
   Japanese edit. An entry whose English text left the page is kept in the PO file as an
   obsolete entry (`#~`) for this purpose, until every entry of the page has a translation; a
   draft that is rejected, or a request that fails, therefore gets the same hint in the next run.
   The page is not built from obsolete entries. The result is written with the `fuzzy` flag. The command runs on the
   author's machine with `GEMINI_API_KEY` set; CI never translates and holds no key.
5. **Review.** A person reads the fuzzy entries in the PR and removes the flag. The site is
   built from fuzzy entries too, so a draft is never worse than English only; `check` lists them
   and `tests/test_docs_i18n.py` fails on entries that have no translation at all.
6. **Build.** `scripts/mkdocs_hooks.py` adds a generated `X.ja.md` to the file set for every page
   that has a PO file and no committed `X.ja.md`, so a page moves to this scheme by adding its
   PO file and deleting its `.ja.md` (`import-ja` makes the PO from the existing Japanese page
   when the blocks line up one to one). The build reads a staged copy of `docs/`
   (`build/docs_site`) that also holds the generated pages; `mkdocs serve` watches `docs/` and
   `locale/ja/`, not the copy, which every build rewrites.
7. **Out of scope for now.** README, CONTRIBUTING and `docs/dev/` stay as hand-written pairs
   (their Japanese versions are read on GitHub, where the build does not run). The language
   switcher line of the English pages still links to `X.ja.md`.

## 46. Stochastic optimisation with MALA and minibatches (SOMALA / D-SOMALA)

1. **Scope (decision, 2026-12-14).** The two strategies of Oka, Chen & Moustaki (2025,
   arXiv:2406.09311v3) are added as a stochastic estimator that reaches the same marginal maximum
   likelihood estimate as MH-RM (§42). (a) The sampler of the person traits changes from random-walk
   Metropolis to the Metropolis-adjusted Langevin algorithm (MALA; Roberts & Tweedie, 1996).
   (b) The parameter update uses the stochastic gradient of a minibatch of persons (the paper's
   D-SOMALA, "doubly stochastic"). The reasons: (i) MALA proposes along the gradient of the
   posterior, so it mixes better than a random walk as the number of factors grows (Roberts &
   Rosenthal, 1998); (ii) with a minibatch one update costs in proportion to $n$ instead of $N$, so
   a large $N$ buys more updates for the same work. The target is what MH-RM already covers,
   many-factor models without nodes (§42.1 (b)); BA-EM and the deterministic paths of §41.11 do not
   change (no minibatch in BA-EM, item 11). Three stages:
   - **Stage 1:** a sampler option of MH-RM, `MHRM(sampler="mala")`. The update rule stays that of
     §42.3, so the fixed point and the validation are those of §42 and the sampler is checked on its
     own.
   - **Stage 2:** a new estimator, `fit(..., method=SOMALA(...), key=)`: stochastic gradient
     updates with a diagonal preconditioner, minibatches and Polyak–Ruppert averaging. `batch_size=None` uses every person
     (the paper's SOMALA); an integer gives D-SOMALA.
   - **Stage 3:** Louis standard errors, the result (log-likelihood on a quadrature, reflection,
     JSON, summary) and validation (V97).
   The models are those of §42.1 (normal latent distribution; 2PL, GRM, GPCM; confirmatory and
   exploratory; multiple groups), and the same settings raise `SpecificationError` (`check_mhrm` is
   shared). `bootstrap()` and `profile_ci()` of a SOMALA fit raise `SpecificationError` in the first
   version (to be added later in the form of §42.9).
2. **The MALA kernel.** Let $\ell_i(\boldsymbol\theta)=\sum_j\log P_j(y_{ij}\mid\boldsymbol\theta;
   \boldsymbol\eta)+\log\phi(\boldsymbol\theta;\boldsymbol\mu,\boldsymbol\Sigma)$ be person $i$'s
   complete-data log-likelihood (one term of the sum in §42.2). The proposal is the Euler–Maruyama
   discretisation of the Langevin diffusion $d\boldsymbol\theta=\nabla\ell_i\,ds+\sqrt2\,d\mathbf B$:
   $$\boldsymbol\theta^*=\boldsymbol\theta+h\,\nabla\ell_i(\boldsymbol\theta)+\sqrt{2h}\,\mathbf z,\qquad
   \mathbf z\sim N(\mathbf 0,\mathbf I_D),$$
   $$\log\alpha=\ell_i(\boldsymbol\theta^*)-\ell_i(\boldsymbol\theta)
   -\frac{\lVert\boldsymbol\theta-\boldsymbol\theta^*-h\nabla\ell_i(\boldsymbol\theta^*)\rVert^2}{4h}
   +\frac{\lVert\boldsymbol\theta^*-\boldsymbol\theta-h\nabla\ell_i(\boldsymbol\theta)\rVert^2}{4h},$$
   accepted with probability $\min(1,\alpha)$ (equations 14–17 of the paper, with $U_i=-\ell_i$). The
   proposal is not symmetric, so the ratio of the proposal densities is needed. Persons are
   independent given $\boldsymbol\eta$, so row $i$ of $\nabla_{\boldsymbol\theta}\sum_i\ell_i$ is
   $\nabla\ell_i(\boldsymbol\theta_i)$ and one `jax.value_and_grad` gives every person's. A step
   costs one evaluation at the proposal (the value and gradient at the current point are carried). A
   proposal with a non-finite $\ell_i(\boldsymbol\theta^*)$ or gradient is rejected. The function has
   the arguments and return values of `_metropolis`, so it drops into the cycle and the Louis stage
   of §42.
3. **The step size $h$.** One value for all persons. It starts at 0.1 and is tuned by
   $h\leftarrow h\exp(a-a^*)$ during the warm-up (50 steps under the starting values) and the
   burn-in (the rule of the proposal scale in §42.3), and in the main stage it keeps being tuned
   with the decaying gain, $h\leftarrow h\exp\{\gamma_t(a-a^*)\}$ (a diminishing adaptation).
   $a^*$ is `target_acceptance`, 0.574 by default for MALA (the asymptotically optimal acceptance
   rate of Roberts & Rosenthal, 1998). `step_size=` fixes the value without tuning. The main
   stage is tuned because the posteriors narrow as the loadings grow after the burn-in, and with
   a fixed $h$ the acceptance kept falling (30 factors and 30,000 persons of IPIP-NEO-300: 0.574,
   then 0.32 at epoch 300 and 0.24 at epoch 650). **Difference from the paper:** the paper runs
   500 epochs for each of $\{0.01,0.05,0.1,0.2\}$, picks by the complete-data log-likelihood of
   the last 50 epochs and keeps the value fixed (0.01 for IPIP; a rejection rate below 0.8 is
   required). That costs four fits and the criterion is not tied directly to the accuracy of the
   estimate, so it is not used.
4. **Minibatch stochastic gradient and update (stage 2).** For a batch $S$ of size $n$, only the
   persons in $S$ take `n_steps` MALA steps (default 1, as in the paper); the other persons'
   $\boldsymbol\theta_i$ stay. By Fisher's identity (§42.2), under exact posterior draws
   $$\mathbf g_S=\frac1n\sum_{i\in S}\nabla_{\boldsymbol\eta}\ell_i(\boldsymbol\theta_i;\boldsymbol\eta)$$
   is an unbiased estimator of the per-person marginal score $N^{-1}\nabla\ell(\boldsymbol\eta)$. With
   $B=\lfloor N/n\rfloor$ batches per epoch, the update is
   $$\boldsymbol\eta\leftarrow\boldsymbol\eta+\frac{\gamma_t}{B}\operatorname{clip}\big(\mathbf g_S\oslash
   \mathbf c,\pm1\big),\qquad\gamma_t=g_1\,t^{-g_2},$$
   with $(g_1,g_2)=$ `gain` $=(1,0.51)$ (the paper's value, after Zhang & Chen, 2022; an exponent in
   $(\tfrac12,1]$ meets the Robbins–Monro conditions). $t$ counts **epochs** and $\gamma_t$ is
   constant within an epoch (as in the paper). $\mathbf c$ is a running diagonal of the
   complete-data information per person ($c_k=-n^{-1}\sum_i\partial^2\ell_i/\partial\eta_k^2$, the
   diagonal of `complete_derivatives` of §42.2), floored at $10^{-2}$. It is computed once on all
   persons after the warm-up and moved at the end of each epoch towards the value $\mathbf c_S$ of
   that epoch's last batch by $\mathbf c\leftarrow\mathbf c+\gamma_t(\mathbf c_S-\mathbf c)$ (constant
   within an epoch; the extra cost is the Hessian of one batch per epoch). The elementwise clipping
   is that of stage I in §42.3. No matrix Hessian is used for the item parameters; the parameters of
   the latent distribution are scaled by their whole block (the last bullet below). **Differences from the paper (three,
   each decided from measurements on 2026-12-14; the two-factor 2PL of V74a, $N=2000$):**
   - *The mean, not the sum.* The paper's pseudocode multiplies $\gamma_t$ into the summed gradient
     $\frac Nn\sum_{i\in S}$, which makes the step proportional to $N$. The paper's Julia code
     (OSF) uses the mean, at least in the covariance update (item 14).
   - *A diagonal preconditioner.* The paper's D-SOMALA has $\mathbf D=\mathbf I$. The mean gradient
     without a preconditioner was too slow: with all persons ($B=1$) the largest error was still
     0.19 after 1000 epochs, and $n=500$ needed about 400 epochs to come within 0.025. Dividing by
     $\mathbf c$ makes $\gamma_t=1$ one diagonal Newton step on the complete-data likelihood, and
     the first window (50 epochs) is within 0.03–0.05. Unlike the quasi-Newton update the paper
     found unstable (Zhang & Chen's diagonal approximation of the marginal Hessian, updated at
     every batch), $\mathbf c$ is the complete-data information (positive for 2PL, GRM and GPCM)
     and moves once per epoch.
   - *The gain divided by $B$.* With the preconditioner and $\gamma_t$ on every update, an epoch
     moves $B\gamma_t$ Newton steps while each person's $\boldsymbol\theta_i$ advances one step, so
     the iterates chase the current draws and the noise grows ($n=100$: errors of the 50-epoch
     window means up to 0.04–0.13). Dividing by $B$ makes the gains of an epoch add up to
     $\gamma_t$, and the error of 100-epoch means became 0.1–0.2 SE (RMS) whatever $n$. In this
     implementation a minibatch therefore does not speed up convergence per epoch (each update
     only uses fresh draws). The paper's advantage, "$N/n$ updates for the same work", is about
     first-order updates without a preconditioner; the speed at large $N$ is measured in (g).
   - *The whole block of the latent distribution (decided 2026-12-15, #313).* The preconditioner
     is a matrix $\mathbf C$: the diagonal for the item parameters and the whole block
     $-n^{-1}\sum_i\nabla^2\ell_i$ of the free parameters of the latent distribution (means,
     variances, correlations of every group), zero elsewhere; the step is
     $\operatorname{clip}(\mathbf C^{-1}\mathbf g_S,\pm1)$ (one Cholesky factorisation per epoch;
     the running average and the floor of the item diagonals are as above). When the block is not
     positive definite, every parameter is divided by its floored diagonal for that epoch. The
     fixed point does not change. Reason: the correlations of many factors are tied to each
     other in $\ell_i$ through $\boldsymbol\Sigma^{-1}$, and their diagonal alone understates the
     step along their common directions by orders of magnitude. With the diagonal, on the
     30-factor IPIP-NEO-300 model the correlations stayed shrunk towards their start (zero) and
     the loadings settled at the best values for those correlations, about 7% below Table 6 of
     the paper, while the fit reported convergence. Measured on the first 3,000 persons of the
     authors' data ($n=250$), against an independent NumPy version of the authors' algorithm
     (which reproduces Table 6 on their 30,000 persons: ratio 1.000, correlation 0.9996, with
     $h=0.01$ and $0.05$, and whose estimate has a zero marginal score along the scale of the
     loadings by long chains: $+0.03$ per person, against $+0.80$ at 0.95 times the loadings):

     | Preconditioner of the correlations | Epochs | Loadings, median ratio | Correlations, slope | Mean of $\theta^2$ under the posterior (1 at a maximum) |
     |---|---|---|---|---|
     | diagonal | 650 | 0.924 | 0.685 | 1.21 |
     | diagonal | 2050 | 0.942 | | |
     | diagonal, `n_steps=10` | 650 | 0.926 | | |
     | diagonal, `gain=(3, 0.51)` | 1050 | 0.948 | | |
     | block | 650 | 0.972 | 0.956 | 1.07 |
     | block | 2050 | 1.002 | 0.999 | 1.01 |
     | block, `gain=(3, 0.51)` | 1050 | 0.994 | 1.009 | 1.02 |

     The sampler was ruled out first: `_mala` and a NumPy MALA at the same parameters and step
     size agree (acceptance 0.676 both, the same moments), and the data are the paper's (the
     authors' file; our own sample of the same source has the same item associations within
     0.2%). Still open: with the block the fit is right but slow in epochs (0.97 after 650), and
     none of these runs met the stopping rule of that time at $N=3000$ (item 7).

     The 30,000 persons (2026-12-15, 16 cores; the ratio is to Table 6, loadings, median):

     | Run | Data | Epochs | Seconds | Stopped by the rule | Ratio | Correlation with Table 6 | Correlations |
     |---|---|---|---|---|---|---|---|
     | diagonal, $n=250$ | our sample | 1000 | 1247 | yes | 0.931 | 0.991 | −0.65 to 0.81 |
     | block, $n=250$ | our sample | 1000 | 1272 | yes | 0.986 | 0.997 | −0.76 to 0.87 |
     | block, $n=250$ | authors' | 1100 | 1390 | yes | 0.989 | 0.999 | −0.77 to 0.87 |
     | block, $n=250$, `tol=0.01` | authors' | 2050 | 2525 | no (limit) | 0.998 | 0.999 | −0.78 to 0.88 |
     | block, $n=1000$, `"independent"` | authors' | 1000 | 1110 | yes | 0.988 | 0.999 | −0.77 to 0.87 |

     (The independent version: correlations −0.78 to 0.89.) Acceptance 0.57 and no halved step
     in every run with the block. So the block removes the 7%; what is left is the stopping
     rule: the default `tol=0.05` stops about 1% short, and `tol=0.01` does not stop within the
     limit although the estimate is there (the rule was replaced on 2026-12-22, item 7).
5. **The epoch kernel.** One epoch is a random permutation of the persons cut into
   $B=\lfloor N/n\rfloor$ batches (the remaining $N\bmod n$ persons are not used in that epoch; the
   permutation is redrawn every epoch). The permutation is an array $(B,n)$ run by `lax.scan`, so
   shapes are static and one jit-compiled kernel advances one epoch. A batch is the `_Static` with
   the rows of `y` and `group` taken out (`dataclasses.replace`), so `_person_logjoint` of §42 is
   used as is. $\mathbf g_S$ is one `jax.grad` of the batch mean in $\boldsymbol\eta$. The updated
   $\boldsymbol\theta_S$ is written back into the full array. Besides the last $\boldsymbol\eta$ the
   kernel returns the mean of the values after the $B$ updates of the epoch (for the average of
   item 7). `batch_size=None` means $n=N$, one update per epoch. The Python loop runs over epochs
   and decides convergence (the form of the implementation in §42.3).
   - **How the batches are drawn (decided 2026-12-14).** The indices $(B,n)$ come from a
     function of their own, `draw_batches`, chosen by the setting `batch_sampling`.
     `"permutation"` (the default) is the cut permutation above. `"independent"` draws, as the
     paper's code does, each batch afresh: $n$ of all $N$ persons without replacement (no
     duplicates within a batch; within an epoch a person may be in several batches or in none;
     $B=\lfloor N/n\rfloor$ and the gain $\gamma_t/B$ are the same). With `"independent"` the
     gradient of every update is unbiased given the history (the noise is a martingale
     difference), so Robbins–Monro theory applies as it is. A cut permutation is not unbiased
     within an epoch (convergence rests on results for random reshuffling), but every person's
     chain advances once per epoch. The default stays the permutation because all comparisons
     so far (V97) were measured with it. Measured (two-factor 2PL, $N=2000$, $n=250$, the same
     key): the two estimates differ by at most 0.015 and the log-likelihoods by 0.04. No
     comparison in high dimensions yet (item 10). The JSON key is `batch_sampling` (schema 19).
   - **Derivatives in chunks of persons (2026-12-15).** The complete-data derivatives
     (`complete_derivatives`, `person_scores` of §42) are sums, or rows, over persons. When
     (persons) × (derivative values per person: the parameter slots of all items plus the
     latent values times $D$) exceeds $2^{26}$, they are taken over equal chunks of persons and
     added (`_person_chunks`; the last chunk is padded with persons that contribute nothing:
     every response missing and no group). Reason: differentiating all persons at once needs
     memory in proportion to the number of persons, and the preconditioner of item 4 is taken
     on all persons at the start, so even a minibatch fit paid for it. With 30 factors, 300
     2PL items and 30,000 persons that was about 21 GB (0.7 MB per person), whatever the batch
     size. A smaller problem is still one pass, with the same result bit for bit; in chunks the
     sums differ at rounding level (about $10^{-16}$ relative). MH-RM (§42) uses the same
     functions, so its cycles and its Louis information are bounded in the same way.
     Measured on 30 factors, 300 items, 30,000 persons (16 cores, 31 GB, CPU), peak resident
     memory of one stage per process:

     | Stage | Before | After |
     |---|---|---|
     | Preconditioner (`_curvature`) | about 21 GB (2.1 GB at 3,000 persons) | 3.1 GB |
     | One MH-RM cycle (either sampler) | about 29 GB (2.9 GB at 3,000) | 3.3 GB |
     | Louis information, 2 cycles | about 40 GB (4.0 GB at 3,000) | 4.3 GB |
     | Person scores | about 17 GB (1.7 GB at 3,000) | 2.6 GB |
     | One SOMALA epoch, $n=250$ | | 1.1 GB |
     | Importance-sampling log-likelihood (10 points) | | 1.9 GB |

     ("Before" at 30,000 persons is 10 times the measured increase at 3,000 persons; only the
     preconditioner was observed directly, as the 21.8 GB of a whole fit.) Whole fits on
     30,000 persons under a 24 GB limit: SOMALA $n=250$ to convergence (1000 epochs, with the
     importance-sampling log-likelihood) 1159 s and 3.3 GB, against 1247 s and 21.8 GB before,
     with the same estimates (largest difference 0 in the saved values) and the same
     log-likelihood; SOMALA $n=N$, 70 epochs, 470 s and 3.4 GB; MH-RM with the random-walk
     sampler, 255 cycles, 2053 s and 3.7 GB; MH-RM with MALA, 255 cycles, 2092 s and 3.7 GB
     (the last three were stopped at their minimum number of iterations, not converged).
6. **Constraints.** $\boldsymbol\eta$ is that of §42 (means, variances and correlations, with the
   bounds of the table).
   - **Correlations (decided 2026-12-14, following the paper's method).** In a group whose
     correlations are all free, the proposed change
     $\boldsymbol\Delta=\mathbf R^{\text{target}}-\mathbf R$ is moved to the Cholesky factor
     ($\mathbf R=\mathbf B\mathbf B^\top$, $\mathbf B$ lower triangular with unit rows) and the
     rows are normalised again:
     $$\mathbf B^*=\mathbf B+\mathbf B\,\Phi(\mathbf B^{-1}\boldsymbol\Delta\mathbf B^{-\top}),\qquad
     \mathbf R^{\text{new}}=\tilde{\mathbf B}\tilde{\mathbf B}^\top .$$
     $\Phi$ keeps the strictly lower triangle and half the diagonal ($\mathbf B\Phi(\cdot)$ is the
     lower-triangular solution of $\mathrm d\mathbf B\,\mathbf B^\top+\mathbf B\,\mathrm d\mathbf
     B^\top=\boldsymbol\Delta$), and $\tilde{\mathbf B}$ is $\mathbf B^*$ with its rows scaled to
     unit length. $\mathbf R^{\text{new}}$ is a correlation matrix whatever the step and equals
     $\mathbf R+\boldsymbol\Delta$ to first order (the error is quadratic in the step). The
     paper and its code (`DSOMALA_CONFM2PL.jl` on OSF) update $\mathbf B$ by its own gradient and
     normalise the rows. Here the step is decided in the space of the correlations and then moved
     to $\mathbf B$, so that the parametrisation of $\boldsymbol\eta$, the preconditioner and the
     Louis standard errors are shared with §42. A group with a fixed correlation (exploratory
     models, `correlated=False`, single fixed correlations) is left out: its step is unchanged.
   - **The rest.** Bounds, positive variances and a finite $\sum_{i\in S}\ell_i$ are judged on
     the batch; a step that fails is halved up to 10 times and otherwise skipped, as in §42.3.
     No step was halved in the cases of V97.
7. **Stages and the final estimate.**
   - **Starting values from a linear factor model (decided 2026-12-22, #323; sum scores of a
     simple structure from 2026-12-15 until then).** With the library's starting values (§4.10;
     correlations 0) the first epochs are spent on the scale of the loadings and on the
     correlations, which move together and slowly. For a confirmatory model, whatever its loading
     pattern, and when no table was passed to `fit`, the fit starts as follows.
     1. *Draws.* The responses are standardised per item over the observed persons, $z_{ij}$, and
        the linear model $\mathbf z_i=\boldsymbol\Lambda\boldsymbol\theta_i+\boldsymbol\varepsilon_i$,
        $\boldsymbol\theta_i\sim N(\mathbf 0,\boldsymbol\Phi)$, with diagonal uniquenesses
        $\boldsymbol\Psi$ is fitted to their correlation matrix (pairwise over the observed
        responses) by 500 iterations of EM (Rubin & Thayer, 1982). $\boldsymbol\Lambda$ has the
        slopes that are free or fixed at a non-zero value; $\boldsymbol\Phi$ is a correlation
        matrix with the entries that are free in the model, the others at their fixed values. An
        iteration works on the $J\times J$ matrix, so its cost does not depend on $N$. A
        uniqueness is at least 0.05. A factor whose loadings sum to a negative number is
        reflected (§15.31), unless a fixed non-zero correlation forbids it. Then the traits of
        every person are drawn from
        $N(\mathbf V_i\sum_j\boldsymbol\lambda_jz_{ij}/\psi_j,\mathbf V_i)$,
        $\mathbf V_i=(\boldsymbol\Phi^{-1}+\sum_j\boldsymbol\lambda_j\boldsymbol\lambda_j^\top/\psi_j)^{-1}$,
        the sums over the person's observed items, and standardised over all persons. Draws, not
        the means (the regression scores): the means were farther from the estimate (below).
     2. *Parameters.* With $\boldsymbol\theta_i$ fixed at the draws, the free parameters of the
        latent distribution are first set to the moments of the draws per group (mean,
        variances and correlations of the covariance with divisor $n_g$; a parameter shared by
        groups takes the mean of their values, within the bounds; skipped if the result is not
        feasible). For one group with means 0 and variances 1 that is the complete-data
        estimate. The steps below alone did not reach it with many factors: on the authors'
        data (30 factors, 435 correlations) the correlations were off by up to 0.33 after 25
        steps, the fit then ran with loadings of whole factors off by factors 0.9 to 1.7, and
        stopped as converged at 1,300 epochs with a correlation of 0.909 with the paper's
        Table 6 (the eight-factor test had agreed to $10^{-15}$). Then 25 steps
        $\boldsymbol\eta\leftarrow\boldsymbol\eta+\operatorname{clip}(\mathbf C^{-1}\mathbf g,\pm1)$
        on all persons, with $\mathbf g$, $\mathbf C$, the retraction and the halving of items 4
        and 6: the complete-data maximum-likelihood estimate given the draws, for the item
        parameters and the latent distribution alike (the correlations end at those of the
        draws). Twenty-five steps are not run to convergence: on eight factors and 500 persons
        the next step is 0.005 at most (items with intercepts beyond 3), and halves every 5
        steps. A start needs no more.
     3. The chains start at the draws. If the linear model cannot be fitted, or the result is not
        finite or not feasible, the library's starting values and
        $\boldsymbol\theta_i=\mathbf 0$ are used.

     An exploratory model keeps the library's starting values: they already come from a factor
     analysis of the polychoric correlations (§41.4) and were closer than this start (below).
     Measured 2026-12-22 (`validation/simulation/somala_starts/`): the distance of the start from
     the estimate, and of the mean of the 50 epochs that end at an epoch (counted from the start of
     the burn-in), in complete-data standard errors, RMS over the parameters. The reference is the
     mean of the last 500 epochs of the runs compared (of 300 with $N=4000$; for the 30 factors, of
     two runs of 2,000 epochs from the library's start).

     | model | start | at the start | 50 | 100 | 200 | 600 |
     |---|---|---|---|---|---|---|
     | 4 factors, 32 items, 8 on two factors, correlations 0.5, $N=2000$ | library | 10.5 | 2.14 | 0.51 | 0.29 | 0.13 |
     | | linear, draws | 1.6 | 0.38 | 0.25 | 0.25 | 0.13 |
     | | linear, means | 4.0 | 1.25 | 0.27 | 0.23 | 0.13 |
     | 8 factors, 48 items, 12 on two factors, correlations 0.5, $N=2000$ | library | 18.6 | 5.84 | 1.76 | 0.56 | 0.26 |
     | | linear, draws | 1.0 | 0.69 | 0.72 | 0.41 | 0.24 |
     | general and 4 specific factors, 32 items, $N=2000$ | library | 9.4 | 3.40 | 1.45 | 0.62 | 0.30 |
     | | linear, draws | 1.6 | 0.80 | 0.64 | 0.54 | 0.30 |
     | | linear, means | 3.4 | 1.35 | 0.94 | 0.66 | 0.31 |
     | 8 factors, 48 items, simple structure, correlations 0.6, $N=4000$ | sum scores | 15.7 | 2.70 | 0.73 | 0.35 | 0.27 |
     | | linear, draws | 1.1 | 0.60 | 0.46 | 0.36 | 0.27 |
     | 4 exploratory factors, $N=2000$ | library | 1.2 | 0.88 | 0.77 | 0.53 | 0.25 |
     | | linear, draws | 1.5 | 1.11 | 1.01 | 0.71 | 0.29 |
     | 30 factors, authors' IPIP-NEO-300, $N=30{,}000$ | sum scores | 23.7 | 10.3 | 5.69 | 3.38 | – |
     | | linear, draws | 7.4 | 4.81 | 3.57 | 2.36 | – |

     The start is better with every confirmatory pattern, the simple structure included, so it
     replaces the sum scores. After a few hundred epochs the starts agree: it saves the first
     epochs, not the later ones, and with the default `n_average` of 500 a small model stops at the
     same epoch. The linear model is an approximation: its error does not shrink with $N$, so in
     standard errors it is larger with 30,000 persons. The draws themselves took 2–3 s for
     2,000 persons (on a busy machine; the 25 steps on all persons take longer).

     On 30 factors the reference of this table had itself not converged. Against the maximum of the
     marginal likelihood (item 7, *The limit on 30 factors*) the two rows are 11.3 / 6.8 / 4.6 and
     5.7 / 4.5 / 3.2 after 50 / 100 / 200 epochs, and 2.7 and 2.1 after 500. The relative rule stops
     at 1,150 epochs instead of 1,200, so the start hardly shortens the fit, but the estimate
     reported there is closer (RMS 1.1 against 1.6, largest error 9 against 22).

     *The start of 2026-12-15.* $\boldsymbol\theta_i$ was the standardised mean of the
     standardised items of each factor, with the sign of an item from the first eigenvector of the
     factor's correlation matrix, and only for a simple structure. Its measurements follow.
     The paper's code starts from the sum scores and their correlations but leaves the loadings
     at 1 and the intercepts at 0 (item 14); that alone did not help here. Measured on the
     authors' IPIP-NEO-300 data (30,000 persons, 30 factors, $n=1000$; an experiment patched from
     outside, with raw sum scores; median ratio of the loadings to the paper's Table 6, for the
     average over the 500 epochs ending at the epoch):

     | start | 500 | 750 | 1000 |
     |---|---|---|---|
     | the library's | 0.958 | 0.981 | 0.989 |
     | scores and their correlations only | – | – | 0.993 (last 50 epochs; the library's: 0.993) |
     | scores, then the parameters fitted to them | 0.988 | 0.993 | 0.996 |
     | this start as implemented (latent moments, then 25 steps) | 0.988 | 0.993 | 0.996 |

     The implemented start follows the patched experiment window by window (median ratio within
     0.0006, correlations of the parameters within 0.001). With the default settings
     (`SOMALA(batch_size=1000)`) the fit stopped as converged at 1,050 epochs (the library's start
     with $n=250$: 1,100) with a median ratio of 0.996 and a correlation of 0.9993 with Table 6
     (0.989 and 0.999).

     The first 50 epochs after the burn-in are at 0.981 instead of 0.902. Raising the gain of the
     item parameters alone (3 and 6 times, the latent distribution at 1) added 0.002 to 0.003 and
     is not adopted; raising the gain of all parameters (3 times and more) broke the
     correlations on 3,000 persons, from either start.
   - **Warm-up:** 50 steps for every person under the starting values (as in §42.3), from the
     draws, or from $\boldsymbol\theta_i=\mathbf 0$ without them.
   - **Burn-in** (`n_burn_in` epochs, default 50): updates while $h$ is tuned; not averaged.
   - **Main stage** (at most `max_epochs`, default 2000): $h$ tuned with the decaying gain
     (item 3). The $t$ of $\gamma_t$ counts
     on from the burn-in.
   - **The final estimate** is the Polyak–Ruppert average (Polyak & Juditsky, 1992; Ruppert,
     1988): the mean of $\boldsymbol\eta$ after **every update** of the last `n_average` epochs
     (500 by default, as in the paper; the mean of the epoch means). The slow decay of the exponent
     0.51 goes together with averaging (the last iterate alone is noisy). The feasible set of
     $\boldsymbol\eta$ (bounds, correlation matrices, ordered GRM thresholds) is convex, so the
     average is feasible.
   - **Convergence (decided 2026-12-22, #322).** The rule is checked every `window` epochs
     (default 50) after the burn-in; `stopping` chooses it.
     - `"relative"` (the default). Let $\bar{\boldsymbol\eta}_1$ and $\bar{\boldsymbol\eta}_2$ be
       the means of the first and the second half of the last `n_average` epochs (default 500),
       the epochs the estimate averages. The fit stops when
       $$\Big\{\frac1p\sum_{k=1}^p\Big(\frac{\bar\eta_{2k}-\bar\eta_{1k}}{s_k}\Big)^2\Big\}^{1/2}
       <\texttt{tol},\qquad s_k=\sqrt{[\mathbf C^{-1}]_{kk}/N},$$
       `n_consecutive` checks in a row (default 1), with `tol` 0.5 by default. $s_k$ is the
       complete-data standard error from the preconditioner of item 4 (with its floor; the floored
       diagonal alone when the latent block is not positive definite), so the rule costs nothing.
       It is smaller than the standard error of the estimate, which also counts the information
       lost with $\boldsymbol\theta$. There is no check before `n_average` epochs.
     - `"absolute"`, the rule of the paper's supplement A.4 and the only one until 2026-12-22:
       the largest absolute difference between the means of adjacent non-overlapping windows of
       `window` epochs below `tol` (default 0.05, the value of the paper's application)
       `n_consecutive` times in a row (default 10, as in the paper); `n_average` is then
       `window * n_consecutive` by default.
     - Otherwise a `ConvergenceWarning` with the value reached at the last check. The JSON key is
       `stopping` (schema 20); a file of schema 19 reads as `"absolute"`.

     *Why.* The Monte Carlo noise of the window means is a fixed fraction of $s_k$ for a given
     model, whatever $N$: on two factors the root mean square (RMS) over the parameters of
     (difference of adjacent window means)$/s_k$ late in the run is 0.061, 0.063, 0.062 and
     0.065 at $N$ = 200, 500, 2,000 and 10,000. An absolute `tol` therefore asks for more than
     the noise allows at a small $N$ (never met at $N=200$) and for almost nothing at a large $N$.
     *Measured (2026-12-22; `validation/simulation/somala_stopping/`).* Where the rules stop, in
     epochs after the burn-in, and the error of the reported estimate in units of $s_k$ (RMS /
     largest). The reference is BA-EM for two confirmatory factors, the mean of the last 1,000
     epochs of a longer run for the exploratory and eight-factor models, and
     for 30,000 persons the maximum of the marginal likelihood found without SOMALA (below).

     | Data | `"absolute"`, 0.05 | `"relative"`, 0.5 |
     |---|---|---|
     | 2 factors, 20 2PL items, $N=200$ (two seeds) | never in 3,000 | 500: 0.10 / 0.2, 0.06 / 0.1 |
     | $N=500$ | 1,200: 0.10 / 0.2; 1,150: 0.09 / 0.3 | 500: 0.07 / 0.2, 0.08 / 0.3 |
     | $N=2000$ | 550: 0.06 / 0.1; 600: 0.07 / 0.2 | 500: 0.05 / 0.1, 0.08 / 0.2 |
     | $N=10{,}000$ | 550: 0.07 / 0.2; 550: 0.09 / 0.2 | 500: 0.08 / 0.2, 0.11 / 0.2 |
     | 2 factors, 20 GRM items, $N=500$ | 600: 0.07 / 0.2; 700: 0.06 / 0.2 | 500: 0.07 / 0.2, 0.07 / 0.2 |
     | the same, $N=5000$ | 550: 0.06 / 0.2 | 500: 0.07 / 0.2 |
     | 2 exploratory factors, $N=1000$ (library's start) | 650: 0.19 / 0.4 | 500: 0.25 / 0.7 |
     | 8 factors, 48 2PL items, $N=500$ | never in 2,000 | 500: 0.21 / 0.8 |
     | the same, $N=2000$ | 1,350: 0.13 / 0.4 | 500: 0.16 / 0.4 |
     | 30 factors, authors' IPIP-NEO-300, $N=30{,}000$, library's start, $n=250$ | 1,050: 2.66 / 29.6 | 1,500: 1.73 / 22.0 |
     | the same, $n=1000$ | 1,050: 2.60 / 28.7 | 1,500: 1.75 / 20.8 |
     | the same, sum-score start, $n=1000$ (a run of 1,000 epochs) | 1,000: 1.84 / 25.2 | not yet at 1,000 (drift 0.53, error 1.84 / 25.2) |
     | the same, another run (1,200 epochs) | – | 1,200: 1.59 / 22.3 |
     | the same, linear-model start (item 5), $n=1000$ | – | 1,150: 1.14 / 9.2 |

     On 30 factors a drift of 0.5 leaves an error of 1.1–1.8 RMS, while the absolute rule stops
     with 1.8–2.7. The largest errors are single parameters that are still moving, and the RMS
     does not bound them. In units of the marginal standard errors, which are larger than $s_k$
     (1.5 times in the median), the estimate reported by the relative rule is off by 0.65 RMS from
     the linear-model start, 0.81 from the sum scores and 0.89–0.90 from the library's start, with
     largest errors of 3.4 and of 7.5–8.2.
     *The limit on 30 factors (2026-12-22; `validation/simulation/somala_starts/newton.py`).* The
     errors above were first measured against the mean of the last 500 epochs of the two runs of
     2,000 epochs from the library's start. Against it the linear-model start seemed to be worse
     (0.72 / 14.9 at 1,150 epochs, against 0.52 / 5.4 at 1,200), because of one correlation, that
     of factors 9 and 20 (`F09` and `F20` in `../somala_stopping/record.py`): 0.873 against 0.858.
     The runs from the other starts were still rising
     there after 2,000 epochs (0.8583 and 0.8598), the new one was level at 0.872–0.873. The
     maximum was therefore computed without SOMALA: independent draws of the traits (an
     independence sampler at the Laplace approximation, 200 per person), the marginal score by
     Fisher's identity, and steps scaled by the outer products of the persons' scores (Berndt et
     al., 1974), four full steps and three half steps, from that reference and from the new
     estimate, with other random numbers. The correlation goes to 0.8747 and 0.8750 (standard
     error 0.003). Over all parameters the two results differ by 0.17 standard errors, or
     0.30 $s_k$, RMS; their mean is the reference. The old reference is 1.27 / 16.9 $s_k$ from
     it: after 2,000 epochs from the library's start the correlations closest to $\pm1$ have not
     arrived. What remains open: the relative rule does not see this, because it averages
     the drift over all 1,035 parameters. For a model with strongly correlated factors a smaller `tol`
     or a longer fit is needed when a single correlation matters.
     *Rejected.* The same window differences relative to $s_k$, as the largest value below 0.5 or
     as the RMS below 0.2, ten times in a row: on 30 factors the noise of a 50-epoch window is
     0.2 $s_k$ RMS and its largest value about 0.9, so neither is met in 2,000 epochs, and a
     threshold above the noise does not see a slow drift (adjacent windows were 0.27 apart when
     the estimate was off by 1.8). Halves of 250 epochs average the noise and add up the drift.
     A limit on the largest drift instead of the RMS: 1.8 after 2,000 epochs. `tol` 0.3 is not
     met in 2,000 epochs on 30 factors (0.33–0.37 there), and 0.7 stops 250–400 epochs
     earlier with errors of 1.0–1.3.
     **MH-RM has the same problem** (§42.3, mirt's rule; not changed here). Its rule is absolute
     and looks at one update, whose size is the gain times the noise, so it depends on $N$ and on
     the decaying gain $\gamma_k$, which makes any fit pass in the end. On the two-factor 2PL data
     above, two or three seeds each, it stops after 235–238 stage-III cycles at $N=200$, 123–139
     at $N=500$, 45–55 at $N=2000$ and 22 at $N=10{,}000$, with errors of 0.12–0.25 $s_k$ RMS.
     The early stop does little harm there, because stages I and II already end near the estimate;
     with many factors it was not measured.
   - **Determinism** is that of §42.3 (`key=` is required; the permutations, proposals and
     acceptances all come from its splits).
8. **Standard errors, log-likelihood and the result (stage 3).** §42.4–42.6 apply as they are
   (`_mhrm.finish` is shared).
   - `se="louis"`: with the estimate fixed, every person is advanced by MALA and the formula of
     §42.4 is used (5 steps per cycle). The averaged estimate differs from the last iterate, and
     persons outside the recent batches hold draws under older parameters, so every person first
     takes 50 steps under the estimate. **Difference from the paper:** equation (31) of the paper
     averages the outer product of a single draw's score, $\nabla\log f_i\,\nabla\log f_i^\top$, in
     place of $E[\nabla\log f_i]E[\nabla\log f_i]^\top$. That is too large by the posterior
     covariance of the score (standard errors come out too small), so it is not used.
   - `loglik` is chosen by a setting (item 13): not evaluated (the default of `SOMALA`), one
     deterministic evaluation on the result's quadrature (§42.5), or importance sampling.
   - `_method` is the `SOMALA` object (JSON type `"SOMALA"`, schema 19; older files are still
     read). `MHRM` gains `sampler` (a file up to schema 18 reads as `"random_walk"`). `history` is per
     epoch, with `stage` (1 burn-in, 2 main), `gain`, `acceptance`, `step_size`, `complete_loglik`
     (per person, the mean over batches) and `safeguard`. The reflection of exploratory models is
     that of §42.6. `summary()` names SOMALA in its convergence line.
9. **Validation (V97).** mirt has neither MALA nor minibatches, so the **estimates** are compared,
   not the algorithm (the maximum likelihood estimate is the same; the structure follows §42.7).
   The numbers are in VALIDATION.md under V97 (measured 2026-12-14).
   - (a) Kernel: one step follows the formulas (the proposal, and $\log\alpha$ written with
     scipy's normal densities; a vanishing $h$ is always accepted). With $\boldsymbol\eta$ fixed,
     the posterior mean and SD of $\boldsymbol\theta_i$ under MALA agree with the EAP and its SE on
     a tensor grid within Monte Carlo error (two-factor 2PL and GRM).
   - (b) Stage 1: on the model of V74a, `MHRM(sampler="mala")` agrees with BA-EM on the tensor
     grid within the tolerances of V74a; Louis standard errors against Oakes.
   - (c) Stage 2: for a two-factor confirmatory 2PL and GRM, `SOMALA()` and
     `SOMALA(batch_size=500)` agree with BA-EM.
   - (d) Exact decomposition: the six-factor independent-cluster 2PL of V78a against the
     separate unidimensional fits (the tolerances of V74b).
   - (e) mirt: the existing references of V74c (three correlated factors, confirmatory GRM; mirt
     EM and its Oakes standard errors) and V78c (six-factor exploratory 2PL), with their
     tolerances. No new R script is needed.
   - (f) Unit tests: the batch gradient equals the mean of the per-person scores; an epoch equals
     its updates composed by hand; an infeasible step is halved; the same key gives the same fit;
     the JSON round trip and the older schema; specification errors.
   - (g) Speed (`validation/simulation/`; a measurement, not a reference check; done
     2026-12-23, results in item 10): error against elapsed time for MH-RM, `MHRM(sampler="mala")`, SOMALA and D-SOMALA
     while the number of factors and $N$ vary, to see whether the paper's claims reproduce (MALA
     faster in higher dimensions; minibatches slightly less accurate at the end in the
     low-dimensional M2PL). User-facing documents say nothing about speed before this measurement.
10. **To be decided after measurement (open).**
    - *Decided 2026-12-22 (#324): the gain stays divided by $B$ and `batch_sampling` stays
      `"permutation"`.* Two questions were open: whether a minibatch keeps an advantage when the
      gain is divided by $B$, and which sampling is better. Distance from the estimate as in
      item 7 (2PL, simple structure, correlations 0.6, $N=4000$, $n=200$, so $B=20$; 3 factors of 8
      items against BA-EM, 8 factors of 6 items against the mean of the long runs; the sum-score
      start; two numbers are two seeds; `validation/simulation/somala_starts/`):

      | factors | gain of an update | 50 | 100 | 200 | 400 | 600 |
      |---|---|---|---|---|---|---|
      | 3 | $\gamma_t/B$ (this implementation) | 1.10, 1.21 | 0.26, 0.32 | 0.27, 0.22 | 0.15, 0.18 | 0.19, 0.14 |
      | 3 | $3\gamma_t/B$ | 0.47 | 0.23 | 0.35 | 0.22 | 0.25 |
      | 3 | $\gamma_t$ (the authors' code) | 0.51 | 0.25 | 0.34 | 0.31 | 0.37 |
      | 3 | $\gamma_t$ in the burn-in, then $\gamma_t/B$ | 0.51 | 0.49 | 0.28 | 0.15 | 0.19 |
      | 3 | all persons in one batch | 1.06 | 0.36 | 0.22 | 0.13 | 0.15 |
      | 3 | $\gamma_t/B$, independent batches | 0.98, 1.19 | 0.35, 0.33 | 0.22, 0.26 | 0.22, 0.22 | 0.22, 0.15 |
      | 8 | $\gamma_t/B$ | 2.70, 2.57 | 0.73, 0.65 | 0.35, 0.39 | 0.32, 0.28 | 0.27, 0.27 |
      | 8 | $3\gamma_t/B$ | 1.25 | 0.52 | 0.45 | 0.48 | 0.39 |
      | 8 | $\gamma_t$ | 14.9 | 0.94 | 0.60 | 0.64 | 0.56 |
      | 8 | $\gamma_t$ in the burn-in, then $\gamma_t/B$ | 14.9 | 0.67 | 0.34 | 0.34 | 0.26 |
      | 8 | all persons in one batch | 2.42 | 0.69 | 0.31 | 0.24 | 0.26 |
      | 8 | $\gamma_t/B$, independent batches | 2.77, 2.60 | 0.77, 0.66 | 0.38, 0.43 | 0.30, 0.31 | 0.26, 0.23 |

      A larger gain helps only in the first 50 epochs, at 3 factors; it doubles the error afterwards,
      and at 8 factors the full $\gamma_t$ makes the parameters run away in the burn-in. The better
      start of item 7 leaves nothing for it to gain. An epoch with minibatches is as accurate as
      an epoch with all persons, not more: with this gain the only advantage of a minibatch is the
      time of an epoch. With 4,000 persons there is none (0.3–0.5 s either way on 8 factors, on a
      busy machine); with 30,000 persons and 30 factors an epoch took 1.2 s with $n=1000$ and 6.9 s
      with all persons, so `batch_size` stays, as an option for large $N$. The two samplings are
      equal within the noise, here and on 30 factors (median ratio to Table 6 0.989 with cuts of a permutation at
      $n=250$, 0.988 with independent batches at $n=1000$; the batch sizes differ, so that pair
      is not a clean comparison). Not measured: other gain exponents, and $B$ above 120.
    - *Speed against MH-RM, (g) (measured 2026-12-23, `validation/simulation/somala_speed/`).* 2PL,
      simple structure, 6 items per factor, every correlation 0.5; two seeds of the algorithm on
      one data set per condition; CPU (16 cores), float64. Errors are root mean squares over all
      parameters in standard errors of the estimate, against a maximum of the marginal
      likelihood found by a method that shares nothing with the four (independence sampler,
      Fisher's identity, outer-product steps; its own error is about 0.03, and with $D=2$,
      $N=1000$ it is 0.02 from BA-EM). "Stop" is the default stopping rule. "To 0.25" is the time after
      which the error stays below 0.25: of the last iterate for MH-RM, and for SOMALA of the mean
      over the last half of the epochs. Seconds are iterations times the time of one iteration
      plus the overhead; compilation and standard errors are left out. "End" is after 1,000
      cycles of stage III, or 1,000 epochs.

      | $D$ | $N$ | method | ms per iteration | stops at | seconds | error there | seconds to 0.25 | error at the end |
      |---|---|---|---|---|---|---|---|---|
      | 2 | 4,000 | MH-RM | 9 | 281, 297 | 2.7, 2.8 | 0.17, 0.13 | 2.4, 2.4 | 0.07, 0.08 |
      | 2 | 4,000 | MH-RM, MALA | 12 | 283, 276 | 3.3, 3.2 | 0.17, 0.12 | 2.7, 3.0 | 0.10, 0.05 |
      | 2 | 4,000 | SOMALA | 6 | 550, 550 | 3.7, 3.7 | 0.08, 0.05 | 0.7, 0.8 | 0.07, 0.10 |
      | 2 | 4,000 | SOMALA, $n=200$ | 10 | 550, 550 | 5.9, 5.9 | 0.09, 0.06 | 0.9, 0.9 | 0.07, 0.05 |
      | 4 | 1,000 | MH-RM | 6 | 371, 321 | 2.5, 2.1 | 0.13, 0.13 | 1.7, 1.7 | 0.08, 0.07 |
      | 4 | 1,000 | MH-RM, MALA | 7 | 343, 344 | 2.6, 2.6 | 0.11, 0.08 | 1.6, 1.7 | 0.07, 0.05 |
      | 4 | 1,000 | SOMALA | 5 | 550, 550 | 2.9, 2.9 | 0.08, 0.14 | 0.8, 0.8 | 0.06, 0.08 |
      | 4 | 1,000 | SOMALA, $n=200$ | 5 | 550, 550 | 3.1, 3.1 | 0.07, 0.08 | 0.8, 1.3 | 0.07, 0.08 |
      | 4 | 4,000 | MH-RM | 17 | 295, 292 | 5.1, 5.1 | 0.19, 0.20 | 4.4, 4.4 | 0.11, 0.11 |
      | 4 | 4,000 | MH-RM, MALA | 19 | 292, 294 | 5.7, 5.8 | 0.12, 0.08 | 4.8, 3.2 | 0.07, 0.05 |
      | 4 | 4,000 | SOMALA | 12 | 550, 550 | 7.0, 7.0 | 0.10, 0.08 | 2.4, 2.4 | 0.08, 0.11 |
      | 4 | 4,000 | SOMALA, $n=200$ | 18 | 550, 550 | 10.6, 10.6 | 0.08, 0.07 | 1.6, 1.9 | 0.09, 0.08 |
      | 4 | 16,000 | MH-RM | 56 | 268, 273 | 15.1, 15.4 | 0.24, 0.15 | 14.2, 14.2 | 0.13, 0.07 |
      | 4 | 16,000 | MH-RM, MALA | 68 | 267, 271 | 18.3, 18.5 | 0.12, 0.10 | 14.9, 17.2 | 0.06, 0.06 |
      | 4 | 16,000 | SOMALA | 45 | 550, 550 | 26.2, 26.2 | 0.11, 0.08 | 5.2, 5.6 | 0.08, 0.10 |
      | 4 | 16,000 | SOMALA, $n=200$ | 71 | 550, 550 | 40.2, 40.2 | 0.07, 0.08 | 6.5, 5.1 | 0.08, 0.08 |
      | 8 | 4,000 | MH-RM | 135 | 291, 304 | 39.6, 41.4 | 0.23, 0.18 | 37.2, 34.2 | 0.12, 0.09 |
      | 8 | 4,000 | MH-RM, MALA | 136 | 306, 299 | 41.8, 40.8 | 0.20, 0.15 | 34.0, 34.3 | 0.13, 0.11 |
      | 8 | 4,000 | SOMALA | 116 | 550, 550 | 66.4, 66.4 | 0.09, 0.12 | 11.8, 14.7 | 0.15, 0.10 |
      | 8 | 4,000 | SOMALA, $n=200$ | 92 | 550, 550 | 53.5, 53.5 | 0.10, 0.11 | 11.5, 9.7 | 0.10, 0.11 |
      | 8 | 4,000 | SOMALA, start of MH-RM | 116 | 600, 600 | 72.2, 72.2 | 0.11, 0.11 | 30.3, 23.5 | 0.15, 0.10 |
      | 8 | 4,000 | SOMALA, $n=200$, start of MH-RM | 92 | 550, 550 | 53.5, 53.5 | 0.16, 0.17 | 20.4, 21.5 | 0.10, 0.11 |

      (1) *At the defaults MH-RM is faster and SOMALA is more accurate.* SOMALA takes 1.2–1.7
      times the time of MH-RM (up to 2.7 with $n=200$) because the rule cannot stop before 550
      epochs; its error there is 0.05–0.14 against 0.13–0.24. (2) *To the same error of 0.25,
      SOMALA is faster*, 2–3 times at $D\le4$ and about 3 at $D=8$. Two things explain it: the start from the
      linear factor model (from the start of MH-RM the ratio at $D=8$ is 1.1–1.8), and the fixed
      stages of MH-RM, whose error falls below 0.25 mostly when stage II ends and its mean is
      taken (cycle 250). It says nothing about MH-RM with shorter stages, which was not measured.
      (3) *After equally long runs the errors are alike* (0.05–0.15), so neither algorithm has a
      better limit. (4) *MALA does not make MH-RM faster here*: a cycle costs the same or up to a
      quarter more. The error at the stop is smaller in most runs at $D\ge4$ (0.08–0.20 against
      0.13–0.24). The paper's claim that MALA wins in higher dimensions is not reproduced up to
      $D=8$, against five random-walk steps per cycle. (5) *A minibatch of 200 has no advantage*
      up to $N=16000$: an epoch is slower than one with all persons at $D\le4$ with
      $N\ge4000$ and a fifth faster at $D=8$, and the errors are alike, not worse. Its use is at the sizes
      of item 10, first point ($N=30000$, 30 factors). (6) The cycle at which MH-RM stops falls
      with $N$ (321–371, 292–295, 268–273 at $D=4$) and the error in standard errors does not:
      `tol` is an absolute change, so a larger sample stops relatively earlier.

      Before the measurement one waste was removed: MH-RM computed the pseudo-inverse of its
      information matrix in every cycle and used it only when the matrix is singular (170–280 ms
      a cycle, more than all the rest at $D\le4$). It is now computed only then, and the iterates are bitwise the
      same. With 1,035 parameters (30 factors) this saves about 1.4 s a cycle, so the 2053 s and
      2092 s of item 5 would be about 370 s lower. At $D=8$ most of an iteration of both algorithms is the second
      derivative of the latent distribution by automatic differentiation over all persons;
      sufficient statistics would make it independent of $N$ (not done). Not measured: GRM and
      other models, more than 8 factors, a GPU, other batch sizes, more than one data set per
      condition.
    - *The two largest loadings of facet A5 (#325, checked 2026-12-22).* On the authors'
      IPIP-NEO-300 data our 30-factor fits give 6.2 and 7.5 for items i174 and i204, the paper's
      Table 6 has 6.10 and 6.92; everything else agrees. The difference is that of an unfinished
      climb. (a) In two runs of 2,000 epochs from the library's start, i204 averages 7.0 over
      epochs 251–500, 7.4 over 751–1,000 and 7.5 at the end, and still rises; the paper's value is
      passed on the way. (b) The score of the marginal log-likelihood of the two loadings, with
      every other parameter at a 30-factor fit, by Fisher's identity from 60 sweeps of all persons
      (`validation/simulation/somala_a5/`), is $-2.0$ (Monte Carlo SE 2.4) and 1.4 (1.3) at our
      6.26 and 7.50, and 4.3 (1.9) and 12.9 (2.1) at the paper's 6.10 and 6.92: at the paper's
      values the likelihood still rises with i204. (c) BA-EM on the ten items of A5 alone, one
      factor, gives 6.44 (SE 0.20) and 8.54 (0.41), the same with 61 and 121 nodes; the other
      eight loadings are 0.61–1.52. With a second facet as a correlated factor (two facets
      tried, correlations $-0.08$ and 0.55), i204 is at 8.6 and 9.2. (d) The maximum of the marginal
      likelihood of the 30 factors (item 7) has 6.4 (standard error 0.15) and 7.8 (0.24): the
      climb was not finished in our runs either. So the two items nearly determine the factor (90% of the
      persons answer them alike), the likelihood is flat there, and a run of a fixed number of
      epochs that writes the last iterate (item 14) can stop short. Nothing is changed here. **Not
      checked:** what the authors' program does on these data. Their fitted values other than the
      printed table and a Julia installation were not available, so that the paper's run stopped
      short is an inference from (a) and (b).
    - The stopping rule of MH-RM, which depends on $N$ and on the decaying gain (item 7). It is
      mirt's, and V74 and V78 compare with mirt under it.
    - The defaults of `n_steps` and of `n_mh_steps` for `MHRM(sampler="mala")` (5 for the random
      walk; a MALA step costs about twice as much; on V74a two steps were as accurate as five).
      `batch_size` gets no integer default.
    - Whether the floor $10^{-2}$ is right for parameters whose $\mathbf c$ is not positive
      (variances and correlations far from the optimum).
11. **No minibatch in BA-EM (decision, 2026-12-14).** In BA-EM only the E-step scales with $N$,
    and the bottleneck is the number of nodes. A stochastic minibatch EM loses the monotone
    likelihood, the strict convergence test, SQUAREM / Anderson acceleration, the Oakes standard
    errors and the many-digit agreement with mirt. SOMALA estimates carry Monte Carlo error anyway,
    so the same trade pays there.
12. **Order of work.** (1) The MALA kernel and (a); (2) `MHRM(sampler="mala")` and (b); (3) the
    epoch kernel and (f); (4) the estimation loop and (c); (5) Louis standard errors and the
    result; (6) (d), (e), (g).
13. **The log-likelihood of the result (decided 2026-12-14).** The evaluation on the quadrature
    of §42.5 is far heavier than the fit itself when the factors and the persons are many. On
    IPIP-NEO-300 (30 factors, 30,000 persons; an experiment with the cap lifted) the optimisation
    took 320 seconds and the adaptive-QMC evaluation had not finished after 10 more minutes (a
    Newton search per person, and nodes $N\times Q\times D$ of about 15 GB with 2048 points). The
    setting `loglik` (of both `MHRM` and `SOMALA`) chooses.
    - `None`: not evaluated. `loglik`, `aic` and `bic` are NaN, `summary()` says "not evaluated"
      and `compare_fits()` raises `SpecificationError`. The result's quadrature is still resolved,
      so scoring and the like work. **The default of `SOMALA`** (it is for large problems).
    - `"quadrature"`: §42.5 as it is. **The default of `MHRM`** (it reports a log-likelihood as
      mirt does; V74 compares this value).
    - `"importance"`: importance sampling with `n_loglik_points` draws (default 1000). The
      proposal of person $i$ is $q_i=N(\mathbf m_i,s^2\mathbf S_i)$: $\mathbf m_i$ is the mean of
      the person's chain over 100 further cycles at the estimate,
      $\mathbf S_i=[-\nabla^2_{\boldsymbol\theta}\ell_i(\mathbf m_i)]^{-1}$ the Laplace covariance
      there (Hessian-vector products in the $D$ directions; the latent covariance where it is not
      positive definite) and $s=1.1$. From the weights
      $w_{iq}=\exp\ell_i(\boldsymbol\theta_{iq})/q_i(\boldsymbol\theta_{iq})$ of $Q$ independent
      draws per person,
      $$\log\hat L=\sum_i\Big[\log\bar w_i+\frac{\widehat{cv}_i^2}{2Q}\Big],\qquad
      \widehat{se}^2=\sum_i\frac{\widehat{cv}_i^2}{Q},\qquad
      \widehat{cv}_i^2=\frac{\overline{w_i^2}}{\bar w_i^2}-1 .$$
      $\bar w_i$ is unbiased for $L_i$ whatever the proposal (Geweke, 1989); the second term
      removes the leading bias of its logarithm, $-cv_i^2/(2Q)$ (it is summed over the persons, so
      without the correction the estimate is low in proportion to $N/Q$). The chain only places
      the proposal, so its Monte Carlo error changes the efficiency and not the target. The
      draws are evaluated one at a time for all persons, so memory is $N\times D$. When
      $\widehat{se}>1$ a `FlexpyirtWarning` reports it with the smallest effective sample size
      ($Q/(1+\widehat{cv}_i^2)$; Kong, 1992).
    - **Difference from the first proposal:** the proposal covariance is the Laplace covariance,
      not the sample covariance of the chain. A covariance in 30 dimensions estimated from 100
      autocorrelated draws has its small eigenvalues too small, which makes the weights
      heavy-tailed. The mean comes from the chain, so no Newton search per person is needed.
    - **Measured (2026-12-14):** two factors ($N=2000$, difference from BA-EM on the product
      grid, $Q=1000$): 2PL $-0.55$ to $+0.07$ ($\widehat{se}$ 0.37), GRM $-0.55$ to $-0.01$
      (0.32), smallest effective sample size 545–801. Thirty factors (3,000 persons of
      IPIP-NEO-300, $Q=1000$): $\widehat{se}$ 2.7, smallest effective sample size 75, about 13
      seconds with the chain (8 cores). With $s$ = 1.0, 1.05, 1.1, 1.2: $\widehat{se}$ 2.6, 2.4,
      2.7, 4.4 and smallest effective sample size 10, 30, 75, 32. With 400 cycles of the chain
      $\widehat{se}$ is 1.9. There is no reference to check 30 dimensions against (no quadrature
      runs), so the 30-factor numbers are the estimator's own reported error, not its accuracy.
    - Lazy evaluation (on first access) is not adopted: `FitResult` is a frozen dataclass without
      the data, and `"importance"` needs the chains. Skipping the inner product for items of a
      simple structure is not added either (the owner's decision).
14. **Comparison with the paper's code (`DSOMALA_CONFM2PL.jl` and `real data analysis.jl` on OSF,
    read 2026-12-14).** `M2PL_functions.jl`, which defines the gradients and the gain, is not on
    OSF.
    - *The scale of the gradient.* The covariance update uses the batch mean
      $n^{-1}\sum_{i\in S}\boldsymbol\theta_i\boldsymbol\theta_i^\top$, so the factor $N/n$ of the
      pseudocode does not seem to be there (not checked for the item side). The same direction as
      the mean of item 4.
    - *Preconditioner and gain.* None; the step of the correlations alone is scaled by 0.1, and
      $\gamma_t$ is used as it is at every batch of an epoch. With 30,000 persons and $n=1000$
      that is 30 updates per epoch and 45,000 over 500 tuning and 1000 estimation epochs. With few
      persons the updates are too few (the measurements of item 4), so this is not adopted.
    - *Batches.* Each update draws $n$ of all persons afresh (about $e^{-1}$ of the persons are
      never drawn in an epoch). The noise is then a martingale difference and Robbins–Monro
      theory applies as it is. Here a permutation is cut (item 5: every person advances once per
      epoch; convergence rests on results for random reshuffling). `batch_sampling` chooses (item 5).
    - *$h$.* Chosen from four candidates and fixed (item 3).
    - *Starting values.* $\boldsymbol\theta_i$ standardised sum scores per factor, loadings 1,
      intercepts 0, correlations those of $\boldsymbol\theta$. Here $\boldsymbol\theta_i=\mathbf 0$
      and 50 steps under the library's starting values; since 2026-12-22 draws under a linear
      factor model, and the parameters fitted to them (item 7).
    - *Convergence.* Windows of 50, differences at most 0.05 ten times in a row (ten here too
      from 2026-12-14 to 2026-12-22, now `stopping="absolute"`; the average is over 500 epochs;
      item 7). The real-data script on OSF,
      however, runs a fixed 1500 epochs without the rule and writes the last iterate, and its
      argument names do not match the function (it does not seem to be the version of the text).
    - *Log-likelihood.* Self-normalised importance sampling with a normal proposal fitted to the
      last 50 draws, 20,000 points (item 13 differs in the proposal covariance and the bias
      correction).

## 47. Robust characteristic-curve linking (`link(..., loss=)`)

1. **Scope (decision, 2026-12-15).** Jewsbury, Nydick, Liao & Chen (2026, arXiv:2609.13590)
   combine separately calibrated periods of an item bank in three parts: (a) a Haebara-type link
   with a robust loss, so that a few drifting anchors do not move the link; (b) that link applied to
   each posterior draw; (c) a product of Gaussian summaries of the item posteriors with the priors
   counted once. Only (a) is designed here, as an option of the existing `link()`. It is useful on
   its own (He, Cui & Osterlind, 2015; Robitzsch, 2020), it fits the differentiable linking kernel
   unchanged, and it can be checked against R. (b) and (c) need posterior draws, which only
   `flexpyirt.experimental` produces, and have no reference implementation (the paper publishes no
   code and does not give its loss scale, node weights or hyperprior); they are not decided
   (item 10).
2. **Criterion.** With the link $\theta^*=A\theta+B$ and the category-curve difference
   $d_{jkq}(A,B)=P^{\mathrm{tgt}}_{jk}(\theta_q)-P^{\mathrm{src}}_{jk}\big((\theta_q-B)/A\big)$ of
   §16.5,

   $$H_\rho(A,B)=\sum_{q}w_q\sum_{j\in\mathcal C}\sum_{k=0}^{K_j-1}\rho\big(d_{jkq}(A,B)\big),$$

   and `symmetric=True` adds the reverse direction with the same $\rho$. Three losses:
   - `"squared"` (default): $\rho(d)=d^2$, the Haebara criterion as it is now.
   - `"power"`: $\rho(d)=(d^2+\varepsilon)^{p/2}$ with $0<p\le2$ and $\varepsilon>0$, the smooth
     form of $|d|^p$ that sirt's `linking.haebara` uses ($p=1$ is the least absolute values method
     of He et al., 2015; $p<1$ follows Robitzsch, 2020).
   - `"pseudo_huber"`: $\rho(d)=2\delta^2\big(\sqrt{1+(d/\delta)^2}-1\big)$ (the smooth form of
     Huber's, 1964, loss; Charbonnier et al., 1997), the loss of Jewsbury et al. The factor 2 makes
     $\rho(d)\to d^2$ as $\delta\to\infty$ and $\rho(d)\approx2\delta|d|$ for $|d|\gg\delta$, so
     `"squared"` is its limit, not a separate scale.

   Both robust losses are twice continuously differentiable in $d$, so the Newton solver and the
   delta method of §35 apply (items 5 and 6). The two are one family:
   $\rho_{\mathrm{PH}}(d;\delta)=2\delta\,\rho_{\mathrm{power}}(d;p=1,\varepsilon=\delta^2)-2\delta^2$,
   so `"pseudo_huber"` with $\delta$ gives the same link and the same standard errors as `"power"`
   with $p=1$, $\varepsilon=\delta^2$ (found while implementing; tested). `"pseudo_huber"` is kept
   because it is the loss of the paper and its scale reads as a probability difference.
3. **The loss is on category curves, per item.** $\rho$ is applied to each item's category-curve
   difference at each node, as the squared Haebara criterion of Kim & Lee (2006) already sums
   them. Jewsbury et al. apply $\rho$ to the difference of expected item scores. For dichotomous
   items the two are the same criterion up to the factor 2 (both categories have the same $|d|$;
   sirt's value is also half of ours); for polytomous items they differ, and the expected-score
   form is not added (item 10).
4. **Haebara only.** A robust loss protects against outlying *terms of the sum*. In Haebara the
   terms are items, so an anchor that drifted is downweighted. In Stocking–Lord the items are
   summed into the test characteristic curve before the loss, so a robust loss would downweight
   regions of $\theta$, not items. `loss != "squared"` with `method="stocking_lord"` (the default
   method) raises `SpecificationError` that names `method="haebara"`.
5. **Solver: continuation from the squared solution.** For $p\le1$ and small $\varepsilon$ the
   criterion has a sharp curvature near $d=0$, and for $p<1$ it is not convex in $d$. The link is
   solved in a fixed number of stages (a Python loop over the jitted `solve_linking`, whose loss
   parameters are traced, so it compiles once): first `"squared"` from the existing mean–mean
   start, then the robust loss with the smoothing relaxed
   and tightened geometrically to the requested value, each stage started at the previous
   solution ($\varepsilon_s$ from $\max(\varepsilon,10^{-1})$ down to $\varepsilon$ for `"power"`;
   $\delta_s$ from $\max(\delta,1)$ down to $\delta$ for `"pseudo_huber"`; 5 stages). `converged`,
   `n_iter` and `grad_norm` describe the last stage. For $p<1$ the result is a local minimum
   reached from the squared solution; the docstring says so.
6. **Standard errors.** $(\hat A,\hat B)$ is still a stationary point of a twice differentiable
   criterion, so the Jacobians $-H_{cc}^{-1}H_{c\eta}$ of §16.5 and everything built on them
   (`vcov`, `LinkResult.inverse()`, `link_chain()`, `irt_equate(..., se=True)`,
   `scale_table(..., link=, se=True)`) need no new formulas: the kernel passes the loss through
   to the same autodiff. They are the standard errors of the *smoothed* estimator. As
   $\varepsilon\to0$ with $p\le1$ the estimator approaches one that is not differentiable in the
   item parameters and the delta method is no longer a description of it. **Decision
   (2026-12-15): no lower bound.** In the check of item 8 (d) (2PL, 20 anchors, item parameter
   SD 0.03) the ratios of the SD of 2,000 recomputed links to the delta-method SE of $(A,B)$
   were: $\varepsilon=10^{-2}$: 0.97, 1.00; $10^{-3}$: 0.96, 0.99; $10^{-4}$: 0.92, 0.95;
   $10^{-5}$: 0.77, 0.89; $10^{-6}$: 0.62, 0.73 ($p=1$; the same for $\delta=\sqrt\varepsilon$).
   The delta method overstates the spread as the smoothing goes to 0, but where it breaks down
   depends on the size of the item parameters' errors, which `link()` does not choose, so a
   fixed bound would be arbitrary. The docstring gives the numbers and suggests a bootstrap below
   $\varepsilon=10^{-4}$ ($\delta=0.01$).
7. **API.** `link(..., loss="squared", power=1.0, smoothing=1e-3, huber_scale=0.03)`.
   - `loss: Literal["squared", "power", "pseudo_huber"]`.
   - `power` is $p$ (sirt `pow`), `smoothing` is $\varepsilon$ (sirt `eps`; in units of a squared
     probability difference, so differences below $\sqrt\varepsilon\approx0.03$ are treated
     almost quadratically), `huber_scale` is $\delta$ (a probability difference). Each is read
     only by its own loss; a non-default value with another loss raises `SpecificationError`.
   - `LinkResult` gains `loss` and `loss_parameters` (a dict), shown in `summary()`.
     `LinkResult` is not written to JSON, so no schema version changes.
   - Stage 1 covers one factor (`transformation="diagonal"`, $D=1$) and every item family that
     `link()` already links. $D>1$ raises for a robust loss; `link_multiple()` and
     `screen_common_items()` have no `loss` argument until they are designed (item 10).
     `link_chain()` reports the loss of its first link, as it does the method.
   - Defaults: $p=1$ is the least absolute values method of He et al., and $\varepsilon=10^{-3}$
     is sirt's default. No source gives a default for $\delta$ (the paper does not state its
     value). **Decision (2026-12-15): $\delta=0.03\approx\sqrt{10^{-3}}$**, so that the two
     defaults give almost the same link (item 2). In the simulation of item 8 (e), $\delta=0.1$
     (equivalently $\varepsilon=10^{-2}$) removed only about half of the error that 10–20%
     drifting anchors put into the squared link, while $\varepsilon=10^{-3}$ removed most of it
     and lost nothing without drift.
8. **Validation (V98).**
   - (a) *Reductions.* `loss="power", power=2` and `loss="pseudo_huber", huber_scale=1e3` return
     the constants of `loss="squared"` (to $10^{-8}$), and the criterion at fixed $(A,B)$ equals a
     NumPy evaluation of item 2.
   - (b) *Reference built in R.* `validation/r/v98_robust_haebara.R` writes the criterion of
     item 2 from its formula and minimises it with `nlminb`: 2PL, 20 anchors of which 3 have
     drifted, $p\in\{1,0.5\}$, $\varepsilon\in\{10^{-3},10^{-4}\}$, $\delta\in\{0.05,0.1\}$, with
     `symmetric` on and off; the same for 3PL and for graded items. Compared: the criterion at
     the reference's constants (to $10^{-12}$ relative, which does not depend on either
     optimiser), the constants (to $10^{-8}$) and the minimised criterion (to $10^{-10}$
     relative). **Result:** all 42 links (3 models × 7 losses × 2 directions) agree to
     $4\times10^{-11}$ in the constants and $6\times10^{-15}$ relative in the criterion, $p=0.5$
     included, so the continuation and the R optimiser started from the squared solution reach
     the same minimum.
   - (c) *sirt.* `sirt::linking.haebara` estimates common item parameters jointly with each
     study's mean and SD, which is a different estimator from a pairwise link. With a weight $W$
     on the source study its common parameters tend to the source's, and its criterion to ours
     with $A=1/\sigma$, $B=-\mu/\sigma$. Tried on prototype data (2PL, 20 anchors of which 3
     drifted) with sirt 4.2.133: at $W=10^4$
     the constants agree to $5\times10^{-6}$ ($p=2$), $9\times10^{-6}$ ($p=1$,
     $\varepsilon=10^{-3}$), $8\times10^{-6}$ ($p=1$, $\varepsilon=10^{-4}$) and
     $4\times10^{-5}$ ($p=0.5$); at $W=10^6$ sirt's optimiser stops near its start for $p<2$. So
     sirt is a check at $10^{-4}$ of the direction and the parameterisation, and (b) is the
     precise one. sirt has no pseudo-Huber loss. **Result** (the 2PL data of (b)):
     $6\times10^{-6}$ to $3\times10^{-5}$ for L2 and $p\in\{1,0.5\}$.
   - (d) *Standard errors.* The Jacobians against central differences of the solver, and `vcov`
     against the covariance of links recomputed on 2,000 draws of the item parameters from
     $N(\hat\eta,\hat V)$, over a grid of $\varepsilon$ and $\delta$. **Result:** Jacobians to
     $10^{-8}$ relative for every loss; the SEs as in item 6. The test keeps the losses whose
     ratio is within 6% ($\varepsilon\ge10^{-3}$, $\delta\ge0.03$).
   - (e) *Beyond agreement.* Bias and RMSE of $(A,B)$ with 0%, 10% and 20% of the anchors
     drifting, against `"squared"` and against `screen_common_items()` followed by `"squared"`.
     **Result** (400 replications, 20 2PL anchors, $A=1.2$, $B=0.4$, parameter noise SD 0.05 or
     0.15 on both forms, drifting anchors shifted by $\pm U(0.5,1)$ in difficulty; RMSE of
     $A$ / $B$):

     | noise, drift | squared | $p=1$, $\varepsilon=10^{-2}$ | $p=1$, $\varepsilon=10^{-3}$ | $p=1$, $\varepsilon=10^{-4}$ | $p=0.5$, $\varepsilon=10^{-3}$ |
     |---|---|---|---|---|---|
     | 0.05, 0% | .019 / .021 | .019 / .021 | .019 / .021 | .020 / .022 | .019 / .021 |
     | 0.05, 10% | .056 / .069 | .031 / .039 | .022 / .027 | .021 / .025 | .020 / .024 |
     | 0.05, 20% | .089 / .099 | .050 / .058 | .031 / .036 | .026 / .031 | .024 / .028 |
     | 0.15, 0% | .056 / .059 | .054 / .059 | .055 / .063 | .057 / .067 | .058 / .069 |
     | 0.15, 10% | .076 / .096 | .064 / .080 | .063 / .077 | .065 / .077 | .066 / .077 |
     | 0.15, 20% | .108 / .116 | .084 / .093 | .077 / .088 | .078 / .088 | .075 / .087 |

     The comparison with `screen_common_items()` followed by `"squared"` is not run yet (it needs
     fitted forms; item 10). The test keeps the case with noise 0.05 and 4 of 20 anchors drifting
     at 200 replications and requires the RMSE of $p=1$, $\varepsilon=10^{-3}$ to be below 0.6 of
     the squared one.
9. **Kernel changes.** `_haebara_direction` takes the loss as a static argument and a pytree of
   its parameters (traced, so the continuation does not recompile); `linking_criterion`,
   `solve_linking`, `linking_jacobians` and `linking_vcov` pass them through. `"squared"` keeps
   its present code path, so existing results do not change in the last digit. Tests:
   `tests/test_robust_linking.py`. Reference: `validation/r/v98_robust_haebara_reference.R` →
   `tests/reference/sirt/v98_robust_haebara.json` (no mirt, so outside the mirt metadata checks,
   like `factorcopula/`).
10. **Open.**
    - The comparison with `screen_common_items()` of item 8 (e).
    - Robust `link_multiple()`. Its Haebara criterion compares each form with the *average* of
      the transformed parameters (Battauz, 2017), and an average is itself moved by a drifting
      item. sirt instead frees the common item parameters; that form would be validated by sirt
      directly, without the weight of item 8 (c), and is probably the one to add.
    - $D>1$ (§19, §35.16): the criterion generalises as it is; no reference exists.
    - Anchor weights $\omega_j$ (Jewsbury et al. weight by response counts; sirt has a weight
      column) and the expected-score form of item 3.
    - `screen_common_items()` after a robust link: the displacement of an item is then measured
      from a link that the item did not move.
    - Parts (b) and (c) of item 1. With a fixed prior common to all periods, (c) reduces to
      $\Lambda_c=\sum_m\Lambda_m-(M-1)\Omega$, which the present Gibbs priors allow; the paper's
      population layer needs a hierarchical model with item covariates, designed in §49. (b) and (c) with fixed priors are stage 2, items 11–19; the population layer is §49.

**Stage 2: per-draw links and the Gaussian consensus (experimental).** Items 11–19 design parts (b)
and (c) of item 1 with one fixed prior per period. The population layer of the paper is stage 3
(§49).

11. **Scope (decision, 2026-12-15).** `flexpyirt.experimental.consensus_calibration()` takes the
    posterior draws of several separately calibrated periods, links every kept draw of each
    non-reference period onto the reference period with the robust Haebara link of items 2–5, and
    combines Gaussian summaries of the linked item posteriors with each prior counted once
    (Jewsbury et al., 2026). It lives in `flexpyirt.experimental` because its input does, emits
    `ExperimentalWarning`, and leaves with the Gibbs samplers at the earliest. No reference
    implementation exists, so it is validated by its algebra, by `link()` on single draws and
    against one pooled Gibbs fit of all periods (item 19), the check the paper itself uses.
12. **Input.** `results`: a mapping from period label to `GibbsResult`, in time order. Every
    result is a one-factor, one-group 2PL of `gibbs_logistic_2pl` or `gibbs_probit_2pl`
    (`settings["model"] == "2pl"`, no `factor_names`, no `group_names`), all with the same link
    function; anything else raises `SpecificationError` (item 18). `reference=` names the reference
    period (default: the first). Items are matched by name (`item_names`). The anchors of period
    $m$ are the items it shares with the reference, or the intersection with `anchors=` (one set
    of names for all periods). An item that two non-reference periods share but the reference does
    not is linked through each period's own link and combined like any other. A period with fewer
    than 2 anchors left after screening (item 15) raises `IdentificationError`; linking through an
    intermediate period is open (item 18).
13. **Which draws are linked, onto what (decision).**
    - *Target: the reference's posterior means, not paired draws.* The link of each draw of period
      $m$ has as its target the posterior means $(\bar a_j,\bar d_j)$ of the anchors in the
      reference period (over all its chains and draws). The reference's scale is fixed by
      $\theta\sim N(0,1)$ in every draw, so a reference *draw* as the target would only add the
      noise of the reference's anchor estimates to each link; and it would make period $m$'s
      linked draws depend on the reference data, which item 16 counts again through
      $\Lambda_{\mathrm{ref}}$. The cost of the mean: the link ignores the uncertainty of the
      reference's anchor estimates (of the order of an anchor's posterior variance divided by the
      number of anchors). Paired draws are open (item 18).
    - *Thinning.* `n_link_draws=200` (the paper's number) draws are taken at evenly spaced
      positions $\mathrm{round}(\mathrm{linspace}(0,CT-1,S))$ of the $C$ chains of $T$ draws
      concatenated in order; `None` takes all. Deterministic, so no key. The reference period is not
      linked and its moments use all its draws.
14. **The per-draw link.** For draw $s$ of period $m$, $(A_s,B_s)$ minimises the Haebara criterion
    of item 2 between the reference's mean anchor curves and the draw's anchor curves, one
    direction (curves compared on the reference scale), with the loss of `loss=` (default
    `"pseudo_huber"`, the paper's; `huber_scale=0.03`, `power=`, `smoothing=` as in `link()`, same
    defaults and checks). The stage 1 kernel `solve_linking` is used unchanged, `jax.vmap`ped over
    the $S$ draws (each draw's anchor parameters are its `eta_s`; the target is fixed), with the
    continuation of item 5 (each stage one vmapped call; one compilation per problem shape). The
    start of each draw is its mean–mean constants (as `link()`, computed in JAX). Nodes and weights
    (not given by the paper; **decision**): the default grid of `link()` for a fit with a
    $N(0,1)$ latent distribution, 61 equally spaced nodes on $[-6,6]$ weighted by the standard
    normal density and normalised, because the reference population is $N(0,1)$ by the samplers'
    identification; `nodes=` and `weights=` as in `link()`. For the probit 2PL the curves are
    $\Phi(a\theta+d)$ (a private kernel that the parameter transform of §16.5 accepts). Each draw's
    linked parameters are $a^*=a/A_s$, $d^*=d-aB_s/A_s$ (`transform_kernel_params`), for every
    item of the period, anchors and unique items. Draws whose link did not converge are kept; their
    number is reported per period with a `ConvergenceWarning`.
15. **Anchor screening (before the link, per non-reference period).**
    - *R-hat.* An anchor is not used for period $m$'s link when the rank-normalised split
      $\hat R$ (§43.7) of its $a_j$ or $d_j$ exceeds `rhat_threshold=1.05` in period $m$ or in the
      reference (the paper's rule). It is still combined (item 16); the result reports its
      $\hat R$.
    - *Purification by mean–sigma (Marco, 1977; iterative in the sense of Candell & Drasgow,
      1988).* On the posterior means of the difficulties $b_j=-\bar d_j/\bar a_j$ of the $n$
      anchors left: starting from all of them, the mean–sigma constants of the kept set $K$,
      $A=\mathrm{sd}(b^{\mathrm{ref}}_K)/\mathrm{sd}(b^{(m)}_K)$,
      $B=\overline{b^{\mathrm{ref}}_K}-A\,\overline{b^{(m)}_K}$, give residuals
      $r_j=|A b^{(m)}_j+B-b^{\mathrm{ref}}_j|$ for all $n$; the next $K$ is the $n-\lfloor fn\rfloor$
      anchors with the smallest residuals ($f$ = `purification_fraction=0.1`, the paper's top
      decile), until $K$ does not change or after `purification_iterations=5` iterations.
      **Interpretation (decision):** "drop the top decile" is read as a fixed point of constant size
      $\lfloor fn\rfloor$ excluded, not as a further decile removed in every iteration (which would
      remove 41% of the anchors after 5 iterations whether or not any drifted). With fewer than 10
      anchors nothing is purged. `purification_fraction=0` turns it off. Purged anchors are still
      combined.
16. **Gaussian summaries (decision: $(a,d)$ jointly).** For item $j$ in period $m$ the linked
    draws give $\mu_{mj}$ (their mean) and $\Sigma_{mj}$ (their sample covariance, $S-1$
    denominator), $\Lambda_{mj}=\Sigma_{mj}^{-1}$, in the slope–intercept pair $(a_j,d_j)$, the
    $2\times2$ block jointly. Why this parameterisation: (i) the samplers' item prior is Gaussian in
    $(a,d)$ (truncation to $a>0$ aside), so dividing it out (item 17) is exact here and not in
    $(\log a,d)$ or $(a,b)$; (ii) for given $(A,B)$ the link is linear in $(a,d)$, so a Gaussian
    posterior stays Gaussian after the link; (iii) the pair is jointly needed because the posterior
    correlation of $a_j$ and $d_j$ is large for items far from the population mean, and the link
    adds to it ($d^*=d-aB/A$). The cost is the skewness of $a_j$'s posterior in small samples,
    which a Gaussian in $(a,d)$ does not describe; $(\log a,d)$ with a matching prior
    approximation is open (item 18).
17. **Combination with each prior counted once.** Period $m$'s prior is
    $N(\mathbf m_m,\Omega_m^{-1})$ with $\mathbf m_m=(\mu_a,\mu_d)$,
    $\Omega_m=\mathrm{diag}(\sigma_a^{-2},\sigma_d^{-2})$ (its `GibbsPriors`), on period $m$'s
    scale. After the link it is the image under $(a,d)\mapsto T_m(a,d)$,
    $T_m=\begin{pmatrix}1/\bar A_m&0\\-\bar B_m/\bar A_m&1\end{pmatrix}$, with $(\bar A_m,\bar B_m)$
    the mean of the per-draw links: $\tilde{\mathbf m}_m=T_m\mathbf m_m$,
    $\tilde\Omega_m=T_m^{-\top}\Omega_mT_m^{-1}$ (the reference's prior is untransformed). The
    consensus prior $N(\mathbf m^*,\Omega^{*-1})$ is the reference period's prior. For item $j$
    with the set $P_j$ of periods that have it:
    $$\Lambda_{cj}=\sum_{m\in P_j}\Lambda_{mj}-\sum_{m\in P_j}\tilde\Omega_m+\Omega^*,\quad
    \mathbf b_{cj}=\sum_{m\in P_j}\Lambda_{mj}\mu_{mj}-\sum_{m\in P_j}\tilde\Omega_m
    \tilde{\mathbf m}_m+\Omega^*\mathbf m^*,\quad\mu_{cj}=\Lambda_{cj}^{-1}\mathbf b_{cj}$$
    (Jewsbury et al., 2026; the Bayesian committee machine of Tresp, 2000). With $A=1$, $B=0$ and
    one prior $\Omega$ for all periods this is $\Lambda_c=\sum_m\Lambda_m-(|P_j|-1)\Omega$.
    **Decision: transform each period's prior by its link.** The prior a linked posterior carries
    is its period's prior seen on the reference scale; dividing out the untransformed prior would
    be wrong by an amount that grows with $|A-1|$ and $|B|$. The mean link is used for the
    transform because the prior's precision is small next to the posterior's, so the variation of
    $(A_s,B_s)$ over draws changes $\tilde\Omega_m$ by a second-order amount; the truncation
    $a>0$ is a common indicator and drops out of the product. An item of one period only gets that
    period's posterior with its prior replaced by the consensus prior (for a reference-only item
    exactly its own posterior). **Non-positive-definite $\Lambda_{cj}$** (smallest eigenvalue
    $\le0$ or not finite; it happens when Monte Carlo error makes a weakly informed period's
    $\Lambda_{mj}$ smaller than its prior): the item is flagged and falls back to the consensus
    prior, as in the paper. The core is the pure function
    `flexpyirt.experimental._consensus.combine_gaussian(means, precisions, prior_means,
    prior_precisions, consensus_mean, consensus_precision, present)` over $P$-dimensional
    parameters with per-period, per-item priors, which stage 3 reuses with a hierarchical
    $\Omega^*$.
18. **Result and coverage.** `ConsensusResult` (frozen dataclass): `item_names`, `period_names`,
    `reference`; `mean` $(J,2)$, `cov` and `precision` $(J,2,2)$ in $(a,d)$; `fallback` $(J,)$;
    `present` $(M,J)$; `period_mean` $(M,J,2)$ and `period_cov` $(M,J,2,2)$ (NaN where absent);
    `links` (period → $(S,2)$ array of $(A_s,B_s)$; not for the reference), `link_converged`
    (period → $(S,)$), `linked_draws` (period → $(S,J_m,2)$), `anchors` (period → names used in the
    link), `screening` (a DataFrame per period and candidate anchor: $\hat R$ of $a$ and $d$, the
    purification residual and the reason an anchor was dropped), `settings`. `summary()` gives
    `mean`, `sd`, `q2.5`, `q97.5` (Gaussian) per (`parameter` $\in\{a,d\}$, `item`), `n_periods`
    and `fallback`. Not written to JSON. **Covered:** the logistic and probit 2PL, one factor, one
    group. **Open:** Rasch (its slopes are fixed at 1, so a link with $A\ne1$ leaves the model),
    3PL (the Beta prior of $g$ is not Gaussian) and the graded model (ordered thresholds), several
    factors, multiple-group results, linking through an intermediate period, paired-draw links,
    $(\log a,d)$ moments, anchor weights, the uncertainty of the link in the prior transform, the
    understated posterior SDs of the anchors (item 20). Fits with `item_covariates=` are rejected:
    their prior is hierarchical, and their consensus is stage 3's `consensus_population` (§49; #331).
19. **Validation (V102).** `tests/test_consensus.py`; the simulations are marked slow.
    - (a) *Algebra.* `combine_gaussian` against a NumPy loop over items and periods (absent
      periods, per-item priors, $P=1,2,3$), the reduction to $\sum\Lambda_m-(M-1)\Omega$, the
      fallback, and exactness on a conjugate linear–Gaussian model where the product of the
      per-period posteriors divided by the prior is the full-data posterior.
    - (b) *Per-draw link.* The vmapped links of single draws against `link(..., method="haebara",
      loss=...)` on fits whose parameters are fixed at those draws (`_make_fixed_fit`), for the
      squared and the pseudo-Huber loss, to $10^{-8}$; the probit criterion against NumPy; the
      screening on constructed posterior means.
    - (c) *Pooled fit.* Three periods simulated from one 2PL bank on a common scale (12 anchors in
      every period, 6 unique items per period, 1,000 persons per period, populations $N(0,1)$,
      $N(0.4,1.2^2)$, $N(-0.3,0.8^2)$, so the true links are $(1.2,0.4)$ and $(0.8,-0.3)$), each
      fitted with `gibbs_logistic_2pl` (4 chains, 1,000 warm-up sweeps, 500 draws); the consensus
      against one multiple-group `gibbs_logistic_2pl` of the stacked data (unadministered items
      missing, the reference period the reference group). `studies/consensus_calibration.py`.
      Result: item 20.
    - (d) *Drift.* The same design with 3 of the 12 anchors of period 2 shifted by $+1,-1,+1$ in
      difficulty: the links of period 2 and the error of the consensus for its unique items
      against the generating values, pseudo-Huber with screening against the squared loss without
      purification. Result: item 20.
20. **Results (2026-12-16, 500 warm-up sweeps, 4 chains).** Every per-period fit converged
    (largest $\hat R$ 1.015).
    - (c) The pooled multiple-group fit converged with all 4 chains (largest $\hat R$ 1.010).
      Before #329 it did not, even with 3,000 warm-up sweeps (largest $\hat R$ 1.55), and
      per-period fits with 300 warm-up sweeps sometimes failed the same way. That was not a
      second posterior mode: in one chain a few items were frozen at their starting values,
      because the item step's normal (Laplace) proposal has lighter tails than the logistic
      posterior far from its peak, so every proposal was rejected (§43). #329 made the proposal a
      normal–$t_4$ mixture, and the study now uses 500 warm-up sweeps.
      `consensus_calibration()` still reports the $\hat R$ of every item. With the pseudo-Huber loss:

      | | $|\Delta\text{mean}|/\text{SD}_{\text{pooled}}$, median (max) | $\text{SD}/\text{SD}_{\text{pooled}}$, median (range) |
      |---|---|---|
      | $a$, anchors | 0.17 (0.26) | 0.85 (0.80–0.93) |
      | $a$, unique | 0.07 (0.34) | 0.97 (0.84–1.15) |
      | $d$, anchors | 0.07 (0.23) | 0.74 (0.63–0.89) |
      | $d$, unique | 0.04 (0.27) | 0.93 (0.78–1.01) |

      Mean links $(1.222,0.454)$ and $(0.772,-0.243)$; no fallback. RMSE against the generating
      values (2026-12-15 run, 3 chains of the pooled fit): consensus $0.095$ ($a$) and $0.101$
      ($d$), pooled $0.096$ and $0.096$. The squared loss gives the same within 0.15 SD (anchors'
      $a$: median 0.28, max 0.43). So the consensus
      means agree with the pooled fit to well within a posterior SD and recover the items as well
      as it does, and the SDs of the unique items agree. **The anchors' SDs are 15–25% too
      small.** Two causes, both of the method as specified: each draw's link is fitted to that
      draw's anchors, so it absorbs their common shift and scale and the linked anchor draws vary
      less than the anchors' posterior on the reference scale; and the link's target is the
      reference's mean (item 13), so the reference's anchor uncertainty does not enter the link.
      The pooled fit instead carries the uncertainty of the focal groups' means and SDs into
      every anchor. A correction (for instance adding the spread of the links to the anchors'
      covariance, or paired-draw links) is open (item 18). Not a nightly test: it takes about
      15 minutes.
    - (d) 3 replications (seeds 101–103):

      | variant | mean link of period 2 (true $(1.2,0.4)$) | RMSE of the unique items $a$ / $d$ | RMSE of the stable anchors $a$ / $d$ |
      |---|---|---|---|
      | pseudo-Huber, screened | $(1.146,0.439)$ | 0.145 / 0.160 | 0.079 / 0.092 |
      | pseudo-Huber, no purification | $(1.129,0.426)$ | 0.160 / 0.147 | 0.082 / 0.092 |
      | squared, no purification | $(1.033,0.338)$ | 0.264 / 0.114 | 0.120 / 0.079 |

      The robust link removes most of the scale error that the drifting anchors put into $A$
      (error 0.05 against 0.17), which halves the error of the unique items' slopes. The
      intercepts do not improve: $d^*=d-aB/A$ depends on $B/A$, and the squared link's errors in
      $A$ and $B$ happen to cancel there ($B/A=0.328$ against the true 0.333; pseudo-Huber 0.383).
      The mean–sigma purification of 12 anchors excludes $\lfloor1.2\rfloor=1$ anchor, so with 3
      drifted ones it cannot remove them all and adds little here; with these sizes the robust
      loss does the work. The nightly test is
      replication 1: the error of $A$ below 0.1 and below the squared loss's, and the unique
      items' slope RMSE below the squared loss's.

## 48. Precision-weighted linking (#315)

`link(source, target, method="precision_weighted")` estimates the linking constants from the
common items one item at a time and averages the item estimates with weights equal to their
precisions (van der Linden & Barrett, 2016, Eqs. 44, 45, 61, 62; Barrett & van der Linden, 2019).
The text of the 2019 paper was not available when this was written (2026-12-15). The estimator
and the example below are from the 2016 paper, which is open access. The 2019 paper derives the
asymptotic standard errors and compares them with those of the other methods. Its abstract
(Crossref) describes the same estimator.

1. **Estimator.** With $\theta^*=A\theta+B$ from the source scale to the target scale, a
   common item $j$ has $a^*_j=a_j/A$ and $b^*_j=Ab_j+B$, so each item identifies both constants:
   $$\hat u_j=\frac{\hat a^{\mathrm{src}}_j}{\hat a^{\mathrm{tgt}}_j},\qquad
   \hat v_j=\hat b^{\mathrm{tgt}}_j-\hat u_j\hat b^{\mathrm{src}}_j
   =\frac{\hat d^{\mathrm{src}}_j-\hat d^{\mathrm{tgt}}_j}{\hat a^{\mathrm{tgt}}_j}$$
   (the second form is in the slope–intercept parameters, $b=-d/a$). The constants are the
   precision-weighted means
   $$\hat A=\frac{\sum_jw^u_j\hat u_j}{\sum_jw^u_j},\quad
   \hat B=\frac{\sum_jw^v_j\hat v_j}{\sum_jw^v_j},\qquad
   w^u_j=\hat\sigma_{u_j}^{-2},\ w^v_j=\hat\sigma_{v_j}^{-2}.$$
   $\hat v_j$ uses the item's own $\hat u_j$, not $\hat A$: this reproduces the paper's Table 3
   from its Table 1 (largest difference 5e-4, the rounding of Table 1).
2. **Item standard errors.** $\hat\sigma^2_{u_j}$ and $\hat\sigma^2_{v_j}$ come from the
   first-order delta method: $g_j^\top V g_j$ with $g_j=\partial(\hat u_j,\hat v_j)/\partial
   (\boldsymbol\eta_s,\boldsymbol\eta_t)$ by automatic differentiation and $V$ the covariance of
   the two fits' common-item free parameters. For independent fits $V$ is block-diagonal (as in
   §16.5). When one multiple-group fit is passed as both `source` and `target`, the cross block
   enters, and so do shared `free_id`s. With the paper's Table 2 covariances this gives Table 3's
   $\hat\sigma_{u_j}$ within 3% and $\hat\sigma_{v_j}$ within 11%. The differences come from the
   three printed decimals of Table 2: a variance of $b$ printed as 0.001 can be anything from
   0.0005 to 0.0015.
3. **Standard errors of the constants.** The paper's
   $\hat\sigma_A=(\sum_jw^u_j)^{-1/2}$ (Eq. 62) treats the item estimates as independent. Within
   one calibration they are not: the items share the identification of the scale. The library
   therefore reports the delta method over all common-item parameters:
   $$J=\frac{\partial(\hat A,\hat B)}{\partial\boldsymbol\eta}
   =\begin{pmatrix}\sum_jw^u_jg^u_j/\sum_jw^u_j\\ \sum_jw^v_jg^v_j/\sum_jw^v_j\end{pmatrix},
   \qquad \operatorname{Cov}(\hat A,\hat B)=JVJ^\top,$$
   with the weights held fixed at their estimates. Holding them fixed is exact to first order.
   The derivative of $\hat A$ with respect to $w^u_j$ is $(\hat u_j-\hat A)/\sum_kw^u_k$, which is
   $O_p(N^{-1/2})$ because every $\hat u_j$ estimates the same $A$. The sampling error of the
   weights therefore enters only at second order. When $V$ is block-diagonal over items, this
   covariance reduces to Eq. 62. The sensitivities are stored as for the other methods, so
   `inverse()`, `link_chain()` and the standard errors of `irt_equate()` work unchanged.
4. **Scope.**
   - Unidimensional fits.
   - Every common item must be dichotomous (`TwoPL`, `ThreePL`, `FourPL`, `Rasch`), graded
     (`GRM`) or generalized partial credit (`GPCM`, `PCM`); see item 8. Nominal items and other
     kernels raise `SpecificationError`.
   - Both fits need `vcov` whenever a common item has a free parameter, because the weights
     depend on it. Otherwise the call raises `SpecificationError`.
   - Items whose $\hat u_j$ has zero variance (slopes fixed in both fits, as in a Rasch model with
     fixed unit slopes):
     - If every common item is like this and the $\hat u_j$ agree, they get equal weights. Then
       $\hat A$ is that common value, with a standard error of 0.
     - If only some items are like this, or the fixed ratios disagree, the call raises
       `SpecificationError`. A zero variance would be an infinite weight.
     - The same rule applies to $v$.
   - $\hat A\le0$ raises `SpecificationError`. Slopes of opposite sign in the two fits mean
     reflected scales.
   - `symmetric=True`, `nodes=` and `weights=` are rejected. The estimator compares no curves.
     It is also not symmetric: the mean of $1/\hat u_j$ is not $1/\hat A$.
5. **Result.**
   - `LinkResult.method == "precision_weighted"`, `criterion` and `grad_norm` are NaN, `n_iter`
     is 0 and `converged` is `True` (as for the moment methods of `link_multiple`).
   - New field `item_constants`, for this method only (`None` otherwise): one row per location
     estimate $\hat v_{jk}$ (item 8), with `item`, `location` ($k$, 1 for a dichotomous item),
     `u`, `u_se`, `v`, `v_se` and the normalised weights `u_weight` and `v_weight`. A
     dichotomous item has one row. The `u` columns describe the item and repeat on each of its
     rows; `v_weight` sums to 1 over all rows, `u_weight` over the items (one row per item). The
     item precisions add up, so the table shows how much each anchor contributes. This was the
     point of the 2019 paper for linking design.
   - `inverse()` sets `item_constants` to `None`, because the table belongs to the original
     direction.
   - `LinkResult` is not written to JSON, so no `schema_version` changes.
6. **Validation (V99).**
   - (a) The paper's example (Tables 1–4) as unit tests, within the rounding of the tables.
   - (b) `validation/r/v99_pw_linking_reference.R` computes $\hat u_j$, $\hat v_j$, their
     analytic delta-method SEs, $(\hat A,\hat B)$ and both standard errors in base R: the full
     $JVJ^\top$ and the independent Eq. 62. The inputs are mirt's estimates and Oakes covariance
     blocks of V20a (2PL), V20d (3PL), V20b (GRM), V20c (GPCM) and V20f (2PL + GPCM).
     flexpyirt's JAX core is compared on the same inputs. For the polytomous cases the script
     also forms the within-item weights $\hat\Sigma_j^{-1}\mathbf 1$ of item 8 by `solve()`.
   - (c) End to end: both forms calibrated in flexpyirt.
   - mirt has no linking. The R script calls no mirt function; it reads `v20_linking.json` and
     copies that file's `mirt_version` and `mirt_sha`.
7. **Not done.** Nominal and multidimensional items, `link_multiple()` and
   `screen_common_items()`: `screen_common_items()` still takes the two criterion methods only.
8. **Polytomous items (graded and generalized partial credit).** Neither paper treats them: the
   2016 paper and the 2019 paper (by its abstract) derive the estimator for the dichotomous
   logistic models. The extension keeps their principle, one estimate of each constant per
   parameter that carries the scale, combined by inverse covariance.
   - **Item constants.** An item has one slope, so one $\hat u_j=\hat a^{\mathrm{src}}_j/
     \hat a^{\mathrm{tgt}}_j$ as before. Each of its $K_j-1$ location parameters transforms as
     $b^*=Ab+B$ and gives one estimate of $B$:
     - GRM, category boundaries $b_{jk}=-d_{jk}/a_j$ (the transformation $d^*_k=d_k-a^*B$ of
       §16.5): $\hat v_{jk}=(\hat d^{\mathrm{src}}_{jk}-\hat d^{\mathrm{tgt}}_{jk})/
       \hat a^{\mathrm{tgt}}_j$.
     - GPCM, step difficulties $b_{jk}=-(d_{jk}-d_{j,k-1})/a_j$ with $d_{j0}=0$ (the cumulative
       intercepts transform as $d^*_k=d_k-k\,a^*B$): $\hat v_{jk}=(\Delta\hat d^{\mathrm{src}}_{jk}
       -\Delta\hat d^{\mathrm{tgt}}_{jk})/\hat a^{\mathrm{tgt}}_j$, $\Delta d_k=d_k-d_{k-1}$.
       The cumulative form $(\hat d^{\mathrm{src}}_{jk}-\hat d^{\mathrm{tgt}}_{jk})/
       (k\hat a^{\mathrm{tgt}}_j)$ is the mean of the first $k$ step estimates, so it would
       count the early steps several times; the step form uses each parameter once.
     - A dichotomous item is the case $K_j=2$, with the formulas of item 1.
   - **Weights within an item.** The $\hat v_{jk}$ of one item share $\hat a^{\mathrm{tgt}}_j$
     and, in the GRM, are positively correlated (0.2–0.7 in V20b). Weighting each by its own
     $\hat\sigma^{-2}_{v_{jk}}$ would count an item with many correlated thresholds as several
     independent anchors. The library uses the generalized least squares mean with a
     block-diagonal covariance, one block $\hat\Sigma_j=\operatorname{Cov}(\hat{\mathbf v}_j)$
     per item:
     $$\hat B=\frac{\sum_j\mathbf w_j^\top\hat{\mathbf v}_j}{\sum_j\mathbf 1^\top\mathbf w_j},
     \qquad \mathbf w_j=\hat\Sigma_j^{-1}\mathbf 1.$$
     Item $j$ then contributes $\mathbf 1^\top\hat\Sigma_j^{-1}\mathbf 1$, the precision of
     its own best linear estimate of $B$, whatever its number of categories. For $K_j=2$,
     $\mathbf w_j=\hat\sigma^{-2}_{v_j}$ and the estimator is the paper's. Within an item a
     weight can be negative when the locations are strongly correlated; the item's total weight
     is positive because $\hat\Sigma_j$ is positive definite. In V99 no weight is negative: the
     GPCM step estimates are nearly uncorrelated ($-0.33$ to $0.20$ in V20c), the GRM
     boundaries moderately ($0.2$ to $0.7$ in V20b). The block structure, not the full covariance over
     items, matches the paper's choice: items are weighted as if independent, and the full
     covariance enters only the standard errors (item 3).
   - **Standard errors.** Item 3 unchanged: $J$ is the weighted mean of the gradients with the
     weights $\mathbf w_j$ held fixed, $\operatorname{Cov}(\hat A,\hat B)=JVJ^\top$. Holding
     them fixed is still exact to first order, because $\partial\hat B/\partial\mathbf w_j=
     (\hat{\mathbf v}_j-\hat B\mathbf 1)/\sum_k\mathbf 1^\top\mathbf w_k=O_p(N^{-1/2})$.
   - **Zero variances.** The rule of item 4 applies to each $\hat v_{jk}$: all zero and equal
     gives equal weights; a mix of zero and positive, or zero ones that differ, raises
     `SpecificationError`. A block $\hat\Sigma_j$ that is not positive definite though its
     diagonal is positive (an equality constraint across an item's intercepts) also raises
     `SpecificationError`.
   - **JAX core.** Items with different $K_j$ are padded to $L=\max_jK_j-1$ location columns
     and masked (§5): the item constants are $(J,1+L)$, $u$ in column 0, padding 0 with zero
     derivatives and zero weight. The weights come from the shell, as before, because they
     involve the checks above.

## 49. Hierarchical item priors with item covariates, and their consensus across periods (experimental)

1. **Scope (decision, 2026-12-15).** Stage 3 of the consensus calibration of Jewsbury, Nydick,
   Liao & Chen (2026, arXiv:2609.13590; §47.1). Their periods are calibrated by SPICE
   (arXiv:2605.21782), a Bayesian explanatory IRT model in which the item parameters have a
   population $\boldsymbol\xi_j\sim N(\mathbf X_j\boldsymbol\beta,\boldsymbol\Sigma)$ with item
   covariates $\mathbf X_j$, and they combine the periods' population parameters before the item
   summaries. Two parts, both in `flexpyirt.experimental`:
   - (a) the hierarchical prior in the 2PL Gibbs samplers, `gibbs_probit_2pl(...,
     item_covariates=)` and `gibbs_logistic_2pl(..., item_covariates=)` (items 2–6);
   - (b)–(d) NumPy functions on posterior draws: the link of the population parameters, their
     combination across periods and the Gaussian combination of the items with the period
     priors counted once (`flexpyirt.experimental.population`, items 7–10).
   It is the Bayesian counterpart of the item designs of §39 with a residual item effect, which
   §39.1 leaves out. Unlike §39 it does not extend `fit()`; the design matrix is the same kind of
   object (one row per item, one column per feature).
2. **Model (decision).** One factor, one group, binary items:
   $P(y_{ij}=1\mid\theta_i)=F\big(a_j(\theta_i-b_j)\big)$, $F=\Phi$ or the logistic function,
   $\theta_i\sim N(0,1)$, and

   $$\boldsymbol\xi_j=(\log a_j,\ b_j)^\top\sim N_2\big(\mathbf B^\top\mathbf x_j,\ \boldsymbol\Sigma\big),\qquad
   \operatorname{vec}\mathbf B\sim N(\mathbf 0,\tau^{-1}\mathbf I_{2p}),\qquad
   \boldsymbol\Sigma\sim\mathcal{IW}(\nu_0,\boldsymbol\Psi_0),$$

   with $\mathbf x_j\in\mathbb R^p$ the item's covariates (row $j$ of $\mathbf X$, $J\times p$) and
   $\mathbf B$ ($p\times2$) the coefficients, column 1 for $\log a$ and column 2 for $b$. The
   samplers still report $a_j$ and the intercept $d_j=-a_jb_j$, so every downstream use of
   `GibbsResult.a` and `.d` is unchanged. Why these coordinates:
   - *$\log a$, not $a$.* A normal prior on $a_j$ needs the truncation $a_j>0$ to remove the
     reflection (§43.3), and the truncation's normalising constant $P(a_j>0\mid\mathbf B,
     \boldsymbol\Sigma)$ depends on the hyperparameters, so the updates of $\mathbf B$ and
     $\boldsymbol\Sigma$ would not be conjugate. On $\log a$ they are exact draws (item 4).
   - *$b$, not $d$.* Under a link $\theta^*=A\theta+B$ the slope–difficulty coordinates move
     affinely, $\log a^*=\log a-\log A$, $b^*=Ab+B$, whereas $d^*=d-aB/A$ is not linear in
     $(\log a,d)$. Only in $(\log a,b)$ does a normal population stay normal under a link, with
     closed forms for the linked $\mathbf B$ and $\boldsymbol\Sigma$ (item 7). Explanatory item
     models also put the covariates on difficulty (Fischer, 1973; De Boeck & Wilson, 2004).
   - *One design for both coordinates.* The same $\mathbf x_j$ enters both columns of
     $\mathbf B$; a coefficient that should be absent is shrunk by the prior, not fixed. Separate
     designs per coordinate are left open (item 12).
   - *Intercept.* `intercept=True` (default) prepends a column of ones named `"(intercept)"`;
     $\mathbf X$ must have full column rank (`IdentificationError`). The link of item 7 needs a
     constant in the column space of $\mathbf X$, which the intercept guarantees.
   - *Priors.* $\tau$ is the same precision for every coefficient, as in the paper, so the user
     should centre and scale the covariates. Defaults: $\tau=1/4$ (coefficient SD 2),
     $\nu_0=4$, $\boldsymbol\Psi_0=\operatorname{diag}(0.25,1)$, so that
     $E\boldsymbol\Sigma=\boldsymbol\Psi_0/(\nu_0-3)=\operatorname{diag}(0.5^2,1^2)$ (population
     SD of $\log a$ about 0.5, of $b$ about 1) with a uniform prior on the correlation's sign and
     a heavy right tail on the variances. Inverse-Wishart, not LKJ with separate SDs, because it is
     conjugate (an exact draw instead of another Metropolis step) and because the consensus
     subtracts priors in closed form (item 9); its known drawback, the coupling of variances and
     correlation (Gelman, 2006), matters least for a $2\times2$ matrix with $J$ in the tens or
     more.
   - *`GibbsPriors` fields:* `coefficient_sd` ($\tau^{-1/2}$, 2.0), `covariance_df` ($\nu_0$, 4.0,
     must exceed 1), `covariance_scale_log_slope` and `covariance_scale_difficulty` (the diagonal
     of $\boldsymbol\Psi_0$, 0.25 and 1.0). The slope and intercept priors are not used with
     `item_covariates=`.
3. **Scope limits.** `item_covariates=` with `group=`, `factors=` or `item_step` other than
   `"collapsed"` raises `SpecificationError`: the augmented item draw is conjugate in $(a,d)$,
   not in $(\log a,b)$, and the HMC step (§43.5) runs on $(\log a,d)$; both could be adapted
   (item 12). The covariates are a DataFrame indexed by item (rows matched to the response columns
   by name; every item needs a row, finite values) or an array with one row per item.
4. **One sweep** (`_gibbs_hierarchical.sweep`). State $(\boldsymbol\theta,\mathbf u,\mathbf b,
   \mathbf B,\boldsymbol\Sigma)$ with $u_j=\log a_j$.
   1. The augmentation and $\boldsymbol\theta$ as in §43.4 / §43.10, with $a_j=e^{u_j}$,
      $d_j=-a_jb_j$ (the existing kernels).
   2. *Items, collapsed* (§43.5): an independence Metropolis step per item on
      $\ell_j(u,b)=\sum_im_{ij}\log F\big(s_{ij}e^u(\theta_i-b)\big)-\tfrac12\mathbf r_j^\top
      \boldsymbol\Omega\mathbf r_j$, $\mathbf r_j=\boldsymbol\xi_j-\mathbf B^\top\mathbf x_j$,
      $\boldsymbol\Omega=\boldsymbol\Sigma^{-1}$. $\ell_j$ is not concave in $(u,b)$, so the
      Newton steps use the Gauss–Newton curvature
      $\mathbf H_j=\sum_im_{ij}c_{ij}\mathbf g_{ij}\mathbf g_{ij}^\top-\boldsymbol\Omega$,
      $\mathbf g_{ij}=\partial\eta_{ij}/\partial(u,b)=(a_j(\theta_i-b_j),\,-a_j)$, $c_{ij}\le0$
      the second derivative of $\log F$ in $\eta$ (§43.10), which is negative definite. 8 steps
      of length at most 1 from the prior mean $\mathbf B^\top\mathbf x_j$ (never from the current
      value, so the proposal depends on $\boldsymbol\theta,\mathbf y,\mathbf B,\boldsymbol\Sigma$
      only). Whether $\mathbf H_j$ is the exact Hessian does not affect validity, only the
      acceptance rate. **The proposal is the defensive mixture** $0.9\,N(\hat{\boldsymbol\xi}_j,
      \mathbf C_j)+0.1\,t_4(\hat{\boldsymbol\xi}_j,\mathbf C_j)$, $\mathbf C_j=(-\mathbf H_j)^{-1}$
      (Hesterberg, 1995; the proposal of §43.19). *Found while validating (2026-12-15):* with the
      Gaussian proposal alone, one of four chains of a probit fit ($N=2000$, $J=40$) kept three
      items for the whole run at points about 10 posterior SDs from the other chains (largest
      $\hat R$ 1.55, smallest bulk ESS 7). An independence sampler is stuck wherever the target
      has more mass than the proposal's tail; in $(\log a,b)$ the conditional is far from
      Gaussian away from the mode (the data fix $(a,d)$, and $b=-d/a$ bends), and a point reached
      during warm-up became such a trap. With the mixture the same run has $\hat R\le1.02$ and
      bulk ESS $\ge306$ of 1,600 draws, acceptance 0.95 (0.95 without it on the chains that were
      not stuck), so the mixture is always on (`Moves.defensive_items`, a test switch).
   3. *Coefficients*: with $\boldsymbol\Xi$ the $J\times2$ matrix of the $\boldsymbol\xi_j$,
      $\operatorname{vec}\mathbf B\mid\cdot\sim N(\mathbf P^{-1}\operatorname{vec}(\mathbf X^\top
      \boldsymbol\Xi\boldsymbol\Omega),\ \mathbf P^{-1})$,
      $\mathbf P=\boldsymbol\Omega\otimes\mathbf X^\top\mathbf X+\tau\mathbf I_{2p}$
      (multivariate regression with a normal prior).
   4. *Covariance*: $\boldsymbol\Sigma\mid\cdot\sim\mathcal{IW}\big(\nu_0+J,\ \boldsymbol\Psi_0+
      \sum_j\mathbf r_j\mathbf r_j^\top\big)$, drawn as the inverse of a Wishart draw of
      $\boldsymbol\Omega$ by the Bartlett decomposition (diagonal $\sqrt{\chi^2_{\nu-k+1}}$,
      $k=1,2$, below it standard normals).
   5. *Group moves* (§43.5), conditional on $(\mathbf B,\boldsymbol\Sigma)$. In $(\log a,b)$ the
      transformations $T_{\mu,s}:\theta\mapsto(\theta-\mu)/s$, $u\mapsto u+\log s$,
      $b\mapsto(b-\mu)/s$ are exactly the links of item 7, which keep every $a_j(\theta_i-b_j)$.
      - *Location* ($s=1$, Jacobian 1): $\pi(\mu)\propto\prod_i\phi(\theta_i-\mu)
        \prod_jN\big(\boldsymbol\xi_j-\mu\mathbf e_2;\mathbf B^\top\mathbf x_j,\boldsymbol\Sigma
        \big)$ is normal with precision $N+J\Omega_{22}$ and mean
        $\big(\sum_i\theta_i+\sum_j\boldsymbol\Omega_{2\cdot}\mathbf r_j\big)/\text{precision}$.
      - *Scale* ($\mu=0$): in the coordinates $(\boldsymbol\theta,\mathbf u,\mathbf b)$ the
        Jacobian is $s^{-N-J}$ and the Haar measure $ds/s$, so
        $\pi(s)\propto s^{-N-J-1}e^{-S/(2s^2)}\prod_jN\big((u_j+\log s,b_j/s);\mathbf B^\top
        \mathbf x_j,\boldsymbol\Sigma\big)$, $S=\sum_i\theta_i^2$. Proposal
        $s^{-2}\sim\mathrm{Gamma}\big((N+J)/2,S/2\big)$, accepted with the ratio of the item
        prior. (In $(\boldsymbol\theta,\mathbf a,\mathbf d)$ this is the move of §43.5: the
        $1/a_j$ of the log-normal density cancels the $s^J$ there.) No condition $N>J$.
      - *Why conditional.* Letting $\mathbf B$ and $\boldsymbol\Sigma$ move with the
        transformation (the intercept column of $\mathbf B$ shifts, $\boldsymbol\Sigma\mapsto
        \mathbf D\boldsymbol\Sigma\mathbf D$) would make the item prior invariant and free the
        location move completely, at the price of the hyperpriors' terms in the move. The
        conditional moves are simpler and their precision $N+J\Omega_{22}$ is dominated by $N$
        when $N\gg J/\Sigma_{22}$; the measured ESS of $\mathbf B$ (item 6) decides whether the
        extended moves are needed (item 12).
   The order is augmentation, $\boldsymbol\theta$, items, $\mathbf B$, $\boldsymbol\Sigma$,
   location, scale. Starting values: $b_j=-d_j^{(0)}$ from the proportions (§43.6), $u_j$
   jittered around 0, $\mathbf B$ by least squares of $\boldsymbol\Xi^{(0)}$ on $\mathbf X$,
   $\boldsymbol\Sigma=\boldsymbol\Psi_0/\max(\nu_0-3,1)$.
5. **Result.** `GibbsResult` gains `covariate_names` (tuple), `covariates` (the $\mathbf X$
   used, items × covariates), `coefficients` (chains, draws,
   $p$, 2; the last axis `("log_a", "b")`) and `item_covariance` (chains, draws, 2, 2), all
   `None` without `item_covariates=`; `settings["item_covariates"]` is `True`. `summary()` adds
   `("coef_log_a", feature)`, `("coef_b", feature)`, `("item_sd", "log_a")`,
   `("item_sd", "b")` and `("item_cor", "log_a~b")`. `to_inference_data()` adds `coefficients`
   (`covariate`, `item_parameter`) and `item_covariance` (`item_parameter`,
   `item_parameter_other`).
6. **Validation of (a) (V101 a–c).**
   - (a) *Joint-distribution test* (Geweke, 2004; §43.9) of the sweep, probit and logit, with and
     without the moves: the first and second moments of $u_1=\log a_1$, $b_1$, $\theta_1$, $B_{11}$,
     $B_{12}$, $\Sigma_{11}$, $\Sigma_{22}$ and $\Sigma_{12}$ against the prior within 4 MCSE
     ($\nu_0=10$ in the test, so that the second moments of $\boldsymbol\Sigma$ exist). A broken
     scale move (shape offset) must fail it.
   - (b) *External posterior*: NUTS in NumPyro (as V95i) on the same model and priors, 400 persons,
     12 items, two covariates plus the intercept, 5% missing, logistic link; means and SDs of every
     $a_j$, $d_j$, coefficient and of $\Sigma_{11},\Sigma_{22},\Sigma_{12}$ within 4 MCSE of the
     difference, persons within 4.5.
   - (c) *Recovery*: 2,000 persons, 40 items generated from known $\mathbf B$ and
     $\boldsymbol\Sigma$; every coefficient within 3 posterior SDs of its true value, and the
     posterior mean of each SD of $\boldsymbol\Sigma$ within 30% of the true one.
7. **Link of the population parameters (b).** With $\theta^*=A\theta+B$ ($A>0$) and a vector
   $\mathbf c$ with $\mathbf X\mathbf c=\mathbf 1$ ($\mathbf c=\mathbf e_1$ with the intercept):

   $$\mathbf B^*_{\cdot1}=\mathbf B_{\cdot1}-(\log A)\,\mathbf c,\qquad
   \mathbf B^*_{\cdot2}=A\,\mathbf B_{\cdot2}+B\,\mathbf c,\qquad
   \boldsymbol\Sigma^*=\mathbf D\boldsymbol\Sigma\mathbf D,\quad\mathbf D=\operatorname{diag}(1,A),$$

   because $\boldsymbol\xi^*_j=\mathbf D\boldsymbol\xi_j+(-\log A,B)^\top$ and
   $(-\log A,B)^\top=\mathbf B_\Delta^\top\mathbf x_j$ for every item with
   $\mathbf B_\Delta=\mathbf c\,(-\log A,B)$. Exact: the population of the linked items is the
   linked population. `link_population(coefficients, item_covariance, *, scale, shift,
   constant=None)` applies it to draws; `scale` and `shift` are scalars (one link) or arrays
   with one value per draw (the per-draw links of stage 2). The same map, applied to the item
   draws, is `link_items` in $(\log a,b)$.
8. **Combination of the population parameters across periods (c).** Periods $m=1,\dots,M$, each
   fitted with its own data and the prior of item 2 (the same covariate definitions), each linked
   to the reference scale by item 7. This item is the paper's combination
   (`population="periods"`). It counts an item calibrated in several periods once per period
   (item 13), so the default is the items-once population of item 13; $\boldsymbol\Sigma^*$ and
   the item step (item 9) are shared.
   - *Coefficients.* Per period the Gaussian summary $(\mathbf b_m,\mathbf V_m)$ of the linked
     draws of $\operatorname{vec}\mathbf B$ (sample mean and covariance; item 10). Each period's
     posterior is its likelihood times *its own prior transformed to the reference scale*: the
     prior $N(\mathbf 0,\tau^{-1}\mathbf I)$ maps by the affine map of item 7,
     $\operatorname{vec}\mathbf B^*=\mathbf T_m\operatorname{vec}\mathbf B+\mathbf t_m$, to
     $N(\mathbf t_m,\tau^{-1}\mathbf T_m\mathbf T_m^\top)$, precision
     $\mathbf P_m=\tau\mathbf T_m^{-\top}\mathbf T_m^{-1}$. Counting the prior once,

     $$\boldsymbol\Lambda_\beta^*=\sum_m\mathbf V_m^{-1}-\sum_m\mathbf P_m+\mathbf P_*,\qquad
     \boldsymbol\beta^*=\boldsymbol\Lambda_\beta^{*-1}\Big(\sum_m\mathbf V_m^{-1}\mathbf b_m-
     \sum_m\mathbf P_m\mathbf t_m+\mathbf P_*\mathbf t_*\Big),$$

     with the kept prior $(\mathbf t_*,\mathbf P_*)=(\mathbf 0,\tau\mathbf I)$ by default (the
     hyperprior stated on the reference scale). With identity links ($\mathbf T_m=\mathbf I$,
     $\mathbf t_m=\mathbf 0$) this is the paper's
     $\boldsymbol\beta^*=(\sum\mathbf V_m^{-1}-(M-1)\tau\mathbf I)^{-1}\sum\mathbf V_m^{-1}\mathbf b_m$.
     **Decision:** the general form, because the paper's subtracts the prior on the wrong scale
     whenever a period is linked with $A\ne1$ or $B\ne0$; the per-draw links of stage 2 vary, and
     $\mathbf T_m,\mathbf t_m$ use the posterior means of $(A_m,B_m)$ (an approximation, stated).
     **$\tau$ is not a tuning constant:** it is the hyperprior of the period fits
     (`GibbsPriors.coefficient_sd`), read from each period's result, so periods may differ.
   - *Covariance.* $\boldsymbol\Sigma^*$ is the weighted Fréchet mean of the periods'
     $\boldsymbol\Sigma_m$ under the log-Cholesky metric (Lin, 2019): with
     $\boldsymbol\Sigma_m=\mathbf L_m\mathbf L_m^\top$ and weights $w_m=n_m/\sum n_m$ ($n_m$ the
     number of items calibrated in period $m$),
     $\mathbf L^*=\sum_mw_m\lfloor\mathbf L_m\rfloor+\exp\big(\sum_mw_m\log\mathbb D(\mathbf L_m)
     \big)$ (strictly lower part averaged, log diagonal averaged), $\boldsymbol\Sigma^*=\mathbf L^*
     \mathbf L^{*\top}$. It minimises $\sum_mw_md^2(\boldsymbol\Sigma,\boldsymbol\Sigma_m)$ with
     $d^2=\lVert\lfloor\mathbf L_1\rfloor-\lfloor\mathbf L_2\rfloor\rVert_F^2+\lVert\log\mathbb D
     (\mathbf L_1)-\log\mathbb D(\mathbf L_2)\rVert_F^2$ (`log_cholesky_mean`). The per-period
     $\boldsymbol\Sigma_m$ is itself the unweighted log-Cholesky mean of that period's linked
     draws, so one rule serves both levels (decision; the paper does not say how
     $\boldsymbol\Sigma_m$ is estimated). The log-Cholesky mean depends on the order of the
     coordinates (Cholesky is not permutation equivariant); the order is fixed as
     $(\log a,b)$.
   - $\boldsymbol\Omega^*=\boldsymbol\Sigma^{*-1}$ and $\mathbf m^*_j=\mathbf B^{*\top}\mathbf x_j$.
9. **Interface with stage 2 (d).** One function, coordinate-agnostic. Stage 2 has it as the
   private, jitted `experimental._consensus.combine_gaussian` (§47; same algebra, but an item
   whose combined precision is not positive definite falls back to the kept prior, with a flag);
   stage 3 calls it through `population._combine_gaussian`, which broadcasts and validates the
   inputs (absent cells may hold NaN, as stage 2's `period_mean` does; #331):
   `_combine_gaussian(means, precisions, prior_means, prior_precisions, *, prior_mean,
   prior_precision, present=None)` with shapes $(M,J,k)$, $(M,J,k,k)$ (or $(M,k,k)$ shared by the
   items), and the kept prior $(J,k)$ / $(k,k)$; `present` $(M,J)$ marks which items each period
   calibrated. It returns

   $$\boldsymbol\Lambda_{c,j}=\sum_{m\ni j}(\boldsymbol\Lambda_{mj}-\boldsymbol\Omega_{mj})+
   \boldsymbol\Omega_{*j},\qquad
   \boldsymbol\mu_{c,j}=\boldsymbol\Lambda_{c,j}^{-1}\Big(\sum_{m\ni j}(\boldsymbol\Lambda_{mj}
   \boldsymbol\mu_{mj}-\boldsymbol\Omega_{mj}\mathbf m_{mj})+\boldsymbol\Omega_{*j}\mathbf m_{*j}
   \Big),$$

   and raises `SpecificationError` if a $\boldsymbol\Lambda_{c,j}$ is not positive definite
   (possible with Monte Carlo noise or a non-Gaussian posterior). Stage 2's fixed prior is the
   case $\boldsymbol\Omega_{mj}=\boldsymbol\Omega_{*j}=\boldsymbol\Omega$,
   $\mathbf m_{mj}=\mathbf m_{*j}=\mathbf m$: $\boldsymbol\Lambda_c=\sum\boldsymbol\Lambda_m-
   (M-1)\boldsymbol\Omega$. Stage 3 passes $\boldsymbol\Omega_{mj}=\boldsymbol\Sigma_m^{-1}$,
   $\mathbf m_{mj}=\mathbf B_m^\top\mathbf x_j$ (period $m$'s population on the reference scale)
   and $\boldsymbol\Omega_*=\boldsymbol\Omega^*$, $\mathbf m_{*j}=\mathbf m^*_j$. The coefficient
   combination of item 8 is the same function with $J=1$, $k=2p$. `consensus_population(periods,
   *, scales=None, shifts=None, coefficient_sd=None, population="items", n_iter=4000, seed=0)`
   chains items 7–9 and 13 from per-period draws (item and population draws and link constants)
   to $(\boldsymbol\beta^*,\boldsymbol\Sigma^*)$ and the item consensus. The item coordinates must
   be those in which the period prior is Gaussian: $(\log a,b)$ here. Stage 2's fixed independent
   priors are Gaussian in $(a,d)$ only up to the truncation of $a$; that choice is stage 2's.
10. **Choices the paper leaves open (decisions).**
    - *Link of $\mathbf B$, $\boldsymbol\Sigma$:* item 7, exact in $(\log a,b)$.
    - *$\tau$:* the period fits' own hyperprior, transformed by each link (item 8), not tuned.
    - *Moments from draws:* sample mean and covariance (`ddof=1`) of the linked draws, precision
      by inverting the covariance; at least $10k$ draws for a $k$-vector (else
      `SpecificationError`), since an inverse sample covariance from few draws is biased upward
      by the factor $(n-1)/(n-k-2)$ (Wishart). No shrinkage.
    - *Plug-in population per period:* $\mathbf m_{mj}$ from the posterior mean of the linked
      $\mathbf B$ and $\boldsymbol\Omega_m$ from the log-Cholesky mean of the linked
      $\boldsymbol\Sigma$, ignoring their uncertainty, as the paper does.
    - *Weights of the Fréchet mean:* the number of items each period calibrated, as the paper.
    - *Coordinate order:* $(\log a,b)$ for items and for the columns of $\mathbf B$;
      $\operatorname{vec}$ stacks the columns ($\log a$ coefficients first).
    - *Anchor items shared by periods:* each item once in the population (item 13), not the
      paper's per-period combination; the paper's stays available as `population="periods"`.
11. **Validation of (b)–(d) (V101 d–g).**
    - (d) NumPy algebra: `link_population` equals the regression of linked item parameters
      (least squares of $\boldsymbol\Xi^*$ on $\mathbf X$ equals the linked least-squares
      $\mathbf B$; the linked sample covariance equals $\mathbf D\mathbf S\mathbf D$) to
      $10^{-12}$; a link followed by its inverse returns the input.
    - (e) `log_cholesky_mean` against a direct numerical minimisation of the weighted
      log-Cholesky Fréchet functional (to $10^{-8}$), its invariances (one matrix returns
      itself; commuting diagonal matrices give the weighted geometric mean of the diagonals).
    - (f) `combine_gaussian` against the product of Gaussian densities computed directly (exact
      Gaussians: the combination of exact posteriors of a conjugate normal model with known
      variance equals the pooled posterior, to $10^{-12}$), and the fixed-prior case.
    - (g) *Simulation:* one bank, $M=3$ periods that share anchor items, each fitted separately
      with the hierarchical sampler, combined by `consensus_population`, and compared with one
      pooled hierarchical fit of all responses (the pooled fit is the target the consensus
      approximates). The periods are linked to the pooled scale from their persons' posterior
      means (item 13). Recorded: the differences of $\boldsymbol\beta^*$,
      $\boldsymbol\Sigma^*$ and the item means in units of the pooled posterior SDs, and the
      ratios of the posterior SDs; `population="items"` must match the pooled fit, and the
      paper's combination must show its overconfidence with anchors (item 13).
12. **Open.** HMC and augmented item steps with `item_covariates=`; several groups and factors;
    separate designs per coordinate; the extended group moves of item 4.5; the uncertainty of the
    links and of the plug-in population in the consensus; the polytomous and 3PL models; wiring
    `consensus_population` to stage 2's per-draw links (§47); the item step of item 9 subtracts
    the plug-in period population, so its uncertainty and the shrinkage of a shared item towards
    each period's population are not propagated (item 13).
13. **Each item once in the population (found with the simulation of item 11 g).**
    - *The double counting.* Period $m$'s posterior of $\mathbf B$ is informed by the items it
      calibrated. An anchor item calibrated in all $M$ periods informs all $M$ posteriors, and the
      combination of item 8 multiplies them, so the anchor's information about $\mathbf B$ is
      counted $M$ times. The "periods independent given the population" assumption that makes the
      product right holds for disjoint item sets only. Measured (item 11 g; 40 items, 10 anchors
      plus 10 unique per period, 800 persons each, probit): the posterior SDs of the coefficients
      were 0.83–0.95 of the pooled fit's (overconfident), their means up to 0.71 pooled SDs away.
      With disjoint item sets (no anchors, otherwise the same) the combination is right: ratios
      1.02–1.08, means within 0.30 SDs.
    - *The method (`population="items"`, default).* For each item, the prior-free likelihood
      summary in canonical form, accumulated over the periods that calibrated it,
      $\mathbf K_j=\sum_{m\ni j}(\boldsymbol\Lambda_{mj}-\boldsymbol\Omega_m)$,
      $\mathbf h_j=\sum_{m\ni j}(\boldsymbol\Lambda_{mj}\boldsymbol\mu_{mj}-
      \boldsymbol\Omega_m\mathbf m_{mj})$ (the per-period terms of item 9 with the plug-in
      period population), enters the normal–normal hierarchical model
      $\exp(\mathbf h_j^\top\boldsymbol\xi_j-\tfrac12\boldsymbol\xi_j^\top\mathbf K_j
      \boldsymbol\xi_j)$, $\boldsymbol\xi_j\sim N(\mathbf B^\top\mathbf x_j,\boldsymbol\Sigma)$
      with the hyperpriors of item 2 once. `population_from_items` draws $(\boldsymbol\xi,
      \mathbf B,\boldsymbol\Sigma)$ by Gibbs in NumPy (Gaussian $\boldsymbol\xi_j$; $\mathbf B$
      and $\boldsymbol\Sigma$ as in item 4; 4,000 kept draws, a quarter more discarded; seed
      0). $\boldsymbol\beta^*$ and its precision are the mean and the inverse sample covariance
      of the $\operatorname{vec}\mathbf B$ draws, $\boldsymbol\Sigma^*$ the log-Cholesky mean of
      the $\boldsymbol\Sigma$ draws; no weights are needed, since each item enters once.
      The hyperpriors are those of the first period; `coefficient_sd=` overrides $\tau^{-1/2}$.
      It is a second level of the same approximation as item 9 (Gaussian per-item likelihoods),
      and a `SpecificationError` if some $\mathbf K_j$ is not positive definite.
    - *Measured* (same simulation): coefficients within 0.03 pooled SDs, SD ratios 0.96–1.01;
      $\boldsymbol\Sigma^*$'s SDs 0.996 and 1.001 of the pooled; items within 0.19 SDs
      ($\log a$) and 0.10 ($b$), SD ratios 0.95–1.18. Disjoint sets: coefficients within 0.03,
      SD ratios 0.95–1.01; items within 0.13.
    - *Plug-in versus predictive period priors.* Subtracting the predictive prior of each period
      (the period population with the uncertainty of $\mathbf B_m$ added) instead of the plug-in
      one was tried and was slightly worse in both designs; dropped.
    - *Linking in the comparison.* Each fit fixes its scale by its own persons
      ($\theta\sim N(0,1)$), so the period scales differ from the pooled scale by sampling error
      (here $A_m$ 0.98–1.02, $B_m$ up to 0.045), which identity links ignore and which was
      larger than the effect measured. Mean–sigma links from the 10 anchors were noisier still.
      The test therefore links each period to the pooled scale from the posterior means of its
      persons in both fits (the same persons), which isolates the combination; in use the links
      come from stage 2 and their uncertainty is open (item 12).

## 50. Verbose reports of internal state (`verbose=`)

1. **Problem.** `progress=True` (§33) shows that a long run is moving, on one line rewritten in
   place; it keeps no record and says little about *why* a fit is slow or does not converge: how
   the log-likelihood rises per iteration, how often the SQUAREM safeguard fires, how MH-RM's
   gain and acceptance or SOMALA's step size evolve, which start of a rotation won. Users had to
   read `FitResult.history` after the fact, and nothing at all for rotation and bootstrap.
2. **Decision: a keyword `verbose: bool | int = False`** on `fit()` (BA-EM, MH-RM, SOMALA),
   `bootstrap()` (and `FitResult.bootstrap()`) and `rotate()` (and `FitResult.rotate(**options)`,
   which passes it on). Three levels, the same everywhere: `0`/`False` nothing; `1`/`True` one
   line per stage (data and model sizes, each EM run's convergence, iterations, log-likelihood,
   last change, safeguards and time; warmup, starts, QMC second stage, standard errors; MH-RM
   and SOMALA settings, stage changes and end; bootstrap batching and convergence; the rotation's
   criterion and local minima); `2` also one line per iteration (EM iteration, MH-RM cycle, SOMALA
   epoch and window check, rotation start, bootstrap replicate). Other values raise
   `SpecificationError`. Like `progress`, it is a function argument, not a `BAEM` field: it
   changes no estimate, and `BAEM` is stored in the result and its JSON. `progress` and `verbose`
   are independent (either, both or neither).
3. **`logging`, not `print`.** Records go to the standard `logging` logger `"flexpyirt"` at
   `INFO` (level 1) and `DEBUG` (level 2). Reasons: a library should not decide where its
   diagnostics go; with `logging` a user routes them to a file, a notebook handler or a job log,
   filters or formats them, and timestamps come for free; pytest's `caplog` tests them. The cost
   of `logging` is that nothing appears unless a handler is configured, which defeats
   `verbose=True` in a notebook. So:
   - `verbose` decides which records are *made*; the handlers decide where they *go*. Records are
     passed to `Logger.handle()`, which skips the logger's own level (the caller asked for them
     explicitly) but keeps handler levels and filters.
   - While a call runs with `verbose > 0` and neither the `"flexpyirt"` logger nor an ancestor
     has a handler, a handler writing `flexpyirt: <message>` to the `sys.stderr` of the moment
     (so `capsys` and Jupyter capture it) is attached for the duration of the call and removed
     after (reference-counted for nested and concurrent calls). A user who configures logging
     gets no second copy.
   - Warnings stay warnings (`warnings.warn`): they are about the result, are emitted whatever
     `verbose` is, and existing filters keep working.
4. **No cost when off.** `_verbose.py` is host-side Python; nothing is traced. The level lives in
   a `ContextVar` set by the `@_verbose.reports` decorator of each public function (keyword-only
   `verbose`, so it is found in `kwargs`; when it is not passed the call runs at 0, which also
   silences reports of an outer call: the inner fits of `bootstrap()`, `dif()` and the like
   report nothing). Inner code asks `_verbose.enabled(level)` before it converts a device array
   for a report, so `verbose=0` adds one context-variable lookup per stage or per iteration of a
   Python loop and no device synchronization. EM runs inside `lax.while_loop`; its per-iteration
   report reuses §33's static `on_iteration` callback, which is compiled in only on a live
   progress line (§33.8: a terminal or Jupyter) or with `verbose=2`. Verbose levels 0 and 1
   therefore never change the compiled program (level 1 reports each EM run from its `EMResult`
   and histories after it returns). `verbose=2` and a live progress line compile the same
   program (the callback is the same module-level function), so having both compiles once; off a
   terminal, `verbose=2` alone adds the callback. MH-RM, SOMALA, bootstrap and rotation already loop in
   Python and hold the reported values as host floats (for `FitResult.history`); rotation's
   per-start iteration counts and the bootstrap's per-replicate values are read only at level 2.
5. **Thread of the EM callback.** XLA runs host callbacks on its own thread, which does not see
   the `ContextVar`. `_run_reported` therefore binds the level when it registers the EM reporter:
   `_verbose.emitter(DEBUG, prefix)` returns a function that emits at level 2 from any thread, or
   `None` when level 2 is off (no callback compiled). The reporter keeps the previous iteration's
   log-likelihood to print the increase.
6. **Coordination with progress lines.** A status line ends in `\r` without a newline, so a log
   line written to the same terminal would be appended to it. Every record is handed to the
   handlers inside `_progress.suspended()`: under one module-level reentrant lock shared with all
   status-line writes, the line on screen (`_progress` tracks it) is blanked with
   `\r<spaces>\r`, the record is written, and the line is drawn again, with the status a
   throttled `update()` held back if there is one. Without a status line on screen it only takes
   the lock. This works for any handler on any stream; a handler writing to a file does not need
   it but loses nothing.
7. **Format.** One line per record, starting with the method or task (`EM iter 12: ...`,
   `MH-RM cycle 40 (stage 3): ...`, `SOMALA epoch 7 (stage 2): ...`, `rotation start 2/5: ...`,
   `replicate 3/200: ...`). Log-likelihoods are printed with 6 decimals (the summary lines of
   `progress` keep 4), changes in `%.3e`. The EM log-likelihood of iteration `t` is that of the
   parameters entering it, as in `FitResult.history` (§4.6). The text is not a stable interface;
   `FitResult.history` is.
8. **Not covered yet.** `fit()` with an item design (§39) reports its start line only and with
   `Quadrature.adaptive_qmc()` (§41) nothing; the batched estimators (§30) and the scoring, DIF
   and fit-statistic functions take no `verbose`. They can adopt the decorator and
   `_verbose.info` without a new design.
9. **Tests.** `tests/test_verbose.py`: level validation; level 0 makes no record, level 1 only
   `INFO`, level 2 one `DEBUG` record per EM iteration, and the estimates are identical; level 1
   never calls the EM callback; inner calls are silenced; the default handler writes to `stderr`
   only when nothing else is configured and is removed after; a log line erases and redraws a
   status line; MH-RM, SOMALA, rotation and bootstrap report their stages and iterations.

## 51. Tracing the parameters of MH-RM, SOMALA and BA-EM (`fit(..., track="params")`)

1. **Problem.** `FitResult.history` keeps the scalars of each iteration (§4.6, §42, §46) but not
   the parameter vector that produced them, so a user cannot see *which* parameter is still
   moving when MH-RM or SOMALA fails to converge, whether a loading drifts or oscillates, or how
   the iterates settle during the Robbins–Monro stage.
2. **Decision: a keyword `track: Literal["params"] | None = None`** on `fit()`. Off by default.
   `"params"` keeps the free-parameter vector $\eta$ after every MH-RM cycle and every SOMALA
   epoch, burn-in included, one row per row of `history` (same `iter`). Like `progress` and
   `verbose` (§50) it is a function argument, not a `MHRM`/`SOMALA` field: it changes no
   estimate, and the method is stored in the result and its JSON. A single value (a string, not
   a bool) leaves room for later levels (`"all"`, with the persons' $\theta$) without a second
   keyword.
3. **Why only MH-RM and SOMALA first.** Both loop in Python and call one compiled kernel per
   cycle or epoch, and already convert scalars to the host each time (the convergence check
   needs `max_change`). Appending a copy of $\eta$ adds no synchronization beyond that and no
   static buffer; the cost is `n_cycles × n_free` floats on the host (1 500 free parameters and
   5 000 cycles: 60 MB in `float64`). BA-EM runs in `lax.while_loop`, so a trace needs a buffer
   of static size `max_iter × n_free` on the device; that, and how to thin it, is left for its
   own design (item 7). Until then `fit(..., track="params")` with `BAEM` raised
   `SpecificationError`.
4. **What a row is.** MH-RM: $\eta$ after the update of the cycle (the `max_change` of the same
   row is the distance to the row before; the first row is measured from the starting values,
   which are not in the trace, and the first row of stage 3 from the stage-2 mean, which is
   not either). SOMALA: the last iterate of the epoch, not the mean over the
   batch updates and not the Polyak–Ruppert average of the last epochs that the result reports
   (§46); the average can be formed from the trace.
5. **Where it lives.** `FitResult.trace`: a `DataFrame` with the column `iter` and one column
   per free parameter, in `free_id` order, or `None` when `track` was `None`. The column label
   is `"item:param"` of the first row of the parameter table with that `free_id`; when two
   labels coincide (several groups) it is `"group:item:param"`, and when they still coincide
   `"...#free_id"`. The values are on the natural scale of `parameters["estimate"]`, except
   that an exploratory fit (§41) traces the chain as it was sampled, before the reflection and
   rotation that `finish` applies to the estimates. `trace` is not saved by `to_json()` and is
   `None` after `from_json()` (as `starts`), so no `schema_version` change. `bootstrap()`
   refits do not trace.
6. **Tests.** `tests/test_mhrm.py` and `tests/test_somala.py`: off by default (`trace is None`);
   with `track="params"` one row per history row, columns of the free parameters, the last MH-RM
   row equal to the (unreflected, confirmatory) estimate, the estimates identical with and
   without tracking for the same key. BA-EM: item 7.
7. **BA-EM (plain EM, SQUAREM, Anderson).**
   a. **Buffer.** `_core.em`, `squarem` and `anderson` take a static `track: bool = False`.
      With `track=True` the `while_loop` state gets one more array `eta_hist` of shape
      `(max_iter, n_free)`, written at the same index as `ll_hist` (a row per iteration, so
      `eta_hist[:n_iter]` lines up with `history`); `EMResult.eta_history` carries it and is
      `None` otherwise. With `track=False` the state, and so the compiled program, is the one
      of before (a static argument is a different cache key, not a branch in the program).
   b. **Row.** Plain EM and SQUAREM: the iterate the iteration produced (the new $\eta$; the
      accepted candidate of SQUAREM, after its stabilizing step), so the last row is the
      estimate. Anderson: the EM image $F(\eta_k)$ of the iterate accepted in that iteration,
      which is also what the result reports (§15.50), so again the last row is the estimate;
      the accelerated iterate itself, which the next E-step evaluates, is not a row. A rejected
      candidate is not a row (it does not advance `iter`). As in `history`, `ll`/`lp` of a row
      are at the parameters *entering* the iteration, so a row of $\eta$ is one step ahead of
      the `loglik` beside it.
   c. **Memory guard.** The buffer is `max_iter × n_free` floats on the device, allocated in
      full whatever number of iterations is used. `fit` raises `SpecificationError` when it
      exceeds 256 MiB (`float64`: 1 500 free parameters need `max_iter` ≤ about 22 000), naming
      `max_iter` as the knob. A warning would let the fit die later with an out-of-memory error
      instead.
   d. **No thinning.** There is no `track_every`: a thinned trace would no longer line up with
      `history` row by row, and the guard already bounds the size. It can be added later as an
      extra keyword without changing this one.
   e. **Out of scope, rejected.** The empirical-histogram latent distribution (the weights are
      not in $\eta$), `n_starts > 1` (the starts run under `vmap`; which start to trace is a
      separate question), the adaptive-QMC quadrature and models with an item design (their own
      loops) raise `SpecificationError` with `track="params"`.
   f. **Warmup and reduced precision.** With `warmup_dtype` only the `float64` run is traced
      (its `history` is the one reported), so the warmup iterations are in neither. With
      `e_step_dtype` the traced run is the reduced one, as `history` is. The second stage of
      QMC traces the second stage, as `history`. An exploratory fit traces $\eta$ before the
      reflection `finish` applies (as MH-RM, item 5). The labels are `_trace_frame`'s.
   g. **Tests.** `tests/test_trace_em.py`: off by default; on, plain EM, SQUAREM and Anderson
      each give one row per `history` row, columns of the free parameters, the last row equal
      to the estimates, estimates identical with and without tracking; the rejected
      combinations and the memory guard raise.

## 52. Warning when fixed items leave the latent moments fixed (`FixedLatentWarning`)

With item parameters fixed (FIPC, §14.6), the scale is set by the items. A `Normal`,
`DavidianCurve` or `NormalMixture` reference group whose mean and variance stay fixed (by default
$N(0,1)$) is then a restriction on the population, and forgetting `Normal.free()` biases the free
items without any sign. The default is kept (a known population is a legitimate assumption, and
changing it would change results silently); `fit()` warns instead.

- An item counts as fixed when `Model.fix()` (or `fix_from()`) fixed one of its intercepts and the
  compiled table has none of its slopes free (Rasch and PCM slopes are fixed by the model).
- The warning is raised when, for a factor such an item loads on, the reference group's `mean` or
  `var` (`mean_m`, `var_m`) is not free. The final table is checked, so `table=` can free them.
- Not checked: nothing fixed with `fix()` (including values fixed only through `table=`);
  `EmpiricalHistogram`, whose constraints are dropped automatically (§15.34); bifactor and
  two-tier models, which cannot free the moments; exploratory models; latent regression and item
  designs, whose location is parameterized differently. Focal groups are not checked.
- A dedicated class lets users who intend the restriction filter it.

## References
- Ackerman, T. A. (1994). Using multidimensional item response theory to understand what items and tests are measuring. *Applied Measurement in Education*, 7(4), 255–278.
- Aitchison, J., & Shen, S. M. (1980). Logistic-normal distributions: Some properties and uses. *Biometrika*, 67(2), 261–272.
- Akaike, H. (1974). A new look at the statistical model identification. *IEEE Transactions on Automatic Control*, 19(6), 716–723.
- Albert, J. H. (1992). Bayesian estimation of normal ogive item response curves using Gibbs sampling. *Journal of Educational Statistics*, 17(3), 251–269.
- Albert, J. H., & Chib, S. (1993). Bayesian analysis of binary and polychotomous response data. *Journal of the American Statistical Association*, 88(422), 669–679.
- Asparouhov, T. (2005). Sampling weights in latent variable modeling. *Structural Equation Modeling*, 12(3), 411–434.
- Aßmann, C., Boysen-Hogrefe, J., & Pape, M. (2016). Bayesian analysis of static and dynamic factor models: An ex-post approach towards the rotation problem. *Journal of Econometrics*, 192(1), 190–206.
- Auerswald, M., & Moshagen, M. (2019). How to determine the number of factors to retain in exploratory factor analysis: A comparison of extraction methods under realistic conditions. *Psychological Methods*, 24(4), 468–491.
- Barnard, J., & Rubin, D. B. (1999). Small-sample degrees of freedom with multiple imputation. *Biometrika*, 86(4), 948–955.
- Barton, M. A., & Lord, F. M. (1981). An upper asymptote for the three-parameter logistic item-response model. *ETS Research Report Series*, RR-81-20.
- Barrett, M. D., & van der Linden, W. J. (2019). Estimating linking functions for response model parameters. *Journal of Educational and Behavioral Statistics*, 44(2), 180–209.
- Battauz, M. (2013). IRT test equating in complex linkage plans. *Psychometrika*, 78(3), 464–480.
- Battauz, M. (2017). Multiple equating of separate IRT calibrations. *Psychometrika*, 82(3), 610–636.
- Béguin, A. A., & Glas, C. A. W. (2001). MCMC estimation and some model-fit analysis of multidimensional IRT models. *Psychometrika*, 66(4), 541–561.
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: A practical and powerful approach to multiple testing. *JRSS B*, 57(1), 289–300.
- Bernaards, C. A., & Jennrich, R. I. (2005). Gradient projection algorithms and software for arbitrary rotation criteria in factor analysis. *Educational and Psychological Measurement*, 65(5), 676–696.
- Berndt, E. R., Hall, B. H., Hall, R. E., & Hausman, J. A. (1974). Estimation and inference in nonlinear structural models. *Annals of Economic and Social Measurement*, 3(4), 653–665.
- Bertsekas, D. P. (1982). Projected Newton methods for optimization problems with simple constraints. *SIAM Journal on Control and Optimization*, 20(2), 221–246.
- Betancourt, M. (2017). A conceptual introduction to Hamiltonian Monte Carlo. *arXiv:1701.02434*.
- Binder, D. A. (1983). On the variances of asymptotically normal estimators from complex surveys. *International Statistical Review*, 51(3), 279–292.
- Birnbaum, A. (1968). Some latent trait models and their use in inferring an examinee's ability. In F. M. Lord & M. R. Novick, *Statistical Theories of Mental Test Scores* (pp. 397–479). Addison-Wesley.
- Bock, R. D. (1972). Estimating item parameters and latent ability when responses are scored in two or more nominal categories. *Psychometrika*, 37(1), 29–51.
- Bock, R. D., & Aitkin, M. (1981). Marginal maximum likelihood estimation of item parameters: Application of an EM algorithm. *Psychometrika*, 46, 443–459.
- Bock, R. D., & Lieberman, M. (1970). Fitting a response model for n dichotomously scored items. *Psychometrika*, 35, 179–197.
- Bock, R. D., & Mislevy, R. J. (1982). Adaptive EAP estimation of ability in a microcomputer environment. *Applied Psychological Measurement*, 6(4), 431–444.
- Bock, R. D., Gibbons, R., & Muraki, E. (1988). Full-information item factor analysis. *Applied Psychological Measurement*, 12(3), 261–280.
- Bollen, K. A. (1989). *Structural Equations with Latent Variables*. Wiley.
- Bolt, D. M., Cohen, A. S., & Wollack, J. A. (2001). A mixture item response model for multiple-choice data. *Journal of Educational and Behavioral Statistics*, 26(4), 381–409.
- Bou-Rabee, N., & Sanz-Serna, J. M. (2017). Randomized Hamiltonian Monte Carlo. *Annals of Applied Probability*, 27(4), 2159–2194.
- Braeken, J. (2011). A boundary mixture approach to violations of conditional independence. *Psychometrika*, 76(1), 57–76.
- Braeken, J., Tuerlinckx, F., & De Boeck, P. (2007). Copula functions for residual dependency. *Psychometrika*, 72(3), 393–411.
- Braeken, J., & van Assen, M. A. L. M. (2017). An empirical Kaiser criterion. *Psychological Methods*, 22(3), 450–466.
- Braun, H. I., & Holland, P. W. (1982). Observed-score test equating: A mathematical analysis of some ETS equating procedures. In P. W. Holland & D. B. Rubin (Eds.), *Test Equating* (pp. 9–49). Academic Press.
- Browne, M. W. (1972). Oblique rotation to a partially specified target. *British Journal of Mathematical and Statistical Psychology*, 25(2), 207–212.
- Cai, L. (2010). A two-tier full-information item factor analysis model with applications. *Psychometrika*, 75(4), 581–612.
- Cai, L. (2010). High-dimensional exploratory item factor analysis by a Metropolis–Hastings Robbins–Monro algorithm. *Psychometrika*, 75(1), 33–57.
- Cai, L. (2010). Metropolis–Hastings Robbins–Monro algorithm for confirmatory item factor analysis. *Journal of Educational and Behavioral Statistics*, 35(3), 307–335.
- Candell, G. L., & Drasgow, F. (1988). An iterative procedure for linking metrics and assessing item bias in item response theory. *Applied Psychological Measurement*, 12(3), 253–260.
- Carvalho, C. M., Chang, J., Lucas, J. E., Nevins, J. R., Wang, Q., & West, M. (2008). High-dimensional sparse factor modeling: Applications in gene expression genomics. *Journal of the American Statistical Association*, 103(484), 1438–1456.
- Casella, G., & Berger, R. L. (2002). *Statistical Inference* (2nd ed.). Duxbury.
- Chalmers, R. P. (2012). mirt: A multidimensional item response theory package for the R environment. *Journal of Statistical Software*, 48(6).
- Chalmers, R. P. (2018). Model-based measures for detecting and quantifying response bias. *Psychometrika*, 83(3), 696–732.
- Chalmers, R. P., Falk, C. F., & Reise, S. P. (2026). A general approach for estimating projective IRT models. *Applied Psychological Measurement*. https://doi.org/10.1177/01466216261474955
- Chalmers, R. P., Pek, J., & Liu, Y. (2017). Profile-likelihood confidence intervals in item response theory models. *Multivariate Behavioral Research*, 52(5), 533–550.
- Charbonnier, P., Blanc-Féraud, L., Aubert, G., & Barlaud, M. (1997). Deterministic edge-preserving regularization in computed imaging. *IEEE Transactions on Image Processing*, 6(2), 298–311.
- Chen, W.-H., & Thissen, D. (1997). Local dependence indexes for item pairs using item response theory. *Journal of Educational and Behavioral Statistics*, 22(3), 265–289.
- Christensen, K. B., Makransky, G., & Horton, M. (2017). Critical values for Yen's Q3: Identification of local dependence in the Rasch model using residual correlations. *Applied Psychological Measurement*, 41(3), 178–194.
- Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement*, 20(1), 37–46.
- Cook, R. D., & Johnson, M. E. (1981). A family of distributions for modelling non-elliptically symmetric multivariate data. *JRSS B*, 43(2), 210–218.
- Cowles, M. K. (1996). Accelerating Monte Carlo Markov chain convergence for cumulative-link generalized linear models. *Statistics and Computing*, 6(2), 101–111.
- Edwards, M. C. (2010). A Markov chain Monte Carlo approach to confirmatory item factor analysis. *Psychometrika*, 75(3), 474–497.
- Erosheva, E. A., & Curtis, S. M. (2017). Dealing with reflection invariance in Bayesian factor analysis. *Psychometrika*, 82(2), 295–307.
- Fox, J.-P., & Glas, C. A. W. (2001). Bayesian estimation of a multilevel IRT model using Gibbs sampling. *Psychometrika*, 66(2), 271–288.
- Barnard, J., McCulloch, R., & Meng, X.-L. (2000). Modeling covariance matrices in terms of standard deviations and correlations, with application to shrinkage. *Statistica Sinica*, 10(4), 1281–1311.
- Geweke, J. (1989). Bayesian inference in econometric models using Monte Carlo integration. *Econometrica*, 57(6), 1317–1339.
- Geweke, J., & Zhou, G. (1996). Measuring the pricing error of the arbitrage pricing theory. *Review of Financial Studies*, 9(2), 557–587.
- He, Y., Cui, Z., & Osterlind, S. J. (2015). New robust scale transformation methods in the presence of outlying common items. *Applied Psychological Measurement*, 39(8), 613–626.
- Huber, P. J. (1964). Robust estimation of a location parameter. *The Annals of Mathematical Statistics*, 35(1), 73–101.
- Imai, K., & van Dyk, D. A. (2005). A Bayesian analysis of the multinomial probit model using marginal data augmentation. *Journal of Econometrics*, 124(2), 311–334.
- Jewsbury, P. A., Nydick, S. W., Liao, M., & Chen, S. (2026). Bayesian consensus calibration of continuously evolving IRT item banks. arXiv:2609.13590.
- Joe, H. (2006). Generating random correlation matrices based on partial correlations. *Journal of Multivariate Analysis*, 97(10), 2177–2189.
- Kuhn, H. W. (1955). The Hungarian method for the assignment problem. *Naval Research Logistics Quarterly*, 2(1–2), 83–97.
- Lin, Z. (2019). Riemannian geometry of symmetric positive definite matrices via Cholesky decomposition. *SIAM Journal on Matrix Analysis and Applications*, 40(4), 1353–1370.
- Liu, X., & Daniels, M. J. (2006). A new algorithm for simulating a correlation matrix based on parameter expansion and reparameterization. *Journal of Computational and Graphical Statistics*, 15(4), 897–914.
- Lewandowski, D., Kurowicka, D., & Joe, H. (2009). Generating random correlation matrices based on vines and extended onion method. *Journal of Multivariate Analysis*, 100(9), 1989–2001.
- Lopes, H. F., & West, M. (2004). Bayesian model assessment in factor analysis. *Statistica Sinica*, 14(1), 41–67.
- Marco, G. L. (1977). Item characteristic curve solutions to three intractable testing problems. *Journal of Educational Measurement*, 14(2), 139–160.
- Papastamoulis, P., & Ntzoufras, I. (2022). On the identifiability of Bayesian factor analytic models. *Statistics and Computing*, 32, 23.
- Robitzsch, A. (2020). Robust Haebara linking for many groups: Performance in the case of uniform DIF. *Psych*, 2(3), 155–173.
- Sahu, S. K. (2002). Bayesian estimation and model choice in item response models. *Journal of Statistical Computation and Simulation*, 72(3), 217–232.
- Gelman, A. (2006). Prior distributions for variance parameters in hierarchical models. *Bayesian Analysis*, 1(3), 515–534.
- Geweke, J. (2004). Getting it right: Joint distribution tests of posterior simulators. *Journal of the American Statistical Association*, 99(467), 799–804.
- Geyer, C. J. (1992). Practical Markov chain Monte Carlo. *Statistical Science*, 7(4), 473–483.
- Gu, M. G., & Kong, F. H. (1998). A stochastic approximation algorithm with Markov chain Monte-Carlo method for incomplete data estimation problems. *Proceedings of the National Academy of Sciences*, 95(13), 7270–7274.
- Hastings, W. K. (1970). Monte Carlo sampling methods using Markov chains and their applications. *Biometrika*, 57(1), 97–109.
- Hayashi, K., Bentler, P. M., & Yuan, K.-H. (2007). On the likelihood ratio test for the number of factors in exploratory factor analysis. *Structural Equation Modeling*, 14(3), 505–526.
- Hendrickson, A. E., & White, P. O. (1964). Promax: A quick method for rotation to oblique simple structure. *British Journal of Statistical Psychology*, 17(1), 65–70.
- Jennrich, R. I. (1973). Standard errors for obliquely rotated factor loadings. *Psychometrika*, 38(4), 593–604.
- Jennrich, R. I. (2001). A simple general procedure for orthogonal rotation. *Psychometrika*, 66(2), 289–306.
- Jennrich, R. I. (2002). A simple general method for oblique rotation. *Psychometrika*, 67(1), 7–19.
- Jennrich, R. I., & Bentler, P. M. (2011). Exploratory bi-factor analysis. *Psychometrika*, 76(4), 537–549.
- Jennrich, R. I., & Sampson, P. F. (1966). Rotation for simple loadings. *Psychometrika*, 31(3), 313–323.
- Kaiser, H. F. (1958). The varimax criterion for analytic rotation in factor analysis. *Psychometrika*, 23(3), 187–200.
- Liu, J. S., & Sabatti, C. (2000). Generalised Gibbs sampler and multigrid Monte Carlo for Bayesian computation. *Biometrika*, 87(2), 353–369.
- Liu, J. S., & Wu, Y. N. (1999). Parameter expansion for data augmentation. *Journal of the American Statistical Association*, 94(448), 1264–1274.
- Liu, J. S., Wong, W. H., & Kong, A. (1994). Covariance structure of the Gibbs sampler with applications to the comparisons of estimators and augmentation schemes. *Biometrika*, 81(1), 27–40.
- Phan, D., Pradhan, N., & Jankowiak, M. (2019). Composable effects for flexible and accelerated probabilistic programming in NumPyro. *arXiv:1912.11554*.
- Papaspiliopoulos, O., Roberts, G. O., & Sköld, M. (2007). A general framework for the parametrization of hierarchical models. *Statistical Science*, 22(1), 59–73.
- Polson, N. G., Scott, J. G., & Windle, J. (2013). Bayesian inference for logistic models using Pólya–Gamma latent variables. *Journal of the American Statistical Association*, 108(504), 1339–1349.
- Pratt, J. W. (1981). Concavity of the log likelihood. *Journal of the American Statistical Association*, 76(373), 103–106.
- Rubin, D. B. (1987). *Multiple imputation for nonresponse in surveys*. Wiley.
- Schönemann, P. H. (1966). A generalized solution of the orthogonal Procrustes problem. *Psychometrika*, 31(1), 1–10.
- Tresp, V. (2000). A Bayesian committee machine. *Neural Computation*, 12(11), 2719–2741.
- van Dyk, D. A., & Meng, X.-L. (2001). The art of data augmentation. *Journal of Computational and Graphical Statistics*, 10(1), 1–50.
- van Dyk, D. A., & Park, T. (2008). Partially collapsed Gibbs samplers: Theory and methods. *Journal of the American Statistical Association*, 103(482), 790–796.
- van der Linden, W. J., & Barrett, M. D. (2016). Linking item response model parameters. *Psychometrika*, 81(3), 650–673. Erratum: *Psychometrika*, 82(1), 273 (2017).
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner, P.-C. (2021). Rank-normalization, folding, and localization: An improved $\widehat{R}$ for assessing convergence of MCMC. *Bayesian Analysis*, 16(2), 667–718.
- von Davier, M. (2005). *A general diagnostic model applied to language testing data* (ETS Research Report RR-05-16). Educational Testing Service.
- von Davier, M., Gonzalez, E., & Mislevy, R. J. (2009). What are plausible values and why are they useful? *IERI Monograph Series*, 2, 9–36.
- Davison, A. C., & Hinkley, D. V. (1997). *Bootstrap Methods and Their Application*. Cambridge University Press.
- De Boeck, P., & Wilson, M. (Eds.). (2004). *Explanatory Item Response Models: A Generalized Linear and Nonlinear Approach*. Springer.
- De Bortoli, V., Durmus, A., Pereyra, M., & Vidal, A. F. (2021). Efficient stochastic optimisation by unadjusted Langevin Monte Carlo: Application to maximum marginal likelihood and empirical Bayesian estimation. *Statistics and Computing*, 31(3).
- Devroye, L. (1986). *Non-Uniform Random Variate Generation*. Springer.
- Drasgow, F., & Lissak, R. I. (1983). Modified parallel analysis: A procedure for examining the latent dimensionality of dichotomously scored item responses. *Journal of Applied Psychology*, 68(3), 363–373.
- Drasgow, F., Levine, M. V., & Williams, E. A. (1985). Appropriateness measurement with polychotomous item response models and standardized indices. *British Journal of Mathematical and Statistical Psychology*, 38(1), 67–86.
- Drezner, Z., & Wesolowsky, G. O. (1990). On the computation of the bivariate normal integral. *Journal of Statistical Computation and Simulation*, 35(1–2), 101–107.
- Edwards, M. C., Houts, C. R., & Cai, L. (2018). A diagnostic procedure to detect departures from local independence in item response theory models. *Psychological Methods*, 23(1), 138–149.
- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Embretson, S. E. (1999). Generating items during testing: Psychometric issues and models. *Psychometrika*, 64(4), 407–433.
- Firth, D. (1993). Bias reduction of maximum likelihood estimates. *Biometrika*, 80(1), 27–38.
- Fischer, G. H. (1973). The linear logistic test model as an instrument in educational research. *Acta Psychologica*, 37(6), 359–374.
- Frank, M. J. (1979). On the simultaneous associativity of $F(x, y)$ and $x + y - F(x, y)$. *Aequationes Mathematicae*, 19, 194–226.
- Fischer, G. H., & Ponocny, I. (1994). An extension of the partial credit model with an application to the measurement of change. *Psychometrika*, 59(2), 177–192.
- Froelich, A. G., & Habing, B. (2008). Conditional covariance-based subtest selection for DIMTEST. *Applied Psychological Measurement*, 32(2), 138–155.
- Garrido, L. E., Abad, F. J., & Ponsoda, V. (2013). A new look at Horn's parallel analysis with ordinal variables. *Psychological Methods*, 18(4), 454–474.
- Genz, A. (2004). Numerical computation of rectangular bivariate and trivariate normal and t probabilities. *Statistics and Computing*, 14(3), 251–260.
- Genz, A., & Keister, B. D. (1996). Fully symmetric interpolatory rules for multiple integrals over infinite regions with Gaussian weight. *Journal of Computational and Applied Mathematics*, 71(2), 299–309.
- Gerstner, T., & Griebel, M. (1998). Numerical integration using sparse grids. *Numerical Algorithms*, 18(3–4), 209–232.
- Gibbons, R. D., & Hedeker, D. R. (1992). Full-information item bi-factor analysis. *Psychometrika*, 57(3), 423–436.
- Glas, C. A. W. (1998). Detection of differential item functioning using Lagrange multiplier tests. *Statistica Sinica*, 8(3), 647–667.
- Glas, C. A. W. (1999). Modification indices for the 2-PL and the nominal response model. *Psychometrika*, 64(3), 273–294.
- Glorfeld, L. W. (1995). An improvement on Horn's parallel analysis methodology for selecting the correct number of factors to retain. *Educational and Psychological Measurement*, 55(3), 377–393.
- Golino, H. F., & Epskamp, S. (2017). Exploratory graph analysis: A new approach for estimating the number of dimensions in psychological research. *PLoS ONE*, 12(6), e0174035.
- Golub, G. H., & Welsch, J. H. (1969). Calculation of Gauss quadrature rules. *Mathematics of Computation*, 23(106), 221–230.
- González, J., Wiberg, M., & von Davier, A. A. (2016). A note on the Poisson's binomial distribution in item response theory. *Applied Psychological Measurement*, 40(4), 302–310.
- Goretzko, D., & Bühner, M. (2020). One model to rule them all? Using machine learning algorithms to determine the number of factors in exploratory factor analysis. *Psychological Methods*, 25(6), 776–786.
- Green, B. F., Bock, R. D., Humphreys, L. G., Linn, R. L., & Reckase, M. D. (1984). Technical guidelines for assessing computerized adaptive tests. *Journal of Educational Measurement*, 21(4), 347–360.
- Haebara, T. (1980). Equating logistic ability scales by a weighted least squares method. *Japanese Psychological Research*, 22(3), 144–149.
- Halton, J. H. (1960). On the efficiency of certain quasi-random sequences of points in evaluating multi-dimensional integrals. *Numerische Mathematik*, 2, 84–90.
- Hannan, E. J., & Quinn, B. G. (1979). The determination of the order of an autoregression. *JRSS B*, 41(2), 190–195.
- Hanson, B. A., & Brennan, R. L. (1990). An investigation of classification consistency indexes estimated under alternative strong true score models. *Journal of Educational Measurement*, 27(4), 345–359.
- Harman, H. H., & Jones, W. H. (1966). Factor analysis by minimizing residuals (minres). *Psychometrika*, 31(3), 351–368.
- Heiss, F., & Winschel, V. (2008). Likelihood approximation by numerical integration on sparse grids. *Journal of Econometrics*, 144(1), 62–80.
- Hesterberg, T. (1995). Weighted average importance sampling and defensive mixture distributions. *Technometrics*, 37(2), 185–194.
- Hoffman, M. D., & Gelman, A. (2014). The No-U-Turn sampler: Adaptively setting path lengths in Hamiltonian Monte Carlo. *Journal of Machine Learning Research*, 15, 1593–1623.
- Holland, P. W., & Thayer, D. T. (1988). Differential item performance and the Mantel–Haenszel procedure. In H. Wainer & H. I. Braun (Eds.), *Test Validity* (pp. 129–145). Erlbaum.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
- Hong, Y. (2013). On computing the distribution function for the Poisson binomial distribution. *Computational Statistics & Data Analysis*, 59, 41–51.
- Horn, J. L. (1965). A rationale and test for the number of factors in factor analysis. *Psychometrika*, 30(2), 179–185.
- Houts, C. R., & Cai, L. (n.d.). *flexMIRT user's manual: Flexible multilevel multidimensional item analysis and test scoring* (versions 3.5–3.7). Vector Psychometric Group.
- Huber, P. J. (1967). The behavior of maximum likelihood estimates under nonstandard conditions. In *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability* (Vol. 1, pp. 221–233). University of California Press.
- Humphreys, L. G., & Ilgen, D. R. (1969). Note on a criterion for the number of common factors. *Educational and Psychological Measurement*, 29(3), 571–578.
- Huynh, H., & Meyer, P. (2010). Use of robust z in detecting unstable items in item response theory models. *Practical Assessment, Research & Evaluation*, 15(2).
- Ip, E. H. (2010). Empirically indistinguishable multidimensional IRT and locally dependent unidimensional item response models. *British Journal of Mathematical and Statistical Psychology*, 63(2), 395–416.
- Jang, E. E., & Roussos, L. (2007). An investigation into the dimensionality of TOEFL using conditional covariance-based nonparametric approach. *Journal of Educational Measurement*, 44(1), 1–21.
- Joe, H. (2014). *Dependence Modeling with Copulas*. Chapman & Hall/CRC.
- Jodoin, M. G., & Gierl, M. J. (2001). Evaluating type I error and power rates using an effect size measure with the logistic regression procedure for DIF detection. *Applied Measurement in Education*, 14(4), 329–349.
- Jöreskog, K. G. (1967). Some contributions to maximum likelihood factor analysis. *Psychometrika*, 32(4), 443–482.
- Kim, S. (2006). A comparative study of IRT fixed parameter calibration methods. *Journal of Educational Measurement*, 43, 355–381.
- Kim, S., & Lee, W.-C. (2006). An extension of four IRT linking methods for mixed-format tests. *Journal of Educational Measurement*, 43(3), 193–213.
- Köhler, C., Robitzsch, A., & Hartig, J. (2020). A bias-corrected RMSD item fit statistic: An evaluation and comparison to alternatives. *Journal of Educational and Behavioral Statistics*, 45(3), 251–273.
- Kong, A. (1992). *A note on importance sampling using standardized weights* (Technical Report 348). Department of Statistics, University of Chicago.
- Kolen, M. J., & Brennan, R. L. (2014). *Test Equating, Scaling, and Linking: Methods and Practices* (3rd ed.). Springer.
- Kopf, J., Zeileis, A., & Strobl, C. (2015). Anchor selection strategies for DIF analysis: Review, assessment, and new approaches. *Educational and Psychological Measurement*, 75(1), 22–56.
- Landis, J. R., Heyman, E. R., & Koch, G. G. (1978). Average partial association in three-way contingency tables: A review and discussion of alternative tests. *International Statistical Review*, 46(3), 237–254.
- Lathrop, Q. N., & Cheng, Y. (2013). Two approaches to estimation of classification accuracy rate under item response theory. *Applied Psychological Measurement*, 37(3), 226–241.
- Le Cam, L. (1960). An approximation theorem for the Poisson binomial distribution. *Pacific Journal of Mathematics*, 10(4), 1181–1197.
- Lee, W.-C. (2010). Classification consistency and accuracy for complex assessments using item response theory. *Journal of Educational Measurement*, 47(1), 1–17.
- Li, Y. H., & Lissitz, R. W. (2000). An evaluation of the accuracy of multidimensional IRT linking. *Applied Psychological Measurement*, 24(2), 115–138.
- Liu, I.-M., & Agresti, A. (1996). Mantel–Haenszel-type inference for cumulative odds ratios with a stratified ordinal response. *Biometrics*, 52(4), 1223–1234.
- Livingston, S. A., & Lewis, C. (1995). Estimating the consistency and accuracy of classifications based on test scores. *Journal of Educational Measurement*, 32(2), 179–197.
- Lord, F. M. (1980). *Applications of Item Response Theory to Practical Testing Problems*. Erlbaum.
- Lord, F. M. (1980). *Applications of Item Response Theory to Practical Testing Problems*. Lawrence Erlbaum.
- Lord, F. M. (1982). Standard error of an equating by item response theory. *Applied Psychological Measurement*, 6(4), 463–472.
- Lord, F. M., & Wingersky, M. S. (1984). Comparison of IRT true-score and equipercentile observed-score "equatings." *Applied Psychological Measurement*, 8(4), 453–461.
- Lorenzo-Seva, U., Timmerman, M. E., & Kiers, H. A. L. (2011). The Hull method for selecting the number of common factors. *Multivariate Behavioral Research*, 46(2), 340–364.
- Louis, T. A. (1982). Finding the observed information matrix when using the EM algorithm. *JRSS B*, 44, 226–233.
- MacCallum, R. C., Browne, M. W., & Sugawara, H. M. (1996). Power analysis and determination of sample size for covariance structure modeling. *Psychological Methods*, 1(2), 130–149.
- Mantel, N. (1963). Chi-square tests with one degree of freedom: Extensions of the Mantel–Haenszel procedure. *Journal of the American Statistical Association*, 58(303), 690–700.
- Mantel, N., & Haenszel, W. (1959). Statistical aspects of the analysis of data from retrospective studies of disease. *Journal of the National Cancer Institute*, 22(4), 719–748.
- Masters, G. N. (1982). A Rasch model for partial credit scoring. *Psychometrika*, 47, 149–174.
- Maydeu-Olivares, A., & Joe, H. (2005). Limited- and full-information estimation and goodness-of-fit testing in $2^n$ contingency tables: A unified framework. *Journal of the American Statistical Association*, 100(471), 1009–1020.
- Maydeu-Olivares, A., & Joe, H. (2006). Limited information goodness-of-fit testing in multidimensional contingency tables. *Psychometrika*, 71(4), 713–732.
- Maydeu-Olivares, A., & Joe, H. (2014). Assessing approximate fit in categorical data analysis. *Multivariate Behavioral Research*, 49(4), 305–328.
- McLachlan, G. J., & Peel, D. (2000). *Finite Mixture Models*. Wiley.
- Metropolis, N., Rosenbluth, A. W., Rosenbluth, M. N., Teller, A. H., & Teller, E. (1953). Equation of state calculations by fast computing machines. *Journal of Chemical Physics*, 21(6), 1087–1092.
- Meade, A. W. (2010). A taxonomy of effect size measures for the differential functioning of items and scales. *Journal of Applied Psychology*, 95(4), 728–743.
- Mislevy, R. J. (1984). Estimating latent distributions. *Psychometrika*, 49(3), 359–381.
- Mislevy, R. J. (1985). Estimation of latent group effects. *Journal of the American Statistical Association*, 80(392), 993–997.
- Mislevy, R. J. (1986). Bayes modal estimation in item response models. *Psychometrika*, 51, 177–195.
- Mislevy, R. J. (1991). Randomization-based inference about latent variables from complex samples. *Psychometrika*, 56(2), 177–196.
- Muraki, E. (1992). A generalized partial credit model: Application of an EM algorithm. *Applied Psychological Measurement*, 16, 159–176.
- Nandakumar, R., & Stout, W. (1993). Refinements of Stout's procedure for assessing latent trait unidimensionality. *Journal of Educational Statistics*, 18(1), 41–68.
- Neal, R. M. (1998). Suppressing random walks in Markov chain Monte Carlo using ordered overrelaxation. In M. I. Jordan (Ed.), *Learning in Graphical Models* (pp. 205–228). Kluwer.
- Neal, R. M. (2011). MCMC using Hamiltonian dynamics. In S. Brooks, A. Gelman, G. L. Jones, & X.-L. Meng (Eds.), *Handbook of Markov Chain Monte Carlo* (pp. 113–162). Chapman & Hall/CRC.
- Nelsen, R. B. (2006). *An Introduction to Copulas* (2nd ed.). Springer.
- Nikoloulopoulos, A. K., & Joe, H. (2015). Factor copula models for item response data. *Psychometrika*, 80(1), 126–150.
- O'Connor, B. P. (2000). SPSS and SAS programs for determining the number of components using parallel analysis and Velicer's MAP test. *Behavior Research Methods, Instruments, & Computers*, 32(3), 396–402.
- Oakes, D. (1999). Direct calculation of the information matrix via the EM algorithm. *JRSS B*, 61, 479–482.
- Oehlert, G. W. (1992). A note on the delta method. *The American Statistician*, 46(1), 27–29.
- Ogasawara, H. (2001). Standard errors of item response theory equating/linking by response function methods. *Applied Psychological Measurement*, 25(1), 53–67.
- Ogasawara, H. (2003). Asymptotic standard errors of IRT observed-score equating methods. *Psychometrika*, 68(2), 193–211.
- Oka, M., Chen, Y., & Moustaki, I. (2025). Boosting stochastic optimisation for high-dimensional latent variable models. arXiv:2406.09311v3.
- Olsson, U. (1979). Maximum likelihood estimation of the polychoric correlation coefficient. *Psychometrika*, 44(4), 443–460.
- Orlando, M., & Thissen, D. (2000). Likelihood-based item-fit indices for dichotomous item response theory models. *Applied Psychological Measurement*, 24(1), 50–64.
- Orlando, M., & Thissen, D. (2003). Further investigation of the performance of S-X2: An item fit index for use with dichotomous item response theory models. *Applied Psychological Measurement*, 27(4), 289–298.
- Oshima, T. C., Davey, T. C., & Lee, K. (2000). Multidimensional linking: Four practical approaches. *Journal of Educational Measurement*, 37(4), 357–373.
- Owen, D. B. (1956). Tables for computing bivariate normal probabilities. *The Annals of Mathematical Statistics*, 27(4), 1075–1090.
- Penfield, R. D. (2001). Assessing differential item functioning among multiple groups: A comparison of three Mantel–Haenszel procedures. *Applied Measurement in Education*, 14(3), 235–259.
- Penfield, R. D., & Algina, J. (2003). Applying the Liu–Agresti estimator of the cumulative common odds ratio to DIF detection in polytomous items. *Journal of Educational Measurement*, 40(4), 353–370.
- Phillips, A., & Holland, P. W. (1987). Estimators of the variance of the Mantel–Haenszel log-odds-ratio estimate. *Biometrics*, 43(2), 425–431.
- Plackett, R. L. (1954). A reduction formula for normal multivariate integrals. *Biometrika*, 41(3–4), 351–360.
- Polyak, B. T., & Juditsky, A. B. (1992). Acceleration of stochastic approximation by averaging. *SIAM Journal on Control and Optimization*, 30(4), 838–855.
- Press, W. H., Teukolsky, S. A., Vetterling, W. T., & Flannery, B. P. (2007). *Numerical Recipes: The Art of Scientific Computing* (3rd ed.). Cambridge University Press.
- Ramsay, J. O. (1991). Kernel smoothing approaches to nonparametric item characteristic curve estimation. *Psychometrika*, 56(4), 611–630.
- Rao, C. R. (1948). Large sample tests of statistical hypotheses concerning several parameters with applications to problems of estimation. *Mathematical Proceedings of the Cambridge Philosophical Society*, 44(1), 50–57.
- Reckase, M. D. (2009). *Multidimensional Item Response Theory*. Springer.
- Reckase, M. D., & McKinley, R. L. (1991). The discriminating power of items that measure more than one dimension. *Applied Psychological Measurement*, 15(4), 361–373.
- Revelle, W. (2024). *psych: Procedures for psychological, psychometric, and personality research* (R package). Northwestern University.
- Roberts, J. S., Donoghue, J. R., & Laughlin, J. E. (2000). A general item response theory model for unfolding unidimensional polytomous responses. *Applied Psychological Measurement*, 24(1), 3–32.
- Robbins, H., & Monro, S. (1951). A stochastic approximation method. *Annals of Mathematical Statistics*, 22(3), 400–407.
- Roberts, G. O., & Rosenthal, J. S. (1998). Optimal scaling of discrete approximations to Langevin diffusions. *JRSS B*, 60(1), 255–268.
- Roberts, G. O., & Tweedie, R. L. (1996). Exponential convergence of Langevin distributions and their discrete approximations. *Bernoulli*, 2(4), 341–363.
- Robins, J., Breslow, N., & Greenland, S. (1986). Estimators of the Mantel–Haenszel variance consistent in both sparse data and large-strata limiting models. *Biometrics*, 42(2), 311–323.
- Rodriguez, A., Reise, S. P., & Haviland, M. G. (2016). Evaluating bifactor models: Calculating and interpreting statistical indices. *Psychological Methods*, 21(2), 137–150.
- Rost, J. (1990). Rasch models in latent classes: An integration of two approaches to item analysis. *Applied Psychological Measurement*, 14(3), 271–282.
- Rudner, L. M. (2001). Computing the expected proportions of misclassified examinees. *Practical Assessment, Research, and Evaluation*, 7, Article 14.
- Rudner, L. M. (2005). Expected classification accuracy. *Practical Assessment, Research, and Evaluation*, 10, Article 13.
- Ruppert, D. (1988). Efficient estimations from a slowly convergent Robbins–Monro process (Technical Report No. 781). School of Operations Research and Industrial Engineering, Cornell University.
- Ruscio, J., & Kaczetow, W. (2008). Simulating multivariate nonnormal data using an iterative algorithm. *Multivariate Behavioral Research*, 43(3), 355–381.
- Ruscio, J., & Roche, B. (2012). Determining the number of factors to retain in an exploratory factor analysis using comparison data of known factorial structure. *Psychological Assessment*, 24(2), 282–292.
- Samejima, F. (1969). Estimation of latent ability using a response pattern of graded scores. *Psychometrika Monograph*, 17.
- Schilling, S., & Bock, R. D. (2005). High-dimensional maximum marginal likelihood item factor analysis by adaptive quadrature. *Psychometrika*, 70(3), 533–555.
- Schwarz, G. (1978). Estimating the dimension of a model. *The Annals of Statistics*, 6(2), 461–464.
- Sclove, S. L. (1987). Application of model-selection criteria to some problems in multivariate analysis. *Psychometrika*, 52(3), 333–343.
- Self, S. G., & Liang, K.-Y. (1987). Asymptotic properties of maximum likelihood estimators and likelihood ratio tests under nonstandard conditions. *Journal of the American Statistical Association*, 82(398), 605–610.
- Sinharay, S. (2016). Asymptotically correct standardization of person-fit statistics beyond dichotomous items. *Psychometrika*, 81(4), 992–1013.
- Skinner, C. J. (1989). Domain means, regression and multivariate analysis. In C. J. Skinner, D. Holt & T. M. F. Smith (Eds.), *Analysis of Complex Surveys* (pp. 59–87). Wiley.
- Smolyak, S. A. (1963). Quadrature and interpolation formulas for tensor products of certain classes of functions. *Soviet Mathematics Doklady*, 4, 240–243.
- Snijders, T. A. B. (2001). Asymptotic null distribution of person fit statistics with estimated person parameter. *Psychometrika*, 66(3), 331–342.
- Somes, G. W. (1986). The generalized Mantel–Haenszel statistic. *The American Statistician*, 40(2), 106–108.
- Stocking, M. L., & Lord, F. M. (1983). Developing a common metric in item response theory. *Applied Psychological Measurement*, 7(2), 201–210.
- Stout, W. (1987). A nonparametric approach for assessing latent trait unidimensionality. *Psychometrika*, 52(4), 589–617.
- Stout, W. (1990). A new item response theory modeling approach with applications to unidimensionality assessment and ability estimation. *Psychometrika*, 55(2), 293–325.
- Stout, W., Froelich, A. G., & Gao, F. (2001). Using resampling methods to produce an improved DIMTEST procedure. In A. Boomsma, M. A. J. van Duijn, & T. A. B. Snijders (Eds.), *Essays on Item Response Theory* (pp. 357–375). Springer.
- Stucky, B. D., Thissen, D., & Edelen, M. O. (2013). Using logistic approximations of marginal trace lines to develop short assessments. *Applied Psychological Measurement*, 37(1), 41–57.
- Swaminathan, H., & Gifford, J. A. (1986). Bayesian estimation in the three-parameter logistic model. *Psychometrika*, 51, 589–601.
- Swaminathan, H., & Rogers, H. J. (1990). Detecting differential item functioning using logistic regression procedures. *Journal of Educational Measurement*, 27(4), 361–370.
- Tchakaloff, V. (1957). Formules de cubatures mécaniques à coefficients non négatifs. *Bulletin des Sciences Mathématiques*, 81, 123–134.
- Thissen, D., & Wainer, H. (Eds.). (2001). *Test Scoring*. Lawrence Erlbaum Associates.
- Thissen, D., Cai, L., & Bock, R. D. (2010). The nominal categories item response model. In M. L. Nering & R. Ostini (Eds.), *Handbook of Polytomous Item Response Theory Models* (pp. 43–75). Routledge.
- Thissen, D., Pommerich, M., Billeaud, K., & Williams, V. S. L. (1995). Item response theory for scores on tests including polytomous items with ordered responses. *Applied Psychological Measurement*, 19(1), 39–49.
- Thissen, D., Steinberg, L., & Wainer, H. (1993). Detection of differential item functioning using the parameters of item response models. In P. W. Holland & H. Wainer (Eds.), *Differential Item Functioning* (pp. 67–113). Erlbaum.
- Tollenaar, N., & Mooijaart, A. (2003). Type I errors and power of the parametric bootstrap goodness-of-fit test: Full and limited information. *British Journal of Mathematical and Statistical Psychology*, 56(2), 271–288.
- Varadhan, R., & Roland, C. (2008). Simple and globally convergent methods for accelerating the convergence of any EM algorithm. *Scand. J. Statist.*, 35, 335–353.
- Velicer, W. F. (1976). Determining the number of components from the matrix of partial correlations. *Psychometrika*, 41(3), 321–327.
- Velicer, W. F., Eaton, C. A., & Fava, J. L. (2000). Construct explication through factor or component analysis: A review and evaluation of alternative procedures for determining the number of factors or components. In R. D. Goffin & E. Helmes (Eds.), *Problems and Solutions in Human Assessment* (pp. 41–71). Kluwer.
- Venzon, D. J., & Moolgavkar, S. H. (1988). A method for computing profile-likelihood-based confidence intervals. *Applied Statistics*, 37(1), 87–94.
- Volkova, A. Y. (1996). A refinement of the central limit theorem for sums of independent random indicators. *Theory of Probability and Its Applications*, 40(4), 791–794.
- Wald, A. (1943). Tests of statistical hypotheses concerning several parameters when the number of observations is large. *Transactions of the American Mathematical Society*, 54(3), 426–482.
- Wang, C. (2015). On latent trait estimation in multidimensional compensatory item response models. *Psychometrika*, 80(2), 428–449.
- Warm, T. A. (1989). Weighted likelihood estimation of ability in item response theory. *Psychometrika*, 54(3), 427–450.
- White, H. (1982). Maximum likelihood estimation of misspecified models. *Econometrica*, 50(1), 1–25.
- Williams, R. L. (2000). A note on robust variance estimation for cluster-correlated data. *Biometrics*, 56(2), 645–646.
- Wilks, S. S. (1938). The large-sample distribution of the likelihood ratio for testing composite hypotheses. *The Annals of Mathematical Statistics*, 9(1), 60–62.
- Woods, C. M. (2007). Empirical histograms in item response theory with ordinal data. *Educational and Psychological Measurement*, 67, 73–87.
- Woods, C. M., & Lin, N. (2009). Item response theory with estimation of the latent density using Davidian curves. *Applied Psychological Measurement*, 33, 102–117.
- Wothke, W. (1993). Nonpositive definite matrices in structural modeling. In K. A. Bollen & J. S. Long (Eds.), *Testing Structural Equation Models* (pp. 256–293). Sage.
- Wright, B. D., & Masters, G. N. (1982). *Rating Scale Analysis*. MESA Press.
- Wu, M. L., Adams, R. J., Wilson, M. R., & Haldane, S. A. (2007). *ACER ConQuest Version 2: Generalised Item Response Modelling Software*. Australian Council for Educational Research.
- Yates, A. (1987). *Multivariate exploratory data analysis: A perspective on exploratory factor analysis*. State University of New York Press.
- Yen, W. M. (1981). Using simulation results to choose a latent trait model. *Applied Psychological Measurement*, 5(2), 245–262.
- Yen, W. M. (1984). Effects of local item dependence on the fit and equating performance of the three-parameter logistic model. *Applied Psychological Measurement*, 8(2), 125–145.
- Yu, Y., & Meng, X.-L. (2011). To center or not to center: That is not the question—An ancillarity–sufficiency interweaving strategy (ASIS) for boosting MCMC efficiency. *Journal of Computational and Graphical Statistics*, 20(3), 531–570.
- Zhang, D., & Davidian, M. (2001). Linear mixed models with flexible distributions of random effects for longitudinal data. *Biometrics*, 57, 795–802.
- Zhang, J. (2007). Conditional covariance theory and DETECT for polytomous items. *Psychometrika*, 72(1), 69–91.
- Zhang, J., & Stout, W. (1999). The theoretical DETECT index of dimensionality and its application to approximate simple structure. *Psychometrika*, 64(2), 213–249.
- Zhang, S., & Chen, Y. (2022). Computation for latent variable model estimation: A unified stochastic proximal framework. *Psychometrika*, 87(4), 1473–1502.
- Zheng, C., Meng, X., Guo, S., & Liu, Z. (2018). Expectation-maximization-maximization: A feasible MLE algorithm for the three-parameter logistic model based on a mixture modeling reformulation. *Frontiers in Psychology*, 8, 2302. https://doi.org/10.3389/fpsyg.2017.02302
- Zieky, M. (1993). Practical questions in the use of DIF statistics in test development. In P. W. Holland & H. Wainer (Eds.), *Differential Item Functioning* (pp. 337–347). Erlbaum.
- Zumbo, B. D. (1999). *A Handbook on the Theory and Methods of Differential Item Functioning (DIF): Logistic Regression Modeling as a Unitary Framework for Binary and Likert-Type (Ordinal) Item Scores*. Directorate of Human Resources Research and Evaluation, Department of National Defense (Canada).
- Zumbo, B. D., & Thomas, D. R. (1997). *A Measure of Effect Size for a Model-Based Approach for Studying DIF*. Edgeworth Laboratory for Quantitative Behavioral Science, University of Northern British Columbia.
- Zwick, R. (2012). A review of ETS differential item functioning assessment procedures: Flagging rules, minimum sample size requirements, and criterion refinement. *ETS Research Report Series*, 2012(1), i–30.
