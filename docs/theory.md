# Theory

English | [日本語](theory.ja.md)

The ideas behind flexpyirt, in brief: what the models are, what is maximized, how the EM algorithm
does it, and where standard errors, scores, fit statistics, linking constants, summed-score tables and dimensionality checks
come from. Each
section ends with a pointer to the [user guide](guide.md) section that shows the code. For full
treatments see the references at the end (e.g. Baker & Kim, 2004; Chalmers, 2012).

1. [Item response models](#1-item-response-models)
2. [Marginal likelihood](#2-marginal-likelihood)
3. [Identification](#3-identification)
4. [The Bock–Aitkin EM algorithm](#4-the-bockaitkin-em-algorithm)
5. [Latent distributions](#5-latent-distributions)
6. [Multiple groups and FIPC](#6-multiple-groups-and-fipc)
7. [Priors and MAP estimation](#7-priors-and-map-estimation)
8. [Missing responses](#8-missing-responses)
9. [Standard errors](#9-standard-errors)
10. [Scoring respondents](#10-scoring-respondents)
11. [Model fit and DIF](#11-model-fit-and-dif)
12. [Scale linking](#12-scale-linking)
13. [Bifactor and two-tier models](#13-bifactor-and-two-tier-models)
14. [Sampling weights](#14-sampling-weights)
15. [Summed scores, information and reliability](#15-summed-scores-information-and-reliability)
16. [Local dependence and dimensionality](#16-local-dependence-and-dimensionality)
17. [Estimation with many factors](#17-estimation-with-many-factors)
18. [Exploratory factor models and rotation](#18-exploratory-factor-models-and-rotation)
19. [Projective IRT](#19-projective-irt)
20. [Classical item analysis](#20-classical-item-analysis)
21. [Copula models](#21-copula-models)

**Notation.** Respondents $i=1,\dots,N$, items $j=1,\dots,J$, response $y_{ij}\in\{0,\dots,K_j-1\}$,
latent trait $\theta$ (a vector $\boldsymbol\theta$ in multidimensional models), groups
$g=1,\dots,G$. $\sigma(z)=1/(1+e^{-z})$ is the logistic function. $\xi_j$ are the parameters of
item $j$ and $\eta$ the vector of all free parameters.

## 1. Item response models

An item response model gives the probability of each response category as a function of
$\theta$. flexpyirt uses the **slope–intercept** form (as mirt does): the linear predictor is
$z=a\theta+d$ with slope $a$ and intercept $d$.

| Model | Category probabilities | Notes |
|---|---|---|
| 2PL (Birnbaum, 1968) | $P(y=1\mid\theta)=\sigma(a\theta+d)$ | |
| Rasch (Rasch, 1960) | $P(y=1\mid\theta)=\sigma(\theta+d)$ | $a=1$; the latent variance carries the scale |
| 3PL / 4PL | $P(y=1\mid\theta)=g+(u-g)\,\sigma(a\theta+d)$ | lower asymptote $g$ ("guessing"), upper asymptote $u$ ($u=1$ in 3PL) |
| GRM (Samejima, 1969) | $P(y\ge k\mid\theta)=\sigma(a\theta+d_k)$, $P(y=k)=P(y\ge k)-P(y\ge k+1)$ | ordered intercepts $d_1>\dots>d_{K-1}$ |
| GPCM (Muraki, 1992) | $P(y=k\mid\theta)\propto\exp(k\,a\theta+d_k)$, $d_0=0$ | adjacent-category logits $\log\frac{P(y=k)}{P(y=k-1)}=a\theta+d_k-d_{k-1}$ |
| PCM (Masters, 1982) | GPCM with $a=1$ | |
| Nominal (Bock, 1972) | $P(y=k\mid\theta)\propto\exp(a\,\mathrm{ak}_k\,\theta+d_k)$ | unordered categories; scoring coefficients $\mathrm{ak}_0=0$, $\mathrm{ak}_{K-1}=K-1$, $d_0=0$ (Thissen, Cai & Bock, 2010) |

**IRT (difficulty) parameterization.** Writing $a\theta+d=a(\theta-b)$ gives the familiar
difficulty $b=-d/a$: the $\theta$ at which $P(y=1)=1/2$ in the 2PL. Likewise $b_k=-d_k/a$ is the
GRM category boundary, and $b_k=-(d_k-d_{k-1})/a$ is the GPCM/PCM step difficulty (where adjacent
categories are equally likely). flexpyirt estimates $(a,d)$, which behaves better numerically
(it is defined at $a=0$), and reports $b$ for display with delta-method standard errors
([section 9](#9-standard-errors)).

**The constant $D=1.7$.** Some programs write $\sigma(1.7\,a(\theta-b))$ so that the logistic curve
approximates the normal ogive. flexpyirt (like mirt) uses no such constant; slopes from a
"$D=1.7$" program are $1.7$ times smaller than flexpyirt's.

**Multidimensional models.** With $D$ factors, $z=\mathbf a^\top\boldsymbol\theta+d$ with a slope
per factor ($a_1,\dots,a_D$), and $\boldsymbol\theta$ follows a multivariate normal distribution.
In a *confirmatory* model each item loads only on the factors you declare; the other slopes are
fixed at 0. Bifactor and two-tier models are confirmatory models with a structure that allows many
factors ([section 13](#13-bifactor-and-two-tier-models)).

**Information.** The Fisher information of an item tells how precisely it measures at each
$\theta$; for the 2PL it is $I_j(\theta)=a_j^2P_j(\theta)\{1-P_j(\theta)\}$, largest at
$\theta=b_j$. The test information $I(\theta)=\sum_jI_j(\theta)$ appears in the WLE
([section 10](#10-scoring-respondents)) and in reliability ([section 15](#15-summed-scores-information-and-reliability)). With several factors the information is a matrix,
$\mathbf I_j(\boldsymbol\theta)=\sum_kP_{jk}\,\nabla\log P_{jk}\,\nabla\log P_{jk}^\top$; for the
multidimensional 2PL it is $P_j(1-P_j)\,\mathbf a_j\mathbf a_j^\top$, so an item informs only along
its slope vector $\mathbf a_j$. The information in a direction $\mathbf u$ ($\|\mathbf u\|=1$) is
$\mathbf u^\top\mathbf I(\boldsymbol\theta)\mathbf u$ (Reckase & McKinley, 1991; Reckase, 2009).

Guide: [section 3](guide.md#3-specifying-a-model).

**Explanatory item models.** An item parameter can itself be modeled: in the linear logistic test
model the Rasch intercepts are $d_j=\mathbf q_j^\top\boldsymbol\beta$, with item features
$\mathbf q_j$ (for example the cognitive operations an item requires) and their effects
$\boldsymbol\beta$ (Fischer, 1973; Embretson, 1999; De Boeck & Wilson, 2004). The linear
partial credit model does the same for the category intercepts of polytomous items,
$d_{jk}=\mathbf q_{jk}^\top\boldsymbol\beta$ (Fischer & Ponocny, 1994). The likelihood is
that of the item model with $\mathbf q_j^\top\boldsymbol\beta$ substituted, so the same EM
applies, with the M-step over $\boldsymbol\beta$.

## 2. Marginal likelihood

**Local independence.** Given $\theta$, responses to different items are independent, so the
likelihood of respondent $i$'s response pattern $\mathbf y_i$ is

$$L(\mathbf y_i\mid\theta)=\prod_j P_j(y_{ij}\mid\theta;\xi_j).$$

**Marginal maximum likelihood (MML).** The person parameters $\theta_i$ are not estimated
together with the items (that would give inconsistent item estimates as $N$ grows). Instead
$\theta$ is treated as a random draw from a population distribution $f(\theta)$ and integrated out
(Bock & Lieberman, 1970; Bock & Aitkin, 1981):

$$\ell(\eta)=\sum_{i=1}^N\log\int L(\mathbf y_i\mid\theta)\,f(\theta)\,d\theta .$$

The item parameters and the parameters of $f$ (its mean and variance, or its shape) are estimated
by maximizing $\ell$.

**Quadrature.** The integral is replaced by a sum over nodes $\theta_1,\dots,\theta_Q$ with weights
$w_q$:

$$\ell(\eta)\approx\sum_i\log\sum_{q=1}^Q L(\mathbf y_i\mid\theta_q)\,w_q .$$

The default grid is 61 equally spaced nodes on $[-6,6]$, with $w_q$ proportional to the density
$f(\theta_q)$ and normalized to sum to 1 on the grid. **This discretized likelihood is the
quantity flexpyirt maximizes exactly** and reports as `loglik`. Respondents with the same
response pattern contribute identical terms, so patterns are counted once with their frequency.
Gauss–Hermite quadrature is an alternative for normal $f$. Multidimensional models use the
Cartesian product of a one-dimensional grid, which is feasible for up to about three factors;
[section 17](#17-estimation-with-many-factors) describes what replaces it beyond that.

Because the weights are normalized on a finite grid, a normal distribution whose mean is far from
0 or whose variance is large is cut off at the grid ends. The reported `var` is the parameter of
the normal density before the cut; the distribution on the grid has a slightly smaller variance.
Widening the grid makes the cut-off negligible (guide
[section 13](guide.md#13-choosing-the-quadrature-grid)).

## 3. Identification

The location and unit of $\theta$ are arbitrary. For any $m$ and $s>0$, replacing $\theta$ by
$\theta^*=s\theta+m$ and the item parameters by $a^*=a/s$, $d^*=d-am/s$ leaves every response
probability unchanged, because $a^*\theta^*+d^*=a\theta+d$. Something has to fix the scale:

- **Default**: the latent distribution is $N(0,1)$ (fixed mean and variance).
- **Rasch / PCM**: slopes are fixed at 1, which fixes the unit, so the latent **variance is
  estimated** and only the mean is fixed at 0.
- **Fixed items (FIPC)**: items fixed at known values carry the scale of the item bank, so the
  latent mean and variance can be estimated.
- **Multiple groups**: the reference group is fixed; a focal group's mean and variance are
  identified through anchor items whose parameters are equal across groups.

The general rule: a free latent variance needs at least one fixed nonzero slope (in the same
connected set of groups), and a free latent mean needs at least one fixed intercept. flexpyirt
checks this before fitting and raises `IdentificationError` otherwise. In confirmatory
multidimensional models, the zero loadings also remove the rotational indeterminacy of
$\boldsymbol\theta$.

Guide: [section 8](guide.md#8-latent-distributions-and-identification).

## 4. The Bock–Aitkin EM algorithm

Maximizing $\ell(\eta)$ directly is awkward because of the log of a sum. The EM algorithm
(Dempster, Laird & Rubin, 1977) applied to IRT by Bock & Aitkin (1981) treats the node at which
each respondent "sits" as missing data and alternates two steps.

**E-step.** With the current parameters $\eta'$, compute each pattern's posterior weights over the
nodes,

$$h_{iq}=\frac{L(\mathbf y_i\mid\theta_q)\,w_q}{\sum_{q'}L(\mathbf y_i\mid\theta_{q'})\,w_{q'}},$$

and from them the **expected counts** ("artificial data"): the expected number of respondents at
node $q$ and the expected number of them choosing category $k$ of item $j$,

$$\bar n_q=\sum_i h_{iq},\qquad \bar r_{jkq}=\sum_i h_{iq}\,\mathbf 1[y_{ij}=k].$$

**M-step.** Maximize the expected complete-data log-likelihood

$$Q(\eta\mid\eta')=\sum_j\sum_q\sum_k\bar r_{jkq}\log P_{jk}(\theta_q;\xi_j)+\sum_q\bar n_q\log w_q .$$

It separates into one small problem per item (the first term) and one for the latent
distribution (the second term). flexpyirt solves each item's problem with a few Newton steps,
using gradients and Hessians from automatic differentiation, and a line search that never lets
$Q$ decrease.

**Monotonicity.** Since $\ell(\eta)=Q(\eta\mid\eta')-H(\eta\mid\eta')$ with $H$ maximized at
$\eta=\eta'$, any step that increases $Q$ also increases $\ell$ (a *generalized* EM). The
log-likelihood therefore never decreases from one iteration to the next; `history["loglik"]`
lets you check this.

**The latent distribution's M-step.** With a normal $f$ the weights are
$w_q(\mu,\sigma^2)\propto\phi(\theta_q;\mu,\sigma^2)$ normalized on the grid. A common shortcut is
to set $\mu$ and $\sigma^2$ to the mean and variance of the expected counts $\bar n_q$; that
maximizes the *continuous* normal likelihood, not the discretized one, and so is not an exact EM
step. flexpyirt maximizes $\sum_q\bar n_q\log w_q(\mu,\sigma^2)$ exactly. The two agree when the
grid comfortably covers the distribution, and differ slightly when the grid cuts it off (this is
the source of small differences from mirt; see [Accuracy and validation](accuracy.md)).

**Convergence.** EM stops when the largest absolute change in any free parameter between two
iterations falls below `tol` (default $10^{-4}$, the same rule as mirt's `TOL`).

**SQUAREM.** EM converges linearly and can be slow when the latent distribution is weakly
determined (free variance, several groups, histograms). SQUAREM (Varadhan & Roland, 2008)
extrapolates along the EM path: with $F$ the EM map, $\mathbf r=F(\eta)-\eta$ and
$\mathbf v=F(F(\eta))-2F(\eta)+\eta$, it moves to $\eta-2\alpha\mathbf r+\alpha^2\mathbf v$ with
$\alpha=-\lVert\mathbf r\rVert/\lVert\mathbf v\rVert$, then applies one stabilizing EM step. If the
extrapolated point is infeasible or lowers the log-likelihood, flexpyirt falls back to the plain
EM point, so monotonicity is kept and the fixed point is the same.

**Anderson acceleration.** An alternative to SQUAREM (`BAEM(anderson=True)`; Anderson, 1965;
Henderson & Varadhan, 2019). It keeps the last five EM steps with their residuals
$\mathbf f_k=F(\eta_k)-\eta_k$ and takes as the next iterate the combination of the stored EM steps
whose combined residual is smallest in the least-squares sense. The combination is formed on the
$\operatorname{logit}$ / $\log$ scales of the bounded parameters and costs one EM evaluation per
iteration. A candidate that leaves the bounds or lowers the log-likelihood is rejected and the
stored steps are discarded, so the next iterate is a plain EM step: monotonicity is kept and the
fixed point is the same.

Guide: [section 4](guide.md#4-fitting).

## 5. Latent distributions

The latent distribution $f(\theta)$ is a model for the population, not only a device for
integration. If the true distribution is skewed or bimodal, assuming normality can bias the item
parameters (Woods, 2007). flexpyirt offers four forms.

- **Normal** $N(\mu,\sigma^2)$: two parameters.
- **Empirical histogram (EH)** (Bock & Aitkin, 1981; Woods, 2007): the weights $w_1,\dots,w_Q$ are
  themselves free parameters. The M-step maximizes $\sum_q\bar n_q\log w_q$ over the probability
  simplex, giving $w_q=\bar n_q/N$ (with a tiny floor). Because a histogram has a free location and
  scale, flexpyirt constrains the reference group's histogram to mean 0 and variance 1 *within* the
  M-step (an exact constrained maximization, which keeps EM monotone) unless fixed items set the
  scale. EH is flexible but has $Q-1$ parameters, so it needs large samples.
- **Davidian curves** (Zhang & Davidian, 2001; Woods & Lin, 2009): a smooth
  seminonparametric density $h_k(z)=P_k(z)^2\varphi(z)$, a squared polynomial of degree $k$
  times the standard normal density. The polynomial coefficients are constrained to the unit
  sphere (so $h_k$ integrates to 1) and parameterized by $k$ angles; all angles 0 is the normal
  distribution. flexpyirt standardizes the curve analytically so that its mean and variance are
  exactly $\mu$ and $\sigma^2$ for any shape, which separates shape from location and scale. The
  degree $k$ (1–10) is usually chosen by AIC or BIC.
- **Normal mixtures** (Mislevy, 1984): $f(\theta)=\sum_c\pi_c\,N(\mu_c,\sigma_c^2)$ with $k$
  components and one common set of item parameters, suited to populations made of
  subpopulations. The mixture is standardized to mean $\mu$ and variance $\sigma^2$ in the same
  way. Components are exchangeable (their numbering is arbitrary) and the likelihood can have
  several local maxima, so refitting from several starts is advisable.

Near the normal distribution the shape parameters of Davidian curves and mixtures are poorly
determined, and likelihood-ratio tests against the normal model do not follow their usual
$\chi^2$ distribution; compare models by AIC / BIC instead.

**Latent regression** (Mislevy, 1985) replaces the single population distribution by one per
respondent, $\theta_i\sim N(\mu+\mathbf x_i^\top\boldsymbol\beta,\sigma^2)$, with person
covariates $\mathbf x_i$. The E-step uses each respondent's own prior weights on the grid, and
the M-step maximizes $\sum_i\sum_q h_{iq}\log w_{iq}(\mu,\sigma^2,\boldsymbol\beta)$, a weighted
regression of the posterior on the covariates. Posterior draws from this model (plausible values)
are conditioned on the covariates, which keeps secondary analyses of them unbiased (Mislevy,
1991). With several groups each group has its own intercept and residual variance, and the
coefficients are shared unless they are freed per group. An analysis is run on each set of
plausible values and the results are combined by Rubin's (1987) rules: the pooled estimate is the
mean of the estimates, and its variance adds the mean sampling variance and $(1+1/M)$ times the
variance of the estimates across the $M$ sets, which carries the measurement error of $\theta$.

Guide: [section 8](guide.md#8-latent-distributions-and-identification).

## 6. Multiple groups and FIPC

**Multiple-group calibration** (Bock & Zimowski, 1997) fits several populations at once, each with
its own latent distribution $f_g$. The marginal log-likelihood is the sum over groups,
$\ell=\sum_g\sum_{i\in g}\log\sum_q L(\mathbf y_i\mid\theta_q)w_{gq}$. Item parameters may differ by
group, except for **anchor items** constrained equal across groups; the anchors put all groups on
the reference group's scale, so the focal groups' means and variances become estimable.
Equality constraints are implemented by letting several parameters share one free parameter, so
the item-wise M-step is kept.

**Differential item functioning (DIF).** An item shows DIF when respondents with the same $\theta$
but from different groups have different response probabilities. With anchors linking the scales,
DIF is tested by comparing a model in which the item's parameters are free across groups with one
in which they are equal ([section 11](#11-model-fit-and-dif)).

**Fixed item parameter calibration (FIPC)** (Kim, 2006) puts new items on an existing item bank's
scale: the bank items are fixed at their known values and the new items and the latent mean and
variance are estimated in one EM run. Keeping the latent distribution at $N(0,1)$ would contradict
the fixed items whenever the new sample differs from the bank's calibration sample, so the latent
distribution is updated at every iteration (Kim's "multiple weights updating, multiple EM cycles"
method).

Guide: [section 9](guide.md#9-multiple-groups), [section 10](guide.md#10-fixed-item-parameter-calibration-fipc).

## 7. Priors and MAP estimation

Small samples, or items whose responses barely constrain a parameter (e.g. the 3PL lower
asymptote), can give unstable or boundary estimates. Bayes modal estimation (Mislevy, 1986)
adds log prior densities to the objective and maximizes the log posterior

$$\ell(\eta)+\log\pi(\eta).$$

In EM, the prior simply enters the M-step: each item maximizes $Q_j(\xi_j)+\log\pi(\xi_j)$, and
EM is monotone in the log posterior. Priors are defined on the natural parameter scale (e.g. a
Beta prior on $g$ itself, a log-normal prior on $a$), without a Jacobian term, as in mirt. The
result is a posterior mode, so the log-likelihood at that point is not the maximum; AIC and BIC
then lose their usual meaning, and flexpyirt warns if you request them.

Guide: [section 11](guide.md#11-priors-and-map-estimation).

## 8. Missing responses

A missing response simply drops out of the likelihood: the product
$L(\mathbf y_i\mid\theta)=\prod_jP_j(y_{ij}\mid\theta)$ runs over the observed items only. This is valid when responses are **missing at random**
(Rubin, 1976): whether a response is missing may depend on observed quantities (including the
group or which test form was administered), but not on the unobserved response itself given those.
Planned missingness from incomplete designs (different forms with common items) satisfies this.
Omitted or not-reached responses that depend on the respondent's ability may not, and are better
handled by scoring them explicitly or with a model for the missingness.

## 9. Standard errors

Asymptotic standard errors come from the inverse of the **observed information matrix**
$I(\hat\eta)=-\partial^2\ell/\partial\eta\,\partial\eta^\top$ at the estimate (plus
$-\partial^2\log\pi/\partial\eta\,\partial\eta^\top$ under MAP).

- **Hessian** (`se="hessian"`): the second derivatives of the marginal log-likelihood, computed
  directly by automatic differentiation.
- **Oakes' identity** (Oakes, 1999; `se="oakes"`, the default): the same matrix computed from the
  EM objective,

    $$I(\hat\eta)=-\left[\frac{\partial^2Q(\eta\mid\eta')}{\partial\eta\,\partial\eta^\top}+\frac{\partial^2Q(\eta\mid\eta')}{\partial\eta\,\partial\eta'^\top}\right]_{\eta=\eta'=\hat\eta}.$$

    The first term is the complete-data information, the second corrects for the information lost
    because $\theta$ is unobserved (Louis, 1982, gives an equivalent form). With automatic
    differentiation both terms are exact, so the two methods agree up to rounding.

Both are only meaningful at a converged interior solution. If the matrix is not positive definite
(an estimate on a boundary, weak identification), flexpyirt reports NaN.

**Cross-product and sandwich.** Let $s_i=\partial\log L_i/\partial\eta$ be the score of
respondent $i$ at the estimate and $B=\sum_i s_is_i^\top$ their cross-product. When the model is
correct, $B$ and $I$ estimate the same matrix (the information equality), so $B^{-1}$ is another
covariance estimate (`se="crossprod"`). When the model is not correct the two differ, the
estimator converges to the parameter that best approximates the truth, and its covariance is the
**sandwich** (Huber, 1967; White, 1982; `se="sandwich"`)

$$\operatorname{Var}(\hat\eta)\approx I(\hat\eta)^{-1}\,B\,I(\hat\eta)^{-1},$$

which reduces to $I^{-1}$ under the information equality. Under MAP the prior's curvature
$-\partial^2\log\pi/\partial\eta\,\partial\eta^\top$ is added to $B$ as it is to $I$, so the three
estimates still coincide for a correct model. The scores are exact (automatic differentiation of
each response pattern's marginal likelihood). Respondents are assumed to be independent; for
sampling weights see [section 14](#14-sampling-weights).

**Delta method.** For a function $b=h(\eta)$ such as $b=-d/a$,
$\operatorname{Var}(\hat b)\approx\nabla h^\top\,\operatorname{Var}(\hat\eta)\,\nabla h$. flexpyirt uses
this for the displayed IRT thresholds and for the standardized mixture components.

**Bootstrap.** Resampling replaces the asymptotic covariance by the spread of re-estimates on
data sets drawn like the original: from the fitted model (parametric) or from the respondents
(nonparametric; Efron & Tibshirani, 1993). It also gives the distribution of any statistic of a
fit and its data under the fitted model, so $p$-values of fit statistics without a known
reference distribution (Tollenaar & Mooijaart, 2003). The percentile interval is
$[\hat\vartheta^*_{(\alpha/2)},\hat\vartheta^*_{(1-\alpha/2)}]$, and the $p$-value
$(1+\#\{T^*_b\ge T\})/(1+B)$ (Davison & Hinkley, 1997).

**Wald tests and profile likelihood.** With the asymptotic covariance $\mathbf V$, a hypothesis
$g(\boldsymbol\eta)=\mathbf c$ is tested by $W=(g-\mathbf c)^\top(\mathbf G\mathbf V\mathbf G^\top)^{-1}
(g-\mathbf c)\sim\chi^2_r$ with $\mathbf G=\partial g/\partial\boldsymbol\eta^\top$ (Wald, 1943). A
profile-likelihood interval inverts the likelihood-ratio test instead:
$\{v:2[\ell(\hat{\boldsymbol\eta})-\max_{\eta_{-k}}\ell(\eta_k=v,\eta_{-k})]\le\chi^2_{1}\}$. It is
invariant to reparameterization and follows the shape of the likelihood, which matters for
skewed or bounded parameters (Venzon & Moolgavkar, 1988; Chalmers, Pek & Liu, 2017).

Guide: [section 6](guide.md#6-standard-errors).

## 10. Scoring respondents

Once the items are calibrated, each respondent's $\theta$ is estimated with the item parameters
treated as known.

| Method | Estimate | Standard error |
|---|---|---|
| EAP (Bock & Mislevy, 1982) | posterior mean $\hat\theta=\sum_q\theta_q h_q$ on the quadrature grid | posterior SD |
| MAP | posterior mode: maximizes $\log L(\mathbf y\mid\theta)+\log\phi(\theta;\mu,\sigma^2)$ | $\{-\partial^2/\partial\theta^2\}^{-1/2}$ at the mode |
| ML | maximizes $\log L(\mathbf y\mid\theta)$ | $I(\hat\theta)^{-1/2}$ from the observed information |
| WLE (Warm, 1989) | solves $\partial\log L/\partial\theta+I'(\theta)/\{2I(\theta)\}=0$ | from the curvature of the weighted likelihood |
| PV (Mislevy, 1991) | random draws from each respondent's posterior | — |

- **Bayesian scores** (EAP, MAP) use the estimated population distribution as the prior. They have
  the smallest mean squared error for individuals but are shrunk toward the group mean, more so
  for short tests; their variance underestimates the population variance.
- **ML** uses no prior, so it is not shrunk, but it has a bias of order $1/J$ in short tests and is
  infinite for all-lowest or all-highest patterns. **WLE**
  (equivalently, maximizing $\log L+\tfrac12\log I(\theta)$; Firth, 1993) removes the leading
  $O(1/J)$ bias of ML and stays finite.
- **Plausible values** are for population-level analyses (means, regressions): analysing each set
  of draws and combining the results with Rubin's rules propagates measurement error correctly,
  which point estimates do not.

Guide: [section 7](guide.md#7-scoring).

## 11. Model fit and DIF

**Information criteria.** $\mathrm{AIC}=-2\ell+2k$ and $\mathrm{BIC}=-2\ell+k\log N$, with $k$ free
parameters, compare models fitted to the same data (smaller is better); BIC penalizes complexity
more.

**Likelihood-ratio tests.** For nested models,
$G^2=2(\ell_{\text{larger}}-\ell_{\text{smaller}})$ is approximately $\chi^2$ with degrees of freedom
equal to the difference in free parameters, provided the smaller model is not on the boundary of
the larger one (which fails, for example, when testing a latent shape against the normal
distribution). DIF tests use this, one item at a time.

**DIF screening and effect sizes.** The Wald test is the large-sample equivalent of the
likelihood-ratio test computed from one fit: with $\mathbf L\boldsymbol\eta$ the differences of an
item's parameters between groups and $\mathbf V$ their covariance,
$W=(\mathbf L\boldsymbol\eta)^\top(\mathbf L\mathbf V\mathbf L^\top)^{-1}\mathbf L\boldsymbol\eta$
(Lord, 1980). Testing every item needs anchors, and anchors that themselves show DIF bias every
test, so screening purifies the anchor set: items flagged in one round are freed and the rest
retested until the flags stop changing (Candell & Drasgow, 1988; Kopf, Zeileis & Strobl, 2015).
How large a difference is follows from the expected item scores of the two groups,
$D(\theta)=E_f(\theta)-E_r(\theta)$, averaged over the focal latent distribution, signed (where
differences of opposite sign cancel) or unsigned (Chalmers, 2018), or standardized at the focal
respondents' scores (Meade, 2010).

**Item fit: S-X2** (Orlando & Thissen, 2000). Respondents are grouped by summed score $s$. For each
score and category, the observed proportion choosing category $k$ of item $j$ is compared with
the model-implied proportion

$$E_{jk}(s)=\frac{\sum_qP_{jk}(\theta_q)\,L_{-j}(s-k\mid\theta_q)\,w_q}{\sum_qL(s\mid\theta_q)\,w_q},$$

where $L(s\mid\theta)$ is the probability of summed score $s$ (from the Lord–Wingersky recursion)
and $L_{-j}$ the same without item $j$. Grouping by the observed summed score, instead of by
estimated $\theta$, makes the statistic approximately $\chi^2$ after sparse cells are collapsed.

**Limited-information fit: $M_2$** (Maydeu-Olivares & Joe, 2005, 2006). Full-information
goodness-of-fit tests over all $\prod_jK_j$ response patterns break down because most patterns are
never observed. $M_2$ uses only the first- and second-order margins (item means and pairwise
cross-products). With $\mathbf e_2$ the residuals of those margins, $\Xi_2$ their asymptotic
covariance and $\Delta_2$ their derivatives with respect to the parameters,

$$M_2=N\,\mathbf e_2^\top C_2\,\mathbf e_2,\qquad C_2=\Xi_2^{-1}-\Xi_2^{-1}\Delta_2(\Delta_2^\top\Xi_2^{-1}\Delta_2)^{-1}\Delta_2^\top\Xi_2^{-1},$$

which is approximately $\chi^2$ with (number of margins − number of parameters) degrees of freedom.
The RMSEA derived from it measures approximate fit on a sample-size-free scale.
The reference distribution only needs the parameter estimates to be consistent, so $M_2$ applies
unchanged to MAP estimates. With several groups the margins of all groups are tested together.
With missing responses each margin is computed from the respondents who answered its items, and
$\Xi_2$ is adjusted for how many respondents answered each combination of items; this is valid
when responses are missing completely at random.

Guide: [section 5](guide.md#5-reading-the-results), [section 9](guide.md#9-multiple-groups).

**Score tests.** The Lagrange multiplier (score) test of releasing constraints uses only the
restricted estimates $\tilde{\boldsymbol\eta}$: with the score $\mathbf s$ and the observed
information $\mathbf I$ of the released model there, $LM=\mathbf s^\top\mathbf I^{-1}\mathbf s\sim\chi^2_{df}$
(Rao, 1948; Glas, 1998, 1999). When an equality across groups is split, the parameter that stays
shared has a nonzero score too, so the whole score vector enters, not only the released part.

**More indices.** Besides AIC and BIC, model comparison reports the sample-size adjusted BIC,
$\mathrm{SABIC}=-2\ell+k\log\{(N+2)/24\}$ (Sclove, 1987), and the Hannan–Quinn criterion,
$\mathrm{HQ}=-2\ell+2k\log\log N$ (Hannan & Quinn, 1979). Next to $M_2$ and its RMSEA, the SRMSR is
the root mean square of the differences between the observed and the model-implied correlations
of item pairs, and for dichotomous items TLI and CFI compare $M_2$ with its value under a model
of independent items.

**Marginal and conditional likelihood.** The $\ell$ of these criteria is the marginal
log-likelihood, $\ell=\sum_i\ell_i$ with
$\ell_i=\log\int p(\mathbf y_i\mid\theta,\boldsymbol\eta)\,g(\theta)\,d\theta$ the contribution of
respondent $i$. It measures how well the model predicts the responses of a new respondent drawn
from the population. The conditional likelihood $p(\mathbf y_i\mid\theta_i,\boldsymbol\eta)$ at an
estimated or sampled $\theta_i$ measures the prediction of new responses of the same respondents
instead; a criterion built on it has an effective number of parameters that grows with the
number of respondents (Merkle, Furr & Rabe-Hesketh, 2019; Luo et al., 2026). flexpyirt reports the
marginal quantities only.

**Person fit.** A person-fit statistic asks whether one respondent's responses look like the
model's at that respondent's $\hat\theta$. With $P_{jk}=P_{jk}(\hat\theta)$ and the sums over
the answered items, the log-likelihood of the responses is standardized by its mean and variance
under the model (Drasgow, Levine & Williams, 1985):

$$l_0=\sum_j\log P_{jy_j},\qquad l_z=\frac{l_0-\mathrm E(l_0)}{\sqrt{\operatorname{Var}(l_0)}},\qquad
\mathrm E(l_0)=\sum_j\sum_kP_{jk}\log P_{jk}.$$

Large negative values mean responses less likely than the model expects (guessing, careless
responding). Because $\hat\theta$ is estimated from the same responses, $l_z$ has variance below
1 and flags too few respondents. $l_z^*$ (Snijders, 2001; Sinharay, 2016, for polytomous items)
corrects the mean and the variance for the estimation of $\theta$, using the estimating equation
of the ML, MAP or WLE estimator, and is close to $N(0,1)$ under the model.

**Infit and outfit** (Wright & Masters, 1982). With the expected score $E_j=\sum_kk\,P_{jk}$, the
residual $r_j=y_j-E_j$ and the variance $W_j=\sum_k(k-E_j)^2P_{jk}$, all at $\hat\theta$,

$$\mathrm{outfit}=\frac1n\sum\frac{r^2}{W},\qquad\mathrm{infit}=\frac{\sum r^2}{\sum W}.$$

The sums run over the items a respondent answered (person fit) or over the respondents who
answered an item (item fit). Both are near 1 when the model fits. Outfit is the plain mean of
the squared standardized residuals, so it reacts to unexpected responses on items far from
$\hat\theta$; infit weights by the information and reacts to responses near $\hat\theta$. The
mean squares are turned into $z$ values by the Wilson–Hilferty cube-root transformation. Their
reference distribution is derived for Rasch-family models; for other models they are
descriptive.

**Observed-score DIF.** DIF can be screened without an IRT model by matching respondents on an
observed score $S$ (the total score, or the score on anchor items) and comparing the groups at
each score.

- **Mantel–Haenszel** (Mantel & Haenszel, 1959; Holland & Thayer, 1988): for a dichotomous item,
  stratum $k$ is a $2\times2$ table with $A_k,B_k$ reference respondents correct / incorrect,
  $C_k,D_k$ focal ones and $T_k$ in total. The common odds ratio is
  $\hat\alpha_{MH}=\sum_kA_kD_k/T_k\big/\sum_kB_kC_k/T_k$, reported on the ETS delta scale
  $\Delta_{MH}=-2.35\ln\hat\alpha_{MH}$ (negative: harder for the focal group) with the ETS classes
  A / B / C, and tested by a $\chi^2$ with one degree of freedom.
- **Mantel's test** (Mantel, 1963) does the same for ordered polytomous items, comparing the
  focal group's sum of item scores with its expectation in each stratum; the **generalized
  Mantel–Haenszel** test handles several focal groups or unordered categories.
- **Logistic regression** (Swaminathan & Rogers, 1990): nested models
  $\operatorname{logit}P(x=1)=\beta_0+\beta_1S\,[+\beta_2G\,[+\beta_3SG]]$ with the group
  indicator $G$. $\beta_2$ is uniform DIF (the same shift at every score) and $\beta_3$
  non-uniform DIF (a difference that changes with the score); the size of the effect is the gain
  in Nagelkerke's $R^2$.

The matching score contains measurement error and, unless purified, the studied items
themselves. With short tests and groups that differ much in ability, items without DIF can be
flagged, so the effect sizes should be read together with the tests.

Guide: [person fit and infit / outfit](guide.md#person-fit-and-infit--outfit),
[observed-score DIF](guide.md#observed-score-dif-mantelhaenszel-logistic-regression).

## 12. Scale linking

When two test forms are calibrated separately, each on its own $N(0,1)$ scale, their parameters
are on different scales that differ by a linear transformation $\theta^*=A\theta+B$ (section 3).
Common items let you estimate $A$ and $B$. Under the transformation, the source form's
slope–intercept parameters become $a^*=a/A$ and $d^*=d-aB/A$ (for GPCM, $d_k^*=d_k-k\,aB/A$; for
the nominal model, $d_k^*=d_k-\mathrm{ak}_k\,aB/A$ with the scoring coefficients $\mathrm{ak}_k$
unchanged). Asymptotes of the 3PL and 4PL do not change.

**Characteristic-curve methods** choose $(A,B)$ so that the transformed source items reproduce
the target items' response curves over the target population:

- **Haebara** (1980): the squared differences of category response curves,
  $\sum_qw_q\sum_j\sum_k\{P^{\text{tgt}}_{jk}(\theta_q)-P^{\text{src}}_{jk}((\theta_q-B)/A)\}^2$
  (summing over all categories, as extended to polytomous items by Kim & Lee, 2006).
- **Stocking–Lord** (1983): the squared difference of the test characteristic curves (the
  expected summed score over the common items),
  $\sum_qw_q\{T^{\text{tgt}}(\theta_q)-T^{\text{src}}((\theta_q-B)/A)\}^2$.
- **Symmetric versions** (Kim & Lee, 2006) add the same criterion in the reverse direction, so
  linking B to A gives exactly the inverse transformation of linking A to B.
- **Robust Haebara** replaces each squared difference $d^2$ by a loss $\rho(d)$ that grows
  slowly for large $\lvert d\rvert$, so that a few drifted common items have less influence: the
  power loss $(d^2+\varepsilon)^{p/2}$, a smooth $\lvert d\rvert^p$ (He, Cui & Osterlind, 2015;
  Robitzsch, 2020), or the pseudo-Huber loss $2\delta^2(\sqrt{1+(d/\delta)^2}-1)$ (Huber, 1964;
  Jewsbury et al., 2026), which equals $2\delta$ times the power loss with $p=1$,
  $\varepsilon=\delta^2$ up to a constant. Both are smooth, so the standard errors below apply
  to the smoothed estimator. Stocking–Lord sums the items before the loss, so the loss there would
  act on regions of $\theta$, not on items.

Characteristic-curve methods are generally more stable than moment methods (mean/mean,
mean/sigma), which `link()` uses only as starting values (`link_multiple()` also offers two of
them as methods). Standard errors of $(A,B)$ follow from
the delta method applied to the condition that the criterion's gradient is zero (Ogasawara,
2001), propagating the sampling error of both calibrations. A linking is only as good as its
common items: check them for DIF across the two forms first.

**Screening the common items.** An item whose parameters changed between the two calibrations
(item parameter drift) distorts $(A,B)$. After a first linking, each common item is compared
across the forms on the target scale: the difference of its locations
$\delta_j=A\,b_j^{\text{src}}+B-b_j^{\text{tgt}}$ (the mean threshold for a polytomous item), the
log ratio of its slopes, and the root mean squared difference of its two expected score curves
over the target population. The **robust $z$** (Huynh & Meyer, 2010) standardizes a difference
by the median and interquartile range over the common items,
$z_j=(x_j-\operatorname{median}x)/(0.74\,\mathrm{IQR})$, so that the drifted items themselves
hardly move the yardstick. Flagged items are removed and the linking is repeated until no item
is flagged.

**Precision-weighted linking** (van der Linden & Barrett, 2016; Barrett & van der Linden, 2019)
is a moment method that does use the sampling error. For dichotomous items, every common item
identifies both constants on its own: $u_j=a_j^{\text{src}}/a_j^{\text{tgt}}$ and
$v_j=b_j^{\text{tgt}}-u_jb_j^{\text{src}}$. The estimate averages them with weights equal to
their precisions:
$$\hat A=\frac{\sum_j\hat u_j/\hat\sigma_{u_j}^2}{\sum_j1/\hat\sigma_{u_j}^2},\qquad
\hat B=\frac{\sum_j\hat v_j/\hat\sigma_{v_j}^2}{\sum_j1/\hat\sigma_{v_j}^2},$$
with $\hat\sigma_{u_j}$ and $\hat\sigma_{v_j}$ from the delta method on the two calibrations'
covariance matrices.

- Mean/mean averages the slopes before taking their ratio. Precision weighting instead lets the
  precisely estimated items dominate.
- If the item estimates were independent, the precisions would add:
  $\operatorname{SE}(\hat A)=(\sum_j1/\hat\sigma_{u_j}^2)^{-1/2}$. Then each additional common
  item could only reduce the standard error, and the item precisions would show how much each
  anchor is worth.
- Within one calibration the item estimates are correlated, so flexpyirt computes the standard
  errors from the full covariance matrix and holds the weights fixed. This is exact to first
  order.

The papers derive the method for dichotomous items. flexpyirt extends it to graded and
generalized partial credit items by the same principle: every parameter that carries the scale
gives one estimate. The slope gives $u_j$; each location $b_{jk}$ (a category boundary of the
graded model, a step difficulty of the GPCM) transforms as $b^*=Ab+B$ and gives
$v_{jk}=b_{jk}^{\text{tgt}}-u_jb_{jk}^{\text{src}}$. The $v_{jk}$ of one item are correlated, so
they are combined by generalized least squares within the item,
$$\hat B=\frac{\sum_j\mathbf w_j^\top\hat{\mathbf v}_j}{\sum_j\mathbf 1^\top\mathbf w_j},\qquad
\mathbf w_j=\hat\Sigma_j^{-1}\mathbf 1,$$
with $\hat\Sigma_j$ the delta-method covariance of the item's $\hat{\mathbf v}_j$. An item then
counts with $\mathbf 1^\top\hat\Sigma_j^{-1}\mathbf 1$, the precision of its own best linear
estimate of $B$, whatever its number of categories, and a dichotomous item gives the paper's
weight $1/\hat\sigma_{v_j}^2$. Weighting each $v_{jk}$ by its own variance would instead count
an item with many correlated thresholds as several independent anchors.

**Multidimensional models.** With $D$ factors the scales differ by
$\boldsymbol\theta^*=\mathbf A\boldsymbol\theta+\boldsymbol\beta$, under which
$\mathbf a^*=\mathbf A^{-\top}\mathbf a$ and $d^*=d-\mathbf a^{*\top}\boldsymbol\beta$ (Oshima, Davey &
Lee, 2000). The same two criteria are summed over the $D$-dimensional grid, with source curves
evaluated at $\mathbf A^{-1}(\boldsymbol\theta_q-\boldsymbol\beta)$. What $\mathbf A$ may be depends
on how the two calibrations were identified. Two confirmatory calibrations with the same
structure of zero slopes and unit factor variances differ only by a unit and an origin per
factor, so $\mathbf A$ is diagonal. If the factor axes themselves may differ, $\mathbf A$ is a
rotation times a dilation (Li & Lissitz, 2000) or a general nonsingular matrix (Oshima, Davey &
Lee, 2000), and the transformed items no longer have zero slopes where the source items did.

**Simultaneous linking.** With more than two forms, linking them pair by pair along a chain uses
only part of the common items and lets errors accumulate. Simultaneous linking (Haberman, 2009;
Battauz, 2017) estimates the constants $(A_t,B_t)$ of every form to a base form together, from
every item that appears in at least two forms. The parameters of such an item on the base scale
are averaged over its forms into one synthetic item, and each form's curves are compared with
the synthetic ones (Haebara or Stocking–Lord criteria summed over forms), or the constants are
obtained from the moments of the slopes and difficulties. An average is moved by an item that
drifted in one form. Robitzsch (2020) therefore estimates the items' parameters on the base scale
together with the constants, so that with a robust loss a drifted item may disagree with them in
one form.

**IRT equating.** Linking puts parameters on one scale; equating converts **summed scores** of a
new form $X$ to those of an old form $Y$ (Kolen & Brennan, 2014).

- **True-score equating** (Lord, 1980): scores with the same $\theta$ are equivalent. With the
  test characteristic curves $\tau^X$ and $\tau^Y$ on the common scale, solve $\tau^X(\theta_x)=x$
  and set $e_Y(x)=\tau^Y(\theta_x)$. No $\theta$ gives a score outside the range of $\tau^X$ (below the
  sum of the lower asymptotes of 3PL items, or the maximum score), so those scores are equated by
  linear interpolation.
- **Observed-score equating** (Lord & Wingersky, 1984): the model-implied distributions of the
  summed scores of both forms in one population,
  $f(x)=\sum_qL(x\mid\theta_q)w_q$ ([section 15](#15-summed-scores-information-and-reliability)),
  are equated by the equipercentile method: $e_Y(x)$ is the score of $Y$ with the same percentile
  rank as $x$. The population is that of the new form, of the old form, or a weighted mixture of
  the two (a synthetic population; Braun & Holland, 1982). With several factors the sum runs over
  the nodes $\boldsymbol\theta_q$ of a multidimensional grid and nothing else changes, whereas
  true-score equating is no longer defined: $\tau^X(\boldsymbol\theta)=x$ has infinitely many
  solutions, with different values of $\tau^Y$.

The two methods agree closely when the model fits and differ mostly at the ends of the score
range. A **raw-to-scale table** applies the same ideas to one form: each summed score gets the
$\theta$ of its true score (or its summed-score EAP) and a linear transformation of it.

**Standard errors of equated scores and chains.** An equated score is a function of the item
parameters of both forms and of $(A,B)$, which in turn depend on the common-item estimates through
the stationarity condition of the criterion. The delta method with the implicit-function
derivatives gives its standard error (Lord, 1982; Ogasawara, 2001, 2003). When forms are linked
through intermediate forms, the composed constants $A=\prod_kA_k$ and
$B=A_K(\cdots(A_2B_1+B_2)\cdots)+B_K$ depend on the middle forms through two links each, so their
standard errors must use each form's covariance matrix once (Battauz, 2013).

Guide: [section 15](guide.md#15-scale-linking), [screening the common items](guide.md#screening-the-common-items),
[equating and raw-to-scale tables](guide.md#equating-and-raw-to-scale-tables).

## 13. Bifactor and two-tier models

**The models.** Tests are often built from item bundles (testlets): several questions about one
reading passage, or items sharing a scenario. Responses within a bundle are then more alike than
the main trait explains. The **bifactor model** gives every item a slope on one general factor
$\theta_0$ and, if it belongs to a bundle, on one specific factor $\theta_s$:

$$z_j=a_{j0}\theta_0+a_{js}\theta_{s(j)}+d_j ,$$

with all factors independent $N(0,1)$. Items in no bundle load on $\theta_0$ only, and each
specific factor needs at least two items. The **two-tier model** (Cai, 2010a) replaces the
general factor by $P$ primary factors $\boldsymbol\theta_0$ (flexpyirt allows $P=1$ or $2$) that
may correlate with each other; the specific factors stay orthogonal to everything. A bifactor
model is the two-tier model with one primary factor on which every item loads.

**Dimension reduction.** With $S$ specific factors the model has $1+S$ dimensions, and a product
quadrature grid with $n$ points per dimension has $n^{1+S}$ nodes, which is out of reach for more
than two or three bundles. Because each item depends on $\theta_0$ and at most one $\theta_s$, and
the specific factors are independent, the marginal likelihood factorizes given the general factor
(Gibbons & Hedeker, 1992):

$$L(\mathbf y_i)=\sum_g w^{(0)}_g\prod_{s=1}^{S}\Big[\sum_t w^{(s)}_t\prod_{j\in s}P_j(y_{ij}\mid\theta_g,\theta_t)\Big]\prod_{j\in s_\varnothing}P_j(y_{ij}\mid\theta_g),$$

where $\{\theta_g\}$ and $\{\theta_t\}$ are one-dimensional grids with normalized weights
$w^{(0)}$ and $w^{(s)}$, and $s_\varnothing$ is the set of general-only items. The cost per
response pattern is $O(S\,n^2)$ instead of $O(n^{1+S})$. For a two-tier model the general node is
replaced by a node of the $P$-dimensional primary grid, with multivariate normal weights that
depend on the primary correlation, and the cost is $O(S\,n^{P+1})$ (Cai, 2010a). Fewer points are
needed per dimension than for a full product grid: the default is 31 for $P=1$ and 15 for $P=2$,
as in mirt's `bfactor()`. flexpyirt fits both models for a single group.

**EM and standard errors.** The posterior of a respondent factorizes in the same way, so the
E-step gives each item expected counts on its own two-dimensional (general × specific) block grid,
and the item-wise M-step of [section 4](#4-the-bockaitkin-em-algorithm) is unchanged. In a
two-tier model the primary correlation is updated by maximizing the expected log weights of the
primary grid, which keeps EM monotone. Standard errors come from the Hessian of the reduced
marginal log-likelihood, or from Oakes' identity differentiated through the reduced E-step; both
are exact by automatic differentiation. Respondents are scored by EAP on the factorized posterior.

**Reading the result.** A specific factor absorbs the dependence within its bundle, so the
general slopes are not inflated by it. Local-dependence statistics for a bifactor fit
([section 16](#16-local-dependence-and-dimensionality)) test pairs *beyond* the specific factor: a
bundle left out of the specification shows up as large positive residual association within it.

Guide: [bifactor models](guide.md#bifactor-models), [two-tier models](guide.md#two-tier-models).

## 14. Sampling weights

In a survey, respondents may be sampled with unequal probabilities, and each carries a weight
$w_i$ (roughly the number of population members it represents). flexpyirt then maximizes the
**weighted marginal log-likelihood**, a pseudo-likelihood (Skinner, 1989):

$$\ell_w(\eta)=\sum_iw_i\log L(\mathbf y_i;\eta)=\sum_pc_p\log L_p(\eta),\qquad c_p=\sum_{i:\,\mathbf y_i=p}w_i .$$

Respondents with the same pattern are combined by summing their weights instead of counting them,
so EM, multiple groups, FIPC and every latent distribution work unchanged. Weights are used as
given (not rescaled): with integer weights the fit is exactly the fit to the data with row $i$
repeated $w_i$ times (*frequency weights*). The log-likelihood is on the scale of the weights, and
BIC uses $\log\sum_iw_i$ in place of $\log N$, as mirt does.

**Standard errors.** The inverse of the information matrix $-\nabla^2\ell_w$ is the right
covariance for frequency weights, but not for sampling weights. Under a sampling design the
estimator's variance is the sandwich

$$\operatorname{Var}(\hat\eta)\approx H^{-1}\Big(\sum_iw_i^2s_is_i^\top\Big)H^{-1},\qquad H=-\nabla^2\ell_w(\hat\eta),$$

with $s_i$ the score of respondent $i$ (Binder, 1983; Skinner, 1989; Asparouhov, 2005); this is
`se="sandwich"`. Multiplying every weight by the same constant scales $H$ by $k$ and the middle
matrix by $k^2$, so the covariance does not depend on the scale of the weights. (R mirt's
`SE.type = "sandwich"` with `survey.weights` uses $\sum_iw_is_is_i^\top$ in the middle, the
frequency-weight version, which shrinks as the weights grow.) The other methods estimate
$H^{-1}$, which is valid for frequency weights only, and flexpyirt warns when they are used with
weights.

**Clustered samples.** When respondents are sampled in clusters (students within schools),
their scores are correlated within a cluster. The cluster-robust sandwich sums the weighted
scores within each of the $G$ clusters before forming the outer products,

$$u_c=\sum_{i\in c}w_is_i,\qquad
  \operatorname{Var}(\hat\eta)\approx H^{-1}\Big(\frac{G}{G-1}\sum_{c=1}^{G}u_cu_c^\top\Big)H^{-1}$$

(Binder, 1983; Williams, 2000). The factor $G/(G-1)$ is the usual small-sample correction of the
with-replacement estimator of the variance of a total over primary sampling units; it matters when
there are only a few dozen clusters. The approximation needs the number of clusters, not only the
number of respondents, to be large. Item fit, $M_2$, local dependence and DIF assume unweighted
counts and are not available for weighted fits.

Guide: [sampling weights](guide.md#sampling-weights).

## 15. Summed scores, information and reliability

**Information.** For any item model the Fisher information about $\theta$ is

$$I_j(\theta)=\sum_{k=0}^{K_j-1}P_{jk}(\theta)\Big(\frac{\partial\log P_{jk}(\theta)}{\partial\theta}\Big)^2$$

(Birnbaum, 1968; Samejima, 1969), which is $a_j^2P_j(1-P_j)$ for the 2PL. flexpyirt computes the
derivative by automatic differentiation of each item model's category probabilities, so the same
code serves every model. The test information $I(\theta)=\sum_jI_j(\theta)$ gives the
conditional standard error $\mathrm{SE}(\theta)=I(\theta)^{-1/2}$ of an efficient estimate of
$\theta$. With categories scored $0,\dots,K_j-1$, the **expected score**
$E_j(\theta)=\sum_kk\,P_{jk}(\theta)$ and the **test characteristic curve**
$T(\theta)=\sum_jE_j(\theta)$ map $\theta$ to the scale of summed scores.

**The summed-score distribution.** Given $\theta$ the item scores are independent, so the
distribution of the summed score $S=\sum_jX_j$ is a convolution, computed by the
**Lord–Wingersky recursion** (Lord & Wingersky, 1984; Thissen, Pommerich, Billeaud & Williams,
1995, for polytomous items):

$$L_0(0)=1,\qquad L_j(s)=\sum_kL_{j-1}(s-k)\,P_{jk}(\theta),\qquad s=0,\dots,\textstyle\sum_j(K_j-1).$$

For dichotomous items this is the **Poisson-binomial distribution**, the distribution of a sum of
independent Bernoulli variables with different success probabilities (González, Wiberg & von
Davier, 2016). Every term of the recursion is non-negative, so it is accurate in relative terms
even in the tails; a log-space version keeps probabilities smaller than the smallest double. The
alternatives are the discrete Fourier transform of the characteristic function (Hong, 2013),
exact up to an absolute error of about $10^{-16}$ and therefore unsuitable for tail
probabilities, and, for dichotomous items, the normal, refined normal (Volkova, 1996) and Poisson
(Le Cam, 1960) approximations.

**Marginal reliability.** With error variance $1/I(\theta)$ at $\theta$, the conditional
reliability of a score is $\sigma^2I(\theta)/\{\sigma^2I(\theta)+1\}$, and its expectation over the
population is

$$\bar\rho=\int\frac{\sigma^2I(\theta)}{\sigma^2I(\theta)+1}\,\phi(\theta;\mu,\sigma^2)\,d\theta$$

(Green, Bock, Humphreys, Linn & Reckase, 1984; Thissen & Wainer, 2001). This form does not change
under a linear change of the latent scale; with $\mu=0$, $\sigma^2=1$ it equals mirt's
`marginal_rxx()`. The **empirical reliability** of a sample is
$s^2_{\hat\theta}/(s^2_{\hat\theta}+\overline{\mathrm{SE}^2})$ from the EAP scores and their
posterior SDs: the variance of the scores estimates the true-score variance and the mean posterior
variance the error variance.

**Summed-score EAP** (Thissen et al., 1995). When respondents should get the same score for the
same summed score (score tables, reporting), the posterior given the summed score replaces the
posterior given the pattern. With the latent weights $w_q$ of the fit,

$$P(s)=\sum_qL(s\mid\theta_q)\,w_q,\qquad \hat\theta(s)=\frac{\sum_q\theta_q\,L(s\mid\theta_q)\,w_q}{P(s)},$$

and the posterior SD likewise. $P(s)$ is the model-implied distribution of summed scores. A
respondent with a missing response has no summed score on this scale and gets no score.

**Classification accuracy and consistency.** When cut scores divide respondents into categories
(pass / fail, proficiency levels), accuracy is the probability that the observed category equals
the true one, and consistency the probability that two independent administrations give the same
category. Both follow from the probabilities $P_h(\theta)$ of being observed in category $h$ at a
true $\theta$:

$$\text{accuracy}=\int P_{t(\theta)}(\theta)\,f(\theta)\,d\theta,\qquad
\text{consistency}=\int\sum_hP_h(\theta)^2\,f(\theta)\,d\theta,$$

with $t(\theta)$ the true category. Lee (2010) puts the cuts on the summed score: $P_h(\theta)$
sums the Lord–Wingersky probabilities $L(s\mid\theta)$ of the scores in category $h$, and the
true category is that of the expected summed score $T(\theta)$. Rudner (2001, 2005) puts the cuts
on $\theta$ and takes the estimate as normal around $\theta$ with standard deviation
$I(\theta)^{-1/2}$. Cohen's kappa is the consistency corrected for the agreement expected by
chance.

Guide: [summed-score distribution](guide.md#summed-score-distribution),
[information, expected score and reliability](guide.md#information-expected-score-and-reliability),
[summed-score EAP](guide.md#summed-score-eap),
[classification accuracy and consistency](guide.md#classification-accuracy-and-consistency).

## 16. Local dependence and dimensionality

Unidimensional IRT assumes that one trait explains the association between items (local
independence, [section 2](#2-marginal-likelihood)). Two different questions check this, and they
are kept apart because one vote over both would be meaningless: **how many dimensions** the
items need (an integer), and whether the data are **essentially unidimensional** (Stout, 1990),
that is, whether one dominant trait remains after minor dependencies (a verdict or an index).

**Polychoric correlations.** Pearson correlations of ordinal item scores are attenuated and
depend on item difficulty, which can create spurious "difficulty factors". The polychoric
correlation assumes that the responses to items $j$ and $j'$ come from cutting a bivariate normal
pair at thresholds $\tau_{jk}$; it is the correlation $\rho$ of that pair (the tetrachoric
correlation for two binary items). In the two-step method (Olsson, 1979) the thresholds come
from the margins, $\hat\tau_{jk}=\Phi^{-1}(\hat P(Y_j\le k))$, and $\rho$ maximizes
$\sum_{ab}n_{ab}\log\pi_{ab}(\rho)$, where $\pi_{ab}$ is the bivariate normal probability of the
rectangle of cell $(a,b)$. Matrices estimated pair by pair need not be positive definite and are
then smoothed through their eigenvalues.

**How many dimensions.** These methods work on the (polychoric) correlation matrix:

- **Parallel analysis** (Horn, 1965): retain the leading eigenvalues that exceed those of data
  without common factors (normal data, or the observed data with each item permuted independently),
  here at the 95th percentile (Glorfeld, 1995; Garrido, Abad & Ponsoda, 2013).
- **Velicer's MAP** (Velicer, 1976; Velicer, Eaton & Fava, 2000): partial out $m$ components and
  choose the $m$ that minimizes the average squared (or fourth-power) partial correlation.
- **Empirical Kaiser criterion** (Braeken & van Assen, 2017): eigenvalues are compared with
  reference values that account for sampling error and for the variance already explained.
- **Hull method** (Lorenzo-Seva, Timmerman & Kiers, 2011): the factor solution at the elbow of the
  convex hull of fit against degrees of freedom.
- **Comparison data** (Ruscio & Roche, 2012): populations with $k$ factors that reproduce the
  observed correlations and marginals are generated, and $k$ is increased while it reproduces the
  observed eigenvalues significantly better.

**Residual association in a fitted model.** These statistics look for pairs of items that remain
associated after the model is fitted:

- **Q3** (Yen, 1984): the correlation over respondents of the residuals
  $d_{ij}=x_{ij}-E(X_j\mid\hat\theta_i)$ of two items. Because Q3 is slightly negative on average
  even when the model holds, **Q3\*** subtracts the mean off-diagonal Q3 (Christensen, Makransky &
  Horton, 2017).
- **LD $X^2$ and $G^2$** (Chen & Thissen, 1997): the observed $K_i\times K_j$ table of a pair is
  compared with the model-implied table $E_{ab}=n_{ij}\sum_qP_{ia}(\theta_q)P_{jb}(\theta_q)w_q$.
  The signed Cramér's $V$ shows whether the pair is more (positive) or less associated than the
  model predicts.
- **Jackknife slope index** (Edwards, Houts & Cai, 2018): refit the model without item $j$; if
  item $j$ is locally dependent with item $i$, the slope of $i$ drops, and
  $(\hat a_i-\hat a_i^{(-j)})/\mathrm{SE}(\hat a_i^{(-j)})$ stands out. flexpyirt also offers
  one-step and Newton approximations to the refit, accurate from about 15 items on.
- **Model-based parallel analysis** (Drasgow & Lissak, 1983): the second eigenvalue of the
  observed polychoric matrix is compared with its distribution in data simulated from the fitted
  unidimensional model. Because the parameters come from the same data, the $p$-value is
  conservative.

**Conditional covariances.** Under essential unidimensionality, two items have covariance close
to 0 among respondents with the same value of the trait. The nonparametric methods replace the
trait by the summed score (Stout, 1987):

- **DETECT** (Zhang & Stout, 1999; Zhang, 2007): for a partition of the items into clusters,
  $\mathrm{DETECT}=100\cdot\overline{\delta_{ij}\,\widehat{\mathrm{Cov}}(X_i,X_j\mid S)}$ over item
  pairs, with $\delta_{ij}=+1$ for pairs in the same cluster and $-1$ otherwise. It is large when
  items in the same cluster covary positively and items in different clusters negatively; values
  below about 0.2 indicate essential unidimensionality (Jang & Roussos, 2007). The exploratory
  version finds the partition by clustering on one half of the sample and evaluates it on the
  other half.
- **DIMTEST** (Stout, 1987; Nandakumar & Stout, 1993): a test of essential unidimensionality that
  compares the variance of an assessment subtest, within groups of equal score on the rest of the
  test, with its value under unidimensionality; bias is removed with unidimensional data
  resampled from the observed item response functions (Stout, Froelich & Gao, 2001). The test is
  conservative (type I error below the nominal level in flexpyirt's simulations): a small
  $p$-value is strong evidence of multidimensionality, a large one weak evidence for
  unidimensionality.

No single method is reliable on its own (Auerswald & Moshagen, 2019). `dimensionality()` runs
several of each kind and reports a separate consensus for each question.

Guide: [section 16](guide.md#16-polychoric-correlations), [section 17](guide.md#17-number-of-dimensions),
[section 18](guide.md#18-local-dependence-and-the-dimensionality-report), [section 19](guide.md#19-detect).

## 17. Estimation with many factors

A product grid with $Q$ points per factor has $Q^D$ nodes, so the EM algorithm of
[section 4](#4-the-bockaitkin-em-algorithm) on such a grid stops at about three factors. Two
routes go further: nodes that are not a product grid, and stochastic algorithms that use no
nodes. Both aim at the same maximum of the marginal likelihood.

**Quasi-Monte Carlo nodes** (four to six factors). A low-discrepancy sequence covers the unit
cube more evenly than random points. The Halton points (Halton, 1960) $\mathbf u_q$ are mapped to
$\mathbf z_q=\Phi^{-1}(\mathbf u_q)$ and placed at
$\boldsymbol\theta_q=\mathbf m+\mathbf L\mathbf z_q$, where $N(\mathbf m,\mathbf L\mathbf L^\top)$
is a proposal distribution. The latent weights are importance weights,

$$w_q\propto\frac{\phi(\boldsymbol\theta_q;\boldsymbol\mu,\boldsymbol\Sigma)}{\phi(\boldsymbol\theta_q;\mathbf m,\mathbf L\mathbf L^\top)},$$

normalized over the nodes. They are positive and the nodes do not move, so the E-step, the exact
M-step of the latent distribution, monotonicity and Oakes' identity hold as on a grid. The
weights degenerate when the latent distribution is much wider than the proposal in some
direction (correlated factors under a standard normal proposal). flexpyirt therefore fits in two
stages: EM on standard normal nodes, then EM again on nodes moved to the fitted mean and
covariance. Each stage is an exact EM for its own discretized likelihood, and the reported
results are those of the second stage. The number of nodes needed grows with the number of factors
and of items: with six factors, 16,384 nodes kept the estimates of a 24-item test within 0.07
standard errors of the exact ones, and 65,536 nodes those of 60 and 90 items within 0.1 and 0.22.

**Adaptive nodes** (six or more factors). With many factors and items, each respondent's
posterior is concentrated in a small part of the space, and few nodes shared by everybody fall
there. Adaptive quadrature (Schilling & Bock, 2005) gives each response pattern $p$ its own
nodes, centered at the mode $\hat{\boldsymbol\mu}_p$ of its posterior and scaled by the
curvature there (a Laplace approximation with factor $\hat{\mathbf L}_p$):

$$\boldsymbol\theta_{pq}=\hat{\boldsymbol\mu}_p+s\,\hat{\mathbf L}_p\mathbf z_q,\qquad
L_p\approx\sum_qw_{pq}\,L(\mathbf y_p\mid\boldsymbol\theta_{pq}),$$

with quasi-Monte Carlo points $\mathbf z_q$ (scrambled Sobol points) and importance weights
$w_{pq}$. The centers depend on the parameters, so the fit proceeds in stages: the nodes are
fixed, the discretized likelihood is increased by a quasi-Newton method, and the nodes are
recentered, until a stage no longer gains. Stages are kept short, because far from the
parameters the nodes were centered for, the importance weights degenerate and the discretized
likelihood stops being a good approximation.

**Fisher's identity.** The stochastic algorithms rest on the fact that the gradient of the
marginal log-likelihood is the posterior expectation of the gradient of the **complete-data**
log-likelihood, the one that treats $\boldsymbol\theta_i$ as known:

$$\nabla\ell(\eta)=\sum_iE\big[\nabla_\eta\ell_i(\boldsymbol\theta_i;\eta)\mid\mathbf y_i,\eta\big],\qquad
\ell_i(\boldsymbol\theta;\eta)=\sum_j\log P_j(y_{ij}\mid\boldsymbol\theta)+\log\phi(\boldsymbol\theta;\boldsymbol\mu,\boldsymbol\Sigma).$$

$\ell_i$ contains no integral. With draws of $\boldsymbol\theta_i$ from its posterior, the
gradient of $\ell_i$ at the draws is an unbiased estimate of the marginal score, and its cost
grows linearly in the number of factors.

**Stochastic approximation** (Robbins & Monro, 1951) finds the root of $\nabla\ell(\eta)=0$
from such noisy gradients $\mathbf g_t$: $\eta_{t+1}=\eta_t+\gamma_t\mathbf g_t$ with gains that
satisfy $\sum_t\gamma_t=\infty$ (any starting point can reach the root) and
$\sum_t\gamma_t^2<\infty$ (the accumulated noise stays finite). The draws need not be exact
posterior draws: a few steps of a Markov chain whose stationary distribution is the posterior,
continued from the previous state, are enough (Gu & Kong, 1998). As $\gamma_t\to0$ the
parameters move more slowly than the chains mix, so the chains follow the posterior at the
current parameters.

**MH-RM** (Cai, 2010b, 2010c). The Metropolis–Hastings Robbins–Monro algorithm draws each
respondent's $\boldsymbol\theta_i$ by random-walk Metropolis steps (Metropolis et al., 1953;
Hastings, 1970): a proposal $\boldsymbol\theta^*=\boldsymbol\theta+c\,\boldsymbol\varepsilon$ is
accepted with probability $\min\{1,\exp(\ell_i(\boldsymbol\theta^*)-\ell_i(\boldsymbol\theta))\}$.
With the gradient $\mathbf s_k$ and the negative Hessian $\mathbf H_k$ of the complete-data
log-likelihood at the draws of cycle $k$, the parameters move by a Newton-type step whose
curvature is itself a running average:

$$\boldsymbol\Gamma_k=\boldsymbol\Gamma_{k-1}+\gamma_k(\mathbf H_k-\boldsymbol\Gamma_{k-1}),\qquad
\eta_k=\eta_{k-1}+\gamma_k\,\boldsymbol\Gamma_k^{-1}\mathbf s_k,\qquad\gamma_k=(g_1/k)^{g_2}.$$

Two stages with a constant gain come first: a burn-in, and a stage whose iterates are averaged
to start the recursion. The proposal scale $c$ is tuned to a target acceptance rate during the
burn-in and then fixed. The fit stops when the mean of the recent Newton steps
$\boldsymbol\Gamma_k^{-1}\mathbf s_k$, which is zero in expectation at the maximum, is small in units of
the complete-data standard errors, both on average over the parameters and for each of them.
The size of a single change would not tell: it is the gain times the noise, so it becomes small
as the gain decays, and sooner in a large sample, wherever the parameters are. A rule on single
changes, that of mirt, is available as an option.

**MALA.** A random walk proposes without knowing where the posterior is, and its step must
shrink quickly as the number of factors grows. The Metropolis-adjusted Langevin algorithm
(Roberts & Tweedie, 1996) proposes one step of the Langevin diffusion, whose stationary
distribution is the posterior:

$$\boldsymbol\theta^*=\boldsymbol\theta+h\,\nabla_{\boldsymbol\theta}\ell_i(\boldsymbol\theta)+\sqrt{2h}\,\mathbf z,\qquad\mathbf z\sim N(\mathbf 0,\mathbf I).$$

The discretization error is removed by a Metropolis–Hastings acceptance step, which includes the
ratio of the proposal densities because the proposal is not symmetric. The optimal step size
decreases as $D^{-1/3}$ instead of the random walk's $D^{-1}$, and the optimal acceptance rate is
0.574 instead of 0.234 (Roberts & Rosenthal, 1998). Respondents are independent given the
parameters, so each chain has the dimension of one respondent's $\boldsymbol\theta$, and one
gradient evaluation serves all respondents. MALA can also replace the random walk inside MH-RM.

**SOMALA** (Oka, Chen & Moustaki, 2025) combines MALA draws with first-order stochastic gradient
steps and minibatches. One update takes a random batch $S$ of $n$ respondents, advances their
chains, and moves the parameters along the mean gradient of the batch:

$$\mathbf g_S=\frac1n\sum_{i\in S}\nabla_\eta\ell_i(\boldsymbol\theta_i;\eta),\qquad
\eta\leftarrow\eta+\frac{\gamma_t}{B}\operatorname{clip}\big(\mathbf C^{-1}\mathbf g_S,\pm1\big),\qquad
\gamma_t=g_1t^{-g_2}.$$

- **Two sources of noise.** $\mathbf g_S$ is random through the draws of $\boldsymbol\theta$ and
  through the choice of respondents, and unbiased for the marginal score per respondent in both
  (the doubly stochastic variant, D-SOMALA; with every respondent in the batch, SOMALA). The
  cost of an update is proportional to $n$, not $N$.
- **Batches need not identify the model.** No maximization is done on a batch; each batch only
  contributes one small step towards the maximum of the full likelihood. An item that nobody in
  the batch answered has a zero gradient in that update, and a category that nobody in the batch
  chose is pushed down slightly and pushed back by the batches in which it occurs.
- **Epochs.** One epoch is one pass over the respondents in $B=\lfloor N/n\rfloor$ batches; $t$
  counts epochs. The gain is divided by $B$ so that the gains of an epoch add up to $\gamma_t$:
  each respondent's chain advances once per epoch, and larger steps would follow the current
  draws instead of the posterior.
- **Scaling.** $\mathbf C$ is the complete-data information per respondent: its diagonal for
  the item parameters, and the whole block for the means, variances and correlations of the
  latent distribution, whose entries are strongly tied to each other. It is updated once per
  epoch. With $\gamma_t=1$ a step is a Newton step on the complete-data likelihood; the paper's
  algorithm uses the unscaled gradient. $\mathbf C^{-1}\mathbf g=\mathbf 0$ exactly when
  $\mathbf g=\mathbf 0$, so the scaling changes the path, not the solution. The clipping limits
  single steps while the gradients are large.
- **Correlations.** A step in the correlations is carried over to the Cholesky factor of the
  correlation matrix, whose rows are then rescaled to unit length, so the matrix remains a
  correlation matrix whatever the step.
- **Averaging.** The gain decreases slowly ($g_2$ just above $1/2$), which moves quickly but
  leaves the last iterate noisy. The estimate is the average of the iterates over the last
  epochs (Polyak & Juditsky, 1992; Ruppert, 1988), which attains the efficiency of the best
  matrix gain without knowing it. The fit stops when the averaged epochs no longer drift: the
  means of their first and second halves differ by less than half a standard error (root mean
  square over the parameters), and no single parameter by more than one and a half. The unit is the complete-data standard error,
  $\sqrt{[\mathbf C^{-1}]_{kk}/N}$. The Monte Carlo noise of the averages is proportional to it,
  so the rule means the same in small and large samples, which a tolerance in the units of the
  parameters does not. The paper's rule, an absolute difference between the means of consecutive
  windows of epochs, is available as an option.
- **Step size.** The MALA step $h$ is tuned towards the target acceptance rate, with a decaying
  gain after the burn-in: as the slopes grow during the fit the posteriors narrow, and a fixed
  $h$ would be accepted less and less often.

**Standard errors.** The stochastic algorithms do not have the marginal Hessian. Louis' (1982)
identity writes the observed information in complete-data terms,

$$I(\hat\eta)=E\big[-\nabla^2\ell_c\mid\mathbf Y\big]-\operatorname{Cov}\big(\nabla\ell_c\mid\mathbf Y\big),\qquad\ell_c=\sum_i\ell_i,$$

the complete-data information minus the information lost because $\boldsymbol\theta$ is not
observed. Both terms are averages over draws from the chains at the fixed estimate
(`se="louis"`). Respondents are independent given the data, so the covariance is summed
respondent by respondent.

**What the results are.** The estimates carry Monte Carlo error on top of sampling error: they
depend on the random key and agree with EM estimates up to that error, not to many digits. No
marginal log-likelihood comes out of these algorithms; it is evaluated afterwards on a
quadrature at the estimate, or by importance sampling, or skipped when the model is too
large for either. In flexpyirt both algorithms apply to multidimensional models
with normal latent distributions and 2PL, GRM or GPCM items.

Guide: [section 4](guide.md#4-fitting), [section 13](guide.md#13-choosing-the-quadrature-grid).
API reference: [`MHRM`](reference.md#mhrm), [`SOMALA`](reference.md#somala),
[`Quadrature`](reference.md#quadrature).

## 18. Exploratory factor models and rotation

**The model.** In an exploratory model every item loads on every factor,
$z_j=\mathbf a_j^\top\boldsymbol\theta+d_j$ with $\boldsymbol\theta\sim N(\mathbf 0,\mathbf I_D)$
(full-information item factor analysis; Bock, Gibbons & Muraki, 1988). The likelihood does not
change when the slope matrix $\mathbf A$ is replaced by $\mathbf A\mathbf R$ with $\mathbf R$
orthogonal, so $D(D-1)/2$ slopes are fixed at 0 in an echelon pattern (one anchor item loads on
the first factor only, another on the first two, and so on). The zeros are a way of writing the
model, not a restriction: the log-likelihood and the rotated solution do not depend on which
items are the anchors. Starting values come from a factor analysis of the polychoric
correlations, because local maxima are common.

**Standardized loadings.** Slopes are converted to the factor-analytic metric,
$\boldsymbol\lambda_j=(\mathbf a_j/1.702)\big/\sqrt{1+\lVert\mathbf a_j/1.702\rVert^2}$, with
communality $h_j^2=\lVert\boldsymbol\lambda_j\rVert^2$; the constant 1.702 moves from the
logistic to the normal-ogive metric.

**Rotation.** The unrotated solution is one of infinitely many equivalent ones. A rotation picks
the one whose loadings are simplest by a criterion $Q(\boldsymbol\Lambda)$, minimized over the
transformation $\mathbf T$:

- **orthogonal**: $\boldsymbol\Lambda^*=\boldsymbol\Lambda\mathbf T$ with
  $\mathbf T^\top\mathbf T=\mathbf I$; the factors stay uncorrelated. Varimax (Kaiser, 1958) and
  quartimax.
- **oblique**: $\boldsymbol\Lambda^*=\boldsymbol\Lambda\mathbf T^{-\top}$ with factor correlations
  $\boldsymbol\Phi=\mathbf T^\top\mathbf T$. Oblimin (quartimin; Jennrich & Sampson, 1966), geomin
  (Yates, 1987), promax (Hendrickson & White, 1964), and rotation towards a partially specified
  target (Browne, 1972).

The criteria are minimized by the gradient projection algorithm (Jennrich, 2001, 2002; Bernaards
& Jennrich, 2005) with gradients from automatic differentiation. Several criteria, geomin in
particular, have more than one local minimum, so rotations can be started from several random
matrices.

**The rotated model.** A rotation corresponds to an equivalent IRT model: factors
$\boldsymbol\theta^*=\mathbf T^\top\boldsymbol\theta\sim N(\mathbf 0,\boldsymbol\Phi)$, slopes
$\mathbf A^*=\mathbf A\mathbf T^{-\top}$, the same intercepts and the same likelihood. Scores, fit
statistics and information can therefore be computed in the rotated metric. Standard errors of
the rotated loadings and factor correlations follow from the delta method: the rotation is
defined by the condition that the gradient of the criterion vanishes, and differentiating that
condition gives the derivative of $\mathbf T$ with respect to the parameters (Jennrich, 1973).

**The number of factors.** Models with $D$ and $D+1$ factors are nested, but the likelihood-ratio
statistic is not $\chi^2$ when the smaller model holds (Hayashi, Bentler & Yuan, 2007). Use AIC /
BIC, $M_2$ and the methods of [section 16](#16-local-dependence-and-dimensionality) instead.

API reference: [exploratory factor analysis and rotation](reference.md#exploratory-factor-analysis-and-rotation).

## 19. Projective IRT

A multidimensional model describes the data, but a score is often wanted on one factor only, for
example the general factor of a bifactor model. Projective IRT (Ip, 2010) describes each item on
that factor $\theta_f$ alone by integrating the other factors out of its response function:

$$\bar P_j(y\mid\theta_f)=\int P_j(y\mid\theta_f,\boldsymbol\theta_{-f})\,g(\boldsymbol\theta_{-f}\mid\theta_f)\,d\boldsymbol\theta_{-f}.$$

The marginal curve is then approximated by a unidimensional item of the same family. The
projected items stay on the metric of $\theta_f$ and have flatter slopes than the original ones,
because the other factors act as additional noise. A unidimensional model with these parameters
scores $\theta_f$ without the dependence within bundles inflating its precision.

**Closed forms.** Given $\theta_f$, the linear predictor $\mathbf a^\top\boldsymbol\theta+d$ is
normal with mean $(\mathbf a^\top\boldsymbol\Phi_{\cdot f})\,\theta_f+d$ and variance
$v=\mathbf a^\top\boldsymbol\Phi\mathbf a-(\mathbf a^\top\boldsymbol\Phi_{\cdot f})^2$.
Approximating the logistic function by a normal distribution function $\Phi(cx)$ and integrating
gives

$$a^*=s\,\mathbf a^\top\boldsymbol\Phi_{\cdot f},\qquad d^*=s\,d,\qquad s=(1+c^2v)^{-1/2},$$

with $c=16\sqrt3/(15\pi)$ (Ip, 2010) or $c=1/1.702$ (Stucky, Thissen & Edelen, 2013). This covers
2PL and graded items, and 3PL / 4PL items, whose asymptotes carry over unchanged because the
response function is linear in the logistic curve.

**Marginal maximum likelihood** (Chalmers, Falk & Reise, 2026). The expected counts of the
multidimensional model's E-step are summed over the other factors, and each item is fitted to
its table of counts on $\theta_f$ by one M-step. The projected item is then the member of its
family that is closest, in Kullback–Leibler divergence weighted by where the respondents are,
to the marginal curve. This is defined for every item model, including GPCM and nominal items,
for which the closed forms do not apply.

Guide: [projective IRT](guide.md#projective-irt).

## 20. Classical item analysis

These statistics need no item response model. They describe the items and the summed score
directly, and are the usual first look at a test.

**Item statistics.** The difficulty of an item is its mean score divided by its maximum (the
proportion correct for a dichotomous item). Its discrimination is the correlation of the item
with the total score, or better with the rest score (the total without the item), which removes
the item's correlation with itself. The point-biserial correlation depends on the item's
difficulty; the biserial and polyserial correlations assume a normal variable behind the item
and remove that dependence (Olsson, Drasgow & Dorans, 1982). For multiple-choice items, the same
correlation computed for each option shows whether the distractors work: a working distractor is
chosen less often as the rest score increases.

**Coefficient alpha** (Cronbach, 1951). With $k$ items and item covariance matrix $\mathbf C$,

$$\alpha=\frac{k}{k-1}\Big(1-\frac{\operatorname{tr}\mathbf C}{\mathbf 1^\top\mathbf C\mathbf 1}\Big),$$

a lower bound of the reliability of the summed score, equal to it when the items measure one
trait with equal loadings. Feldt's interval (Feldt, Woodruff & Salih, 1987) is based on the $F$
distribution of $(1-\alpha)/(1-\hat\alpha)$.

**Coefficient omega** (McDonald, 1999) drops the assumption of equal loadings: with loadings
$\lambda_j$ of a one-factor model fitted to the correlation matrix $\mathbf R$,

$$\omega=1-\frac{\sum_j(1-\lambda_j^2)}{\mathbf 1^\top\mathbf R\,\mathbf 1},$$

the share of the variance of the sum of the standardized items that is not unique variance
(items with negative loadings are reversed first).
Compare both with the model-based reliabilities of
[section 15](#15-summed-scores-information-and-reliability), which describe $\theta$ scores, not
summed scores.

Guide: [section 21](guide.md#21-classical-item-analysis).

## 21. Copula models

A copula $C(u_1,\dots,u_m;\delta)$ is a joint distribution function with uniform margins. It joins
given marginal distributions into a joint one, with the strength of the dependence set by $\delta$
(Nelsen, 2006; Joe, 2014).

**Residual dependence in testlets** (Braeken, Tuerlinckx & De Boeck, 2007). Given $\theta$, the
items of a testlet $c$ are joined by a copula of their cumulative category probabilities:

$$P(\mathbf Y_c\le\mathbf y\mid\theta)=C_c\big(F_1(y_1\mid\theta),\dots,F_m(y_m\mid\theta);\delta_c\big),\qquad F_j(k\mid\theta)=\sum_{l\le k}P_{jl}(\theta).$$

The probability of a joint response is a difference of this function over the corners of a
rectangle, with $F_j(-1)=0$:

$$P(\mathbf Y_c=\mathbf y\mid\theta)=\sum_{\mathbf s\in\{0,1\}^m}(-1)^{\lvert\mathbf s\rvert}\,C_c\big(F_1(y_1-s_1\mid\theta),\dots,F_m(y_m-s_m\mid\theta);\delta_c\big).$$

Items outside the testlets, and different testlets, are independent given $\theta$. The margins
remain $P_{jk}(\theta)$, so the item parameters mean the same as under local independence. That
distinguishes this model from the bifactor model ([section 13](#13-bifactor-and-two-tier-models)),
in which the slopes are conditional on the specific factor. A missing response has $F_j=1$, which
removes the item from the copula. The families are:

| Family | $C(u_1,\dots,u_m;\delta)$ | Range | Independence |
|---|---|---|---|
| `Frank` (Frank, 1979) | $-\frac1\delta\log\Big(1+\frac{\prod_j(e^{-\delta u_j}-1)}{(e^{-\delta}-1)^{m-1}}\Big)$ | $\delta>0$ | $\delta\to0$ |
| `CookJohnson` (Cook & Johnson, 1981) | $\big(\sum_ju_j^{-\delta}-m+1\big)^{-1/\delta}$ | $\delta>0$ | $\delta\to0$ |
| `BoundaryMixture` (Braeken, 2011) | $(1-\delta)\prod_ju_j+\delta\min_ju_j$ | $0\le\delta\le1$ | $\delta=0$ |
| `GumbelHougaard` (Nelsen, 2006) | $\exp\{-(\sum_j(-\log u_j)^\delta)^{1/\delta}\}$ | $\delta\ge1$ | $\delta=1$ |

**Estimation.** The E-step treats a testlet as one item whose categories are its joint responses.
The M-step maximizes over the parameters of its items and $\delta_c$ together. The information of a
testlet is that of its joint response,
$I_c(\theta)=\sum_{\mathbf y}P_{c\mathbf y}(\partial\log P_{c\mathbf y}/\partial\theta)^2$, which
replaces the sum over its items in the test information. Independence is on the boundary of the
range of $\delta_c$: for one testlet the likelihood-ratio statistic against the independence model
follows $\tfrac12\chi^2_0+\tfrac12\chi^2_1$, not $\chi^2_1$ (Self & Liang, 1987).

**Factor copulas** (Nikoloulopoulos & Joe, 2015). Here the items are independent given a latent
variable $V\sim U(0,1)$, and a bivariate copula links each item to it. With the marginal cumulative
proportions $a_{jk}=P(Y_j\le k)$,

$$P(Y_j\le k\mid V=v)=\frac{\partial C_j(a_{jk},v;\delta_j)}{\partial v},\qquad v=\Phi(\theta),\quad\theta\sim N(0,1).$$

flexpyirt estimates $\delta_j$ and the thresholds $\tau_{j,k+1}=\Phi^{-1}(a_{jk})$. With the
bivariate normal copula this is the normal-ogive graded model,
$P(Y_j\le k\mid\theta)=\Phi\big((\tau_{j,k+1}-\rho_j\theta)/\sqrt{1-\rho_j^2}\big)$. The Gumbel
copula has dependence in the upper tail, the survival Gumbel copula in the lower tail, the $t$
copula in both, and the Frank copula in neither. With two independent latent variables (Krupskii &
Joe, 2013) the second copula acts on the result of the first, written $C_{j|1}$ and $C_{j|2}$ for
the two conditional distributions:

$$P(Y_j\le k\mid v_1,v_2)=C_{j|2}\big(C_{j|1}(a_{jk}\mid v_1;\delta_{j1})\mid v_2;\delta_{j2}\big).$$

The two factors are therefore not exchangeable, and for links other than the normal one no rotation
leaves the model unchanged.

Guide: [section 22](guide.md#22-copula-models).

## References

- Anderson, D. G. (1965). Iterative procedures for nonlinear integral equations. *Journal of the ACM*, 12(4), 547–560.
- Asparouhov, T. (2005). Sampling weights in latent variable modeling. *Structural Equation Modeling*, 12(3), 411–434.
- Auerswald, M., & Moshagen, M. (2019). How to determine the number of factors to retain in exploratory factor analysis: A comparison of extraction methods under realistic conditions. *Psychological Methods*, 24(4), 468–491.
- Baker, F. B., & Kim, S.-H. (2004). *Item Response Theory: Parameter Estimation Techniques* (2nd ed.). Marcel Dekker.
- Barrett, M. D., & van der Linden, W. J. (2019). Estimating linking functions for response model parameters. *Journal of Educational and Behavioral Statistics*, 44(2), 180–209.
- Battauz, M. (2013). IRT test equating in complex linkage plans. *Psychometrika*, 78(3), 464–480.
- Battauz, M. (2017). Multiple equating of separate IRT calibrations. *Psychometrika*, 82(3), 610–636.
- Bernaards, C. A., & Jennrich, R. I. (2005). Gradient projection algorithms and software for arbitrary rotation criteria in factor analysis. *Educational and Psychological Measurement*, 65(5), 676–696.
- Binder, D. A. (1983). On the variances of asymptotically normal estimators from complex surveys. *International Statistical Review*, 51(3), 279–292.
- Birnbaum, A. (1968). Some latent trait models and their use in inferring an examinee's ability. In F. M. Lord & M. R. Novick, *Statistical Theories of Mental Test Scores*. Addison-Wesley.
- Bock, R. D. (1972). Estimating item parameters and latent ability when responses are scored in two or more nominal categories. *Psychometrika*, 37, 29–51.
- Bock, R. D., & Aitkin, M. (1981). Marginal maximum likelihood estimation of item parameters: Application of an EM algorithm. *Psychometrika*, 46, 443–459.
- Bock, R. D., & Lieberman, M. (1970). Fitting a response model for n dichotomously scored items. *Psychometrika*, 35, 179–197.
- Bock, R. D., & Mislevy, R. J. (1982). Adaptive EAP estimation of ability in a microcomputer environment. *Applied Psychological Measurement*, 6, 431–444.
- Bock, R. D., & Zimowski, M. F. (1997). Multiple group IRT. In W. J. van der Linden & R. K. Hambleton (Eds.), *Handbook of Modern Item Response Theory*. Springer.
- Bock, R. D., Gibbons, R., & Muraki, E. (1988). Full-information item factor analysis. *Applied Psychological Measurement*, 12(3), 261–280.
- Braeken, J. (2011). A boundary mixture approach to violations of conditional independence. *Psychometrika*, 76(1), 57–76.
- Braeken, J., & van Assen, M. A. L. M. (2017). An empirical Kaiser criterion. *Psychological Methods*, 22(3), 450–466.
- Braeken, J., Tuerlinckx, F., & De Boeck, P. (2007). Copula functions for residual dependency. *Psychometrika*, 72(3), 393–411.
- Braun, H. I., & Holland, P. W. (1982). Observed-score test equating: A mathematical analysis of some ETS equating procedures. In P. W. Holland & D. B. Rubin (Eds.), *Test Equating* (pp. 9–49). Academic Press.
- Browne, M. W. (1972). Orthogonal rotation to a partially specified target. *British Journal of Mathematical and Statistical Psychology*, 25(1), 115–120.
- Cai, L. (2010a). A two-tier full-information item factor analysis model with applications. *Psychometrika*, 75(4), 581–612.
- Cai, L. (2010b). High-dimensional exploratory item factor analysis by a Metropolis–Hastings Robbins–Monro algorithm. *Psychometrika*, 75(1), 33–57.
- Cai, L. (2010c). Metropolis–Hastings Robbins–Monro algorithm for confirmatory item factor analysis. *Journal of Educational and Behavioral Statistics*, 35(3), 307–335.
- Candell, G. L., & Drasgow, F. (1988). An iterative procedure for linking metrics and assessing item bias in item response theory. *Applied Psychological Measurement*, 12(3), 253–260.
- Chalmers, R. P. (2012). mirt: A multidimensional item response theory package for the R environment. *Journal of Statistical Software*, 48(6).
- Chalmers, R. P. (2018). Model-based measures for detecting and quantifying response bias. *Psychometrika*, 83(3), 696–732.
- Chalmers, R. P., Falk, C. F., & Reise, S. P. (2026). A general approach for estimating projective IRT models. *Applied Psychological Measurement*. https://doi.org/10.1177/01466216261474955
- Chalmers, R. P., Pek, J., & Liu, Y. (2017). Profile-likelihood confidence intervals in item response theory models. *Multivariate Behavioral Research*, 52(5), 533–550.
- Chen, W.-H., & Thissen, D. (1997). Local dependence indexes for item pairs using item response theory. *Journal of Educational and Behavioral Statistics*, 22(3), 265–289.
- Christensen, K. B., Makransky, G., & Horton, M. (2017). Critical values for Yen's Q3: Identification of local dependence in the Rasch model using residual correlations. *Applied Psychological Measurement*, 41(3), 178–194.
- Cook, R. D., & Johnson, M. E. (1981). A family of distributions for modelling non-elliptically symmetric multivariate data. *JRSS B*, 43(2), 210–218.
- Cronbach, L. J. (1951). Coefficient alpha and the internal structure of tests. *Psychometrika*, 16(3), 297–334.
- Davison, A. C., & Hinkley, D. V. (1997). *Bootstrap Methods and Their Application*. Cambridge University Press.
- De Boeck, P., & Wilson, M. (Eds.). (2004). *Explanatory Item Response Models: A Generalized Linear and Nonlinear Approach*. Springer.
- Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. *JRSS B*, 39, 1–38.
- Drasgow, F., & Lissak, R. I. (1983). Modified parallel analysis: A procedure for examining the latent dimensionality of dichotomously scored item responses. *Journal of Applied Psychology*, 68(3), 363–373.
- Drasgow, F., Levine, M. V., & Williams, E. A. (1985). Appropriateness measurement with polychotomous item response models and standardized indices. *British Journal of Mathematical and Statistical Psychology*, 38(1), 67–86.
- Edwards, M. C., Houts, C. R., & Cai, L. (2018). A diagnostic procedure to detect departures from local independence in item response theory models. *Psychological Methods*, 23(1), 138–149.
- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Embretson, S. E. (1999). Generating items during testing: Psychometric issues and models. *Psychometrika*, 64(4), 407–433.
- Feldt, L. S., Woodruff, D. J., & Salih, F. A. (1987). Statistical inference for coefficient alpha. *Applied Psychological Measurement*, 11(1), 93–103.
- Firth, D. (1993). Bias reduction of maximum likelihood estimates. *Biometrika*, 80, 27–38.
- Fischer, G. H. (1973). The linear logistic test model as an instrument in educational research. *Acta Psychologica*, 37(6), 359–374.
- Fischer, G. H., & Ponocny, I. (1994). An extension of the partial credit model with an application to the measurement of change. *Psychometrika*, 59(2), 177–192.
- Frank, M. J. (1979). On the simultaneous associativity of $F(x, y)$ and $x + y - F(x, y)$. *Aequationes Mathematicae*, 19, 194–226.
- Garrido, L. E., Abad, F. J., & Ponsoda, V. (2013). A new look at Horn's parallel analysis with ordinal variables. *Psychological Methods*, 18(4), 454–474.
- Gibbons, R. D., & Hedeker, D. R. (1992). Full-information item bi-factor analysis. *Psychometrika*, 57(3), 423–436.
- Glas, C. A. W. (1998). Detection of differential item functioning using Lagrange multiplier tests. *Statistica Sinica*, 8(3), 647–667.
- Glas, C. A. W. (1999). Modification indices for the 2-PL and the nominal response model. *Psychometrika*, 64(3), 273–294.
- Glorfeld, L. W. (1995). An improvement on Horn's parallel analysis methodology for selecting the correct number of factors to retain. *Educational and Psychological Measurement*, 55(3), 377–393.
- González, J., Wiberg, M., & von Davier, A. A. (2016). A note on the Poisson's binomial distribution in item response theory. *Applied Psychological Measurement*, 40(4), 302–310.
- Green, B. F., Bock, R. D., Humphreys, L. G., Linn, R. L., & Reckase, M. D. (1984). Technical guidelines for assessing computerized adaptive tests. *Journal of Educational Measurement*, 21(4), 347–360.
- Gu, M. G., & Kong, F. H. (1998). A stochastic approximation algorithm with Markov chain Monte-Carlo method for incomplete data estimation problems. *Proceedings of the National Academy of Sciences*, 95(13), 7270–7274.
- Haberman, S. J. (2009). *Linking parameter estimates derived from an item response model through separate calibrations* (Research Report RR-09-40). Educational Testing Service.
- Haebara, T. (1980). Equating logistic ability scales by a weighted least squares method. *Japanese Psychological Research*, 22, 144–149.
- Halton, J. H. (1960). On the efficiency of certain quasi-random sequences of points in evaluating multi-dimensional integrals. *Numerische Mathematik*, 2, 84–90.
- Hannan, E. J., & Quinn, B. G. (1979). The determination of the order of an autoregression. *Journal of the Royal Statistical Society: Series B*, 41(2), 190–195.
- Hastings, W. K. (1970). Monte Carlo sampling methods using Markov chains and their applications. *Biometrika*, 57(1), 97–109.
- Hayashi, K., Bentler, P. M., & Yuan, K.-H. (2007). On the likelihood ratio test for the number of factors in exploratory factor analysis. *Structural Equation Modeling*, 14(3), 505–526.
- He, Y., Cui, Z., & Osterlind, S. J. (2015). New robust scale transformation methods in the presence of outlying common items. *Applied Psychological Measurement*, 39(8), 613–626.
- Henderson, N. C., & Varadhan, R. (2019). Damped Anderson acceleration with restarts and monotonicity control for accelerating EM and EM-like algorithms. *Journal of Computational and Graphical Statistics*, 28(4), 834–846.
- Hendrickson, A. E., & White, P. O. (1964). Promax: A quick method for rotation to oblique simple structure. *British Journal of Statistical Psychology*, 17(1), 65–70.
- Holland, P. W., & Thayer, D. T. (1988). Differential item performance and the Mantel–Haenszel procedure. In H. Wainer & H. I. Braun (Eds.), *Test Validity* (pp. 129–145). Erlbaum.
- Hong, Y. (2013). On computing the distribution function for the Poisson binomial distribution. *Computational Statistics & Data Analysis*, 59, 41–51.
- Horn, J. L. (1965). A rationale and test for the number of factors in factor analysis. *Psychometrika*, 30(2), 179–185.
- Huber, P. J. (1964). Robust estimation of a location parameter. *The Annals of Mathematical Statistics*, 35(1), 73–101.
- Huber, P. J. (1967). The behavior of maximum likelihood estimates under nonstandard conditions. In *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability* (Vol. 1, pp. 221–233). University of California Press.
- Huynh, H., & Meyer, P. (2010). Use of robust z in detecting unstable items in item response theory models. *Practical Assessment, Research & Evaluation*, 15(2).
- Ip, E. H. (2010). Empirically indistinguishable multidimensional IRT and locally dependent unidimensional item response models. *British Journal of Mathematical and Statistical Psychology*, 63(2), 395–416.
- Jang, E. E., & Roussos, L. (2007). An investigation into the dimensionality of TOEFL using conditional covariance-based nonparametric approach. *Journal of Educational Measurement*, 44(1), 1–21.
- Jennrich, R. I. (1973). Standard errors for obliquely rotated factor loadings. *Psychometrika*, 38(4), 593–604.
- Jennrich, R. I. (2001). A simple general procedure for orthogonal rotation. *Psychometrika*, 66(2), 289–306.
- Jennrich, R. I. (2002). A simple general method for oblique rotation. *Psychometrika*, 67(1), 7–19.
- Jennrich, R. I., & Sampson, P. F. (1966). Rotation for simple loadings. *Psychometrika*, 31(3), 313–323.
- Jewsbury, P. A., Nydick, S. W., Liao, M., & Chen, S. (2026). Bayesian consensus calibration of continuously evolving IRT item banks. arXiv:2609.13590.
- Joe, H. (2014). *Dependence Modeling with Copulas*. Chapman & Hall/CRC.
- Kaiser, H. F. (1958). The varimax criterion for analytic rotation in factor analysis. *Psychometrika*, 23(3), 187–200.
- Kim, S. (2006). A comparative study of IRT fixed parameter calibration methods. *Journal of Educational Measurement*, 43, 355–381.
- Kim, S., & Lee, W.-C. (2006). An extension of four IRT linking methods for mixed-format tests. *Journal of Educational Measurement*, 43, 193–213.
- Kolen, M. J., & Brennan, R. L. (2014). *Test Equating, Scaling, and Linking* (3rd ed.). Springer.
- Kopf, J., Zeileis, A., & Strobl, C. (2015). Anchor selection strategies for DIF analysis: Review, assessment, and new approaches. *Educational and Psychological Measurement*, 75(1), 22–56.
- Krupskii, P., & Joe, H. (2013). Factor copula models for multivariate data. *Journal of Multivariate Analysis*, 120, 85–101.
- Le Cam, L. (1960). An approximation theorem for the Poisson binomial distribution. *Pacific Journal of Mathematics*, 10(4), 1181–1197.
- Lee, W.-C. (2010). Classification consistency and accuracy for complex assessments using item response theory. *Journal of Educational Measurement*, 47(1), 1–17.
- Li, Y. H., & Lissitz, R. W. (2000). An evaluation of the accuracy of multidimensional IRT linking. *Applied Psychological Measurement*, 24, 115–138.
- Lord, F. M. (1980). *Applications of Item Response Theory to Practical Testing Problems*. Erlbaum.
- Lord, F. M. (1982). Standard error of an equating by item response theory. *Applied Psychological Measurement*, 6(4), 463–472.
- Lord, F. M., & Wingersky, M. S. (1984). Comparison of IRT true-score and equipercentile observed-score "equatings". *Applied Psychological Measurement*, 8, 453–461.
- Lorenzo-Seva, U., Timmerman, M. E., & Kiers, H. A. L. (2011). The Hull method for selecting the number of common factors. *Multivariate Behavioral Research*, 46(2), 340–364.
- Louis, T. A. (1982). Finding the observed information matrix when using the EM algorithm. *JRSS B*, 44, 226–233.
- Luo, Dong, Liu, Liu, & Merkle (2026). Bayesian evaluation for latent variable models: A tutorial on computing information criteria and Bayes factors with the R package bleval. *Psychological Methods*. https://doi.org/10.1037/met0000852
- Mantel, N. (1963). Chi-square tests with one degree of freedom; extensions of the Mantel–Haenszel procedure. *Journal of the American Statistical Association*, 58(303), 690–700.
- Mantel, N., & Haenszel, W. (1959). Statistical aspects of the analysis of data from retrospective studies of disease. *Journal of the National Cancer Institute*, 22(4), 719–748.
- Masters, G. N. (1982). A Rasch model for partial credit scoring. *Psychometrika*, 47, 149–174.
- Maydeu-Olivares, A., & Joe, H. (2005). Limited- and full-information estimation and goodness-of-fit testing in $2^n$ contingency tables. *Journal of the American Statistical Association*, 100, 1009–1020.
- Maydeu-Olivares, A., & Joe, H. (2006). Limited information goodness-of-fit testing in multidimensional contingency tables. *Psychometrika*, 71, 713–732.
- McDonald, R. P. (1999). *Test Theory: A Unified Treatment*. Erlbaum.
- Meade, A. W. (2010). A taxonomy of effect size measures for the differential functioning of items and scales. *Journal of Applied Psychology*, 95(4), 728–743.
- Merkle, E. C., Furr, D., & Rabe-Hesketh, S. (2019). Bayesian comparison of latent variable models: Conditional versus marginal likelihoods. *Psychometrika*, 84(3), 802–829.
- Metropolis, N., Rosenbluth, A. W., Rosenbluth, M. N., Teller, A. H., & Teller, E. (1953). Equation of state calculations by fast computing machines. *The Journal of Chemical Physics*, 21(6), 1087–1092.
- Mislevy, R. J. (1984). Estimating latent distributions. *Psychometrika*, 49, 359–381.
- Mislevy, R. J. (1985). Estimation of latent group effects. *Journal of the American Statistical Association*, 80(392), 993–997.
- Mislevy, R. J. (1986). Bayes modal estimation in item response models. *Psychometrika*, 51, 177–195.
- Mislevy, R. J. (1991). Randomization-based inference about latent variables from complex samples. *Psychometrika*, 56, 177–196.
- Muraki, E. (1992). A generalized partial credit model: Application of an EM algorithm. *Applied Psychological Measurement*, 16, 159–176.
- Nandakumar, R., & Stout, W. (1993). Refinements of Stout's procedure for assessing latent trait unidimensionality. *Journal of Educational Statistics*, 18(1), 41–68.
- Nelsen, R. B. (2006). *An Introduction to Copulas* (2nd ed.). Springer.
- Nikoloulopoulos, A. K., & Joe, H. (2015). Factor copula models for item response data. *Psychometrika*, 80(1), 126–150.
- Oakes, D. (1999). Direct calculation of the information matrix via the EM algorithm. *JRSS B*, 61, 479–482.
- Ogasawara, H. (2001). Standard errors of item response theory equating/linking by response function methods. *Applied Psychological Measurement*, 25, 53–67.
- Ogasawara, H. (2003). Asymptotic standard errors of IRT observed-score equating methods. *Psychometrika*, 68(2), 193–211.
- Oka, M., Chen, Y., & Moustaki, I. (2025). Boosting stochastic optimisation for high-dimensional latent variable models. arXiv:2406.09311v3.
- Olsson, U. (1979). Maximum likelihood estimation of the polychoric correlation coefficient. *Psychometrika*, 44(4), 443–460.
- Olsson, U., Drasgow, F., & Dorans, N. J. (1982). The polyserial correlation coefficient. *Psychometrika*, 47(3), 337–347.
- Orlando, M., & Thissen, D. (2000). Likelihood-based item-fit indices for dichotomous item response theory models. *Applied Psychological Measurement*, 24, 50–64.
- Oshima, T. C., Davey, T. C., & Lee, K. (2000). Multidimensional linking: Four practical approaches. *Journal of Educational Measurement*, 37, 357–373.
- Polyak, B. T., & Juditsky, A. B. (1992). Acceleration of stochastic approximation by averaging. *SIAM Journal on Control and Optimization*, 30(4), 838–855.
- Rao, C. R. (1948). Large sample tests of statistical hypotheses concerning several parameters with applications to problems of estimation. *Mathematical Proceedings of the Cambridge Philosophical Society*, 44(1), 50–57.
- Rasch, G. (1960). *Probabilistic Models for Some Intelligence and Attainment Tests*. Danish Institute for Educational Research.
- Reckase, M. D. (2009). *Multidimensional Item Response Theory*. Springer.
- Reckase, M. D., & McKinley, R. L. (1991). The discriminating power of items that measure more than one dimension. *Applied Psychological Measurement*, 15(4), 361–373.
- Robbins, H., & Monro, S. (1951). A stochastic approximation method. *The Annals of Mathematical Statistics*, 22(3), 400–407.
- Roberts, G. O., & Rosenthal, J. S. (1998). Optimal scaling of discrete approximations to Langevin diffusions. *Journal of the Royal Statistical Society: Series B*, 60(1), 255–268.
- Roberts, G. O., & Tweedie, R. L. (1996). Exponential convergence of Langevin distributions and their discrete approximations. *Bernoulli*, 2(4), 341–363.
- Robitzsch, A. (2020). Robust Haebara linking for many groups: Performance in the case of uniform DIF. *Psych*, 2(3), 155–173.
- Rubin, D. B. (1976). Inference and missing data. *Biometrika*, 63, 581–592.
- Rubin, D. B. (1987). *Multiple imputation for nonresponse in surveys*. Wiley.
- Rudner, L. M. (2001). Computing the expected proportions of misclassified examinees. *Practical Assessment, Research & Evaluation*, 7(14).
- Rudner, L. M. (2005). Expected classification accuracy. *Practical Assessment, Research & Evaluation*, 10(13).
- Ruppert, D. (1988). *Efficient estimations from a slowly convergent Robbins–Monro process* (Technical Report 781). Cornell University, School of Operations Research and Industrial Engineering.
- Ruscio, J., & Roche, B. (2012). Determining the number of factors to retain in an exploratory factor analysis using comparison data of known factorial structure. *Psychological Assessment*, 24(2), 282–292.
- Samejima, F. (1969). Estimation of latent ability using a response pattern of graded scores. *Psychometrika Monograph*, 17.
- Schilling, S., & Bock, R. D. (2005). High-dimensional maximum marginal likelihood item factor analysis by adaptive quadrature. *Psychometrika*, 70(3), 533–555.
- Sclove, S. L. (1987). Application of model-selection criteria to some problems in multivariate analysis. *Psychometrika*, 52(3), 333–343.
- Self, S. G., & Liang, K.-Y. (1987). Asymptotic properties of maximum likelihood estimators and likelihood ratio tests under nonstandard conditions. *Journal of the American Statistical Association*, 82(398), 605–610.
- Sinharay, S. (2016). Asymptotically correct standardization of person-fit statistics beyond dichotomous items. *Psychometrika*, 81(4), 992–1013.
- Skinner, C. J. (1989). Domain means, regression and multivariate analysis. In C. J. Skinner, D. Holt & T. M. F. Smith (Eds.), *Analysis of Complex Surveys* (pp. 59–87). Wiley.
- Snijders, T. A. B. (2001). Asymptotic null distribution of person fit statistics with estimated person parameter. *Psychometrika*, 66(3), 331–342.
- Stocking, M. L., & Lord, F. M. (1983). Developing a common metric in item response theory. *Applied Psychological Measurement*, 7, 201–210.
- Stout, W. (1987). A nonparametric approach for assessing latent trait unidimensionality. *Psychometrika*, 52(4), 589–617.
- Stout, W. (1990). A new item response theory modeling approach with applications to unidimensionality assessment and ability estimation. *Psychometrika*, 55(2), 293–325.
- Stout, W., Froelich, A. G., & Gao, F. (2001). Using resampling methods to produce an improved DIMTEST procedure. In A. Boomsma, M. A. J. van Duijn, & T. A. B. Snijders (Eds.), *Essays on Item Response Theory* (pp. 357–375). Springer.
- Stucky, B. D., Thissen, D., & Edelen, M. O. (2013). Using logistic approximations of marginal trace lines to develop short assessments. *Applied Psychological Measurement*, 37(1), 41–57.
- Swaminathan, H., & Rogers, H. J. (1990). Detecting differential item functioning using logistic regression procedures. *Journal of Educational Measurement*, 27(4), 361–370.
- Thissen, D., & Wainer, H. (Eds.). (2001). *Test Scoring*. Lawrence Erlbaum Associates.
- Thissen, D., Cai, L., & Bock, R. D. (2010). The nominal categories item response model. In M. L. Nering & R. Ostini (Eds.), *Handbook of Polytomous Item Response Theory Models* (pp. 43–75). Routledge.
- Thissen, D., Pommerich, M., Billeaud, K., & Williams, V. S. L. (1995). Item response theory for scores on tests including polytomous items with ordered responses. *Applied Psychological Measurement*, 19(1), 39–49.
- Tollenaar, N., & Mooijaart, A. (2003). Type I errors and power of the parametric bootstrap goodness-of-fit test: Full and limited information. *British Journal of Mathematical and Statistical Psychology*, 56(2), 271–288.
- van der Linden, W. J., & Barrett, M. D. (2016). Linking item response model parameters. *Psychometrika*, 81(3), 650–673.
- Varadhan, R., & Roland, C. (2008). Simple and globally convergent methods for accelerating the convergence of any EM algorithm. *Scandinavian Journal of Statistics*, 35, 335–353.
- Velicer, W. F. (1976). Determining the number of components from the matrix of partial correlations. *Psychometrika*, 41(3), 321–327.
- Velicer, W. F., Eaton, C. A., & Fava, J. L. (2000). Construct explication through factor or component analysis: A review and evaluation of alternative procedures for determining the number of factors or components. In R. D. Goffin & E. Helmes (Eds.), *Problems and Solutions in Human Assessment* (pp. 41–71). Kluwer.
- Venzon, D. J., & Moolgavkar, S. H. (1988). A method for computing profile-likelihood-based confidence intervals. *Applied Statistics*, 37(1), 87–94.
- Volkova, A. Y. (1996). A refinement of the central limit theorem for sums of independent random indicators. *Theory of Probability and Its Applications*, 40(4), 791–794.
- Wald, A. (1943). Tests of statistical hypotheses concerning several parameters when the number of observations is large. *Transactions of the American Mathematical Society*, 54(3), 426–482.
- Warm, T. A. (1989). Weighted likelihood estimation of ability in item response theory. *Psychometrika*, 54, 427–450.
- White, H. (1982). Maximum likelihood estimation of misspecified models. *Econometrica*, 50(1), 1–25.
- Williams, R. L. (2000). A note on robust variance estimation for cluster-correlated data. *Biometrics*, 56(2), 645–646.
- Woods, C. M. (2007). Empirical histograms in item response theory with ordinal data. *Educational and Psychological Measurement*, 67, 73–87.
- Woods, C. M., & Lin, N. (2009). Item response theory with estimation of the latent density using Davidian curves. *Applied Psychological Measurement*, 33, 102–117.
- Wright, B. D., & Masters, G. N. (1982). *Rating Scale Analysis*. MESA Press.
- Yates, A. (1987). *Multivariate Exploratory Data Analysis: A Perspective on Exploratory Factor Analysis*. State University of New York Press.
- Yen, W. M. (1984). Effects of local item dependence on the fit and equating performance of the three-parameter logistic model. *Applied Psychological Measurement*, 8(2), 125–145.
- Zhang, D., & Davidian, M. (2001). Linear mixed models with flexible distributions of random effects for longitudinal data. *Biometrics*, 57, 795–802.
- Zhang, J. (2007). Conditional covariance theory and DETECT for polytomous items. *Psychometrika*, 72(1), 69–91.
- Zhang, J., & Stout, W. (1999). The theoretical DETECT index of dimensionality and its application to approximate simple structure. *Psychometrika*, 64(2), 213–249.
