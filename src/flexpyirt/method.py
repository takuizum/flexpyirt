"""Estimation method settings."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Literal

from flexpyirt.errors import FlexpyirtWarning, SpecificationError

__all__ = ["BAEM", "MHRM", "SOMALA"]


@dataclass(frozen=True)
class BAEM:
    r"""Settings of the Bock–Aitkin EM algorithm (Bock & Aitkin, 1981).

    Parameters
    ----------
    tol : float
        Convergence when the maximum absolute change of the free parameters between successive
        accepted iterates is below ``tol`` (same definition as mirt's ``TOL``; DESIGN.md §4.6).
    max_iter : int
        Maximum number of accepted EM (or SQUAREM) iterations.
    m_step_newton_steps : int
        Newton steps per M-step. The M-step need not be solved exactly; each step never decreases
        the expected complete-data log-likelihood, so EM stays monotone (generalized EM).
    squarem : bool
        If ``True``, accelerate the EM map with SQUAREM scheme S3 (Varadhan & Roland, 2008) and a
        monotonicity/feasibility safeguard (DESIGN.md §4.6). Defaults to ``False``.
    m_step_scale : {"natural", "unconstrained"}
        Scale on which the M-step Newton steps the bounded parameters (DESIGN.md §15.2, §15.47).
        ``"natural"`` (default) steps every parameter on its natural scale with a bounded active
        set, so boundary solutions (e.g. :math:`g=0`) are reached and flagged by
        :class:`~flexpyirt.errors.HeywoodWarning`. ``"unconstrained"`` steps each free parameter
        with a finite bound on :math:`\operatorname{logit}((x-l)/(u-l))` (both bounds finite,
        e.g. :math:`g`, :math:`u` and factor correlations), :math:`\log(x-l)` (lower bound only,
        e.g. latent variances) or :math:`\log(u-x)`; unbounded parameters such as slopes are
        not transformed. The objective, the estimates at an interior solution, the parameter
        table, the priors, the standard errors and SQUAREM are unchanged; a boundary solution is
        only approached and may need many more iterations.
    asymptote_m_step : {"joint", "mixture"}
        M-step of 3PL / 4PL items (DESIGN.md §15.49). ``"joint"`` (default) maximizes the usual
        expected complete-data log-likelihood over :math:`(a, d, g, u)` jointly by Newton.
        ``"mixture"`` (EMM; Zheng, Meng, Guo & Liu, 2018) treats each response as a guess, a slip
        or an ability-based response, which makes the asymptote update closed form and the
        slope–intercept update a weighted 2PL fit; both parts are concave. The marginal
        likelihood, its maximum, the priors and the standard errors are unchanged; the number of
        iterations differs. Other item models, and items linked across items, are unaffected.
    anderson : bool
        If ``True``, accelerate the EM map :math:`F` with Anderson acceleration (Anderson, 1965;
        Henderson & Varadhan, 2019) on the coordinates :math:`z=T(\eta)`: the log transform of
        ``m_step_scale="unconstrained"`` for a parameter with one bound, the identity for the
        others (parameters with two bounds, such as the asymptotes, included). With residual
        :math:`g_k=T(F(\eta_k))-z_k` and the last :math:`m=5` differences
        :math:`\Delta Z, \Delta G` of :math:`z` and :math:`g`,
        :math:`z_{k+1}=z_k+g_k-(\Delta Z+\Delta G)\gamma_k` with
        :math:`\gamma_k=\arg\min_\gamma\lVert g_k-\Delta G\gamma\rVert_2`. Each iteration
        costs one EM map evaluation (SQUAREM costs three plus the candidate checks). A candidate
        that leaves the bounds or lowers the log posterior is discarded and EM restarts from the
        last EM step, so the log posterior never decreases. Convergence needs the change of the
        accepted iterate and of the EM step from it below ``tol`` on two consecutive iterations,
        or on 20 in a row when candidates keep being discarded (DESIGN.md §15.50). Cannot be
        combined with ``squarem``. Defaults to ``False``.
    warmup_dtype : {"float32"} or None
        If ``"float32"``, first run EM (or SQUAREM or Anderson EM) on a ``float32`` copy of the
        problem until the largest change is below :attr:`warmup_tol`, then continue in ``float64``
        on the original problem from there until the largest change is below ``tol`` (DESIGN.md
        §29). The estimates, log-likelihood and standard errors all come from the ``float64``
        stage, so they meet the same stopping rule as a pure ``float64`` fit; they agree with it to
        about ``tol`` (the two runs stop at different points of the same EM path, not bit for bit).
        If the ``float32`` stage returns non-finite values, it is discarded and the ``float64``
        stage starts from the usual starting values. ``None`` (default) runs in ``float64``
        only. The ``float32`` stage pays off on hardware with slow ``float64`` arithmetic (most
        GPUs); on a CPU it saves at most about 15–20% of warm plain-EM time on the largest
        problems, nothing with ``squarem=True``, costs time on small problems, and adds a
        second compilation. With a likelihood that has
        several maxima (``NormalMixture``, 3PL) the warm start may lead to a different maximum
        than the classical starting values would. Needs ``jax_enable_x64`` (in ``float32`` mode
        both stages would run in ``float32``).
    e_step_dtype : {"bfloat16", "float16"} or None
        **Experimental.** If set, the E-step products over patterns, items and quadrature nodes
        (the item part of the log joint and the expected counts) round their operands to this
        16-bit dtype and accumulate in the dtype of the fit (``float64``, or ``float32`` when
        ``jax_enable_x64`` is off); the M-step, the latent distribution, the log-likelihood and
        the standard errors stay in the dtype of the fit, and ``loglik`` is recomputed in it at
        the estimates (DESIGN.md §44). A 16-bit dtype keeps about 3 significant digits, so the
        estimates differ from a full-precision fit by about :math:`10^{-3}` (``float16``) or
        :math:`10^{-2}` (``bfloat16``) whatever ``tol`` is, and EM may need many more
        iterations or stop with a ``ConvergenceWarning``. Meant for accelerators with fast 16-bit
        arithmetic; on a CPU it is slower. Emits
        :class:`~flexpyirt.experimental.ExperimentalWarning`. Not combined with
        ``warmup_dtype``, ``fit(n_starts > 1)``, an item design, a bifactor or two-tier model or
        ``Quadrature.adaptive_qmc``.
        ``None`` (default) computes the E-step in the dtype of the fit.
    """

    tol: float = 1e-4
    max_iter: int = 2000
    m_step_newton_steps: int = 3
    squarem: bool = False
    m_step_scale: Literal["natural", "unconstrained"] = "natural"
    asymptote_m_step: Literal["joint", "mixture"] = "joint"
    anderson: bool = False
    warmup_dtype: Literal["float32"] | None = None
    e_step_dtype: Literal["bfloat16", "float16"] | None = None

    def __post_init__(self) -> None:
        """Validate settings."""
        if not self.tol > 0:
            raise SpecificationError(f"tol must be positive, got {self.tol}.")
        if self.max_iter < 1:
            raise SpecificationError(f"max_iter must be >= 1, got {self.max_iter}.")
        if self.m_step_newton_steps < 1:
            raise SpecificationError(
                f"m_step_newton_steps must be >= 1, got {self.m_step_newton_steps}."
            )
        if not isinstance(self.squarem, bool):
            raise SpecificationError(f"squarem must be a bool, got {type(self.squarem).__name__}.")
        if not isinstance(self.anderson, bool):
            raise SpecificationError(
                f"anderson must be a bool, got {type(self.anderson).__name__}."
            )
        if self.anderson and self.squarem:
            raise SpecificationError(
                "squarem and anderson are alternative accelerations; set at most one to True."
            )
        if self.m_step_scale not in ("natural", "unconstrained"):
            raise SpecificationError(
                f"m_step_scale must be 'natural' or 'unconstrained', got {self.m_step_scale!r}."
            )
        if self.asymptote_m_step not in ("joint", "mixture"):
            raise SpecificationError(
                f"asymptote_m_step must be 'joint' or 'mixture', got {self.asymptote_m_step!r}."
            )
        if self.warmup_dtype not in (None, "float32"):
            raise SpecificationError(
                f"warmup_dtype must be 'float32' or None, got {self.warmup_dtype!r}."
            )
        if self.e_step_dtype not in (None, "bfloat16", "float16"):
            raise SpecificationError(
                f"e_step_dtype must be 'bfloat16', 'float16' or None, got {self.e_step_dtype!r}."
            )
        if self.e_step_dtype is not None and self.warmup_dtype is not None:
            raise SpecificationError(
                "e_step_dtype and warmup_dtype are alternative reduced-precision options; "
                "set at most one."
            )

    @property
    def warmup_tol(self) -> float:
        r"""Stopping tolerance of the ``float32`` warmup, :math:`\max(10\,\mathrm{tol},10^{-3})`.

        ``float32`` resolves about :math:`10^{-7}` relative, so the warmup stops well above that
        and leaves the last digits to the ``float64`` stage (DESIGN.md §29).
        """
        return max(10.0 * self.tol, 1e-3)


@dataclass(frozen=True)
class MHRM:
    r"""Settings of the Metropolis–Hastings Robbins–Monro algorithm (Cai, 2010; DESIGN.md §42).

    MH-RM maximizes the marginal likelihood stochastically. Each cycle imputes the latent traits
    :math:`\boldsymbol\Theta` by random-walk Metropolis (Metropolis et al., 1953; Hastings,
    1970) from :math:`p(\boldsymbol\Theta\mid\mathbf Y,\boldsymbol\eta_k)` and takes a
    stochastic Newton step on the complete-data log-likelihood
    :math:`\ell(\boldsymbol\eta;\mathbf Y,\boldsymbol\Theta)` with gradient :math:`\mathbf s_k`
    and negative Hessian :math:`\mathbf H_k`. Stage I (``n_burn_in`` cycles) and stage II
    (``n_sem_cycles``) take :math:`\boldsymbol\eta_{k+1}=\boldsymbol\eta_k+\gamma_0\,
    \operatorname{clip}(\mathbf H_k^{-1}\mathbf s_k,\pm1)`; stage III starts from the mean of
    the stage-II iterates and uses the Robbins–Monro recursion (Robbins & Monro, 1951)

    .. math::
        \boldsymbol\Gamma_k=\boldsymbol\Gamma_{k-1}+\gamma_k(\mathbf H_k-\boldsymbol\Gamma_{k-1}),
        \qquad \boldsymbol\eta_k=\boldsymbol\eta_{k-1}+\gamma_k\boldsymbol\Gamma_k^{-1}\mathbf s_k,
        \qquad \gamma_k=(g_1/k)^{g_2}.

    The defaults other than the stopping rule are mirt's (``BURNIN``,
    ``SEMCYCLES``, ``NCYCLES``, ``TOL``, ``gain``,
    ``MHDRAWS``, ``MHRM_SE_draws`` is 2000 in mirt). A fit needs a JAX PRNG key
    (``fit(..., method=MHRM(), key=jax.random.key(0))``) and is deterministic given it.

    Parameters
    ----------
    n_burn_in : int
        Stage-I cycles (mirt ``BURNIN``); the Metropolis proposal scale is tuned during them.
    n_sem_cycles : int
        Stage-II cycles (mirt ``SEMCYCLES``), averaged to start stage III.
    max_cycles : int
        Maximum stage-III cycles (mirt ``NCYCLES``).
    stopping : {"relative", "absolute"}, optional
        The stopping rule of stage III (DESIGN.md §42.3); ``"relative"`` when not given.
        ``"relative"`` looks at the mean Newton step over the second half of the :math:`K`
        cycles of stage III, in standard errors,

        .. math::
            u_k=\frac{\eta_{K,k}-\eta_{h,k}}{s_k\sum_{j=h+1}^{K}\gamma_j},\qquad
            h=\lfloor K/2\rfloor,\qquad s_k=\sqrt{[\boldsymbol\Gamma_K^{-1}]_{kk}},

        every 50 cycles from the 100th on: the fit stops when the root mean square of
        :math:`u_k` over the parameters is below ``tol`` and the largest :math:`|u_k|` below
        three times ``tol``. Neither the number of persons nor the decay of the gain changes
        its meaning. ``"absolute"`` is mirt's rule: the largest absolute parameter change is
        below ``tol`` on three consecutive cycles. A change is the gain times the noise, so
        with many persons this rule can stop far from the maximum.
    tol : float, optional
        Tolerance of the rule: in standard errors for ``"relative"`` (default 0.25), in the
        units of the parameters for ``"absolute"`` (default 0.001, mirt's ``TOL``).
        Up to version 0.5 ``tol`` always belonged to ``"absolute"``, so a ``tol`` without
        ``stopping`` gives a :class:`~flexpyirt.errors.FlexpyirtWarning`.
    gain : tuple of float
        :math:`(g_1, g_2)` of the stage-III gain :math:`\gamma_k=(g_1/k)^{g_2}` (mirt ``gain``);
        :math:`g_2\in(1/2, 1]`.
    initial_gain : float
        Gain :math:`\gamma_0` of stages I and II.
    n_mh_steps : int
        Metropolis steps per person and cycle (mirt ``MHDRAWS``).
    target_acceptance : float, optional
        Acceptance rate the proposal scale :math:`c` is tuned towards in stage I, by
        :math:`c\leftarrow c\exp(a-a^*)`; :math:`c` is fixed from stage II on. The default is
        0.3 for the random walk and 0.574 for MALA (Roberts & Rosenthal, 1998).
    n_se_cycles : int
        Cycles at the fixed estimate for the Louis (1982) information of ``se="louis"``.
    sampler : {"random_walk", "mala"}
        Sampler of the latent traits. ``"mala"`` is the Metropolis-adjusted Langevin algorithm
        (Roberts & Tweedie, 1996; Oka, Chen & Moustaki, 2025; DESIGN.md §46): the proposal
        :math:`\boldsymbol\theta^*=\boldsymbol\theta+h\nabla\ell_i(\boldsymbol\theta)+\sqrt{2h}\,
        \mathbf z` follows the gradient of the person's complete-data log-likelihood, and the
        tuned scale is the step size :math:`h`. The parameter updates are the same.
    loglik : {"quadrature", "importance"} or None
        How the result's log-likelihood is obtained (DESIGN.md §46.13): on the result's
        quadrature; by importance sampling with ``n_loglik_points`` draws per person from a
        normal proposal at the mean of the person's chain (Geweke, 1989), bias-corrected; or
        not at all (``None``: ``loglik`` is NaN). Default ``"quadrature"``.
    n_loglik_points : int
        Draws per person for ``loglik="importance"``.
    """

    n_burn_in: int = 150
    n_sem_cycles: int = 100
    max_cycles: int = 2000
    stopping: Literal["relative", "absolute"] | None = None
    tol: float | None = None
    gain: tuple[float, float] = (0.1, 0.75)
    initial_gain: float = 0.2
    n_mh_steps: int = 5
    target_acceptance: float | None = None
    n_se_cycles: int = 1000
    sampler: Literal["random_walk", "mala"] = "random_walk"
    loglik: Literal["quadrature", "importance"] | None = "quadrature"
    n_loglik_points: int = 1000

    def __post_init__(self) -> None:
        """Validate settings."""
        tol_alone = self.stopping is None and self.tol is not None
        stopping = "relative" if self.stopping is None else self.stopping
        if stopping not in _MHRM_TOL:
            raise SpecificationError(
                f"stopping must be 'relative' or 'absolute', got {stopping!r}."
            )
        object.__setattr__(self, "stopping", stopping)
        if self.tol is None:
            object.__setattr__(self, "tol", _MHRM_TOL[stopping])
        assert self.tol is not None  # filled above
        names = ("n_burn_in", "n_sem_cycles", "max_cycles", "n_mh_steps", "n_se_cycles")
        for name in (*names, "n_loglik_points"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise SpecificationError(f"{name} must be a positive integer, got {value!r}.")
        if not self.tol > 0:
            raise SpecificationError(f"tol must be positive, got {self.tol}.")
        gain = tuple(self.gain)
        if len(gain) != 2 or not gain[0] > 0 or not 0.5 < gain[1] <= 1.0:
            raise SpecificationError(
                f"gain must be (g1, g2) with g1 > 0 and 0.5 < g2 <= 1, got {self.gain!r}."
            )
        object.__setattr__(self, "gain", (float(gain[0]), float(gain[1])))
        if not 0 < self.initial_gain <= 1:
            raise SpecificationError(f"initial_gain must be in (0, 1], got {self.initial_gain}.")
        _resolve_sampler(self)
        if tol_alone:
            _warn_tol_alone(self)


@dataclass(frozen=True)
class SOMALA:
    r"""Settings of stochastic optimisation by MALA with minibatches (DESIGN.md §46).

    The algorithm of Oka, Chen & Moustaki (2025): the latent traits are drawn by the
    Metropolis-adjusted Langevin algorithm (Roberts & Tweedie, 1996) and the parameters move
    along a first-order stochastic gradient of the complete-data log-likelihood. For a batch
    :math:`S` of ``batch_size`` persons, only those persons' traits are redrawn and

    .. math::
        \boldsymbol\eta\leftarrow\boldsymbol\eta+\frac{\gamma_t}{B}\operatorname{clip}\Big(
        \mathbf C^{-1}\frac1n\sum_{i\in S}\nabla_{\boldsymbol\eta}\ell_i(
        \boldsymbol\theta_i;\boldsymbol\eta),\pm1\Big),\qquad\gamma_t=g_1\,t^{-g_2},

    where :math:`t` counts epochs (passes over the persons), :math:`B` is the number of batches
    of an epoch and :math:`\mathbf C` is the running complete-data information per person (its
    diagonal for the item parameters, the whole block for the latent distribution). The
    estimate is the Polyak–Ruppert average (Polyak & Juditsky, 1992; Ruppert, 1988) of the
    iterates of the last ``n_average`` epochs. With ``batch_size=None`` every person is in the
    batch (the paper's SOMALA); an integer gives its doubly stochastic variant (D-SOMALA). A fit
    needs a JAX PRNG key and is deterministic given it. The scaling of the step (the batch mean,
    the preconditioner :math:`\mathbf C` and the division by :math:`B`) differs from the paper's
    (DESIGN.md §46.4).

    Parameters
    ----------
    batch_size : int, optional
        Persons per parameter update; ``None`` uses all of them.
    batch_sampling : {"permutation", "independent"}
        How the batches of an epoch are drawn. ``"permutation"`` cuts one random permutation
        of the persons, so nobody is in two batches of an epoch. ``"independent"`` draws each
        batch afresh from all persons without replacement, as the code of Oka, Chen &
        Moustaki (2025) does; a person may then be in several batches of an epoch or in none.
    n_burn_in : int
        Epochs at the start during which the MALA step size is tuned; they are not averaged.
    max_epochs : int
        Maximum epochs after the burn-in.
    stopping : {"relative", "absolute"}, optional
        The stopping rule, checked every ``window`` epochs (DESIGN.md §46.7); ``"relative"``
        when not given. ``"relative"`` compares the two halves of the last ``n_average``
        epochs, the ones the estimate averages: the fit stops when the root mean
        square over the parameters of

        .. math::
            (\bar\eta_{2k}-\bar\eta_{1k})\big/s_k,\qquad
            s_k=\sqrt{[\mathbf C^{-1}]_{kk}/N},

        is below ``tol`` and the largest absolute value below three times ``tol``, with
        :math:`\bar\eta_{1k},\bar\eta_{2k}` the means of the halves and :math:`s_k` the
        complete-data standard error; its meaning does not depend on the number of persons.
        The largest value catches a few parameters that still move among many that do not.
        ``"absolute"`` is the rule of Oka, Chen & Moustaki (2025): the largest
        absolute difference between the parameter means of adjacent windows of ``window``
        epochs is below ``tol``.
    tol : float, optional
        Tolerance of the rule: in standard errors for ``"relative"`` (default 0.5), in the units
        of the parameters for ``"absolute"`` (default 0.05). Up to version 0.5 ``tol`` always
        belonged to ``"absolute"``, so a ``tol`` without ``stopping`` gives a
        :class:`~flexpyirt.errors.FlexpyirtWarning`.
    window : int
        Epochs between two checks (and per window mean of ``"absolute"``).
    n_consecutive : int, optional
        Checks in a row that must pass; by default 1 for ``"relative"`` and 10 for
        ``"absolute"``.
    n_average : int, optional
        Epochs averaged into the estimate; by default 500 for ``"relative"`` and the windows the
        rule needs, ``window * n_consecutive``, for ``"absolute"``. ``"relative"`` does not stop
        before this many epochs after the burn-in.
    gain : tuple of float
        :math:`(g_1, g_2)` of the gain :math:`\gamma_t=g_1t^{-g_2}` of an epoch;
        :math:`g_2\in(1/2, 1]` (0.51 after Zhang & Chen, 2022).
    n_steps : int
        MALA steps per person in a batch.
    step_size : float, optional
        MALA step size :math:`h`. By default it starts at 0.1 and is tuned towards
        ``target_acceptance`` during the warm-up and burn-in by
        :math:`h\leftarrow h\exp(a-a^*)`, and afterwards with the decaying gain,
        :math:`h\leftarrow h\exp\{\gamma_t(a-a^*)\}`. A given value is kept fixed.
    target_acceptance : float, optional
        Acceptance rate :math:`a^*`; 0.574 by default (Roberts & Rosenthal, 1998).
    n_se_cycles : int
        Cycles at the fixed estimate for the Louis (1982) information of ``se="louis"``.
    loglik : {"quadrature", "importance"} or None
        How the result's log-likelihood is obtained (DESIGN.md §46.13): on the result's
        quadrature; by importance sampling with ``n_loglik_points`` draws per person from a
        normal proposal at the mean of the person's chain (Geweke, 1989), bias-corrected; or
        not at all (``None``: ``loglik`` is NaN). Default ``None``: the quadrature is slow or
        infeasible for the large problems SOMALA is for.
    n_loglik_points : int
        Draws per person for ``loglik="importance"``.
    """

    batch_size: int | None = None
    batch_sampling: Literal["permutation", "independent"] = "permutation"
    n_burn_in: int = 50
    max_epochs: int = 2000
    stopping: Literal["relative", "absolute"] | None = None
    tol: float | None = None
    window: int = 50
    n_consecutive: int | None = None
    n_average: int | None = None
    gain: tuple[float, float] = (1.0, 0.51)
    n_steps: int = 1
    step_size: float | None = None
    target_acceptance: float | None = None
    n_se_cycles: int = 1000
    loglik: Literal["quadrature", "importance"] | None = None
    n_loglik_points: int = 1000

    def __post_init__(self) -> None:
        """Validate settings."""
        tol_alone = self.stopping is None and self.tol is not None
        stopping = "relative" if self.stopping is None else self.stopping
        if stopping not in _STOPPING_DEFAULTS:
            raise SpecificationError(
                f"stopping must be 'relative' or 'absolute', got {stopping!r}."
            )
        object.__setattr__(self, "stopping", stopping)
        tol, default_consecutive = _STOPPING_DEFAULTS[stopping]
        if self.tol is None:
            object.__setattr__(self, "tol", tol)
        n_consecutive = default_consecutive if self.n_consecutive is None else self.n_consecutive
        object.__setattr__(self, "n_consecutive", n_consecutive)
        if self.n_average is None:
            average = 500 if self.stopping == "relative" else self.window * n_consecutive
            object.__setattr__(self, "n_average", average)
        names = ["window", "n_consecutive", "n_average", "n_burn_in", "max_epochs", "n_steps"]
        names += ["n_se_cycles", "n_loglik_points"]
        if self.batch_size is not None:
            names.append("batch_size")
        for name in names:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise SpecificationError(f"{name} must be a positive integer, got {value!r}.")
        assert self.n_average is not None and self.tol is not None  # filled above
        if self.stopping == "relative" and self.n_average < 2:
            raise SpecificationError("stopping='relative' needs n_average >= 2 (two halves).")
        if self.batch_sampling not in ("permutation", "independent"):
            raise SpecificationError(
                "batch_sampling must be 'permutation' or 'independent', "
                f"got {self.batch_sampling!r}."
            )
        if not self.tol > 0:
            raise SpecificationError(f"tol must be positive, got {self.tol}.")
        gain = tuple(self.gain)
        if len(gain) != 2 or not gain[0] > 0 or not 0.5 < gain[1] <= 1.0:
            raise SpecificationError(
                f"gain must be (g1, g2) with g1 > 0 and 0.5 < g2 <= 1, got {self.gain!r}."
            )
        object.__setattr__(self, "gain", (float(gain[0]), float(gain[1])))
        if self.step_size is not None and not self.step_size > 0:
            raise SpecificationError(f"step_size must be positive, got {self.step_size}.")
        _resolve_sampler(self)
        if tol_alone:
            _warn_tol_alone(self)


def _warn_tol_alone(method: MHRM | SOMALA) -> None:
    """Warn that ``tol``, given without ``stopping``, is not in the unit it had up to 0.5."""
    name = type(method).__name__
    default = _MHRM_TOL["relative"] if name == "MHRM" else _STOPPING_DEFAULTS["relative"][0]
    warnings.warn(
        f"{name}(tol={method.tol:g}) without stopping uses the rule 'relative', whose tol is in "
        f"standard errors (default {default:g}). Up to flexpyirt 0.5, tol was the largest "
        "absolute parameter change: give stopping='absolute' for that rule, or "
        "stopping='relative' to keep the new one without this warning.",
        FlexpyirtWarning,
        stacklevel=4,  # the generated __init__ is in "<string>", which warn_user would not skip
    )


#: Defaults of ``tol`` and ``n_consecutive`` for the stopping rules of SOMALA (DESIGN.md §46.7).
_STOPPING_DEFAULTS = {"relative": (0.5, 1), "absolute": (0.05, 10)}
#: Default ``tol`` of the stopping rules of MH-RM (DESIGN.md §42.3).
_MHRM_TOL = {"relative": 0.25, "absolute": 1e-3}
#: Default acceptance rates: the random walk (mirt keeps 0.3–0.4) and MALA (Roberts &
#: Rosenthal, 1998).
_TARGET_ACCEPTANCE = {"random_walk": 0.3, "mala": 0.574}


def _resolve_sampler(method: MHRM | SOMALA) -> None:
    """Validate ``sampler`` and fill the sampler's default ``target_acceptance``."""
    if method.loglik not in ("quadrature", "importance", None):
        raise SpecificationError(
            f"loglik must be 'quadrature', 'importance' or None, got {method.loglik!r}."
        )
    sampler = getattr(method, "sampler", "mala")
    if sampler not in _TARGET_ACCEPTANCE:
        raise SpecificationError(f"sampler must be 'random_walk' or 'mala', got {sampler!r}.")
    target = method.target_acceptance
    if target is None:
        target = _TARGET_ACCEPTANCE[sampler]
    if not 0 < target < 1:
        raise SpecificationError(f"target_acceptance must be in (0, 1), got {target}.")
    object.__setattr__(method, "target_acceptance", float(target))
