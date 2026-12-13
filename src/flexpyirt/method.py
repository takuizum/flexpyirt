"""Estimation method settings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from flexpyirt.errors import SpecificationError

__all__ = ["BAEM", "MHRM"]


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

    The defaults are mirt's (``BURNIN``, ``SEMCYCLES``, ``NCYCLES``, ``TOL``, ``gain``,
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
    tol : float
        Stage III stops when the largest absolute parameter change is below ``tol`` on three
        consecutive cycles (mirt's rule and its MH-RM default ``TOL``).
    gain : tuple of float
        :math:`(g_1, g_2)` of the stage-III gain :math:`\gamma_k=(g_1/k)^{g_2}` (mirt ``gain``);
        :math:`g_2\in(1/2, 1]`.
    initial_gain : float
        Gain :math:`\gamma_0` of stages I and II.
    n_mh_steps : int
        Metropolis steps per person and cycle (mirt ``MHDRAWS``).
    target_acceptance : float
        Acceptance rate the proposal scale :math:`c` is tuned towards in stage I, by
        :math:`c\leftarrow c\exp(a-a^*)`; :math:`c` is fixed from stage II on.
    n_se_cycles : int
        Cycles at the fixed estimate for the Louis (1982) information of ``se="louis"``.
    """

    n_burn_in: int = 150
    n_sem_cycles: int = 100
    max_cycles: int = 2000
    tol: float = 1e-3
    gain: tuple[float, float] = (0.1, 0.75)
    initial_gain: float = 0.2
    n_mh_steps: int = 5
    target_acceptance: float = 0.3
    n_se_cycles: int = 1000

    def __post_init__(self) -> None:
        """Validate settings."""
        for name in ("n_burn_in", "n_sem_cycles", "max_cycles", "n_mh_steps", "n_se_cycles"):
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
        if not 0 < self.target_acceptance < 1:
            raise SpecificationError(
                f"target_acceptance must be in (0, 1), got {self.target_acceptance}."
            )
