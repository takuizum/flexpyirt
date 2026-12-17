r"""Analytic rotation of factor loadings (DESIGN.md §41.6).

:func:`rotate` rotates any loading matrix (an exploratory IRT solution, or the unrotated EFA
loadings of :func:`flexpyctt.efa`) by gradient projection (Jennrich, 2001, 2002; Bernaards &
Jennrich, 2005) with criterion gradients from JAX autodiff, or by promax (Hendrickson & White,
1964).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from flexpyirt import _rotation, _verbose
from flexpyirt._precision import check_precision, full_precision
from flexpyirt.errors import ConvergenceWarning, SpecificationError

__all__ = ["Rotation", "RotationMethod", "rotate"]

RotationMethod = Literal[
    "varimax", "quartimax", "oblimin", "quartimin", "geomin", "promax", "target"
]

# Default obliqueness of each method; None means the method allows both.
_ORTHOGONAL_ONLY = frozenset({"varimax", "quartimax"})
_OBLIQUE_ONLY = frozenset({"oblimin", "quartimin", "promax"})
# GPA's descent test stalls near a projected gradient of 1e-8 (rounding), so GPA stops here and
# Newton steps in local coordinates finish (DESIGN.md §41.6).
_GPA_FLOOR = 1e-7
# Distinct local minima are counted on criterion values rounded to this many digits.
_MINIMA_DIGITS = 8


@dataclass(frozen=True)
class Rotation:
    r"""Result of :func:`rotate`.

    Attributes
    ----------
    loadings : pandas.DataFrame
        Rotated (pattern) loadings :math:`\boldsymbol\Lambda^*`, same index and columns as the
        input.
    phi : pandas.DataFrame
        Factor correlations :math:`\boldsymbol\Phi` (the identity for an orthogonal rotation).
    rotation_matrix : numpy.ndarray
        :math:`\mathbf T`: :math:`\boldsymbol\Lambda^*=\boldsymbol\Lambda\mathbf T` (orthogonal)
        or :math:`\boldsymbol\Lambda\mathbf T^{-\top}` (oblique), with
        :math:`\boldsymbol\Phi=\mathbf T^\top\mathbf T`.
    method : str
        Rotation criterion.
    oblique : bool
        Whether the rotation is oblique.
    criterion : float
        Criterion value at the solution (NaN for promax, which has none).
    converged : bool
        Whether the projected gradient fell below ``tol``.
    n_iter : int
        GPA iterations of the best start.
    n_local_minima : int
        Number of distinct criterion values among the converged starts (1 with one start).
    """

    loadings: pd.DataFrame
    phi: pd.DataFrame
    rotation_matrix: np.ndarray
    method: str
    oblique: bool
    criterion: float
    converged: bool
    n_iter: int
    n_local_minima: int
    # How to rebuild the criterion (for the standard errors of DESIGN.md §41.7).
    criterion_name: str = field(default="", repr=False)
    criterion_args: np.ndarray = field(default_factory=lambda: np.zeros(1), repr=False)
    normalize: bool = field(default=False, repr=False)
    kappa: float = field(default=4.0, repr=False)
    reflection: np.ndarray = field(default_factory=lambda: np.ones(1), repr=False)

    @property
    def structure(self) -> pd.DataFrame:
        r"""Structure loadings :math:`\boldsymbol\Lambda^*\boldsymbol\Phi`."""
        return pd.DataFrame(
            self.loadings.to_numpy() @ self.phi.to_numpy(),
            index=self.loadings.index,
            columns=self.loadings.columns,
        )


def _resolve_oblique(method: str, oblique: bool | None) -> bool:
    if method in _ORTHOGONAL_ONLY:
        if oblique:
            raise SpecificationError(f"{method!r} is an orthogonal rotation; use oblique=False.")
        return False
    if method in _OBLIQUE_ONLY:
        if oblique is False:
            raise SpecificationError(f"{method!r} is an oblique rotation; use oblique=True.")
        return True
    return True if oblique is None else bool(oblique)


def _criterion_args(
    method: str, gamma: float, delta: float, target: np.ndarray | None, shape: tuple[int, int]
) -> tuple[str, np.ndarray]:
    """Return the kernel criterion name and its argument array."""
    if method == "target":
        if target is None:
            raise SpecificationError("method='target' needs a target matrix.")
        tgt = np.asarray(target, dtype=float)
        if tgt.shape != shape:
            raise SpecificationError(
                f"target must have the shape of the loadings {shape}, got {tgt.shape}."
            )
        mask = np.isfinite(tgt)
        if not mask.any():
            raise SpecificationError("target has no specified (non-NaN) entries.")
        return "target", np.stack([np.where(mask, tgt, 0.0), mask.astype(float)])
    if target is not None:
        raise SpecificationError("target is only used with method='target'.")
    if method == "quartimin":
        return "oblimin", np.array([0.0])
    if method == "oblimin":
        return "oblimin", np.array([float(gamma)])
    if method == "geomin":
        if not delta > 0.0:
            raise SpecificationError(f"delta must be positive, got {delta!r}.")
        return "geomin", np.array([float(delta)])
    return method, np.array([0.0])


def _haar_orthogonal(key: jax.Array, n: int, d: int) -> np.ndarray:
    """``n`` Haar-distributed orthogonal ``d x d`` matrices (QR of Gaussian matrices)."""
    z = np.asarray(jax.random.normal(key, (n, d, d), dtype=float))
    out = np.empty_like(z)
    for i in range(n):
        q, r = np.linalg.qr(z[i])
        out[i] = q * np.sign(np.diag(r))
    return out


def _kaiser_weights(a: np.ndarray) -> np.ndarray:
    r"""Return the row norms :math:`h_j=\lVert\mathbf a_j\rVert` (Kaiser normalization, 1958)."""
    h = np.sqrt((a**2).sum(axis=1))
    if np.any(h <= 0.0):
        raise SpecificationError("Kaiser normalization needs every row of loadings to be nonzero.")
    return h


def _run_gpa(
    a: np.ndarray,
    name: str,
    oblique: bool,
    args: np.ndarray,
    starts: np.ndarray,
    tol: float,
    max_iter: int,
) -> tuple[np.ndarray, float, bool, int, int]:
    """Run GPA from each start; return the best ``T``, value, convergence, iterations, minima."""
    a_j = jnp.asarray(a)
    args_j = jnp.asarray(args)
    results = [
        _rotation.gpa(
            a_j,
            jnp.asarray(t0),
            args_j,
            name=name,
            oblique=oblique,
            tol=max(tol, _GPA_FLOOR),
            max_iter=max_iter,
        )
        for t0 in starts
    ]
    values = np.array([float(r.value) for r in results])
    # Starts are compared on GPA's result (projected gradient below _GPA_FLOOR); the best one is
    # then polished.
    converged = np.array([bool(r.converged) for r in results])
    if _verbose.enabled(_verbose.DEBUG):
        for k, r in enumerate(results):
            _verbose.debug(
                f"rotation start {k + 1}/{len(results)}: criterion {values[k]:.10g}, "
                f"{'converged' if converged[k] else 'not converged'} after {int(r.n_iter)} "
                "GPA iterations"
            )
    pool = np.flatnonzero(converged) if converged.any() else np.arange(len(results))
    best = int(pool[np.argmin(values[pool])])
    n_minima = (
        len({round(float(v), _MINIMA_DIGITS) for v in values[converged]}) if converged.any() else 0
    )
    res = results[best]
    t, grad_norm, _ = _rotation.newton_polish(
        a_j, res.t, args_j, name=name, oblique=oblique, tol=tol
    )
    value = float(_rotation.criterion(name, oblique, a_j, t, args_j))
    if _verbose.enabled(_verbose.DEBUG):
        _verbose.debug(
            f"rotation: Newton polish of start {best + 1}, projected gradient norm "
            f"{float(grad_norm):.3e} (tol {tol:.0e})"
        )
    return np.asarray(t), value, float(grad_norm) < tol, int(res.n_iter), n_minima


def _promax(a: np.ndarray, kappa: float, tol: float, max_iter: int) -> tuple[np.ndarray, bool, int]:
    r"""Return the oblique :math:`\mathbf T` of promax (mirt's ``promax``; ``stats::promax``).

    Kaiser-normalized varimax :math:`\mathbf X=\mathbf A\mathbf R`, then
    :math:`\mathbf P=\mathbf X\circ|\mathbf X|^{\kappa-1}`, the least-squares
    :math:`\mathbf U=(\mathbf X^\top\mathbf X)^{-1}\mathbf X^\top\mathbf P` with columns scaled by
    :math:`\sqrt{\operatorname{diag}((\mathbf U^\top\mathbf U)^{-1})}`, and the total
    :math:`\mathbf U_{\text{tot}}=\mathbf R\mathbf U`, so :math:`\boldsymbol\Lambda^*=\mathbf A
    \mathbf U_{\text{tot}}` and :math:`\mathbf T=\mathbf U_{\text{tot}}^{-\top}`
    (Hendrickson & White, 1964).
    """
    h = _kaiser_weights(a)
    d = a.shape[1]
    t_v, _, conv, n_iter, _ = _run_gpa(
        a / h[:, None], "varimax", False, np.array([0.0]), np.eye(d)[None], tol, max_iter
    )
    x = a @ t_v
    power = x * np.abs(x) ** (kappa - 1.0)
    u = np.linalg.solve(x.T @ x, x.T @ power)
    u = u * np.sqrt(np.diag(np.linalg.inv(u.T @ u)))[None, :]
    u_total = t_v @ u
    return np.linalg.inv(u_total).T, conv, n_iter


@full_precision
@_verbose.reports
def rotate(
    loadings: pd.DataFrame | np.ndarray,
    *,
    method: RotationMethod = "oblimin",
    oblique: bool | None = None,
    gamma: float = 0.0,
    delta: float = 0.01,
    kappa: float = 4.0,
    target: pd.DataFrame | np.ndarray | None = None,
    normalize: bool = False,
    n_starts: int = 1,
    key: Any = None,
    tol: float = 1e-8,
    max_iter: int = 10_000,
    verbose: bool | int = False,
) -> Rotation:
    r"""Rotate a loading matrix analytically (DESIGN.md §41.6).

    Gradient projection minimizes a criterion :math:`Q(\boldsymbol\Lambda^*)` over orthogonal
    rotations :math:`\boldsymbol\Lambda^*=\boldsymbol\Lambda\mathbf T`,
    :math:`\mathbf T^\top\mathbf T=\mathbf I` (Jennrich, 2001), or oblique ones
    :math:`\boldsymbol\Lambda^*=\boldsymbol\Lambda\mathbf T^{-\top}`,
    :math:`\boldsymbol\Phi=\mathbf T^\top\mathbf T`, :math:`\operatorname{diag}\boldsymbol\Phi=
    \mathbf 1` (Jennrich, 2002), with :math:`\partial Q/\partial\mathbf T` from ``jax.grad`` and
    GPArotation's step rule (Bernaards & Jennrich, 2005). The criteria are those of
    GPArotation's ``vgQ.*``:

    - ``"varimax"`` (orthogonal): :math:`-\tfrac14\sum_{jm}(\lambda_{jm}^2-
      \overline{\lambda^2_{\cdot m}})^2` (Kaiser, 1958);
    - ``"quartimax"`` (orthogonal): :math:`-\tfrac14\sum_{jm}\lambda_{jm}^4`;
    - ``"oblimin"`` / ``"quartimin"`` (oblique, ``gamma`` :math:`=\gamma`, 0 for quartimin):
      :math:`\tfrac14\sum_{jm}\lambda_{jm}^2\big(x_{jm}-\tfrac{\gamma}{J}\sum_i x_{im}\big)`,
      :math:`x_{jm}=\sum_{k\ne m}\lambda_{jk}^2` (Jennrich & Sampson, 1966);
    - ``"geomin"`` (oblique by default, ``delta`` :math:`=\delta`):
      :math:`\sum_j\prod_m(\lambda_{jm}^2+\delta)^{1/D}` (Yates, 1987);
    - ``"target"`` (oblique by default): :math:`\sum_{(j,m)\in W}(\lambda_{jm}-b_{jm})^2` over
      the specified entries of ``target`` (NaN entries are unspecified: a partially specified
      target; Browne, 1972);
    - ``"promax"`` (oblique, power ``kappa``): Kaiser-normalized varimax followed by a
      least-squares fit to :math:`\lambda|\lambda|^{\kappa-1}` (Hendrickson & White, 1964), as
      mirt's and R's ``promax``.

    Each rotated column is reflected so that its largest absolute loading is positive, as mirt.
    mirt's ``rotate = "geominQ"`` / ``"geominT"`` are ``method="geomin"`` with
    ``oblique=True`` / ``False``; ``"targetQ"`` / ``"pstQ"`` are ``method="target"``.

    Parameters
    ----------
    loadings : pandas.DataFrame or numpy.ndarray
        Unrotated loadings, items x factors (at least two factors).
    method : str, default "oblimin"
        Rotation criterion (see above).
    oblique : bool, optional
        Oblique (True) or orthogonal (False) rotation for ``"geomin"`` and ``"target"``
        (default True); fixed by the other methods.
    gamma : float, default 0.0
        Oblimin :math:`\gamma` (0: quartimin, 0.5: biquartimin).
    delta : float, default 0.01
        Geomin :math:`\delta`.
    kappa : float, default 4.0
        Promax power.
    target : pandas.DataFrame or numpy.ndarray, optional
        Target matrix for ``method="target"``; NaN marks unspecified entries.
    normalize : bool, default False
        Kaiser row normalization (rotate :math:`\lambda_{jm}/h_j`, :math:`h_j=
        \lVert\boldsymbol\lambda_j\rVert`, and scale back); off by default, as mirt and
        GPArotation. Promax always normalizes its varimax step.
    n_starts : int, default 1
        Number of starting rotations: the identity, then Haar-random orthogonal matrices drawn
        from ``key``. The converged start with the lowest criterion wins. Geomin often has
        several local minima.
    key : jax.Array, optional
        PRNG key for the random starts (required when ``n_starts > 1``).
    tol : float, default 1e-8
        Convergence tolerance on the Frobenius norm of the projected gradient.
    max_iter : int, default 10000
        Maximum GPA iterations per start.
    verbose : bool or int, default False
        Report through the ``"flexpyirt"`` :mod:`logging` logger (DESIGN.md §50). ``1`` (or
        ``True``): the criterion, convergence, iterations and number of distinct local minima.
        ``2``: also each start's criterion and iterations, and the final gradient norm. Without
        a handler configured, the lines go to ``sys.stderr``. The rotation is unchanged.

    Returns
    -------
    Rotation

    Raises
    ------
    SpecificationError
        Invalid loadings or options.

    Warns
    -----
    ConvergenceWarning
        If no start converged.
    """
    check_precision()
    if isinstance(loadings, pd.DataFrame):
        index, columns = loadings.index, loadings.columns
        a = loadings.to_numpy(dtype=float)
    else:
        a = np.asarray(loadings, dtype=float)
        if a.ndim != 2:
            raise SpecificationError("loadings must be a 2-D matrix (items x factors).")
        index, columns = (
            pd.RangeIndex(a.shape[0]),
            pd.Index([f"F{m + 1}" for m in range(a.shape[1])]),
        )
    if a.ndim != 2 or a.shape[1] < 2 or a.shape[0] < a.shape[1]:
        raise SpecificationError(
            f"loadings must have at least two factors and as many items, got shape {a.shape}."
        )
    if not np.all(np.isfinite(a)):
        raise SpecificationError("loadings must be finite.")
    valid = ("varimax", "quartimax", "oblimin", "quartimin", "geomin", "promax", "target")
    if method not in valid:
        raise SpecificationError(f"method must be one of {valid}, got {method!r}.")
    if isinstance(n_starts, bool) or not isinstance(n_starts, int) or n_starts < 1:
        raise SpecificationError(f"n_starts must be a positive integer, got {n_starts!r}.")
    if n_starts > 1 and key is None:
        raise SpecificationError("n_starts > 1 needs a JAX PRNG key (key=jax.random.key(...)).")
    if not (tol > 0.0) or isinstance(max_iter, bool) or max_iter < 1:
        raise SpecificationError("tol must be positive and max_iter a positive integer.")
    is_oblique = _resolve_oblique(method, oblique)
    d = a.shape[1]
    tgt = target.to_numpy(dtype=float) if isinstance(target, pd.DataFrame) else target

    if method == "promax":
        if tgt is not None:
            raise SpecificationError("target is only used with method='target'.")
        if not kappa > 1.0:
            raise SpecificationError(f"kappa must be greater than 1, got {kappa!r}.")
        t, converged, n_iter = _promax(a, float(kappa), tol, max_iter)
        value, n_minima = float("nan"), 1
        name, args = "varimax", np.array([0.0])
    else:
        name, args = _criterion_args(method, gamma, delta, tgt, a.shape)
        h = _kaiser_weights(a) if normalize else np.ones(a.shape[0])
        starts = np.eye(d)[None]
        if n_starts > 1:
            starts = np.concatenate([starts, _haar_orthogonal(key, n_starts - 1, d)])
        t, value, converged, n_iter, n_minima = _run_gpa(
            a / h[:, None], name, is_oblique, args, starts, tol, max_iter
        )
    if _verbose.enabled(_verbose.INFO):
        _verbose.info(
            f"rotation {method!r} ({'oblique' if is_oblique else 'orthogonal'}): criterion "
            f"{value:.10g}, {'converged' if converged else 'did not converge'} after {n_iter} "
            f"iterations, {n_starts if method != 'promax' else 1} start(s), {n_minima} distinct "
            "local minima among the converged starts"
        )
    if not converged:
        import warnings

        warnings.warn(
            f"Rotation {method!r} did not converge in {max_iter} iterations (tol={tol}).",
            ConvergenceWarning,
            stacklevel=2,
        )
    lam = a @ np.linalg.inv(t).T if is_oblique else a @ t
    phi = t.T @ t if is_oblique else np.eye(d)
    # Reflect each column so that its largest absolute loading is positive (as mirt's Rotate()).
    sign = np.sign(lam[np.argmax(np.abs(lam), axis=0), np.arange(d)])
    sign[sign == 0.0] = 1.0
    lam = lam * sign
    phi = phi * np.outer(sign, sign)
    t = t * sign
    if is_oblique:
        np.fill_diagonal(phi, 1.0)
    return Rotation(
        loadings=pd.DataFrame(lam, index=index, columns=columns),
        phi=pd.DataFrame(phi, index=columns, columns=columns),
        rotation_matrix=t,
        method=method,
        oblique=is_oblique,
        criterion=value,
        converged=converged,
        n_iter=n_iter,
        n_local_minima=n_minima,
        criterion_name=name,
        criterion_args=args,
        normalize=bool(normalize) or method == "promax",
        kappa=float(kappa),
        reflection=sign,
    )
