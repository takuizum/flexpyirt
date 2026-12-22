r"""Loadings and rotated results of exploratory fits (DESIGN.md §41.6–§41.7).

The standardized loadings of an item with slopes :math:`\mathbf a_j` and
:math:`\boldsymbol\theta\sim N(\mathbf 0,\boldsymbol\Phi)` are

.. math::
    \boldsymbol\lambda_j=\frac{\mathbf a_j/1.702}{\sqrt{1+\mathbf a_j^\top\boldsymbol\Phi
    \mathbf a_j/1.702^2}}

(the normal-ogive factor-analytic metric of mirt's ``summary()``; Bock, Gibbons & Muraki, 1988).
For GPCM items with :math:`K>2` categories, mirt first multiplies the slopes by
:math:`c_j=\sqrt{(K-1)\,1.702}` (its ``Lambdas()``; the rescaling of the scoring function is 1 for
GPCM's fixed scores :math:`0,\dots,K-1`), and so does :func:`slope_scales`. For nominal items
with :math:`K>2` that rescaling is :math:`\max_k\mathrm{ak}_k/(K-1)`, which depends on the
estimated scoring function. mirt also reflects such an item's row by the sign of its first slope;
that only changes displayed signs and is not copied.
Rotating them by :math:`\mathbf T` is the same as rotating the slopes,
:math:`\mathbf A^*=\mathbf A\mathbf T^{-\top}` (oblique) or :math:`\mathbf A\mathbf T`
(orthogonal), because the row scale is invariant.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from flexpyirt._compile import LATENT_ITEM
from flexpyirt.errors import SpecificationError
from flexpyirt.rotation import Rotation, rotate

if TYPE_CHECKING:
    from flexpyirt.result import FitResult

__all__ = [
    "Loadings",
    "RotationRecord",
    "loadings_of",
    "rotated_fit",
    "slope_matrix",
    "standardized_loadings",
]

# Logistic-to-normal-ogive scaling constant of the standardized loadings (as mirt).
SCALE = 1.702


@dataclass(frozen=True)
class RotationRecord:
    """What :meth:`FitResult.rotate` did, kept on the rotated result.

    ``unrotated`` is the fit it was rotated from: the statistics that count the free parameters or
    differentiate with respect to them are computed from it (DESIGN.md §41.7).
    """

    rotation: Rotation
    unrotated: FitResult


@dataclass(frozen=True)
class Loadings:
    r"""Standardized loadings of an exploratory fit (:meth:`FitResult.loadings`).

    Attributes
    ----------
    pattern : pandas.DataFrame
        Pattern loadings :math:`\boldsymbol\Lambda^*` (items x factors).
    structure : pandas.DataFrame
        Structure loadings :math:`\boldsymbol\Lambda^*\boldsymbol\Phi`.
    phi : pandas.DataFrame
        Factor correlations :math:`\boldsymbol\Phi`.
    communality : pandas.Series
        :math:`h_j^2`, the same for every rotation.
    ss_loadings : pandas.Series
        Sums of squared pattern loadings per factor.
    rotation : Rotation or None
        The rotation (``None`` for ``rotation="none"``).
    pattern_se, phi_se : pandas.DataFrame or None
        Delta-method standard errors (``se=True``; DESIGN.md §41.7).
    """

    pattern: pd.DataFrame
    structure: pd.DataFrame
    phi: pd.DataFrame
    communality: pd.Series
    ss_loadings: pd.Series
    rotation: Rotation | None
    pattern_se: pd.DataFrame | None = None
    phi_se: pd.DataFrame | None = None


def slope_matrix(fit: FitResult) -> np.ndarray:
    """Return the ``(J, D)`` slope estimates of a single-group multidimensional fit."""
    model = fit._model
    params = fit.parameters
    rows = params[params["item"] != LATENT_ITEM]
    col_of = {name: j for j, name in enumerate(model.item_names)}
    slopes = np.zeros((len(model.item_names), model.n_factors))
    for item, param, est in zip(rows["item"], rows["param"], rows["estimate"], strict=True):
        if param.startswith("a") and param[1:].isdigit():
            slopes[col_of[item], int(param[1:]) - 1] = float(est)
    return slopes


def scale_terms(fit: FitResult) -> list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
    r"""Return the interior scoring coefficients of the nominal items with :math:`K>2`.

    One ``(j, K, values, free, free_ids)`` per such item: its column, number of categories, the
    estimates of :math:`\mathrm{ak}_1,\dots,\mathrm{ak}_{K-2}`, which of them are free, and the
    free indices of those (so :mod:`flexpyirt._rotation_se` can differentiate the scale).
    """
    from flexpyirt.items import Nominal

    model = fit._model
    params = fit.parameters
    rows = params[params["item"] != LATENT_ITEM].set_index(["item", "param"])
    out = []
    for j, (name, m) in enumerate(model.items):
        if not (isinstance(m, Nominal) and m.n_categories > 2):
            continue
        keys = [(name, f"ak{k}") for k in range(1, m.n_categories - 1)]
        sub = rows.loc[keys]
        free = sub["free"].to_numpy(dtype=bool)
        out.append(
            (
                j,
                m.n_categories,
                sub["estimate"].to_numpy(dtype=float),
                free,
                sub["free_id"].to_numpy(dtype=int)[free],
            )
        )
    return out


def nominal_scale(n_categories: int, interior: Any, xp: Any = np) -> Any:
    r"""Return mirt's slope multiplier of a nominal item with interior scores ``interior``.

    :math:`\sqrt{(K-1)\,1.702}\,\max_k\mathrm{ak}_k/(K-1)`, the maximum over
    :math:`0,\mathrm{ak}_1,\dots,\mathrm{ak}_{K-2},K-1` (``xp`` is NumPy or ``jax.numpy``).
    """
    k1 = n_categories - 1
    top = xp.maximum(xp.max(interior), float(k1)) if len(interior) else float(k1)
    return math.sqrt(k1 * SCALE) * top / k1


def slope_scales(fit: FitResult) -> np.ndarray:
    r"""Return the per-item slope multipliers :math:`c_j` of the standardized loadings.

    As mirt's ``Lambdas()``: :math:`\sqrt{(K-1)\,1.702}` for GPCM items with :math:`K>2`
    categories, :math:`\sqrt{(K-1)\,1.702}\,\max_k\mathrm{ak}_k/(K-1)` for nominal items with
    :math:`K>2` (``nominal_rescale_d``: the largest scoring coefficient, including the fixed
    :math:`\mathrm{ak}_0=0` and :math:`\mathrm{ak}_{K-1}=K-1`, over :math:`K-1`), 1 otherwise.
    """
    from flexpyirt.items import GPCM

    model = fit._model
    scales = np.array(
        [
            math.sqrt((m.n_categories - 1) * SCALE)
            if isinstance(m, GPCM) and m.n_categories > 2
            else 1.0
            for _, m in model.items
        ]
    )
    for j, k, values, _, _ in scale_terms(fit):
        scales[j] = nominal_scale(k, values)
    return scales


def standardized_loadings(
    slopes: np.ndarray, phi: np.ndarray | None = None, scales: np.ndarray | None = None
) -> np.ndarray:
    r"""Return the standardized loadings of ``slopes`` row by row.

    :math:`\boldsymbol\lambda_j=(c_j\mathbf a_j/1.702)/\sqrt{1+c_j^2\mathbf a_j^\top\boldsymbol\Phi
    \mathbf a_j/1.702^2}` with the multipliers :math:`c_j` of :func:`slope_scales` (1 when
    ``scales`` is omitted; module docstring).
    """
    slopes = np.asarray(slopes, dtype=float)
    if scales is not None:
        slopes = slopes * np.asarray(scales, dtype=float)[:, None]
    scaled = slopes / SCALE
    cov = np.eye(scaled.shape[1]) if phi is None else np.asarray(phi, dtype=float)
    denom = np.sqrt(1.0 + np.einsum("jm,mk,jk->j", scaled, cov, scaled))
    out: np.ndarray = scaled / denom[:, None]
    return out


def require_exploratory(fit: FitResult, what: str) -> None:
    """Raise unless ``fit`` is an unrotated exploratory fit."""
    if getattr(fit, "_rotation", None) is not None:
        raise SpecificationError(
            f"{what} needs the unrotated exploratory fit; this result is already rotated."
        )
    if not fit._model.exploratory:
        raise SpecificationError(
            f"{what} is defined for exploratory fits (Model.with_exploratory_factors()); "
            "a confirmatory model has no rotational indeterminacy to resolve."
        )


def loadings_of(fit: FitResult, rotation: str, *, se: bool, options: dict[str, Any]) -> Loadings:
    """Implement :meth:`FitResult.loadings`."""
    require_exploratory(fit, "loadings()")
    model = fit._model
    items = pd.Index(model.item_names)
    factors = pd.Index(model.factor_names)
    lam0 = standardized_loadings(slope_matrix(fit), scales=slope_scales(fit))
    communality = pd.Series((lam0**2).sum(axis=1), index=items, name="h2")
    if rotation == "none":
        if options:
            raise SpecificationError("Rotation options need a rotation other than 'none'.")
        pattern = pd.DataFrame(lam0, index=items, columns=factors)
        phi = pd.DataFrame(np.eye(len(factors)), index=factors, columns=factors)
        rot = None
    else:
        rot = rotate(pd.DataFrame(lam0, index=items, columns=factors), method=rotation, **options)  # type: ignore[arg-type]
        pattern, phi = rot.loadings, rot.phi
    pattern_se = phi_se = None
    if se:
        from flexpyirt._rotation_se import rotated_standard_errors

        pattern_se, phi_se, _ = rotated_standard_errors(fit, rot)
    return Loadings(
        pattern=pattern,
        structure=pattern @ phi,
        phi=phi,
        communality=communality,
        ss_loadings=(pattern**2).sum(axis=0).rename("ss_loadings"),
        rotation=rot,
        pattern_se=pattern_se,
        phi_se=phi_se,
    )


def rotated_fit(fit: FitResult, rotation: str, *, se: bool, options: dict[str, Any]) -> FitResult:
    r"""Implement :meth:`FitResult.rotate`: the equivalent model with rotated slopes.

    The slopes :math:`\mathbf A^*` and the factor correlations :math:`\boldsymbol\Phi` are
    fixed at their rotated values in the parameter table (every item loads on every factor, so
    they would not be identified as free parameters); the intercepts keep their estimates and
    covariance. With ``se=True`` and a covariance, the ``se`` column of the slopes and
    correlations holds the delta-method standard errors (DESIGN.md §41.7).
    """
    require_exploratory(fit, "rotate()")
    if rotation == "none":
        raise SpecificationError("rotate() needs a rotation method; 'none' is the fit itself.")
    model = fit._model
    items = pd.Index(model.item_names)
    factors = pd.Index(model.factor_names)
    slopes = slope_matrix(fit)
    lam0 = standardized_loadings(slopes, scales=slope_scales(fit))
    rot = rotate(pd.DataFrame(lam0, index=items, columns=factors), method=rotation, **options)  # type: ignore[arg-type]
    t = rot.rotation_matrix
    rotated_slopes = slopes @ np.linalg.inv(t).T if rot.oblique else slopes @ t
    phi = rot.phi.to_numpy()

    d = model.n_factors
    rotated_model = replace(
        model,
        factors=tuple((name, model.item_names) for name in model.factor_names),
        correlated_factors=rot.oblique,
        exploratory=False,
    )
    slope_se = cor_se = None
    if se and fit.vcov is not None:
        from flexpyirt._rotation_se import rotated_standard_errors

        _, phi_se, slope_se_frame = rotated_standard_errors(fit, rot)
        slope_se = slope_se_frame.to_numpy() if slope_se_frame is not None else None
        cor_se = None if phi_se is None else phi_se.to_numpy()

    table = fit.parameters.copy()
    col_of = {name: j for j, name in enumerate(model.item_names)}
    old_free = table["free"].to_numpy(dtype=bool).copy()
    new_value = table["value"].to_numpy(dtype=float).copy()
    new_est = table["estimate"].to_numpy(dtype=float).copy()
    new_se = table["se"].to_numpy(dtype=float).copy()
    new_free = old_free.copy()
    for k, (item, param) in enumerate(zip(table["item"], table["param"], strict=True)):
        if item != LATENT_ITEM and param.startswith("a") and param[1:].isdigit():
            j, m = col_of[item], int(param[1:]) - 1
            new_value[k] = new_est[k] = rotated_slopes[j, m]
            new_se[k] = np.nan if slope_se is None else slope_se[j, m]
            new_free[k] = False
        elif item == LATENT_ITEM and param.startswith("cor_"):
            i, m = int(param[4]) - 1, int(param[5]) - 1
            new_value[k] = new_est[k] = phi[i, m]
            new_se[k] = np.nan if cor_se is None else cor_se[i, m]
    old_ids = table["free_id"].to_numpy(dtype=int)
    kept = np.unique(old_ids[new_free])
    remap = {int(old): new for new, old in enumerate(kept)}
    table["value"] = new_value
    table["estimate"] = new_est
    table["se"] = new_se
    table["free"] = new_free
    table["free_id"] = [remap[int(i)] if f else -1 for i, f in zip(old_ids, new_free, strict=True)]
    vcov = None if fit.vcov is None else fit.vcov[np.ix_(kept, kept)]
    assert d == rot.loadings.shape[1]
    return replace(
        fit,
        parameters=table,
        vcov=vcov,
        _model=rotated_model,
        _eta=np.asarray(fit._eta)[kept],
        _rotation=RotationRecord(rotation=rot, unrotated=fit),
    )
