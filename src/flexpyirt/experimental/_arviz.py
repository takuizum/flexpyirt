"""Conversion of a :class:`~flexpyirt.experimental.GibbsResult` to ArviZ (DESIGN.md §43.7).

ArviZ is the optional extra ``flexpyirt[arviz]`` and is imported here only when a conversion is
asked for. ArviZ 0.x keeps the groups in ``az.InferenceData``, ArviZ 1.x in ``xarray.DataTree``;
both are built from the same ``xarray.Dataset`` per group, so only the wrapping depends on the
version.
"""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import numpy as np

from flexpyirt.errors import MissingDependencyError

if TYPE_CHECKING:
    from flexpyirt.experimental.gibbs import GibbsResult

_SAMPLE_DIMS = ("chain", "draw")

_POSTERIOR_DIMS: dict[str, tuple[tuple[str, ...], ...]] = {
    # Field of GibbsResult -> the possible dims after (chain, draw), one per number of axes; the
    # one whose length matches the array is used. A new draw field is one line here.
    "a": (("item",), ("item", "factor")),
    "d": (("item",), ("item", "threshold")),
    "g": (("item",),),
    "latent_sd": ((),),
    "group_mean": (("group",), ("group", "factor")),
    "group_sd": (("group",), ("group", "factor")),
    "factor_correlation": (("factor", "factor_other"), ("group", "factor", "factor_other")),
    "theta": (("person",), ("person", "factor")),
    "loadings": (("item", "factor"),),
    "communality": (("item",),),
    "coefficients": (("covariate", "item_parameter"),),
    "item_covariance": (("item_parameter", "item_parameter_other"),),
}
"""Posterior variables and their trailing dims."""

_ACCEPTANCE = (
    "scale_acceptance",
    "item_acceptance",
    "group_sd_acceptance",
    "correlation_acceptance",
)
"""Per-chain acceptance rates stored in ``sample_stats`` (dims ``("chain",)``)."""

LOG_LIKELIHOOD_NAME = "responses"
"""Variable of the ``log_likelihood`` group: one observation is a person's response vector."""

_HMC_TUNING = ("hmc_step_size", "hmc_leapfrog_steps")
"""Per-chain, per-item HMC tuning from ``settings`` stored in ``sample_stats``."""


def _import_arviz() -> Any:
    """Import and return ArviZ, or raise a clear error when it is missing."""
    try:
        import arviz
    except ImportError as exc:
        raise MissingDependencyError(
            "GibbsResult.to_inference_data() needs ArviZ, which is not installed; install it with "
            '`uv add "flexpyirt[arviz]"` (or `pip install "flexpyirt[arviz]"`).'
        ) from exc
    return arviz


def _trailing_dims(name: str, values: np.ndarray) -> tuple[str, ...]:
    """Return the dims after (chain, draw): the candidate of ``name`` with one name per axis."""
    for dims in _POSTERIOR_DIMS[name]:
        if len(dims) == values.ndim - 2:
            return dims
    raise AssertionError(f"{name} has unexpected shape {values.shape}")


def _attrs(result: GibbsResult) -> dict[str, Any]:
    """Provenance, scalar settings (booleans as 0/1) and priors as ``prior_<field>``."""
    from flexpyirt import __version__

    attrs: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(),
        "inference_library": "flexpyirt",
        "inference_library_version": __version__,
    }
    for key, value in result.settings.items():
        if isinstance(value, (bool, np.bool_)):
            attrs[key] = int(value)
        elif isinstance(value, (str, int, float, np.integer, np.floating)):
            attrs[key] = value
    for prior in dataclasses.fields(result.priors):
        attrs[f"prior_{prior.name}"] = float(getattr(result.priors, prior.name))
    return attrs


def require_arviz() -> None:
    """Raise :class:`MissingDependencyError` unless ArviZ can be imported."""
    _import_arviz()


def to_inference_data(result: GibbsResult, log_likelihood: np.ndarray | None = None) -> Any:
    """Build the ArviZ groups of ``result`` (see :meth:`GibbsResult.to_inference_data`).

    ``log_likelihood`` is the ``(n_chains, n_draws, n_persons)`` array of
    :meth:`GibbsResult.person_loglik`; it becomes the group of that name (DESIGN.md §54.7).
    """
    arviz = _import_arviz()
    import xarray as xr

    n_chains, n_draws = result.n_chains, result.n_draws
    coords: dict[str, Any] = {
        "chain": np.arange(n_chains),
        "draw": np.arange(n_draws),
        "item": list(result.item_names),
    }
    if result.factor_names is not None:
        coords["factor"] = list(result.factor_names)
        coords["factor_other"] = list(result.factor_names)
    if result.group_names is not None:
        coords["group"] = [str(name) for name in result.group_names]
    if result.n_categories is not None:
        coords["threshold"] = np.arange(1, max(result.n_categories))
    if result.theta is not None:
        coords["person"] = np.arange(result.theta.shape[2])
    if log_likelihood is not None:
        # The rows of the data passed, which need not be the persons of the run.
        log_coords = {**coords, "person": np.arange(log_likelihood.shape[2])}
    if result.covariate_names is not None:
        # Hierarchical item prior (DESIGN.md §49.5).
        coords["covariate"] = list(result.covariate_names)
        coords["item_parameter"] = ["log_a", "b"]
        coords["item_parameter_other"] = ["log_a", "b"]

    posterior: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
    for name in _POSTERIOR_DIMS:
        values = getattr(result, name)
        if values is None or (name == "a" and result.latent_sd is not None):
            # The Rasch model's slopes are fixed at 1 and not a parameter.
            continue
        values = np.asarray(values)
        posterior[name] = (_SAMPLE_DIMS + _trailing_dims(name, values), values)

    sample_stats: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
    for name in _ACCEPTANCE:
        values = getattr(result, name)
        if values is not None:
            sample_stats[name] = (("chain",), np.asarray(values))
    for name in _HMC_TUNING:
        if name in result.settings:
            values = np.asarray(result.settings[name])
            sample_stats[name] = (("chain", "item"), values)

    constant_data: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
    if result.slope_mask is not None:
        constant_data["slope_mask"] = (("item", "factor"), np.asarray(result.slope_mask))
    if result.n_categories is not None:
        constant_data["n_categories"] = (("item",), np.asarray(result.n_categories))
    if result.covariates is not None:
        constant_data["covariates"] = (("item", "covariate"), np.asarray(result.covariates))

    attrs = _attrs(result)

    def dataset(
        variables: dict[str, tuple[tuple[str, ...], np.ndarray]],
        coords: dict[str, Any] = coords,
    ) -> Any:
        used = {dim for dims, _ in variables.values() for dim in dims}
        return xr.Dataset(
            variables,
            coords={dim: value for dim, value in coords.items() if dim in used},
            attrs=dict(attrs),
        )

    groups = {"posterior": dataset(posterior), "sample_stats": dataset(sample_stats)}
    if constant_data:
        groups["constant_data"] = dataset(constant_data)
    if log_likelihood is not None:
        pointwise: dict[str, tuple[tuple[str, ...], np.ndarray]] = {
            LOG_LIKELIHOOD_NAME: ((*_SAMPLE_DIMS, "person"), log_likelihood)
        }
        groups["log_likelihood"] = dataset(pointwise, log_coords)
    if int(str(arviz.__version__).split(".")[0]) >= 1:
        return xr.DataTree.from_dict(groups)
    return arviz.InferenceData(**groups)
