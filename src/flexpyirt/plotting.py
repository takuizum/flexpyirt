r"""Figures of fitted models and of their diagnostics, drawn with matplotlib (DESIGN.md §21).

matplotlib is an optional dependency (``pip install "flexpyirt[plot]"``). It is imported when a
plot function is called, never by ``import flexpyirt`` or ``import flexpyirt.plotting``; without
it the plot functions raise :class:`~flexpyirt.errors.MissingDependencyError`.

The functions are thin: every number they draw comes from a public function returning a
DataFrame (:func:`~flexpyirt.item_probabilities`, :func:`~flexpyirt.empirical_item_curve`,
:func:`~flexpyirt.item_information`, :func:`~flexpyirt.test_information`,
:func:`~flexpyirt.expected_score`, :func:`~flexpyirt.wright_map_table`,
:func:`~flexpyirt.item_parameter_covariance`, :func:`~flexpyirt.latent_density`,
:func:`~flexpyirt.expected_score_difference`, :func:`~flexpyirt.dif_effect_sizes`) or from the
tables of a result object (:class:`~flexpyirt.CommonItemScreeningResult`,
:class:`~flexpyirt.LocalDependenceResult`, :class:`~flexpyirt.JSIResult`), and only those numbers
are validated. They return matplotlib objects and never call ``plt.show()``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from types import ModuleType
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from flexpyirt.curves import (
    PersonMethod,
    _normal_density,
    _select_items,
    empirical_item_curve,
    expected_score_difference,
    item_parameter_covariance,
    item_probabilities,
    latent_density,
    wright_map_table,
)
from flexpyirt.dif import (
    DIFScreenResult,
    EffectDensity,
    _check_choice,
    _effect_groups,
    dif_effect_sizes,
)
from flexpyirt.dimensionality import JSIResult, LocalDependenceResult
from flexpyirt.errors import MissingDependencyError, SpecificationError
from flexpyirt.information import (
    _coerce_theta,
    _group_names,
    _require_unidimensional,
    _resolve_group,
    expected_score,
    item_information,
    test_information,
)
from flexpyirt.result import FitResult
from flexpyirt.screening import CommonItemScreeningResult

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = [
    "plot_common_items",
    "plot_dif_effects",
    "plot_expected_score",
    "plot_information",
    "plot_item_curves",
    "plot_latent_density",
    "plot_local_dependence",
    "plot_parameter_ellipses",
    "plot_wright_map",
]

_DEFAULT_THETA = np.linspace(-4.0, 4.0, 161)
r"""Default :math:`\theta` grid of the curves."""
_PANEL_COLUMNS = 3
"""Panels per row of :func:`plot_item_curves`."""
_PANEL_LEGEND_ROWS = 12
"""Most legend rows in a panel of :func:`plot_item_curves`; more entries use more columns."""
_LEGEND_ROWS = 20
"""Most legend rows in a figure with a single panel; more entries use more columns."""
_WRIGHT_PANEL_HEIGHT = 3.8
"""Height (inches) kept for the panels of :func:`plot_wright_map` under long item names."""
_WRIGHT_LABEL_HEIGHT = 0.5
"""Height (inches) of the x label, ticks and padding of :func:`plot_wright_map`."""
_THETA_LABEL = r"$\theta$"
_FIXED_SLOPE_MODELS = ("Rasch", "PCM")
"""Item models whose slopes are all equal, so :func:`plot_common_items` leaves them out."""
_LOCAL_DEPENDENCE_LABELS = {
    "q3": "Q3",
    "q3_star": "Q3*",
    "cramer_v": "signed Cramér's V",
    "jsi": "jackknife slope index",
    "folded": "folded jackknife slope index",
}
"""Colour-bar label of each statistic of :func:`plot_local_dependence`."""
_DENSITY_ALPHA = 0.12
"""Opacity of the latent densities behind the curves of :func:`plot_dif_effects`."""
_INNER_FILL_ALPHA = 0.18
"""Fill opacity of the innermost ellipse of :func:`plot_parameter_ellipses`."""
_FILL_ALPHA_RATIO = 0.4
"""Each further ellipse is filled at this fraction of the opacity of the one inside it."""


def _pyplot() -> ModuleType:
    """Import and return ``matplotlib.pyplot``, or raise a clear error when it is missing."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise MissingDependencyError(
            "flexpyirt.plotting needs matplotlib, which is not installed; install it with "
            '`pip install "flexpyirt[plot]"` (or `uv add "flexpyirt[plot]"`).'
        ) from exc
    return plt


def _theta(theta: Any) -> np.ndarray:
    return _DEFAULT_THETA if theta is None else _coerce_theta(theta)


def _groups_to_draw(res: FitResult, group: str | None, what: str) -> list[str | None]:
    """``[group]`` when given, every group of a multiple-group model, else ``[None]``."""
    if group is not None or not res._model.is_multigroup:
        _resolve_group(res, group, what)
        return [group]
    return list(_group_names(res))


def _new_axes(ax: Axes | None) -> Axes:
    if ax is not None:
        return ax
    _, new = _pyplot().subplots(layout="constrained")
    return new  # type: ignore[no-any-return]


def _add_legend(
    axes: Axes, handles: Sequence[Any], labels: Sequence[Any], *, max_rows: int, new_figure: bool
) -> None:
    """Draw a legend that cannot squeeze the panel.

    Constrained layout makes room for a legend taller or wider than its axes by shrinking the
    axes. The entries are therefore spread over columns of at most ``max_rows`` rows, and in a
    figure created here the legend is left out of the layout. In a caller's figure the layout
    is the caller's.
    """
    legend = axes.legend(
        handles, labels, fontsize="small", ncols=max(1, math.ceil(len(handles) / max_rows))
    )
    if new_figure:
        legend.set_in_layout(False)


def plot_item_curves(
    res: FitResult,
    items: str | Sequence[str] | None = None,
    *,
    data: Any = None,
    group: Any = None,
    n_bins: int = 5,
    leave_item_out: bool = True,
    theta: Any = None,
    item_names: list[str] | None = None,
    ax: Axes | None = None,
) -> Figure:
    r"""Plot item characteristic curves, with observed proportions when ``data`` is given.

    One panel per item. A dichotomous item shows :math:`P_{j1}(\theta)`; a polytomous item
    shows every category :math:`P_{jk}(\theta)`. The curves are
    :func:`~flexpyirt.item_probabilities`; with ``data``, the points are the bin proportions
    :math:`(\bar\theta_b, O_{bk})` of :func:`~flexpyirt.empirical_item_curve`. A multiple-group
    model draws one curve per group (the DIF plot of the item).

    Parameters
    ----------
    res : FitResult
        A fitted unidimensional model.
    items : str or sequence of str, optional
        Items to plot (default: all).
    data : DataFrame or array-like, optional
        Responses; when given, the observed proportions are drawn as points.
    group : array-like, optional
        Group label of each row of ``data`` (required with ``data`` for a multiple-group
        model).
    n_bins : int, default 5
        Number of :math:`\theta` bins of the observed proportions.
    leave_item_out : bool, default True
        Bin each item by the EAP score from the other items (see
        :func:`~flexpyirt.empirical_item_curve`); ``False`` uses all items, as mirt does.
    theta : array-like, optional
        :math:`\theta` grid of the curves (default: 161 points on :math:`[-4, 4]`).
    item_names : list of str, optional
        Column names when ``data`` is an array.
    ax : matplotlib Axes, optional
        Axes to draw into; only for a single item.

    Returns
    -------
    matplotlib Figure
        The figure holding the panels (``ax.figure`` when ``ax`` is given).

    Raises
    ------
    MissingDependencyError
        If matplotlib is not installed.
    SpecificationError
        As :func:`~flexpyirt.empirical_item_curve`, and for ``ax`` with more than one item or
        ``group`` / ``item_names`` without ``data``.
    """
    _require_unidimensional(res, "plot_item_curves()")
    plt = _pyplot()
    chosen = _select_items(res, items)
    if ax is not None and len(chosen) != 1:
        raise SpecificationError("ax= draws a single item; pass one item or leave ax=None.")
    if data is None and (group is not None or item_names is not None):
        raise SpecificationError("group= and item_names= are only used together with data.")
    grid = _theta(theta)
    groups = _groups_to_draw(res, None, "plot_item_curves()")
    observed = (
        None
        if data is None
        else empirical_item_curve(
            res,
            data,
            items=chosen,
            n_bins=n_bins,
            leave_item_out=leave_item_out,
            group=group,
            item_names=item_names,
        )
    )
    if ax is not None:
        axes = [ax]
        figure = ax.figure
    else:
        n_cols = min(_PANEL_COLUMNS, len(chosen))
        n_rows = math.ceil(len(chosen) / n_cols)
        figure, grid_axes = plt.subplots(
            n_rows,
            n_cols,
            squeeze=False,
            figsize=(4.0 * n_cols, 3.2 * n_rows),
            layout="constrained",
        )
        axes = list(grid_axes.ravel())
        for unused in axes[len(chosen) :]:
            unused.set_visible(False)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for panel, item in zip(axes, chosen, strict=False):
        for g_pos, g in enumerate(groups):
            curves = item_probabilities(res, grid, items=item, group=g)
            n_categories = int(curves["category"].max()) + 1
            shown = [1] if n_categories == 2 else list(range(n_categories))
            for k_pos, k in enumerate(shown):
                color = colors[(g_pos if len(groups) > 1 else k_pos) % len(colors)]
                curve = curves[curves["category"] == k]
                label = ", ".join(
                    part
                    for part in (g, None if n_categories == 2 else f"category {k}")
                    if part is not None
                )
                panel.plot(
                    curve["theta"].to_numpy(),
                    curve["probability"].to_numpy(),
                    color=color,
                    linestyle=["-", "--", ":", "-."][k_pos % 4] if len(groups) > 1 else "-",
                    label=label or None,
                )
                if observed is not None:
                    rows = observed[(observed["item"] == item) & (observed["category"] == k)]
                    if g is not None:
                        rows = rows[rows["group"] == g]
                    panel.scatter(
                        rows["theta"].to_numpy(), rows["observed"].to_numpy(), color=color, s=14
                    )
        panel.set_title(item)
        panel.set_xlabel(_THETA_LABEL)
        panel.set_ylabel(r"$P(\theta)$")
        panel.set_ylim(-0.02, 1.02)
        if any(not str(line.get_label()).startswith("_") for line in panel.lines):
            _add_legend(
                panel,
                *panel.get_legend_handles_labels(),
                max_rows=_PANEL_LEGEND_ROWS,
                new_figure=ax is None,
            )
    return figure  # type: ignore[return-value]


def plot_information(
    res: FitResult,
    items: str | Sequence[str] | None = None,
    *,
    standard_error: bool = False,
    group: str | None = None,
    theta: Any = None,
    ax: Axes | None = None,
) -> Axes:
    r"""Plot the test information (default) or the information of the given items.

    The curves are :func:`~flexpyirt.test_information` (column ``information``) or
    :func:`~flexpyirt.item_information`. With ``standard_error=True`` the conditional standard
    error :math:`I(\theta)^{-1/2}` (column ``se``) is drawn on a second y axis. A
    multiple-group model draws every group unless ``group`` names one.

    Parameters
    ----------
    res : FitResult
        A fitted unidimensional model.
    items : str or sequence of str, optional
        Items whose information is drawn; default: the test information.
    standard_error : bool, default False
        Also draw the standard error of the test information (not with ``items``).
    group : str, optional
        Group name (default: every group of a multiple-group model).
    theta : array-like, optional
        :math:`\theta` grid (default: 161 points on :math:`[-4, 4]`).
    ax : matplotlib Axes, optional
        Axes to draw into (default: a new figure).

    Returns
    -------
    matplotlib Axes
        The axes of the information curves; the standard error is on twin axes made with
        ``ax.twinx()`` (the other axes of ``ax.figure``).

    Raises
    ------
    MissingDependencyError
        If matplotlib is not installed.
    SpecificationError
        For a multidimensional model, an unknown item or group, or ``standard_error`` with
        ``items``.
    """
    _require_unidimensional(res, "plot_information()")
    _pyplot()
    if standard_error and items is not None:
        raise SpecificationError("standard_error=True draws the test information's SE only.")
    chosen = None if items is None else _select_items(res, items)
    grid = _theta(theta)
    groups = _groups_to_draw(res, group, "plot_information()")
    axes = _new_axes(ax)
    twin = axes.twinx() if standard_error else None
    for g in groups:
        prefix = "" if g is None else f"{g}: "
        if chosen is None:
            info = test_information(res, grid, group=g)
            axes.plot(grid, info["information"].to_numpy(), label=f"{prefix}information")
            if twin is not None:
                twin.plot(grid, info["se"].to_numpy(), linestyle="--", label=f"{prefix}SE")
        else:
            info = item_information(res, grid, group=g)
            for item in chosen:
                axes.plot(grid, info[item].to_numpy(), label=f"{prefix}{item}")
    axes.set_xlabel(_THETA_LABEL)
    axes.set_ylabel("information")
    if twin is not None:
        twin.set_ylabel("standard error")
    if len(axes.lines) > 1 or twin is not None:
        handles, labels = axes.get_legend_handles_labels()
        if twin is not None:
            more_handles, more_labels = twin.get_legend_handles_labels()
            handles, labels = handles + more_handles, labels + more_labels
        _add_legend(axes, handles, labels, max_rows=_LEGEND_ROWS, new_figure=ax is None)
    return axes


def plot_expected_score(
    res: FitResult,
    *,
    group: str | None = None,
    theta: Any = None,
    ax: Axes | None = None,
) -> Axes:
    r"""Plot the test characteristic curve :math:`T(\theta)=\sum_jE_j(\theta)`.

    The curve is the column ``total`` of :func:`~flexpyirt.expected_score`. A multiple-group
    model draws every group unless ``group`` names one.

    Parameters
    ----------
    res : FitResult
        A fitted unidimensional model.
    group : str, optional
        Group name (default: every group of a multiple-group model).
    theta : array-like, optional
        :math:`\theta` grid (default: 161 points on :math:`[-4, 4]`).
    ax : matplotlib Axes, optional
        Axes to draw into (default: a new figure).

    Returns
    -------
    matplotlib Axes

    Raises
    ------
    MissingDependencyError
        If matplotlib is not installed.
    SpecificationError
        For a multidimensional model or an unknown group.
    """
    _require_unidimensional(res, "plot_expected_score()")
    _pyplot()
    grid = _theta(theta)
    groups = _groups_to_draw(res, group, "plot_expected_score()")
    axes = _new_axes(ax)
    for g in groups:
        total = expected_score(res, grid, group=g)["total"].to_numpy()
        axes.plot(grid, total, label=g)
    axes.set_xlabel(_THETA_LABEL)
    axes.set_ylabel("expected test score")
    if len(groups) > 1:
        _add_legend(
            axes, *axes.get_legend_handles_labels(), max_rows=_LEGEND_ROWS, new_figure=ax is None
        )
    return axes


def plot_wright_map(
    res: FitResult,
    data: Any,
    *,
    group: Any = None,
    item_names: list[str] | None = None,
    method: PersonMethod = "EAP",
    n_bins: int = 30,
) -> Figure:
    r"""Plot an item–person (Wright) map: the person distribution beside the item locations.

    The left panel is a horizontal histogram of the person scores and the right panel shows
    each item's Thurstonian thresholds on the same :math:`\theta` axis; both come from
    :func:`~flexpyirt.wright_map_table`. A multiple-group model overlays one histogram and one
    set of item markers per group.

    Parameters
    ----------
    res : FitResult
        A fitted unidimensional model.
    data : DataFrame or array-like
        Responses on the fitted items (NaN is missing).
    group : array-like, optional
        Group label of each row of ``data`` (required for a multiple-group model).
    item_names : list of str, optional
        Column names when ``data`` is an array.
    method : {"EAP", "MAP", "WLE"}, default "EAP"
        Scoring method of the persons.
    n_bins : int, default 30
        Number of histogram bins.

    Returns
    -------
    matplotlib Figure
        A figure with two axes sharing the :math:`\theta` (y) axis: persons, then items. It is
        8 by 5 inches, and taller when long item names need the room.

    Raises
    ------
    MissingDependencyError
        If matplotlib is not installed.
    SpecificationError
        As :func:`~flexpyirt.wright_map_table`, or ``n_bins`` that is not a positive integer.
    """
    _require_unidimensional(res, "plot_wright_map()")
    plt = _pyplot()
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
        raise SpecificationError(f"n_bins must be a positive integer, got {n_bins!r}.")
    table = wright_map_table(res, data, group=group, item_names=item_names, method=method)
    figure, (left, right) = plt.subplots(
        1,
        2,
        sharey=True,
        figsize=(8.0, 5.0),
        gridspec_kw={"width_ratios": [1, 2]},
        layout="constrained",
    )
    persons, items = table.persons, table.items
    names = list(res._model.item_names)
    groups: list[str | None] = list(_group_names(res)) if res._model.is_multigroup else [None]
    finite = persons["theta"].to_numpy()
    edges = np.histogram_bin_edges(finite[np.isfinite(finite)], bins=n_bins)
    offsets = np.linspace(-0.15, 0.15, len(groups)) if len(groups) > 1 else [0.0]
    for g, offset in zip(groups, offsets, strict=True):
        p = persons if g is None else persons[persons["group"] == g]
        left.hist(
            p["theta"].to_numpy(),
            bins=edges,
            orientation="horizontal",
            histtype="step" if len(groups) > 1 else "bar",
            label=g,
        )
        it = items if g is None else items[items["group"] == g]
        x = np.asarray([names.index(i) for i in it["item"]], dtype=float) + offset
        right.scatter(x, it["location"].to_numpy(), marker="_", s=120, label=g)
    left.invert_xaxis()
    left.set_xlabel("persons")
    left.set_ylabel(_THETA_LABEL)
    right.set_xticks(range(len(names)), names, rotation=90)
    right.set_xlabel("items (Thurstonian thresholds)")
    if len(groups) > 1:
        _add_legend(
            right, *right.get_legend_handles_labels(), max_rows=_LEGEND_ROWS, new_figure=True
        )
    # The item names are vertical: a taller figure keeps long ones from squeezing the panels.
    name_height = max(t.get_window_extent().height for t in right.get_xticklabels()) / figure.dpi
    width, height = figure.get_size_inches()
    figure.set_size_inches(
        width, max(height, _WRIGHT_PANEL_HEIGHT + _WRIGHT_LABEL_HEIGHT + name_height)
    )
    return figure  # type: ignore[no-any-return]


def plot_parameter_ellipses(
    res: FitResult,
    x: str = "d",
    y: str = "a",
    *,
    items: str | Sequence[str] | None = None,
    group: str | None = None,
    radii: Sequence[float] = (1.0, 2.0),
    labels: bool = True,
    ax: Axes | None = None,
) -> Axes:
    r"""Plot each item's estimates of two parameters with their joint sampling ellipses.

    For item :math:`j` with estimates :math:`\hat{\boldsymbol\xi}_j=(\hat x_j,\hat y_j)^\top` and
    covariance :math:`\hat{\boldsymbol\Sigma}_j` (:func:`~flexpyirt.item_parameter_covariance`,
    the block of ``res.vcov``), the ellipse of radius :math:`r` is

    .. math::

        \{\boldsymbol\xi:(\boldsymbol\xi-\hat{\boldsymbol\xi}_j)^\top
        \hat{\boldsymbol\Sigma}_j^{-1}(\boldsymbol\xi-\hat{\boldsymbol\xi}_j)\le r^2\},

    with axes along the eigenvectors of :math:`\hat{\boldsymbol\Sigma}_j` and half-lengths
    :math:`r\sqrt{\lambda}`. Under asymptotic normality it covers the true value with
    probability :math:`1-e^{-r^2/2}` (:math:`\chi^2_2`): 39% for :math:`r=1` and 86% for
    :math:`r=2` (not the 68% and 95% of one parameter); ``radii=(2.4477,)`` gives a 95%
    region. The inner ellipse is filled darkest and each outer one lighter. A fixed parameter
    flattens the ellipse to a segment. A multiple-group model draws every group in its own
    colour unless ``group`` names one.

    Parameters
    ----------
    res : FitResult
        A fitted model with a covariance matrix (``se`` not ``None``).
    x, y : str, default "d" and "a"
        Parameter names on the x and y axes, as in ``res.parameters["param"]``.
    items : str or sequence of str, optional
        Items to draw. Default: every item that has both parameters.
    group : str, optional
        Group name (default: every group of a multiple-group model).
    radii : sequence of float, default (1.0, 2.0)
        Mahalanobis radii :math:`r` of the ellipses (1σ and 2σ), each positive.
    labels : bool, default True
        Write the item name beside each estimate.
    ax : matplotlib Axes, optional
        Axes to draw into (default: a new figure).

    Returns
    -------
    matplotlib Axes

    Raises
    ------
    MissingDependencyError
        If matplotlib is not installed.
    SpecificationError
        As :func:`~flexpyirt.item_parameter_covariance`, or for empty or non-positive
        ``radii``.
    """
    plt = _pyplot()
    from matplotlib.patches import Ellipse, Patch

    sizes = [float(r) for r in radii]
    if not sizes or not all(np.isfinite(r) and r > 0 for r in sizes):
        raise SpecificationError(f"radii must be positive numbers, got {list(radii)!r}.")
    table = item_parameter_covariance(res, x, y, items=items, group=group)
    axes = _new_axes(ax)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    multigroup = "group" in table.columns
    groups = list(dict.fromkeys(table["group"])) if multigroup else [None]
    ordered = sorted(sizes)
    alphas = {r: _INNER_FILL_ALPHA * _FILL_ALPHA_RATIO**k for k, r in enumerate(ordered)}
    for g_pos, g in enumerate(groups):
        color = colors[g_pos % len(colors)]
        rows = table if g is None else table[table["group"] == g]
        values = rows[["x", "y", "x_var", "y_var", "covariance"]].to_numpy(dtype=np.float64)
        for item, (x_hat, y_hat, x_var, y_var, cov_xy) in zip(rows["item"], values, strict=True):
            center = (float(x_hat), float(y_hat))
            cov = np.array([[x_var, cov_xy], [cov_xy, y_var]])
            eigenvalues, eigenvectors = np.linalg.eigh(cov)
            eigenvalues = np.clip(eigenvalues, 0.0, None)
            angle = float(np.degrees(np.arctan2(eigenvectors[1, 1], eigenvectors[0, 1])))
            for r in reversed(ordered):
                axes.add_patch(
                    Ellipse(
                        center,
                        2.0 * r * float(np.sqrt(eigenvalues[1])),
                        2.0 * r * float(np.sqrt(eigenvalues[0])),
                        angle=angle,
                        facecolor=color,
                        edgecolor=color,
                        alpha=alphas[r],
                        linewidth=1.2 if r == ordered[0] else 0.6,
                    )
                )
            if labels:
                axes.annotate(
                    str(item),
                    center,
                    xytext=(5, 5),
                    textcoords="offset points",
                    fontsize="small",
                )
        axes.scatter(
            rows["x"].to_numpy(), rows["y"].to_numpy(), color=color, s=14, zorder=3, label=g
        )
    axes.autoscale_view()
    axes.set_xlabel(x)
    axes.set_ylabel(y)
    handles, names = axes.get_legend_handles_labels()
    gray = "0.4"
    for r in ordered:
        handles.append(Patch(facecolor=gray, edgecolor=gray, alpha=alphas[r]))
        names.append(f"r = {r:g} ({1.0 - np.exp(-0.5 * r * r):.0%})")
    _add_legend(axes, handles, names, max_rows=_LEGEND_ROWS, new_figure=ax is None)
    return axes


def _common_item_panel(axes: Axes, table: Any, parameter: str, labels: str) -> None:
    """Draw one parameter of the common items, target against transformed source."""
    colors = _pyplot().rcParams["axes.prop_cycle"].by_key()["color"]
    kept = table["kept"].to_numpy(dtype=bool)
    flagged = table["flagged"].to_numpy(dtype=bool)
    x = table[f"{parameter}_target"].to_numpy(dtype=float)
    y = table[f"{parameter}_source"].to_numpy(dtype=float)
    names = table["item"].tolist()
    classes = [
        ("kept", kept & ~flagged, "o", False, 0),
        ("flagged, kept", kept & flagged, "^", True, 1),
        ("removed", ~kept, "X", True, 3),
    ]
    axes.axline((0.0, 0.0), slope=1.0, color="0.6", linewidth=1.0, zorder=1)
    for name, mask, marker, marked, color in classes:
        if not mask.any():
            continue
        axes.scatter(
            x[mask],
            y[mask],
            color=colors[color % len(colors)],
            marker=marker,
            s=36 if marked else 20,
            label=name,
            zorder=3,
        )
        if labels == "all" or (labels == "flagged" and marked):
            for j in np.flatnonzero(mask):
                if np.isfinite(x[j]) and np.isfinite(y[j]):
                    axes.annotate(
                        str(names[j]),
                        (x[j], y[j]),
                        xytext=(5, 5),
                        textcoords="offset points",
                        fontsize="small",
                    )
    both = np.concatenate([x, y])
    both = both[np.isfinite(both)]
    if both.size:
        low, high = float(both.min()), float(both.max())
        pad = 0.08 * (high - low) if high > low else 0.5
        axes.set_xlim(low - pad, high + pad)
        axes.set_ylim(low - pad, high + pad)
    axes.set_aspect("equal", adjustable="box")
    what = {"a": "slope a", "b": "location b"}[parameter]
    axes.set_xlabel(f"{what}, target")
    axes.set_ylabel(f"{what}, source after linking")


def plot_common_items(
    screening: CommonItemScreeningResult,
    *,
    parameter: Literal["a", "b"] | None = None,
    labels: Literal["flagged", "all", "none"] = "flagged",
    ax: Axes | None = None,
) -> Figure:
    r"""Plot the common items of a linking, target against transformed source estimates.

    One panel for the location :math:`b` and one for the slope :math:`a`. Each point is a common
    item: the target estimate on the x axis and the source estimate on the target scale,

    .. math::

        b_j^*=A\,b_j+B,\qquad a_j^*=a_j/A,

    on the y axis (Kolen & Brennan, 2014), read from the ``table`` of
    :func:`~flexpyirt.screen_common_items`. Without drift the points lie on the identity line up
    to sampling error. The marks tell the items kept, those flagged but kept (``purify=False``,
    or a purification that stopped early) and those removed. For a linking that was not
    screened, use ``screen_common_items(..., purify=False)``.

    Parameters
    ----------
    screening : CommonItemScreeningResult
        Result of :func:`~flexpyirt.screen_common_items`.
    parameter : {"a", "b"}, optional
        Draw only the slopes or only the locations. Default: both, or only the locations when
        every common item is a Rasch or PCM item (their slopes are all equal).
    labels : {"flagged", "all", "none"}, default "flagged"
        Items whose names are written: the flagged and the removed ones, every item or none.
    ax : matplotlib Axes, optional
        Axes to draw into; only for a single panel.

    Returns
    -------
    matplotlib Figure
        The figure holding the panels (``ax.figure`` when ``ax`` is given).

    Raises
    ------
    MissingDependencyError
        If matplotlib is not installed.
    SpecificationError
        If ``screening`` is not a :class:`~flexpyirt.CommonItemScreeningResult`, for an unknown
        ``parameter`` or ``labels``, or for ``ax`` with two panels.
    """
    if not isinstance(screening, CommonItemScreeningResult):
        raise SpecificationError(
            "plot_common_items() needs the result of screen_common_items(), got "
            f"{type(screening).__name__}; for a plain linking use "
            "screen_common_items(..., purify=False)."
        )
    if parameter not in (None, "a", "b"):
        raise SpecificationError(f"Unknown parameter={parameter!r}; use 'a', 'b' or None.")
    if labels not in ("flagged", "all", "none"):
        raise SpecificationError(f"Unknown labels={labels!r}; use 'flagged', 'all' or 'none'.")
    plt = _pyplot()
    table = screening.table
    if parameter is not None:
        shown = [parameter]
    elif table["model"].isin(_FIXED_SLOPE_MODELS).all():
        shown = ["b"]
    else:
        shown = ["b", "a"]
    if ax is not None and len(shown) != 1:
        raise SpecificationError("ax= draws a single panel; pass parameter='a' or parameter='b'.")
    if ax is not None:
        axes = [ax]
        figure = ax.figure
    else:
        figure, grid_axes = plt.subplots(
            1, len(shown), squeeze=False, figsize=(4.6 * len(shown), 4.6), layout="constrained"
        )
        axes = list(grid_axes.ravel())
    for panel, name in zip(axes, shown, strict=True):
        _common_item_panel(panel, table, name, labels)
    handles, names = axes[0].get_legend_handles_labels()
    _add_legend(axes[0], handles, names, max_rows=_LEGEND_ROWS, new_figure=ax is None)
    return figure  # type: ignore[return-value]


def _histogram_steps(
    res: FitResult, theta: Any, group: str | None
) -> tuple[np.ndarray, np.ndarray]:
    """Bin densities and bin edges of an empirical histogram, cut to the range of ``theta``."""
    nodes = np.asarray(res._quadrature.nodes(), dtype=float)
    half = 0.5 * (nodes[-1] - nodes[0]) / (nodes.size - 1)
    if theta is not None:
        grid = _coerce_theta(theta)
        shown = (nodes + half > grid.min()) & (nodes - half <= grid.max())
        if not shown.any():
            raise SpecificationError("theta= lies outside the grid of the EmpiricalHistogram.")
        nodes = nodes[shown]
    density = latent_density(res, nodes, group=group)["density"].to_numpy()
    return density, np.append(nodes - half, nodes[-1] + half)


def plot_latent_density(
    res: FitResult,
    *,
    group: str | None = None,
    theta: Any = None,
    normal_reference: bool = False,
    ax: Axes | None = None,
) -> Axes:
    r"""Plot the estimated density of the latent trait.

    The curve is :func:`~flexpyirt.latent_density`. An
    :class:`~flexpyirt.EmpiricalHistogram` is drawn as steps, one per node of the quadrature
    grid. A multiple-group model draws every group unless ``group`` names one.

    Parameters
    ----------
    res : FitResult
        A fitted unidimensional model without latent regression.
    group : str, optional
        Group name (default: every group of a multiple-group model).
    theta : array-like, optional
        :math:`\theta` grid (default: 161 points on :math:`[-4, 4]`). For an empirical
        histogram only its range is used: the bins that overlap it are drawn (default: all).
    normal_reference : bool, default False
        Also draw, dashed, the normal density with the mean and variance of ``res.latent``, to
        judge how far the estimated density is from normal.
    ax : matplotlib Axes, optional
        Axes to draw into (default: a new figure).

    Returns
    -------
    matplotlib Axes

    Raises
    ------
    MissingDependencyError
        If matplotlib is not installed.
    SpecificationError
        As :func:`~flexpyirt.latent_density`, or for a ``theta`` outside the grid of an
        empirical histogram.
    """
    _require_unidimensional(res, "plot_latent_density()")
    plt = _pyplot()
    histogram = res._model.is_empirical_histogram
    groups = _groups_to_draw(res, group, "plot_latent_density()")
    grid = _theta(theta)
    curves = [
        _histogram_steps(res, theta, g)
        if histogram
        else (latent_density(res, grid, group=g)["density"].to_numpy(), grid)
        for g in groups
    ]
    axes = _new_axes(ax)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    latent = res.latent.set_index("group")
    for position, (g, (density, x)) in enumerate(zip(groups, curves, strict=True)):
        color = colors[position % len(colors)]
        label = "estimated" if g is None else g
        if histogram:
            axes.stairs(density, x, color=color, label=label)
        else:
            axes.plot(x, density, color=color, label=label)
        if normal_reference:
            name = latent.index[0] if g is None else g
            mean, var = latent.loc[name, ["mean", "var"]].to_numpy(dtype=float)
            reference = np.linspace(x[0], x[-1], _DEFAULT_THETA.size) if histogram else x
            axes.plot(
                reference,
                _normal_density(reference, mean, var),
                color=color,
                linestyle="--",
                linewidth=1.0,
                label="normal" if g is None else f"{g}: normal",
            )
    axes.set_xlabel(_THETA_LABEL)
    axes.set_ylabel("density")
    axes.set_ylim(bottom=0.0)
    if len(groups) > 1 or normal_reference:
        _add_legend(
            axes, *axes.get_legend_handles_labels(), max_rows=_LEGEND_ROWS, new_figure=ax is None
        )
    return axes


def _items_with_differences(res: FitResult, focal: Sequence[str]) -> list[str]:
    """Items with a parameter estimate that differs between the reference and a focal group."""
    table = res.parameters
    reference = _group_names(res)[0]
    wide = table.pivot(index=["item", "param"], columns="group", values="estimate")
    unequal = wide[list(focal)].ne(wide[reference], axis=0).any(axis=1)
    differing = set(unequal[unequal].index.get_level_values("item"))
    return [i for i in res._model.item_names if i in differing]


def _shade_density(
    panel: Axes, res: FitResult, grid: np.ndarray, groups: Sequence[str], colors: Sequence[str]
) -> None:
    """Shade the latent densities of ``groups`` behind ``panel``, on a hidden second y axis."""
    behind = panel.twinx()
    for g, color in zip(groups, colors, strict=True):
        if res._model.is_empirical_histogram:
            density, edges = _histogram_steps(res, grid, g)
            behind.stairs(density, edges, fill=True, color=color, alpha=_DENSITY_ALPHA)
        else:
            density = latent_density(res, grid, group=g)["density"].to_numpy()
            behind.fill_between(grid, density, color=color, alpha=_DENSITY_ALPHA, linewidth=0)
    behind.set_ylim(bottom=0.0)
    behind.set_axis_off()
    # Twin axes are drawn over the original ones: lift the panel and let the shading show through.
    panel.set_zorder(behind.get_zorder() + 1)
    panel.patch.set_visible(False)


def plot_dif_effects(
    result: FitResult | DIFScreenResult,
    items: str | Sequence[str] | None = None,
    *,
    level: Literal["item", "test"] = "item",
    focal: str | Iterable[str] | None = None,
    density: EffectDensity = "focal",
    theta: Any = None,
    ax: Axes | None = None,
) -> Figure:
    r"""Plot where on :math:`\theta` the expected scores of the groups differ, and by how much.

    One panel per item with the difference :math:`D_{fj}(\theta)=E_{fj}(\theta)-E_{rj}(\theta)`
    of each focal group :math:`f` from the reference (first) group, from
    :func:`~flexpyirt.expected_score_difference`; ``level="test"`` draws the sum over the items
    (differential test functioning) in a single panel. The shading is the latent density that
    weights the effect sizes (:func:`~flexpyirt.latent_density`, its own scale), so a large
    difference where nobody is located is seen as such. The legend gives the signed and
    unsigned differences of :func:`~flexpyirt.dif_effect_sizes` (Chalmers, 2018).

    Parameters
    ----------
    result : FitResult or DIFScreenResult
        A unidimensional multiple-group fit (for a :class:`~flexpyirt.DIFScreenResult`, its
        ``fit``).
    items : str or sequence of str, optional
        Items to draw or, with ``level="test"``, to sum over. Default: for the items, the
        ``flagged_items`` of a :class:`~flexpyirt.DIFScreenResult`, or the items of a
        :class:`~flexpyirt.FitResult` whose estimates differ between the groups drawn (an item
        constrained equal has no difference); for the test, every item.
    level : {"item", "test"}, default "item"
        Item differences or their sum.
    focal : str or iterable of str, optional
        Focal groups (default: every group but the first).
    density : {"focal", "reference"}, default "focal"
        Latent density that is shaded and weights the effect sizes.
    theta : array-like, optional
        :math:`\theta` grid (default: 161 points on :math:`[-4, 4]`).
    ax : matplotlib Axes, optional
        Axes to draw into; only for a single panel.

    Returns
    -------
    matplotlib Figure
        The figure holding the panels (``ax.figure`` when ``ax`` is given). The panels share
        the y axis; the shading is on twin axes made with ``ax.twinx()``.

    Raises
    ------
    MissingDependencyError
        If matplotlib is not installed.
    SpecificationError
        As :func:`~flexpyirt.expected_score_difference`, for an unknown ``level`` or
        ``density``, for ``ax`` with several items, or when no item differs between the groups.
    """
    res, groups, focal_groups = _effect_groups(result, focal, "plot_dif_effects()")
    _check_choice("level", level, ("item", "test"))
    _check_choice("density", density, ("focal", "reference"))
    plt = _pyplot()
    if items is not None or level == "test":
        chosen = _select_items(res, items)
    elif isinstance(result, DIFScreenResult):
        chosen = list(result.flagged_items)
        if not chosen:
            raise SpecificationError("The screening flagged no items; pass items= to draw some.")
    else:
        chosen = _items_with_differences(res, focal_groups)
        if not chosen:
            raise SpecificationError(
                "Every item has equal parameters in the groups, so all differences are 0; "
                "pass items= to draw some anyway."
            )
    panels = chosen if level == "item" else ["test"]
    if ax is not None and len(panels) != 1:
        raise SpecificationError("ax= draws a single item; pass one item or leave ax=None.")
    grid = _theta(theta)
    curves = expected_score_difference(res, grid, items=chosen, focal=focal_groups)
    effects = dif_effect_sizes(res, items=chosen, focal=focal_groups, density=density)
    curves = curves[curves["level"] == level]
    effects = effects[effects["level"] == level].set_index(["group", "item"])
    if ax is not None:
        axes = [ax]
        figure = ax.figure
    else:
        n_cols = min(_PANEL_COLUMNS, len(panels))
        n_rows = math.ceil(len(panels) / n_cols)
        figure, grid_axes = plt.subplots(
            n_rows,
            n_cols,
            squeeze=False,
            sharey=True,
            figsize=(4.0 * n_cols, 3.2 * n_rows) if len(panels) > 1 else (6.0, 4.2),
            layout="constrained",
        )
        axes = list(grid_axes.ravel())
        for unused in axes[len(panels) :]:
            unused.set_visible(False)
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = [cycle[k % len(cycle)] for k in range(len(focal_groups))]
    for position, (panel, item) in enumerate(zip(axes, panels, strict=False)):
        if density == "focal":
            _shade_density(panel, res, grid, focal_groups, colors)
        else:
            _shade_density(panel, res, grid, groups[:1], ["0.4"])
        panel.axhline(0.0, color="0.6", linewidth=1.0, zorder=1)
        for g, color in zip(focal_groups, colors, strict=True):
            rows = curves[(curves["group"] == g) & (curves["item"] == item)]
            signed, unsigned = effects.loc[
                (g, item), ["signed_difference", "unsigned_difference"]
            ].to_numpy(dtype=float)
            panel.plot(
                rows["theta"].to_numpy(),
                rows["difference"].to_numpy(),
                color=color,
                label=f"{g}: signed {signed:.2f}, unsigned {unsigned:.2f}",
            )
        panel.set_title("test" if level == "test" else item)
        panel.set_xlabel(_THETA_LABEL)
        if ax is not None or position % _PANEL_COLUMNS == 0:
            panel.set_ylabel(f"expected score, focal − {groups[0]}")
        _add_legend(
            panel,
            *panel.get_legend_handles_labels(),
            max_rows=_PANEL_LEGEND_ROWS,
            new_figure=ax is None,
        )
    return figure  # type: ignore[return-value]


def _symmetric_matrix(pairs: Any, column: str, names: list[str]) -> np.ndarray:
    """Item x item matrix of a statistic given once per pair; NaN on the diagonal."""
    position = {name: k for k, name in enumerate(names)}
    i = pairs["item_i"].map(position).to_numpy(dtype=int)
    j = pairs["item_j"].map(position).to_numpy(dtype=int)
    out = np.full((len(names), len(names)), np.nan)
    out[i, j] = out[j, i] = pairs[column].to_numpy(dtype=float)
    return out


def _local_dependence_panels(
    result: LocalDependenceResult | JSIResult, statistic: str | None, group: str | None
) -> tuple[str, list[str], dict[str | None, np.ndarray]]:
    """Return the statistic drawn, the item names and one matrix per panel, keyed by group."""
    if isinstance(result, JSIResult):
        name = statistic or "jsi"
        _check_choice("statistic", name, ("jsi", "folded"))
        if group is not None:
            raise SpecificationError("A JSIResult has no groups; leave group=None.")
        items = [str(i) for i in result.matrix.columns]
        matrix = (
            result.matrix.to_numpy(dtype=float)
            if name == "jsi"
            else _symmetric_matrix(result.pairs, "folded", items)
        )
        return name, items, {None: matrix}
    if not isinstance(result, LocalDependenceResult):
        raise SpecificationError(
            "plot_local_dependence() needs the result of FitResult.local_dependence() or "
            f"FitResult.jsi(), got {type(result).__name__}."
        )
    name = statistic or "q3_star"
    _check_choice("statistic", name, ("q3_star", "q3", "cramer_v"))
    items = [str(i) for i in result.q3.columns]
    pairs = result.pairs
    if "group" not in pairs.columns:
        if group is not None:
            raise SpecificationError("group= is only valid for a multiple-group model.")
        return name, items, {None: _symmetric_matrix(pairs, name, items)}
    groups = list(dict.fromkeys(pairs["group"]))
    if group is not None and group not in groups:
        raise SpecificationError(f"Unknown group={group!r}; available groups: {groups}.")
    shown = groups if group is None else [group]
    return (
        name,
        items,
        {g: _symmetric_matrix(pairs[pairs["group"] == g], name, items) for g in shown},
    )


def plot_local_dependence(
    result: LocalDependenceResult | JSIResult,
    *,
    statistic: Literal["q3_star", "q3", "cramer_v", "jsi", "folded"] | None = None,
    group: str | None = None,
    annotate: bool = False,
    ax: Axes | None = None,
) -> Figure:
    r"""Plot a local-dependence statistic of every item pair as an item by item heat map.

    The colours diverge from white at 0 and share one scale, :math:`\pm\max\lvert\cdot\rvert`
    over the panels drawn, so a group of items that depend on each other beyond
    :math:`\theta` stands out as a block. The diagonal and the pairs without a value (nobody
    answered both items, or an item without a free slope) are grey. No critical value is
    marked: no single cut-off holds for Q3* (Christensen, Makransky & Horton, 2017).

    Parameters
    ----------
    result : LocalDependenceResult or JSIResult
        Result of :meth:`FitResult.local_dependence` or :meth:`FitResult.jsi`.
    statistic : str, optional
        For a :class:`~flexpyirt.LocalDependenceResult`: ``"q3_star"`` (default; Q3 minus its
        mean over the pairs, since Q3 is centred near :math:`-1/(J-1)` and not at 0 when the
        model holds; Yen, 1993), ``"q3"`` or ``"cramer_v"`` (signed). For a
        :class:`~flexpyirt.JSIResult`: ``"jsi"`` (default; not symmetric, the removed item in
        rows and the item whose slope changes in columns) or ``"folded"`` (the sum of both
        directions).
    group : str, optional
        Group name (default: one panel per group of a multiple-group model).
    annotate : bool, default False
        Write the values into the cells.
    ax : matplotlib Axes, optional
        Axes to draw into; only for a single panel.

    Returns
    -------
    matplotlib Figure
        The figure holding the panels and the colour bar (``ax.figure`` when ``ax`` is given).

    Raises
    ------
    MissingDependencyError
        If matplotlib is not installed.
    SpecificationError
        For another kind of result, a ``statistic`` that the result does not have, an unknown
        ``group``, or ``ax`` with several groups.
    """
    name, items, matrices = _local_dependence_panels(result, statistic, group)
    if ax is not None and len(matrices) != 1:
        raise SpecificationError("ax= draws a single group; pass group= or leave ax=None.")
    plt = _pyplot()
    largest = max(
        (float(np.max(np.abs(m[np.isfinite(m)]), initial=0.0)) for m in matrices.values()),
        default=0.0,
    )
    limit = largest if largest > 0.0 else 1.0
    if ax is not None:
        axes = [ax]
        figure: Any = ax.figure
    else:
        side = min(max(4.5, 1.8 + 0.26 * len(items)), 16.0)
        figure, grid_axes = plt.subplots(
            1,
            len(matrices),
            squeeze=False,
            figsize=(side * len(matrices) + 0.8, side),
            layout="constrained",
        )
        axes = list(grid_axes.ravel())
    colormap = plt.get_cmap("RdBu_r").with_extremes(bad="0.8")
    ticks = range(len(items))
    image = None
    for panel, (g, matrix) in zip(axes, matrices.items(), strict=True):
        image = panel.imshow(
            np.ma.masked_invalid(matrix), cmap=colormap, vmin=-limit, vmax=limit, aspect="equal"
        )
        panel.set_xticks(ticks, items, rotation=90, fontsize="small")
        panel.set_yticks(ticks, items, fontsize="small")
        if name == "jsi":
            panel.set_xlabel("item whose slope changes")
            panel.set_ylabel("removed item")
        if g is not None:
            panel.set_title(g)
        if annotate:
            for row, column in zip(*np.nonzero(np.isfinite(matrix)), strict=True):
                value = matrix[row, column]
                panel.text(
                    column,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize="x-small",
                    color="white" if abs(value) > 0.6 * limit else "black",
                )
    figure.colorbar(image, ax=axes, label=_LOCAL_DEPENDENCE_LABELS[name])
    return figure  # type: ignore[no-any-return]
