"""Every warning of the package names the user's call (DESIGN.md §44, item 7; #412, #414).

``tests/test_link_unusable_items.py`` checks the warnings of the linking and screening functions.
"""

from __future__ import annotations

import ast
import contextlib
import importlib
import inspect
import warnings
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any, cast

import jax
import numpy as np
import pandas as pd
import pytest

import flexpyirt
from flexpyirt import (
    BAEM,
    MHRM,
    SOMALA,
    FitResult,
    Model,
    Normal,
    Quadrature,
    Rasch,
    TwoPL,
    compare_fits,
    dif_screen,
    fit,
    irt_equate,
    model_parallel_analysis,
    polychoric,
    project,
    rotate,
)
from flexpyirt.errors import (
    ConvergenceWarning,
    FixedLatentWarning,
    FlexpyirtWarning,
    HeywoodWarning,
    NotPositiveDefiniteWarning,
    SpecificationError,
)
from flexpyirt.experimental import (
    ExperimentalWarning,
    consensus_calibration,
    gibbs_logistic_2pl,
    gibbs_logistic_3pl,
    gibbs_logistic_rasch,
    gibbs_probit_2pl,
    gibbs_probit_3pl,
    gibbs_probit_graded,
    link_periods,
)
from flexpyirt.experimental.population import consensus_population
from flexpyirt.priors import NormalPrior

PACKAGE = Path(flexpyirt.__file__).parent
ITEMS = [f"i{j}" for j in range(6)]
FACTORS = {"F1": ITEMS[:3], "F2": ITEMS[3:]}
GROUP = np.repeat(["a", "b"], 150)
KEY = jax.random.key(0)


# ---- no counted frames -----------------------------------------------------------------------


def _direct_warns(path: Path) -> list[str]:
    """Calls of ``warnings.warn`` and numeric ``stacklevel`` arguments in a module."""
    name = path.relative_to(PACKAGE).as_posix()
    calls = [n for n in ast.walk(ast.parse(path.read_text("utf-8"))) if isinstance(n, ast.Call)]
    return [
        name
        for call in calls
        if ast.unparse(call.func) in ("warnings.warn", "warn")
        or any(k.arg == "stacklevel" for k in call.keywords)
    ]


def test_warnings_go_through_warn_user() -> None:
    """``method.py`` warns from a dataclass ``__init__``, whose file name is ``<string>``."""
    found = [name for path in sorted(PACKAGE.rglob("*.py")) for name in _direct_warns(path)]
    assert found == ["_warnings.py", "method.py"]


# ---- the location ----------------------------------------------------------------------------


@cache
def _data(n_items: int = 6) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    p = 1.0 / (1.0 + np.exp(-(1.3 * rng.normal(size=(300, 1)) + np.linspace(-1, 1, n_items))))
    return pd.DataFrame((rng.random(p.shape) < p).astype(int), columns=ITEMS[:n_items])


def _model() -> Model:
    return Model.uniform(TwoPL(), items=ITEMS)


@cache
def _fitted(kind: str = "plain") -> FitResult:
    model, options = _model(), dict[str, Any]()
    if kind == "prior":
        model = model.prior(param="d", dist=NormalPrior(0.0, 2.0))
    elif kind == "clustered":
        options = {"cluster": np.arange(300) // 10, "se": "sandwich"}
    elif kind == "factors":
        model = model.with_factors(FACTORS)
    elif kind == "exploratory":
        model = model.with_exploratory_factors(2)
    elif kind == "weighted factors":
        model, options = model.with_factors(FACTORS), {"weights": np.ones(300)}
    elif kind == "groups":
        model = model.with_groups(a=Normal.standard(), b=Normal.standard()).equal_across_groups(
            items=None
        )
        options = {"group": GROUP}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FlexpyirtWarning)
        return fit(model, _data(), progress=False, **options)


@cache
def _three_items() -> FitResult:
    model = Model.uniform(TwoPL(), items=ITEMS[:3])
    return fit(model, _data(3), se=None, progress=False)


def _duplicated() -> pd.DataFrame:
    """Two equal items: their correlation is 1 and their slopes diverge."""
    return _data().assign(i1=_data()["i0"])


def _quick(**options: Any) -> dict[str, Any]:
    return {"progress": False, "se": None, **options}


LOADINGS = np.array([[0.8, 0.2], [0.7, 0.3], [0.6, 0.1], [0.1, 0.7], [0.3, 0.8], [0.2, 0.6]])

Case = tuple[Callable[..., Any], Callable[[], tuple[Any, ...]], dict[str, Any], type[Warning], str]
"""Function, its positional arguments, its options, and a warning the call must give."""

_CASES: dict[str, Case] = {
    "fit: EM": (
        fit,
        lambda: (_model(), _data()),
        _quick(method=BAEM(max_iter=2)),
        ConvergenceWarning,
        "EM did not converge",
    ),
    "fit: weights": (
        fit,
        lambda: (_model(), _data()),
        {"progress": False, "weights": np.ones(300)},
        FlexpyirtWarning,
        "with weights= estimates the inverse information",
    ),
    "fit: fixed items": (
        fit,
        lambda: (_model().fix(item="i0", a=1.0, d=0.0), _data()),
        _quick(),
        FixedLatentWarning,
        "Item parameters are fixed",
    ),
    "fit: Heywood": (
        fit,
        lambda: (_model(), _duplicated()),
        _quick(),
        HeywoodWarning,
        "Boundary (Heywood) solution",
    ),
    "fit: reduced E-step": (
        fit,
        lambda: (_model(), _data()),
        _quick(method=BAEM(e_step_dtype="float16", max_iter=2)),
        ExperimentalWarning,
        "is experimental",
    ),
    "fit: item design": (
        fit,
        lambda: (
            Model.uniform(Rasch(), items=ITEMS).with_item_design(
                pd.DataFrame({"x": np.ones(6), "y": np.arange(6.0)}, index=ITEMS)
            ),
            _data(),
        ),
        _quick(method=BAEM(max_iter=1)),
        ConvergenceWarning,
        "EM did not converge",
    ),
    "fit: one anchor item": (
        fit,
        lambda: (
            _model()
            .with_groups(a=Normal.standard(), b=Normal.free())
            .equal_across_groups(items=["i0"]),
            _data(),
        ),
        _quick(group=GROUP, method=BAEM(max_iter=2)),
        FlexpyirtWarning,
        "is linked by a single anchor parameter",
    ),
    "fit: MH-RM": (
        fit,
        lambda: (_model().with_factors(FACTORS), _data()),
        _quick(method=MHRM(n_burn_in=5, n_sem_cycles=5, max_cycles=2, n_se_cycles=5), key=KEY),
        ConvergenceWarning,
        "MH-RM did not converge",
    ),
    "fit: SOMALA": (
        fit,
        lambda: (_model().with_factors(FACTORS), _data()),
        _quick(
            method=SOMALA(max_epochs=2, window=2, n_average=2, stopping="relative", tol=1e-9),
            key=KEY,
        ),
        ConvergenceWarning,
        "SOMALA did not converge",
    ),
    "fit: adaptive QMC": (
        fit,
        lambda: (_model().with_factors(FACTORS), _data()),
        _quick(quadrature=Quadrature.adaptive_qmc(128, max_stages=2, stage_iterations=1)),
        ConvergenceWarning,
        "Adaptive QMC stages did not settle",
    ),
    "FitResult.aic": (
        lambda res: res.aic,
        lambda: (_fitted("prior"),),
        {},
        FlexpyirtWarning,
        "evaluated at the MAP estimate",
    ),
    "FitResult.loadings": (
        FitResult.loadings,
        lambda: (_fitted("exploratory"),),
        {"se": True},
        FlexpyirtWarning,
        "has no strict local minimum",
    ),
    "FitResult.m2": (
        FitResult.m2,
        lambda: (_three_items(), _data(3)),
        {},
        FlexpyirtWarning,
        "non-positive degrees of freedom",
    ),
    "FitResult.jsi": (
        FitResult.jsi,
        lambda: (_fitted(), _data()),
        {"max_iter": 1, "tol": 1e-14, "progress": False},
        ConvergenceWarning,
        "The refit without items",
    ),
    "FitResult.profile_ci": (
        FitResult.profile_ci,
        lambda: (_fitted("clustered"), _data()),
        {"params": ["i0.d"]},
        FlexpyirtWarning,
        "The fit used cluster=",
    ),
    "FitResult.dif": (
        FitResult.dif,
        lambda: (_fitted("groups"), _duplicated()),
        {"group": GROUP, "items": ["i1", "i2"], "scheme": "drop", "progress": False},
        HeywoodWarning,
        "Boundary (Heywood) solution",
    ),
    "dif_screen": (
        dif_screen,
        lambda: (
            _model().with_groups(a=Normal.standard(), b=Normal.standard()),
            _duplicated(),
        ),
        {
            "group": GROUP,
            "items": ["i1", "i2"],
            "strategy": "sequential_constrain",
            "max_iter": 1,
            "alpha": 1e-9,
            "progress": False,
        },
        ConvergenceWarning,
        "did not repeat its flags",
    ),
    "compare_fits": (
        compare_fits,
        lambda: (_fitted("prior"), _fitted()),
        {},
        FlexpyirtWarning,
        "have priors",
    ),
    "FitResult.bootstrap": (
        FitResult.bootstrap,
        lambda: (_fitted("clustered"), _data()),
        {"kind": "nonparametric", "n_replicates": 2, "key": KEY, "progress": False},
        FlexpyirtWarning,
        "The fit used cluster=",
    ),
    "project: weights": (
        project,
        lambda: (_fitted("weighted factors"), _data()),
        {"factor": "F1", "weights": np.ones(300)},
        FlexpyirtWarning,
        "inverts the information of the weighted projected",
    ),
    "project: MML": (
        project,
        lambda: (_fitted("factors"), _data()),
        {"factor": "F1", "se": None},
        ConvergenceWarning,
        "The projected MML objective",
    ),
    "irt_equate": (
        irt_equate,
        lambda: (_fitted(), _fitted()),
        {},
        ConvergenceWarning,
        "Solving tau(theta) = x",
    ),
    "model_parallel_analysis": (
        model_parallel_analysis,
        lambda: (_fitted(), _data()),
        {"key": KEY, "n_replications": 4, "progress": False},
        FlexpyirtWarning,
        "were skipped",
    ),
    "polychoric: boundary": (
        polychoric,
        lambda: (_duplicated(),),
        {"zero_cell_correction": 0.0},
        HeywoodWarning,
        "maximum at |rho| -> 1",
    ),
    "polychoric: max_iter": (
        polychoric,
        lambda: (_data(),),
        {"max_iter": 1},
        ConvergenceWarning,
        "did not converge in max_iter=1",
    ),
    "rotate": (
        rotate,
        lambda: (LOADINGS,),
        {"tol": 1e-300},
        ConvergenceWarning,
        "Rotation 'oblimin' did not converge",
    ),
}

_SLOW = {
    "fit: MH-RM",
    "fit: SOMALA",
    "fit: adaptive QMC",
    "FitResult.m2",
    "FitResult.profile_ci",
    "FitResult.dif",
    "FitResult.loadings",
    "fit: one anchor item",
    "FitResult.bootstrap",
    "polychoric: boundary",
    "dif_screen",
    "project: weights",
    "project: MML",
}

_EXPERIMENTAL: dict[str, tuple[Callable[..., Any], dict[str, Any]]] = {
    "gibbs_probit_2pl": (gibbs_probit_2pl, {"item_step": "x", "key": KEY}),
    "gibbs_logistic_2pl": (gibbs_logistic_2pl, {"item_step": "x", "key": KEY}),
    "gibbs_logistic_rasch": (gibbs_logistic_rasch, {"item_step": "x", "key": KEY}),
    "gibbs_probit_graded": (gibbs_probit_graded, {"item_step": "x", "key": KEY}),
    "gibbs_probit_3pl": (gibbs_probit_3pl, {"guessing_step": "x", "key": KEY}),
    "gibbs_logistic_3pl": (gibbs_logistic_3pl, {"guessing_step": "x", "key": KEY}),
    "link_periods": (link_periods, {}),
    "consensus_calibration": (consensus_calibration, {}),
    "consensus_population": (consensus_population, {"population": "x"}),
}
"""Calls that warn and then fail on their arguments, before any computation."""


@pytest.mark.parametrize(
    "name", [pytest.param(n, marks=pytest.mark.slow if n in _SLOW else ()) for n in _CASES]
)
def test_warnings_point_at_the_call(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    function, make_args, options, category, text = _CASES[name]
    args = make_args()
    if name == "project: MML":
        monkeypatch.setattr("flexpyirt.projection.MML_MAX_ITER", 1)
    elif name == "FitResult.loadings":
        monkeypatch.setattr("numpy.linalg.eigvalsh", lambda a: np.zeros(len(a)))
    elif name == "irt_equate":
        monkeypatch.setattr("flexpyirt.equating._MAX_ITER", 1)
    elif name == "model_parallel_analysis":
        _skip_first_replication(monkeypatch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        line = cast(Any, inspect.currentframe()).f_lineno + 1
        function(*args, **options)
    assert any(w.category is category and text in str(w.message) for w in caught)
    if name == "FitResult.aic":  # the lambda of the case is the caller
        line = function.__code__.co_firstlineno
    assert [(w.filename, w.lineno) for w in caught] == [(__file__, line)] * len(caught)


def _skip_first_replication(monkeypatch: pytest.MonkeyPatch) -> None:
    module = importlib.import_module("flexpyirt.dimensionality")
    original = module._observed_correlation
    calls: list[int] = []

    def correlation(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        if len(calls) == 2:  # the first call is the observed matrix
            raise SpecificationError("constant item")
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "_observed_correlation", correlation)


@pytest.mark.parametrize("name", _EXPERIMENTAL)
def test_experimental_warnings_point_at_the_call(name: str) -> None:
    function, options = _EXPERIMENTAL[name]
    data: Any = {} if name in ("link_periods", "consensus_calibration") else _data()
    with warnings.catch_warnings(record=True) as caught, contextlib.suppress(SpecificationError):
        warnings.simplefilter("always")
        line = cast(Any, inspect.currentframe()).f_lineno + 1
        function(data, **options)
    assert [(w.category, w.filename, w.lineno) for w in caught] == [
        (ExperimentalWarning, __file__, line)
    ]


@pytest.mark.slow
def test_a_smoothed_matrix_points_at_the_call() -> None:
    rng = np.random.default_rng(0)
    data = pd.DataFrame(rng.integers(0, 2, size=(12, 9)))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        line = cast(Any, inspect.currentframe()).f_lineno + 1
        polychoric(data)
    assert NotPositiveDefiniteWarning in [w.category for w in caught]
    assert {(w.filename, w.lineno) for w in caught} == {(__file__, line)}
