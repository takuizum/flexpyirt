"""flexpyirt: Bock–Aitkin EM estimation for item response theory models, built on JAX.

The model-free tools (``parallel_analysis``, ``efa``, ``detect``, ``item_analysis``,
``mantel_haenszel``, ...) are defined in flexpyctt and re-exported here; ``polychoric`` is
flexpyirt's JAX implementation
(DESIGN.md §16.18).
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from flexpyctt.dif import (
    DIFResult,
    generalized_mantel_haenszel,
    logistic_dif,
    mantel,
    mantel_haenszel,
)
from flexpyctt.item_analysis import (
    AlphaResult,
    OmegaResult,
    coefficient_alpha,
    coefficient_omega,
    distractor_analysis,
    item_analysis,
    score_responses,
)

from flexpyirt import errors
from flexpyirt._exploratory import Loadings
from flexpyirt.bootstrap import BootstrapResult
from flexpyirt.cache import enable_compilation_cache
from flexpyirt.classification import ClassificationResult, classification_accuracy
from flexpyirt.comparison import compare_fits
from flexpyirt.correlation import PolychoricResult, polychoric
from flexpyirt.curves import (
    WrightMapTable,
    empirical_item_curve,
    expected_score_difference,
    item_parameter_covariance,
    item_probabilities,
    latent_density,
    wright_map_table,
)
from flexpyirt.dif import DIFScreenResult, dif_effect_sizes, dif_screen
from flexpyirt.dimensionality import (
    ComparisonDataResult,
    DetectResult,
    DimensionalityResult,
    DimtestResult,
    EFAResult,
    EmpiricalKaiserResult,
    ExploratoryDetectResult,
    HullResult,
    JSIResult,
    LocalDependenceResult,
    MAPResult,
    ModelParallelAnalysisResult,
    ParallelAnalysisResult,
    comparison_data,
    detect,
    dimensionality,
    dimtest,
    efa,
    empirical_kaiser,
    exploratory_detect,
    hull,
    model_parallel_analysis,
    parallel_analysis,
    velicer_map,
)
from flexpyirt.equating import IRTEquatingResult, irt_equate, scale_table, score_distribution
from flexpyirt.fit import fit
from flexpyirt.information import (
    expected_score,
    information_matrix,
    item_information,
    reliability,
    summed_score_table,
    test_information,
)
from flexpyirt.items import GPCM, GRM, PCM, FourPL, Nominal, Rasch, ThreePL, TwoPL
from flexpyirt.latent import DavidianCurve, EmpiricalHistogram, Normal, NormalMixture
from flexpyirt.linking import LinkResult, MultipleLinkResult, link, link_chain, link_multiple
from flexpyirt.method import BAEM, MHRM, SOMALA
from flexpyirt.model import Model
from flexpyirt.plausible import PooledEstimate, pool_plausible_values
from flexpyirt.priors import (
    BetaPrior,
    InverseWishartPrior,
    LogitNormalPrior,
    LogNormalPrior,
    NormalPrior,
)
from flexpyirt.projection import project
from flexpyirt.quadrature import Quadrature
from flexpyirt.result import FitResult
from flexpyirt.rotation import Rotation, rotate
from flexpyirt.screening import (
    CommonItemScreeningResult,
    screen_common_items,
    stack_screening_tables,
)
from flexpyirt.simulate import SimulatedData, simulate_responses
from flexpyirt.sumscore import summed_score_distribution

try:
    __version__ = version("flexpyirt")
except PackageNotFoundError:  # pragma: no cover - only when running from an unbuilt source tree
    __version__ = "0.0.0+unknown"

__all__ = [
    "BAEM",
    "GPCM",
    "GRM",
    "MHRM",
    "PCM",
    "SOMALA",
    "AlphaResult",
    "BetaPrior",
    "BootstrapResult",
    "ClassificationResult",
    "CommonItemScreeningResult",
    "ComparisonDataResult",
    "DIFResult",
    "DIFScreenResult",
    "DavidianCurve",
    "DetectResult",
    "DimensionalityResult",
    "DimtestResult",
    "EFAResult",
    "EmpiricalHistogram",
    "EmpiricalKaiserResult",
    "ExploratoryDetectResult",
    "FitResult",
    "FourPL",
    "HullResult",
    "IRTEquatingResult",
    "InverseWishartPrior",
    "JSIResult",
    "LinkResult",
    "Loadings",
    "LocalDependenceResult",
    "LogNormalPrior",
    "LogitNormalPrior",
    "MAPResult",
    "Model",
    "ModelParallelAnalysisResult",
    "MultipleLinkResult",
    "Nominal",
    "Normal",
    "NormalMixture",
    "NormalPrior",
    "OmegaResult",
    "ParallelAnalysisResult",
    "PolychoricResult",
    "PooledEstimate",
    "Quadrature",
    "Rasch",
    "Rotation",
    "SimulatedData",
    "ThreePL",
    "TwoPL",
    "WrightMapTable",
    "__version__",
    "classification_accuracy",
    "coefficient_alpha",
    "coefficient_omega",
    "compare_fits",
    "comparison_data",
    "detect",
    "dif_effect_sizes",
    "dif_screen",
    "dimensionality",
    "dimtest",
    "distractor_analysis",
    "efa",
    "empirical_item_curve",
    "empirical_kaiser",
    "enable_compilation_cache",
    "errors",
    "expected_score",
    "expected_score_difference",
    "exploratory_detect",
    "fit",
    "generalized_mantel_haenszel",
    "hull",
    "information_matrix",
    "irt_equate",
    "item_analysis",
    "item_information",
    "item_parameter_covariance",
    "item_probabilities",
    "latent_density",
    "link",
    "link_chain",
    "link_multiple",
    "logistic_dif",
    "mantel",
    "mantel_haenszel",
    "model_parallel_analysis",
    "parallel_analysis",
    "polychoric",
    "pool_plausible_values",
    "project",
    "reliability",
    "rotate",
    "scale_table",
    "score_distribution",
    "score_responses",
    "screen_common_items",
    "simulate_responses",
    "stack_screening_tables",
    "summed_score_distribution",
    "summed_score_table",
    "test_information",
    "velicer_map",
    "wright_map_table",
]
