"""GSX: tuple-level LLM cascades for set-valued semantic extraction with
precision and recall guarantees relative to a gold algorithm."""
from .cache import Cache, View, auroc, full_view, take
from .policy import Config, evaluate, precision_recall, w_stats
from .families import FAMILIES, FAMILY_LABELS, Family, Grid, make_family
from .certify import (family_aggregates, select_bonferroni, select_empirical,
                      select_fixed_sequence, test_config)
from .runner import population_optimum, run_query
from .bounds import BOUNDS, reject

__all__ = [
    "Cache", "View", "auroc", "full_view", "take", "Config", "evaluate", "precision_recall",
    "w_stats", "FAMILIES", "FAMILY_LABELS", "Family", "Grid", "make_family",
    "family_aggregates", "select_bonferroni", "select_empirical", "select_fixed_sequence",
    "test_config",
    "population_optimum", "run_query", "BOUNDS", "reject",
]
__version__ = "0.1.0"
