from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .registry import REPORTED_METRIC_REGISTRY, ReportedMetricDefinition, resolve_metric

if TYPE_CHECKING:
    from .derived import DerivedMetricResult

__all__ = [
    "DerivedMetricResult",
    "REPORTED_METRIC_REGISTRY",
    "ReportedMetricDefinition",
    "SUPPORTED_DERIVED_METRICS",
    "compute_derived_metric",
    "resolve_metric",
]


def __getattr__(name: str) -> Any:
    if name in {"DerivedMetricResult", "SUPPORTED_DERIVED_METRICS", "compute_derived_metric"}:
        return getattr(import_module(".derived", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
