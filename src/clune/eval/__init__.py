"""Evaluation: labelled demo data and retrieval metrics."""

from .demo_data import DEMO_CORPUS, DEMO_QUERIES
from .metrics import evaluate

__all__ = ["DEMO_CORPUS", "DEMO_QUERIES", "evaluate"]
