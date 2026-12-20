"""Compatibility helper for the frozen src.evaluation.matched module."""

from experiments.reporting.portable_stats import signed_ranks


def paired_stats(left, right):
    # The caller applies the metric direction when classifying wins and losses.
    return signed_ranks((left - right).dropna(), direction=1)
