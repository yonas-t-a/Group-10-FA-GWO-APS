"""Declared feature restrictions shared by projection and independent assessment."""

from math import isfinite
from numbers import Real


def allowed(spec: dict, original, value) -> bool:
    if original == value:
        return True
    transitions = spec.get("transitions")
    if transitions is not None and value not in transitions.get(
        original, transitions.get(str(original), ())
    ):
        return False
    direction = spec.get("direction", "either")
    if direction == "either":
        return True
    levels = spec.get("levels")
    if levels:
        if not spec.get("ordinal"):
            raise ValueError("Nominal directions require explicit transitions")
        original, value = levels.index(original), levels.index(value)
    if direction == "increase_only":
        return value >= original
    if direction == "decrease_only":
        return value <= original
    raise ValueError(f"Unknown direction {direction}")


def violations(geometry, x: dict, z: dict) -> list:
    if set(z) != set(geometry.names):
        return [
            dict(feature="*", category="schema", reason="Missing or extra features")
        ]
    issues = []
    for n, s in geometry.specs.items():
        v = z[n]
        category = None
        if s.get("levels"):
            if v not in s["levels"]:
                category = "domain"
        elif isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v):
            category = "domain"
        elif v != x[n]:
            lo, hi = s["bounds"]
            if not lo <= v <= hi or round(float(v), s["precision"]) != v:
                category = "domain"
            elif not geometry.ranges[n]:
                category = "constant"
        if not category and v != x[n]:
            if s["immutable"]:
                category = "immutable"
            elif not allowed(s, x[n], v):
                category = "transition" if "transitions" in s else "direction"
        if category:
            issues.append(
                dict(
                    feature=n, category=category, reason="Declared feature restriction"
                )
            )
    return issues


def project(geometry, x: dict, raw: dict, *, syntax_only=False) -> dict:
    """Restore fixed coordinates, enforce legal values, then restrict transitions."""
    if set(raw) != set(geometry.names):
        return raw.copy()
    z = raw.copy()
    for n, s in geometry.specs.items():
        value = raw[n]
        levels = s.get("levels")
        if not syntax_only and (
            s["immutable"] or (not levels and not geometry.ranges[n])
        ):
            z[n] = x[n]
            continue
        if value == x[n]:
            continue
        if levels:
            if value not in levels:
                value = x[n]
        elif isinstance(value, Real) and isfinite(value):
            lo, hi = s["bounds"]
            digits = s["precision"]
            unit = 10.0 ** (-digits)
            lo = round(float(lo), digits) + (
                unit if round(float(lo), digits) < lo else 0.0
            )
            hi = round(float(hi), digits) - (
                unit if round(float(hi), digits) > hi else 0.0
            )
            value = round(max(lo, min(hi, float(value))), digits) if lo <= hi else x[n]
            if not digits:
                value = int(value)
        else:
            continue
        z[n] = value if syntax_only or allowed(s, x[n], value) else x[n]
    return z
