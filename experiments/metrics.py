"""Small statistical helpers shared by experiment scripts."""
from __future__ import annotations

import math


def wilson_interval(wins: int, games: int, *, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return a two-sided Wilson score interval for a binomial proportion."""
    if games <= 0:
        raise ValueError("games must be positive")
    if not 0 <= wins <= games:
        raise ValueError("wins must be between zero and games")
    proportion = wins / games
    z_squared = z * z
    denominator = 1 + z_squared / games
    center = (proportion + z_squared / (2 * games)) / denominator
    margin = (
        z
        * math.sqrt(proportion * (1 - proportion) / games + z_squared / (4 * games**2))
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)
