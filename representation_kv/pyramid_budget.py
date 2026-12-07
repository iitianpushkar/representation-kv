"""Exact integer layer budgets for a PyramidKV-style arithmetic schedule."""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_CEILING


def pyramid_historical_counts(prefix: int, layers: int, ratio: float,
                              beta: float = 4.0) -> list[int]:
    """Keep layer 0 full; spread a ratio of other layers' prefix slots.

    The protected observation window is excluded from ``prefix`` and added
    separately to every layer. The requested ratio applies to layers 1..L-1.
    """
    if (prefix < 0 or layers < 2 or not 0 < ratio <= 1 or
            not math.isfinite(ratio) or beta < 1 or not math.isfinite(beta)):
        raise ValueError("Invalid pyramid budget parameters")
    count = layers - 1
    return [prefix, *_pyramid_counts(prefix, count, ratio, beta)]


def pyramid_all_layer_counts(prefix: int, layers: int, ratio: float,
                             beta: float = 4.0) -> list[int]:
    """Spread the average historical budget across every layer, including 0.

    This matches direct cross-head selection, which compresses layer 0 too.
    The protected observation window is added separately to every KV head.
    """
    if (prefix < 0 or layers < 1 or not 0 < ratio <= 1 or
            not math.isfinite(ratio) or beta < 1 or not math.isfinite(beta)):
        raise ValueError("Invalid pyramid budget parameters")
    return _pyramid_counts(prefix, layers, ratio, beta)


def _pyramid_counts(prefix: int, count: int, ratio: float,
                    beta: float) -> list[int]:
    total = min(count * prefix, int((Decimal(str(ratio)) * count * prefix)
                                    .to_integral_value(rounding=ROUND_CEILING)))
    if total == 0 or total == count * prefix:
        return [total // count] * count

    # PyramidKV's endpoints relative to the mean are 2-1/beta and 1/beta.
    weights = ([1.0] if count == 1 else [
        2.0 - 1.0 / beta - 2.0 * (1.0 - 1.0 / beta) * i / (count - 1)
        for i in range(count)
    ])
    low, high = 0.0, float(total)
    while sum(min(prefix, high * weight) for weight in weights) < total:
        high *= 2
    for _ in range(80):
        mid = (low + high) / 2
        if sum(min(prefix, mid * weight) for weight in weights) < total:
            low = mid
        else:
            high = mid
    fractional = [min(prefix, high * weight) for weight in weights]
    integers = [math.floor(value) for value in fractional]
    remainder = total - sum(integers)
    order = sorted(range(count), key=lambda i: (-(fractional[i] - integers[i]), i))
    for index in order:
        if remainder == 0:
            break
        if integers[index] < prefix:
            integers[index] += 1
            remainder -= 1
    if remainder != 0 or sum(integers) != total:
        raise RuntimeError("Could not allocate exact pyramid budget")
    return integers
