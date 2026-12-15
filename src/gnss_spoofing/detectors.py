"""Three detectors. Each returns one score per GNSS fix; high means suspicious."""

import numpy as np

from .filter import FilterOutput


def snapshot(output: FilterOutput) -> np.ndarray:
    """Normalised innovation squared of the current fix. No memory."""
    return output.nis


def window(output: FilterOutput, size: int = 10) -> np.ndarray:
    """Squared length of the mean innovation over the last fixes."""
    total = np.cumsum(np.vstack([np.zeros((1, 2)), output.innovation]), axis=0)
    end = np.arange(1, len(total))
    start = np.maximum(end - size, 0)
    mean = (total[end] - total[start]) / np.sqrt(end - start)[:, None]
    return (mean**2).sum(axis=1)


def cusum(output: FilterOutput, slack: float = 0.5) -> np.ndarray:
    """Two-sided CUSUM for each axis, combined by the maximum.

    A shift that is constant but smaller than the noise adds up over time.
    """
    scores = np.zeros(len(output.innovation))
    up, down = np.zeros(2), np.zeros(2)
    for k, value in enumerate(output.innovation):
        up = np.maximum(0, up + value - slack)
        down = np.maximum(0, down - value - slack)
        scores[k] = max(up.max(), down.max())
    return scores


DETECTORS = {"Snapshot (chi-square)": snapshot, "Window of 10": window, "CUSUM": cusum}
