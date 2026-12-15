import numpy as np
import pytest

from gnss_spoofing.detectors import DETECTORS, cusum, snapshot, window
from gnss_spoofing.evaluate import detection, drives, roc, thresholds
from gnss_spoofing.filter import FilterOutput, run_filter
from gnss_spoofing.scenario import ATTACKS, Config, simulate

CONFIG = Config()


def output(innovation):
    innovation = np.asarray(innovation, dtype=float)
    return FilterOutput(innovation, (innovation**2).sum(axis=1), np.zeros_like(innovation))


def test_filter_tracks_the_vehicle_without_attack():
    data = simulate(np.random.default_rng(0), CONFIG)
    result = run_filter(data, CONFIG)
    truth = data.truth[CONFIG.ratio :: CONFIG.ratio, :2]
    error = np.linalg.norm(result.position - truth, axis=1)[50:]
    assert np.sqrt((error**2).mean()) < 2.5
    # close to 2 for two axes; lower because part of the GNSS error is slow
    assert 1.0 < result.nis[20:].mean() < 2.5


def test_attack_changes_gnss_only_after_the_start():
    for attack in ATTACKS:
        clean = simulate(np.random.default_rng(3), CONFIG)
        spoofed = simulate(np.random.default_rng(3), CONFIG, attack)
        before = ~spoofed.attacked
        assert spoofed.attacked.sum() == 150
        assert np.array_equal(clean.accel, spoofed.accel)
        shift = np.linalg.norm(spoofed.gnss - clean.gnss, axis=1)
        assert shift[~before].mean() > 10
        assert shift[before].max() == 0


def test_unknown_attack():
    with pytest.raises(ValueError, match="unknown"):
        simulate(np.random.default_rng(0), CONFIG, "magic")


def test_detectors_on_known_sequences():
    shifted = output([[0, 0]] * 5 + [[1, 0]] * 10)
    assert snapshot(shifted)[-1] == 1
    assert window(shifted)[-1] == pytest.approx(10)
    assert cusum(shifted)[-1] == pytest.approx(5)
    assert all(score(output([[0, 0]] * 5)).max() == 0 for score in DETECTORS.values())


def test_detectors_are_causal():
    rng = np.random.default_rng(0)
    first = rng.normal(size=(50, 2))
    second = first.copy()
    second[30:] += 5
    for score in DETECTORS.values():
        assert np.array_equal(score(output(first))[:30], score(output(second))[:30])


def test_end_to_end():
    clean = [o for _, o in drives(30, CONFIG, None, 0)]
    limits = thresholds(clean, 0.05)
    attacked = drives(15, CONFIG, "step", 1)
    result = detection(attacked, limits, CONFIG)
    assert all(row["detected"] == 1 for row in result.values())
    curves = roc(clean, [o for _, o in attacked], CONFIG)
    assert all(area > 0.95 for _, _, area in curves.values())
