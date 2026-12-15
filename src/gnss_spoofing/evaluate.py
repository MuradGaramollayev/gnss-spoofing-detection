"""Thresholds, detection delay and ROC curves: python -m gnss_spoofing.evaluate"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .detectors import DETECTORS
from .filter import FilterOutput, run_filter
from .scenario import ATTACKS, Config, simulate

ROOT = Path(__file__).resolve().parents[2]
COLOURS = {"Snapshot (chi-square)": "#64748b", "Window of 10": "#1d4ed8", "CUSUM": "#c2410c"}
WARM_UP = 20
REACTION = 30  # seconds after the start of an attack that count for the ROC curve


def drives(runs: int, config: Config, attack: str | None, stream: int) -> list[tuple]:
    """Independent simulated drives. `stream` separates calibration from test data."""
    seeds = np.random.SeedSequence([2026, stream]).spawn(runs)
    out = []
    for seed in seeds:
        data = simulate(np.random.default_rng(seed), config, attack)
        out.append((data, run_filter(data, config)))
    return out


def thresholds(clean: list[FilterOutput], false_alarm: float) -> dict[str, float]:
    """Limit that a share of `false_alarm` of the clean drives exceeds at least once."""
    return {
        name: float(np.quantile([score(f)[WARM_UP:].max() for f in clean], 1 - false_alarm))
        for name, score in DETECTORS.items()
    }


def detection(attacked: list[tuple], limits: dict[str, float], config: Config) -> dict:
    """Share of detected attacks, delay, and position error at the alarm."""
    first = round(config.attack_start / config.gnss_period)
    out = {}
    for name, score in DETECTORS.items():
        delays, errors = [], []
        for data, output in attacked:
            hit = np.flatnonzero(score(output)[first:] > limits[name])
            if hit.size:
                fix = first + hit[0]
                truth = data.truth[(fix + 1) * config.ratio, :2]
                delays.append((hit[0] + 1) * config.gnss_period)
                errors.append(np.linalg.norm(output.position[fix] - truth))
        out[name] = {
            "detected": len(delays) / len(attacked),
            "median_delay_s": float(np.median(delays)) if delays else None,
            "median_error_m": float(np.median(errors)) if errors else None,
        }
    return out


def roc(clean: list[FilterOutput], attacked: list[FilterOutput], config: Config) -> dict:
    """ROC over whole drives: highest score in the first 30 seconds of the attack."""
    first = round(config.attack_start / config.gnss_period)
    part = slice(first, first + round(REACTION / config.gnss_period))
    out = {}
    for name, score in DETECTORS.items():
        negative = np.array([score(f)[part].max() for f in clean])
        positive = np.array([score(f)[part].max() for f in attacked])
        cuts = np.concatenate([[np.inf], np.sort(np.concatenate([negative, positive]))[::-1]])
        false_rate = np.array([(negative >= c).mean() for c in cuts])
        true_rate = np.array([(positive >= c).mean() for c in cuts])
        out[name] = (false_rate, true_rate, float(np.trapezoid(true_rate, false_rate)))
    return out


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="small run, writes nothing")
    quick = parser.parse_args().quick
    runs, config = (20 if quick else 400), Config()
    outputs = lambda items: [output for _, output in items]  # noqa: E731

    limits = thresholds(outputs(drives(runs, config, None, 0)), false_alarm=0.05)
    clean = outputs(drives(runs, config, None, 1))
    alarms = {
        name: float(np.mean([score(f)[WARM_UP:].max() > limits[name] for f in clean]))
        for name, score in DETECTORS.items()
    }
    table = {
        attack: detection(drives(runs, config, attack, 2 + i), limits, config)
        for i, attack in enumerate(ATTACKS)
    }
    rates = [0.2, 0.35, 0.5, 1.0, 2.0]
    sweep, curves = {}, {}
    for i, rate in enumerate(rates):
        variant = replace(config, drift_rate=rate)
        attacked = drives(runs, variant, "drift", 10 + i)
        sweep[str(rate)] = detection(attacked, limits, variant)
        curves[rate] = roc(clean, outputs(attacked), variant)
    results = {
        "drives": runs,
        "thresholds": limits,
        "false_alarm_rate": alarms,
        "attacks": table,
        "drift_sweep": sweep,
        "auc_30s": {str(r): {n: c[2] for n, c in curves[r].items()} for r in rates},
    }
    print(json.dumps(results, indent=2))
    if quick:
        return
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/results.json").write_text(json.dumps(results, indent=2) + "\n", newline="\n")
    plot(curves, limits, config, ROOT / "docs/figures")


def plot(curves: dict, limits: dict[str, float], config: Config, folder: Path) -> None:
    """ROC curves and one example of every attack."""
    plt.rcParams.update({"figure.dpi": 140, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    for axis, rate in zip(axes, (0.2, 0.35, 0.5), strict=True):
        for name, (false_rate, true_rate, area) in curves[rate].items():
            label = f"{name}, AUC {area:.2f}"
            axis.plot(false_rate, true_rate, color=COLOURS[name], lw=1.8, label=label)
        axis.plot([0, 1], [0, 1], ls=":", color="black", lw=1)
        axis.set_title(f"Drift {rate} m/s", fontsize=11)
        axis.set_xlabel("False-alarm rate")
        axis.legend(frameon=False, fontsize=8, loc="lower right")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Detection rate within 30 s")
    figure.tight_layout()
    figure.savefig(folder / "roc.png")

    figure, axes = plt.subplots(3, 2, figsize=(10, 7), sharex=True)
    for row, attack in zip(axes, ATTACKS, strict=True):
        data = simulate(np.random.default_rng(7), config, attack)
        output = run_filter(data, config)
        truth = data.truth[config.ratio :: config.ratio, :2]
        error = np.linalg.norm(output.position - truth, axis=1)
        row[0].plot(data.time, error, color="#0f172a", lw=1.3)
        row[0].set_ylabel(f"{attack.capitalize()}\nposition error (m)")
        for name, score in DETECTORS.items():
            row[1].semilogy(
                data.time,
                score(output) / limits[name] + 1e-3,
                color=COLOURS[name],
                lw=1.2,
                label=name,
            )
        row[1].axhline(1, color="black", lw=1, ls="--")
        row[1].set_ylabel("Score / threshold")
        row[1].set_ylim(0.02, None)
        for axis in row:
            axis.axvline(config.attack_start, color="#b91c1c", lw=1, ls=":")
            axis.grid(alpha=0.2)
    axes[2, 0].set_xlabel("Time (s)")
    axes[2, 1].set_xlabel("Time (s)")
    handles, labels = axes[0, 1].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(folder / "attacks.png")


if __name__ == "__main__":
    main()
