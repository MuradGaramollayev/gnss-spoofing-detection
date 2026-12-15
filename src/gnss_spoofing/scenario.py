"""Vehicle trajectory, sensor models and spoofing attacks (2-D, simulated)."""

from dataclasses import dataclass

import numpy as np

ATTACKS = ("step", "drift", "replay")


@dataclass(frozen=True)
class Config:
    """Simulation settings. Noise values are typical for low-cost sensors (assumed)."""

    dt: float = 0.1
    gnss_period: float = 1.0
    duration: float = 300.0
    attack_start: float = 150.0
    speed: float = 8.0

    gnss_sigma: float = 1.5
    gnss_correlated_sigma: float = 1.0
    gnss_correlation_time: float = 60.0
    accel_sigma: float = 0.05
    accel_bias_sigma: float = 0.02
    gyro_sigma: float = 0.002
    gyro_bias_sigma: float = 0.0002

    step_size: float = 20.0
    drift_rate: float = 0.5
    replay_delay: float = 5.0

    @property
    def steps(self) -> int:
        """Number of IMU samples."""
        return round(self.duration / self.dt)

    @property
    def ratio(self) -> int:
        """IMU samples per GNSS fix."""
        return round(self.gnss_period / self.dt)


@dataclass(frozen=True)
class Recording:
    """Sensor data of one drive. GNSS row k belongs to IMU sample (k + 1) * ratio."""

    truth: np.ndarray  # x, y, speed, heading for every IMU sample (plus the start)
    accel: np.ndarray
    gyro: np.ndarray
    gnss: np.ndarray
    time: np.ndarray
    attacked: np.ndarray


def simulate(rng: np.random.Generator, config: Config, attack: str | None = None) -> Recording:
    """Drive with smooth random turns and speed changes, then falsify GNSS."""
    c, n = config, config.steps
    t = np.arange(n) * c.dt
    phase = rng.uniform(0, 2 * np.pi, 4)
    turn = 0.06 * np.sin(2 * np.pi * t / 70 + phase[0]) + 0.04 * np.sin(
        2 * np.pi * t / 31 + phase[1]
    )
    accel = 0.25 * np.sin(2 * np.pi * t / 45 + phase[2])
    truth = np.empty((n + 1, 4))
    truth[0] = 0, 0, c.speed, phase[3]
    for k in range(n):
        x, y, speed, heading = truth[k]
        truth[k + 1] = (
            x + speed * np.cos(heading) * c.dt,
            y + speed * np.sin(heading) * c.dt,
            speed + accel[k] * c.dt,
            heading + turn[k] * c.dt,
        )

    measured_accel = accel + rng.normal(0, c.accel_bias_sigma) + rng.normal(0, c.accel_sigma, n)
    measured_turn = turn + rng.normal(0, c.gyro_bias_sigma) + rng.normal(0, c.gyro_sigma, n)

    positions = truth[c.ratio :: c.ratio, :2]
    time = np.arange(1, len(positions) + 1) * c.gnss_period
    attacked = np.zeros(len(positions), bool) if attack is None else time > c.attack_start
    gnss = positions + attack_offset(positions, time, attack, c, rng)
    gnss += rng.normal(0, c.gnss_sigma, positions.shape) + correlated_noise(rng, len(positions), c)
    return Recording(truth, measured_accel, measured_turn, gnss, time, attacked)


def correlated_noise(rng: np.random.Generator, n: int, config: Config) -> np.ndarray:
    """Slowly changing error, for example from the atmosphere (Gauss-Markov process)."""
    decay = np.exp(-config.gnss_period / config.gnss_correlation_time)
    noise = np.empty((n, 2))
    noise[0] = rng.normal(0, config.gnss_correlated_sigma, 2)
    for k in range(1, n):
        drive = config.gnss_correlated_sigma * np.sqrt(1 - decay**2)
        noise[k] = decay * noise[k - 1] + rng.normal(0, drive, 2)
    return noise


def attack_offset(
    positions: np.ndarray,
    time: np.ndarray,
    attack: str | None,
    config: Config,
    rng: np.random.Generator,
) -> np.ndarray:
    """False displacement added to the GNSS position."""
    since = np.clip(time - config.attack_start, 0, None)
    angle = rng.uniform(0, 2 * np.pi)
    direction = np.array([np.cos(angle), np.sin(angle)])
    if attack is None:
        return np.zeros_like(positions)
    if attack == "step":
        return (since > 0)[:, None] * config.step_size * direction
    if attack == "drift":
        return since[:, None] * config.drift_rate * direction
    if attack == "replay":
        delay = round(config.replay_delay / config.gnss_period)
        delayed = np.concatenate([np.repeat(positions[:1], delay, axis=0), positions[:-delay]])
        return (since > 0)[:, None] * (delayed - positions)
    raise ValueError(f"unknown attack: {attack}")
