"""EKF that predicts with the IMU and corrects with GNSS.

State: [x, y, speed, heading, accelerometer bias]
"""

from dataclasses import dataclass

import numpy as np

from .scenario import Config, Recording


@dataclass(frozen=True)
class FilterOutput:
    """One row per GNSS fix."""

    innovation: np.ndarray  # whitened innovation, standard normal without attack
    nis: np.ndarray  # normalised innovation squared
    position: np.ndarray


def run_filter(data: Recording, config: Config) -> FilterOutput:
    """Process a recording."""
    c = config
    state = np.array([*data.truth[0], 0.0])
    covariance = np.diag([2.0, 2.0, 0.5, 0.05, c.accel_bias_sigma]) ** 2
    process = np.diag([1e-3, 1e-3, c.accel_sigma * c.dt, c.gyro_sigma * c.dt + 3e-5, 1e-5]) ** 2
    # The slow GNSS error is not modelled as a state, so it is added to the noise
    noise = np.eye(2) * (c.gnss_sigma**2 + c.gnss_correlated_sigma**2)
    observe = np.eye(2, 5)
    innovations, nis, positions = [], [], []

    for k in range(c.steps):
        x, y, speed, heading, bias = state
        cos, sin = np.cos(heading), np.sin(heading)
        jacobian = np.eye(5)
        jacobian[0, 2:4] = cos * c.dt, -speed * sin * c.dt
        jacobian[1, 2:4] = sin * c.dt, speed * cos * c.dt
        jacobian[2, 4] = -c.dt
        state = np.array(
            [
                x + speed * cos * c.dt,
                y + speed * sin * c.dt,
                speed + (data.accel[k] - bias) * c.dt,
                heading + data.gyro[k] * c.dt,
                bias,
            ]
        )
        covariance = jacobian @ covariance @ jacobian.T + process

        if (k + 1) % c.ratio == 0:
            error = data.gnss[(k + 1) // c.ratio - 1] - state[:2]
            spread = covariance[:2, :2] + noise
            whitened = np.linalg.solve(np.linalg.cholesky(spread), error)
            innovations.append(whitened)
            nis.append(whitened @ whitened)
            gain = covariance @ observe.T @ np.linalg.inv(spread)
            state = state + gain @ error
            covariance = (np.eye(5) - gain @ observe) @ covariance
            positions.append(state[:2].copy())
    return FilterOutput(np.array(innovations), np.array(nis), np.array(positions))
