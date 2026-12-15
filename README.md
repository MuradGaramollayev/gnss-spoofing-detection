# gnss-spoofing-detection

Detects false GNSS positions by checking them against inertial sensors. Compares three detectors on three simulated attacks.

[![CI](https://github.com/MuradGaramollayev/gnss-spoofing-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/MuradGaramollayev/gnss-spoofing-detection/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

> Personal project inspired by my work at ASTRYX. Not ASTRYX code.

A spoofer sends false satellite signals, and the receiver reports a wrong position. The accelerometer and the gyro are not affected. An extended Kalman filter (EKF) predicts the position from inertial data. If the GNSS position keeps disagreeing with the prediction, something is wrong.

```mermaid
flowchart LR
    I[Accelerometer, gyro<br/>10 Hz] --> P[EKF prediction]
    G[GNSS position<br/>1 Hz] --> N[Innovation:<br/>GNSS minus prediction]
    P --> N
    N --> U[EKF correction]
    U --> P
    N --> D1[Snapshot]
    N --> D2[Window of 10]
    N --> D3[CUSUM]
    D1 & D2 & D3 --> A{Alarm}
```

## Results

From `python -m gnss_spoofing.evaluate`, 400 simulated drives of five minutes per case ([results/results.json](results/results.json)). All thresholds are set on separate clean drives so that 5 % of them raise a false alarm. On fresh clean drives the rate was 4.5 to 5.3 %.

Share of detected attacks, and median time until the alarm:

| Attack | Snapshot | Window of 10 | CUSUM |
|---|---|---|---|
| Step, 20 m at once | 100 %, 1 s | 100 %, 2 s | 100 %, 3 s |
| Replay, 5 s old signal | 100 %, 1 s | 100 %, 1 s | 100 %, 1 s |
| Drift, 1.0 m/s | 100 %, 9 s | 100 %, 8 s | 100 %, 12 s |
| Drift, 0.5 m/s | 83 %, 32 s | **100 %, 14 s** | 100 %, 21 s |
| Drift, 0.35 m/s | 37 %, 52 s | **98 %, 27 s** | 92 %, 35 s |
| Drift, 0.2 m/s | 10 %, 52 s | 48 %, 55 s | 34 %, 49 s |

- Sudden attacks are easy. The simplest detector is also the fastest.
- Slow drift is hard, because the filter follows the false position and the disagreement stays small.
- I expected CUSUM to win on slow drift. With this tuning, the simple window was better.
- Below about 0.3 m/s no detector is reliable. At 0.2 m/s the best one misses about half of the attacks within 150 seconds, while the GNSS position moves 30 m away.

![ROC curves](docs/figures/roc.png)

![Examples](docs/figures/attacks.png)

## Quick start

```bash
pip install -e ".[dev]"
python -m gnss_spoofing.evaluate    # a few minutes; add --quick for a short run
pytest
```

## Limitations

- Everything is simulated in two dimensions. Sensor noise values are assumptions for low-cost parts.
- The false-alarm rate is per drive of five minutes. A real product would need a far lower rate.
- The filter models slow GNSS errors only as extra noise. A better error model would help against slow drift.
- Only position is checked. Real receivers also offer signal strength, Doppler and clock data, which make spoofing easier to see.
- The vehicle has no magnetometer, wheel sensor or map.

## Project status and history

Written in December 2026 as a personal project. It contains no code, data or configuration from ASTRYX. An AI coding assistant was used, as the commit trailers show.

## License

[MIT](LICENSE)
