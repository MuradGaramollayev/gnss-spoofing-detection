# Walkthrough

Plain-English notes for explaining this project in an interview.

## One-minute version

Satellite signals can be faked, but an attacker at a distance cannot fake the forces on an accelerometer. I predict the next position from inertial sensors and compare it with GNSS. A jump is easy to see. The hard case is a slow drift, because the filter believes it and moves along. I measured how slow an attacker must be to stay hidden: in this simulation about 0.2 to 0.3 m/s.

## Follow the code

1. `scenario.py`: true path, sensors and attacks. The attack only adds an offset to the GNSS position.
2. `filter.py`: the EKF. The innovation is divided by its expected spread, so without an attack it behaves like a standard normal value.
3. `detectors.py`: three short functions that turn innovations into a score.
4. `evaluate.py`: sets thresholds on one group of clean drives and measures on others.

## The three detectors

- **Snapshot** looks only at the current fix.
- **Window** averages the last ten innovations. Random errors cancel out, a constant offset does not.
- **CUSUM** adds up what exceeds a slack value and never goes below zero. Small but steady shifts accumulate.

## Questions to expect

**Why set thresholds on data instead of using the chi-square table?** GNSS errors change slowly, so neighbouring innovations are correlated. The table assumes independence and would give too many false alarms.

**Why is the same false-alarm rate important?** Any detector looks good if it may raise more alarms. With equal rates the comparison is fair.

**Why does the window beat CUSUM?** The CUSUM slack of 0.5 removes most of a very small shift. A smaller slack would help with slow drift and cause more false alarms.

**What should happen after an alarm?** Stop using GNSS, continue with inertial data for a limited time, and warn the operator. This project covers detection only.

**How does this relate to your work at ASTRYX?** The topic is the same: comparing IMU-based and GPS positions. The code, data and parameters here are my own.
