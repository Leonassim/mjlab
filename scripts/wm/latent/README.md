# What a small network recovers from the robot's own sensors

Learnt in simulation only (three walkers, pushes, 364 falls), read as is on 12 real logs, 27 minutes armed. Inputs: gyro, tilt, leg encoders and speeds. No foot force.

| | Speed error in simulation | On the robot, against the support foot | Balance losses announced |
|---|---:|---:|---|
| Waiko | 6 cm/s | 12 to 36 cm/s | |
| Ten instants (0.2 s) | 4.5 cm/s | 8 to 22 cm/s, better on every log | 6 of 6, 0.14 to 1.14 s before 20 deg of tilt, median 0.6 |
| Recurrent memory | 4.6 cm/s | not better in simulation, not pursued | |

- No alarm while the robot walked normally. The nine others follow a fall, or are Léo's push of 2026-12-18 and the second fall of 2026-12-23.
- The operator had already released the stick 0.5 s before 20 deg in four of the six cases: the alarm is about as fast as an attentive human.
- The support foot's speed comes from the same encoders as the network's inputs, so the gain over Waiko is an indication, not a proof.
- Conclusion for walking: the 10 instants of history are enough. A memory is only worth trying for what leaves the camera's view.

`data.sh`, then `fit.py`; `real.py` (system python) on the robot's logs, then `on_robot.py`.
