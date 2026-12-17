# cz curriculum: targets (Léo's criteria, mc_mujoco bench)

Bench: pq.sh with K_HIP 5000/7000/10000, delay 10 ms, posture K 1000, chest +5 kg, policy step 0.02 for 50 Hz policies.
Bar: slot 30 (avgr114500), confirmed by the ctlr control (avgh117500, 2026-12-17).

| Criterion | Metric | Slot 30 bar | Goal |
|---|---|---|---|
| No fall | falls, 3 hip plants | 0 | 0 |
| Soft landing | contact speed med / p90 (m/s) | 0.08 / 0.11 | lower |
| Low impact | peak med / p90 (BW) | 1.35 / 1.55 | lower |
| Swing leg does not vibrate | swing target rms 4-30 Hz | 89-97 | < 89 |
| Swing leg does not vibrate | legvib swing / stance (deg/s) | 3.3-4.2 / 3.6-4.4 | lower |
| Torso steady | 2-6 Hz body (deg/s), slowroll | 5.2-6.0, 4.8-5.1 | lower |
| Foot lift | lift med (cm) | 6.8-7.1 | >= 5 |
| No slide | walk slip per stance med / max (cm) | 0.42 / 0.8 | lower |
| Tracking | x+0.15, x-0.15, y+-0.12, z+-0.3 | 0.85, 0.56, 0.4-0.5, 0.9 | >= |
| Clean start | stance slip max at the 4 starts (cm) | < 1 | < 1 |
| Clean stop | largest step after a stop (cm) | 9.5-12 | < 5, no drag |
| Still at rest | rest sway pelvis xy p-p (cm), rest 2-10 Hz | 0.2-1, 0.1 | lower |
| Sim = real | 2-6 Hz target/enc/body vs the robot (slot 18 witness) | 6.4/4.8/5.5 | match |

Stage order (each gated: plateau over 2 reads, falls < 15 %, mc_mujoco walking without a fall):
0 walk (cz0g), 1 landing/clearance/slip, 2 smoothness (vibration, action rate, roll rate) early (Léo: the main gap),
3 real plant (soft hips, mass, CoM), 4 posture, 5 pushes, 6 stops/starts.
