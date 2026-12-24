# Why RHPS1 is simulated this way

Each choice: what is simulated, why, the proof, and what it implies. Values and sources are in [plant.md](plant.md).

## From the policy to the motors

**Posture task, simulated as a filter.** On the robot the policy's target goes through mc_rtc's posture task, a spring with a brake, before reaching the motors.
*Proof:* the simulated filter follows the controller to 0.15 deg. *Implies:* 63 ms of lag at K 1000. A policy trained without it oscillates on the robot, and K cannot be changed
under a policy that already exists.

**Command delay of 5 to 25 ms.** Computation, network and interpolation. *Proof:* with it, slot 32 has its real step rate, lift and vibration. *Implies:* the policy anticipates.
Too short a delay in training gives a policy that shakes on the robot.

**Joint speed limits of the robot.** The QP holds them on the robot. *Implies:* nothing for a mature walk (knee at 2.5 of 5.7 rad/s), but a young policy cannot count on impossible moves.

**Not simulated: the QP's self-collision limits.** *Proof that it matters little:* they move slot 32's hips by less than 0.1 deg. *Implies:* a policy that keeps its legs too close
is pushed apart by the QP on the robot and in mc_mujoco, not in training. `verify.sh` prints that correction: above 0.5 deg, distrust the policy.

## Motors and transmissions

**Real drive loops, not a perfect motor.** Position then speed control with the gains read in the drives. *Implies:* 20 to 33 ms of lag per joint. The ankles' integral gain was lowered on
the robot itself (2026-10-29) because it fed a 1 Hz rocking.

**Two motors per hip and ankle pair, with the cylinders' geometry.** *Implies:* the strength of a joint depends on the posture, and on what the other joint of the pair does.

**Strength of the drives: 0.6 to 0.85 of nominal.** 0.70 is measured: the drives count peak amperes, the datasheets rms ones. *Proof:* replay on unseen logs. *Implies:* before
2026-12-25 part of the training robots were too weak.

**Rotor inertia on the motor side.** *Proof:* 160 real landings. The former model put 1 kg.m2 on every joint, on the leg side: legs too heavy, landings too hard, so policies learnt to avoid
shocks the robot does not have.

**Hidden springs behind the encoders.** Ankles, hips, hip yaw and knee reducer give under load, and the encoders do not see it. *Proof:* pelvis tilt against foot moment; the 1 Hz rocking and
the 5.5 Hz twist seen on the robot appear with these springs and not without. *Implies:* the robot can lean while its joints read perfectly. The hip springs are equivalent values, not measurements.

## Ground, time, sensors

**5 ms physics step.** *Proof:* same walk at 1, 2.5 and 5 ms for a policy proven on the robot. *Implies:* 1.5 times faster. Only valid with the real hip springs: stiffer ones explode.

**Default contact softness.** The sole is 1 cm of soft material on steel; its stiffness was never measured. *Implies:* do not trust a landing force to better than 10 to 20 %.

**Base speed as Waiko gives it, not the truth.** Leg odometry, 40 ms late, 2 to 18 % short, noisy. *Implies:* the policy does not lean on a precision the robot lacks. The fault of the left foot
sensor (2026-12-11 to 12-18) is not simulated: it multiplies that error by 3 to 5.

**Everything uncertain is drawn at random** within what was measured: friction, masses, springs, delay, drive strength. *Implies:* a robust policy, at the price of a more cautious one. A range
that leaves reality costs quality for nothing, as 0.35 for the drives did.

## Known gaps

- The real foot lands at 0.14 m/s, 0.10 in simulation; the real pelvis vibrates at 4.6 deg/s, 3.8 in simulation. Not explained yet.
- Arms and trunk still have 1 kg.m2 of inertia per joint. Little effect expected on the legs.
- mc_mujoco lands harder than the robot: 1.44 body weights against 1.19.
