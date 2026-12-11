# Environment specification

## Scene

The scene used in the paper is tier D8 of `configs/protocol_1v2_tiers_20261119.json`, summarized in
`configs/D8_scene.json`.

| Parameter | Train set | Test set |
|---|---|---|
| Initial heading offset limit (°) | 52.5 | 57.5 |
| Interceptor bearing (°) | 1.25–39.375 | 0–44.375 |
| Initial interceptor range (m) | 1.1–3.0 | 0.9–3.2 |

| Fixed parameter | Value |
|---|---|
| Arena size (m) | 4.2 × 4.2 |
| Nominal evader start (m) | (−1.8, −1.8) |
| Goal position (m) | (1.8, 1.8) |
| Initial-position perturbation (m) | ±0.15 |
| Evader forward / lateral speed limit (m/s) | 0.075 / 0.048 |
| Interceptor speed (m/s) | 0.05062 |
| Number of interceptors | 2, on opposite sides of the evader–goal line |
| Minimum interceptor separation (m) | 0.6 |
| Goal / capture radius (m) | 0.3 / 0.3 |
| Episode time limit (s) | 150 |
| Interceptor guidance | Sensor-based PN, $N = 3$ |
| Physics step / control step (s) | 0.01 / 0.05 |

An episode ends when the evader:
- reaches the goal,
- is captured,
- leaves the arena,
- reaches the time limit.

## Sensing and observations

Simulation generates noisy sensor measurements:
- camera bearing, confidence and depth with a validity flag,
- 2D lidar,
- odometry and IMU.

The policies never receive noise-free states. A fusion stage (`vendor/`) turns these measurements into
the policy observations.

| Observation | Dimension | Content |
|---|---:|---|
| Shared observation | 29 | 7 entries for each of the goal and the two interceptors (range, radial relative velocity, bearing sine and cosine, bearing rate, confidence, measurement age), plus 8 entries for measured body velocity, previous command and sensor health |
| Expert input | 41 | Shared observation augmented with geometric, pose and behaviour states |
| Selector frame | 67 | High-level features computed at each selector decision |
| SDRL-NN input | 201 | Three stacked 67-dimensional frames |

During measurement gaps, geometry is predicted, and confidence and age are updated. Missing targets are not
encoded as zero range.

## Actions and decision schedule

| Item | Value |
|---|---|
| Control period | 0.05 s |
| Expert behaviour-request update | every 25 control steps (1.25 s) |
| Pure RL action | multi-discrete behaviour request, `nvec` [2, 2, 3, 3] |
| Residual RL action | multi-discrete behaviour request on top of PN-based base guidance, `nvec` [4, 2, 3, 3] |
| Selector decision | every two expert updates (50 control steps, 2.50 s) |
| Selector action | Discrete(2): Pure RL or Residual RL |
| Switches per episode | at most 2 |

Closed-loop primitives keep using fresh observations between behaviour requests. Each expert keeps its
own LSTM state along the actual observation history; switching does not clear it. An episode reset clears
recurrent states, history frames, primitive timers and switch counters.

## Reward

Appendix Table VI applies to Gym. In the planar task each expert decision
spans up to 25 simulator steps. The two experts share the original planar
potential difference (0.997 times the new potential minus the old potential)
and terminal values (+10 goal, −10 capture or boundary, −2 timeout).
There is no additional penalty for changing a residual behavior.

The selector adds the task rewards for the expert decisions actually executed
in a window. A final partial decision contributes once. The planar implementation
retains the original cost of 0.01 per actual handover. The first window is
held on Pure RL, with at most two changes per episode as constrained in
Appendix C. The cost and first expert are inherited settings. The observation
uses three 67-entry frames. The command difference is Residual minus Pure.
Regenerate checkpoints when changing the feature order or reward definition.

## Network and optimizer settings

| Setting | Both experts | SDRL-NN |
|---|---|---|
| Algorithm | RecurrentPPO | PPO |
| Network | LSTM (256 hidden) + MLP | MLP |
| MLP hidden layers | 128, 128 | 256, 256 |
| Activation | Tanh | SiLU |
| Learning rate | 3×10⁻⁴ | 1×10⁻⁴ |
| Discount | 0.997 | 0.995 |
| GAE parameter | 0.95 | 0.95 |
| Rollout length | 240 | 1,024 |
| Minibatch size | 120 | 256 |
| Epochs per update | 10 | 5 |
| PPO clip range | 0.2 | 0.15 |
| Entropy coefficient | 0.01 | 0.01 |
