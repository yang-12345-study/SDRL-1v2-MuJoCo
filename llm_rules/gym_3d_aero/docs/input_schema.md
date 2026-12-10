# Input schema and execution semantics

The rule runtime receives `[observation, Pure action, Residual action, Residual action - Pure action]`: 34 float32 channels in 3D and 44 in Aero. The underlying observations have 28 and 38 channels respectively. This interface does not require a gate network or a critic. Candidate actions still have to be supplied by the underlying experts or a compatible caller; the complete control system is not neural-network-free.

Action 0 = Pure; action 1 = Residual. Tables use first-match semantics. Trees follow one branch per comparison. The archived Python tree implementation is a single-state router: call it once per row, rather than passing an entire batch.

Formula evaluation uses float64 intermediate arithmetic. sqrt clips its argument at zero; inverse trigonometric functions clip to [-1,1]; exp and log1p use the guards in `featexpr.py`. Each expression maps NaN to 0 and infinities to ±1e6. Comparisons and thresholds are exactly those in the JSON.

## 3d input order

| Zero-based index | Feature |
|---:|---|
| 0 | `goal_distance_scaled` |
| 1 | `goal_radial_velocity_scaled` |
| 2 | `goal_los_x` |
| 3 | `goal_los_y` |
| 4 | `goal_los_z` |
| 5 | `goal_los_rate_x_scaled` |
| 6 | `goal_los_rate_y_scaled` |
| 7 | `goal_los_rate_z_scaled` |
| 8 | `p1_distance_scaled` |
| 9 | `p1_radial_velocity_scaled` |
| 10 | `p1_los_x` |
| 11 | `p1_los_y` |
| 12 | `p1_los_z` |
| 13 | `p1_los_rate_x_scaled` |
| 14 | `p1_los_rate_y_scaled` |
| 15 | `p1_los_rate_z_scaled` |
| 16 | `p2_distance_scaled` |
| 17 | `p2_radial_velocity_scaled` |
| 18 | `p2_los_x` |
| 19 | `p2_los_y` |
| 20 | `p2_los_z` |
| 21 | `p2_los_rate_x_scaled` |
| 22 | `p2_los_rate_y_scaled` |
| 23 | `p2_los_rate_z_scaled` |
| 24 | `theta_over_pi` |
| 25 | `psi_over_pi` |
| 26 | `accel_channel0_scaled` |
| 27 | `accel_channel1_scaled` |
| 28 | `pure_u0` |
| 29 | `pure_u1` |
| 30 | `pn_residual_u0` |
| 31 | `pn_residual_u1` |
| 32 | `delta_u0` |
| 33 | `delta_u1` |

## aero input order

| Zero-based index | Feature |
|---:|---|
| 0 | `goal_distance_scaled` |
| 1 | `goal_radial_velocity_scaled` |
| 2 | `goal_los_x` |
| 3 | `goal_los_y` |
| 4 | `goal_los_z` |
| 5 | `goal_los_rate_x_scaled` |
| 6 | `goal_los_rate_y_scaled` |
| 7 | `goal_los_rate_z_scaled` |
| 8 | `p1_distance_scaled` |
| 9 | `p1_radial_velocity_scaled` |
| 10 | `p1_los_x` |
| 11 | `p1_los_y` |
| 12 | `p1_los_z` |
| 13 | `p1_los_rate_x_scaled` |
| 14 | `p1_los_rate_y_scaled` |
| 15 | `p1_los_rate_z_scaled` |
| 16 | `p2_distance_scaled` |
| 17 | `p2_radial_velocity_scaled` |
| 18 | `p2_los_x` |
| 19 | `p2_los_y` |
| 20 | `p2_los_z` |
| 21 | `p2_los_rate_x_scaled` |
| 22 | `p2_los_rate_y_scaled` |
| 23 | `p2_los_rate_z_scaled` |
| 24 | `theta_over_pi` |
| 25 | `psi_over_pi` |
| 26 | `accel_channel0_scaled` |
| 27 | `accel_channel1_scaled` |
| 28 | `speed_scaled` |
| 29 | `density_scaled` |
| 30 | `available_accel0_scaled` |
| 31 | `available_accel1_scaled` |
| 32 | `p1_speed_scaled` |
| 33 | `p2_speed_scaled` |
| 34 | `p1_accel_scaled` |
| 35 | `p2_accel_scaled` |
| 36 | `lateral_position_scaled` |
| 37 | `altitude_error_scaled` |
| 38 | `pure_u0` |
| 39 | `pure_u1` |
| 40 | `pn_residual_u0` |
| 41 | `pn_residual_u1` |
| 42 | `delta_u0` |
| 43 | `delta_u1` |

## Built-in derived features

The authoritative formulas for built-in names such as `p1_time_to_go`, `min_pursuer_distance` and action norms are in `builtin()` of [rule_runtime.py](../runtime/rule_runtime.py). All custom programs are reproduced in the per-rule pages. Scale constants and units must follow the original observation generator; the supplied `.npy` examples already use that schema.
