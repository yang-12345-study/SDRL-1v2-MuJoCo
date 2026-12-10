# Frozen SDRL-Rule selectors

The three rule selectors reported in the paper, with every branch and every feature
program. Output 0 selects Pure RL ($`P`$), output 1 selects Residual RL ($`R`$). Inputs use the physical
scaling of the expert observations, before any neural-selector standardization. Both complete
expert-command candidates are required. Units: m, s, m/s², rad. $`\mathrm{clip}(v, l, h) = \min(\max(v, l), h)`$.

| Domain | Rule (tree + feature programs) | Readable tree | Figure | Same rule as |
|---|---|---|---|---|
| Gym 3D | [`3d_policy_with_features.json`](3d_policy_with_features.json) | [`3d_tree.txt`](3d_tree.txt) | [png](figures/3d_decision_tree.png), [svg](figures/3d_decision_tree.svg) | `../gym_3d_aero/rules/M5_claude__3d.json` |
| Gym Aero | [`aero_policy_with_features.json`](aero_policy_with_features.json) | [`aero_tree.txt`](aero_tree.txt) | [png](figures/aero_decision_tree.png), [svg](figures/aero_decision_tree.svg) | `../gym_3d_aero/rules/M5_claude__aero.json` |
| MuJoCo 2D | [`2d_d8_policy_with_features.json`](2d_d8_policy_with_features.json) | [`2d_d8_tree.txt`](2d_d8_tree.txt) | [png](figures/2d_d8_decision_tree.png), [svg](figures/2d_d8_decision_tree.svg) | `../mujoco_v2d8/llm_runs/V2D8_claude/frozen.json` |

The `policy` object in each file here is identical to the one in the file in the last column, and
`source_frozen_sha256` is the SHA-256 of the extraction-run record it was frozen from. The rules run with
the runtimes in `../gym_3d_aero/runtime/` and `../mujoco_v2d8/featexpr.py`.

Execution of feature programs: a program returns its last assignment; $`\sqrt{x}`$ uses $`\max(x, 0)`$,
exponential arguments are clipped to $`[-50, 50]`$, NaN maps to 0 and infinities to $`\pm 10^6`$.

## Airborne feature inputs

For pursuer $`i \in \{1, 2\}`$, $`\bar d_{p_i}, \bar v_{p_i}, \bar{\mathbf q}_{p_i}`$ are the scaled range,
radial-speed and LOS-rate fields; $`\boldsymbol\ell_{p_i}`$ and $`\boldsymbol\ell_g`$ are the pursuer and
goal LOS unit vectors.

```math
d_{p_i} = 10^4 \bar d_{p_i},\qquad \mathbf r_{p_i} = d_{p_i}\boldsymbol\ell_{p_i},\qquad
\Delta\mathbf v_{p_i} = 400\,\bar v_{p_i}\boldsymbol\ell_{p_i} + 0.1\,d_{p_i}\bar{\mathbf q}_{p_i}
```

```math
t_i^* = -\frac{\mathbf r_{p_i}^\top\Delta\mathbf v_{p_i}}{\lVert\Delta\mathbf v_{p_i}\rVert^2 + 10^{-6}},\qquad
\bar t_i = \mathrm{clip}(t_i^*, 0, 4),\qquad
\mathbf m_{p_i} = \mathbf r_{p_i} + \bar t_i\,\Delta\mathbf v_{p_i}
```

$`i_* = 1`$ if $`\lVert\mathbf m_{p_1}\rVert < \lVert\mathbf m_{p_2}\rVert`$, else $`2`$.
$`\theta_e = \pi\cdot`$`theta_over_pi`, $`\psi_e = \pi\cdot`$`psi_over_pi`. The complete normalized expert
commands are $`\mathbf a_k = (a_{k,y}, a_{k,z})`$, $`k \in \{P, R\}`$ (`pure_u0`, `pure_u1`,
`pn_residual_u0`, `pn_residual_u1`).

## Gym 3D (`3d_r3_k0`)

![Gym 3D rule](figures/3d_decision_tree.png)

```
if tgo_min > 0:
  if tgo_min <= 9:
    if dmiss_lag_sat <= -200: P
    elif arb_score > 20:      R
    else:                     P
  else: R
else: R
```

$`y`$-up command map and current realized acceleration:

```math
\mathbf e_\theta = (-\sin\theta_e\cos\psi_e,\ \cos\theta_e,\ \sin\theta_e\sin\psi_e)^\top,\qquad
\mathbf e_\psi = (\sin\psi_e,\ 0,\ \cos\psi_e)^\top
```

```math
\mathbf A_k = 100\,(a_{k,y}\mathbf e_\theta + a_{k,z}\mathbf e_\psi),\qquad
\mathbf a_e^{\mathrm{act}} = 100\,(\bar b_0\mathbf e_\theta + \bar b_1\mathbf e_\psi)
```

with $`\bar b_0, \bar b_1`$ = `accel_channel0_scaled`, `accel_channel1_scaled`.

- `tgo_min` $`= t^*_{i_*}`$.
- `dmiss_lag_sat`, with $`\tau_a = 0.2`$ s: $`h_i = \tfrac12\bar t_i^2`$,
  $`k_i = \tau_a[\bar t_i - \tau_a(1 - e^{-\bar t_i/\tau_a})]`$,
  $`M_{ik} = \lVert\mathbf r_{p_i} + \bar t_i\Delta\mathbf v_{p_i} - h_i\mathbf A_k - k_i(\mathbf a_e^{\mathrm{act}} - \mathbf A_k)\rVert`$,
  $`D_k = \min(M_{1k}, M_{2k}, 500)`$, `dmiss_lag_sat` $`= D_R - D_P`$.
- `arb_score`, with $`\Delta\mathbf A = \mathbf A_R - \mathbf A_P`$:
  $`-\dfrac{\Delta\mathbf A^\top\mathbf m_{p_{i_*}}}{\lVert\mathbf m_{p_{i_*}}\rVert + 10^{-6}} - 2\,\Delta\mathbf A^\top\boldsymbol\ell_g`$.

## Gym Aero (`aero_r1_k1`)

![Gym Aero rule](figures/aero_decision_tree.png)

```
if alt_pred_pure <= 800: R
elif threat_tgo <= 10:
  if escape_score_res <= -100: P
  elif lateral_position_scaled <= -0.02:
    if goal_heading_err > -0.2: P
    else:                       R
  else: R
elif pure_u0 <= -0.5:           R
elif goal_distance_scaled <= 0.35: R
else: P
```

Scaled distance thresholds in the figure are converted to physical units (−0.02 → −200 m, 0.35 → 3.5 km).
With $`\alpha_y, \alpha_z`$ = `available_accel0_scaled`, `available_accel1_scaled` and
$`A_j = 100\,\alpha_j`$, the $`z`$-up map for $`j \in \{y, z\}`$ (pitch, yaw) is

```math
A_{k,j} = \mathrm{clip}(100\,a_{k,j}, -A_j, A_j),\quad
\mathbf e_\theta = (-\sin\theta_e\cos\psi_e,\ -\sin\theta_e\sin\psi_e,\ \cos\theta_e)^\top,\quad
\mathbf e_\psi = (\sin\psi_e,\ -\cos\psi_e,\ 0)^\top,\quad
\mathbf A_k = A_{k,y}\mathbf e_\theta + A_{k,z}\mathbf e_\psi.
```

- `alt_pred_pure`, with $`V_e = 200\cdot`$`speed_scaled`, $`z_e = 2500 + 10^4\cdot`$`altitude_error_scaled`,
  $`g = 9.81`$: $`z_e + 3V_e\sin\theta_e + \tfrac12 A_{P,y}\cos\theta_e\,(2.8)^2 - \tfrac12 g\,(3)^2`$.
- `escape_score_res`: $`\mathcal T = \{1, 2, 3, 4\}`$, $`(c_1, c_2, c_3, c_4) = (0.32, 1.62, 3.92, 7.22)`$,
  $`M_k = \min_{i \in \{1,2\},\,h \in \mathcal T}\lVert\mathbf r_{p_i} + h\Delta\mathbf v_{p_i} - c_h\mathbf A_k\rVert`$,
  $`S_{\mathrm{esc}} = \tfrac12(A_{R,y} - A_{P,y})\cos\theta_e\,(2.8)^2 + \tfrac12(M_R - M_P)`$.
- `goal_heading_err`: $`\psi_g = \mathrm{atan2}(\ell_{g,y}, \ell_{g,x})`$,
  $`\mathrm{atan2}(\sin(\psi_e - \psi_g), \cos(\psi_e - \psi_g))`$.
- `threat_tgo`: $`v_{c,i} = -400\,\bar v_{p_i}`$; $`T_i = d_{p_i}/\max(v_{c,i}, 1)`$ if $`v_{c,i} > 1`$, else 999;
  `threat_tgo` $`= \min(T_1, T_2)`$.
- Direct fields: `lateral_position_scaled` $`= y_e/10^4`$, `pure_u0` $`= a_{P,y}`$,
  `goal_distance_scaled` $`= d_g/10^4`$.

## MuJoCo 2D (`v2d8_r0_k0`)

![MuJoCo 2D rule](figures/2d_d8_decision_tree.png)

```
if active_expert >= 0.5: R
elif episode_time <= 0.3: P      # normalized time 0.3 = 45 s
elif ca_m2_10s <= 0.2:   P
else:                    R
```

`active_expert` $`\in \{0, 1\}`$ denotes $`P / R`$; `episode_time` $`= n/3000`$ with control step 0.05 s.
Requests obey the environment's dwell and two-switch limit.

`ca_m2_10s`: with $`\bar r_i, s_i, b_i`$ the pursuer's scaled range and bearing sine / cosine in the
evader body frame,

```math
R_i = \max(4.8\,\bar r_i, 0.01),\quad \mathbf r^B_{p_i} = R_i(b_i, s_i)^\top,\quad
\mathbf v^B_R = (0.075\cdot\texttt{m2\_cmd\_vx},\ 0.048\cdot\texttt{m2\_cmd\_vy})^\top,
```

```math
\mathbf w^B_i = -0.0506\,\mathbf r^B_{p_i}/R_i - \mathbf v^B_R,\quad
\tau_i = \mathrm{clip}\!\left(-\frac{(\mathbf r^B_{p_i})^\top\mathbf w^B_i}{\lVert\mathbf w^B_i\rVert^2 + 10^{-9}}, 0, 10\right),\quad
\texttt{ca\_m2\_10s} = \min_{i \in \{1,2\}}\lVert\mathbf r^B_{p_i} + \tau_i\mathbf w^B_i\rVert.
```

## Candidate histories

`3d_candidate_history.json` and `aero_candidate_history.json` hold every candidate of the Gym 3D and Gym
Aero runs across the four rounds, with the incumbent after each round. The MuJoCo 2D history is
`../mujoco_v2d8/llm_runs/V2D8_claude/v2d8/state.json`. Extraction settings:
[`../extraction_protocol.md`](../extraction_protocol.md).
