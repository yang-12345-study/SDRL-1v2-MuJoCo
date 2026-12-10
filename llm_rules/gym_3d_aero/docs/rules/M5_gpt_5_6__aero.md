# GPT-5.6: aero frozen rule

Rule ID: `M5_gpt_5_6__aero`

Selected candidate: `aero_r1_k4`

Current paper SDRL-Rule: **false**

Policy SHA-256: `334db9c7f947d1b0fc583364b7ce8fbc3c6e46600a9f53e8ac10f4a95461f438`

Original frozen-file SHA-256: `2924a3897ec269550d27bbc47e2582e90a0a1e1df0f8969b4ef205d39e7c5c1f`

## Decision structure

Action 0 selects Pure; action 1 selects Residual. The snippets below transcribe the frozen conditions without changing thresholds. Feature names refer to the formula programs below or the base input schema.

```mermaid
flowchart TD
    n0{"delta_norm &lt;= 0.6"}
    n1{"capture_before_goal_margin &gt; 1.5"}
    n2["Residual (1)"]
    n3["Pure (0)"]
    n1 -->|True| n2
    n1 -->|False| n3
    n4{"phys_goal_adv_1p5 &lt;= 0.0004"}
    n5{"time_energy_threat_margin &gt;= 1.8"}
    n6{"capture_before_goal_margin &lt;= 1.85"}
    n7["Pure (0)"]
    n8["Residual (1)"]
    n6 -->|True| n7
    n6 -->|False| n8
    n9["Residual (1)"]
    n5 -->|True| n6
    n5 -->|False| n9
    n10["Pure (0)"]
    n4 -->|True| n5
    n4 -->|False| n10
    n0 -->|True| n1
    n0 -->|False| n4
```

```python
if delta_norm <= 0.6:
    if capture_before_goal_margin > 1.5:
        return 1  # Residual (1)
    else:
        return 0  # Pure (0)
else:
    if phys_goal_adv_1p5 <= 0.0004:
        if time_energy_threat_margin >= 1.8:
            if capture_before_goal_margin <= 1.85:
                return 0  # Pure (0)
            else:
                return 1  # Residual (1)
        else:
            return 1  # Residual (1)
    else:
        return 0  # Pure (0)
```

## Structure counts

```json
{
  "kind": "tree",
  "splits": 5,
  "leaves": 6,
  "depth": 4,
  "decision_features": 4
}
```

`decision_features` counts distinct features used in split/row conditions. It does not count all temporary variables, all defined programs, or raw-input dependencies.

## Complete custom feature definitions

Programs execute assignments in order and return the last assignment. A formula string returns its expression value. Definitions are preserved even if a frozen policy does not reference all of them. The runtime, rather than Python built-in eval, defines numeric behavior.

### `capture_before_goal_margin`

```python
p1_close = maximum(-p1_radial_velocity_scaled, 0.001)
p2_close = maximum(-p2_radial_velocity_scaled, 0.001)
p1_ttc = p1_distance_scaled / p1_close
p2_ttc = p2_distance_scaled / p2_close
fast_ttc = minimum(p1_ttc, p2_ttc)
margin = goal_time_to_go - fast_ttc
return margin
```

### `phys_goal_adv_1p5`

```python
th = theta_over_pi*pi
ps = psi_over_pi*pi
b0x = -sin(th)*cos(ps)
b0y = -sin(th)*sin(ps)
b0z = cos(th)
b1x = sin(ps)
b1y = -cos(ps)
cur0 = 100*accel_channel0_scaled
cur1 = 100*accel_channel1_scaled
pay = clip(100*pure_u0,-100*available_accel0_scaled,100*available_accel0_scaled)
paz = clip(100*pure_u1,-100*available_accel1_scaled,100*available_accel1_scaled)
ray = clip(100*pn_residual_u0,-100*available_accel0_scaled,100*available_accel0_scaled)
raz = clip(100*pn_residual_u1,-100*available_accel1_scaled,100*available_accel1_scaled)
grx = 10000*goal_distance_scaled*goal_los_x
gry = 10000*goal_distance_scaled*goal_los_y
grz = 10000*goal_distance_scaled*goal_los_z
gvx = 400*goal_radial_velocity_scaled*goal_los_x+1000*goal_distance_scaled*goal_los_rate_x_scaled
gvy = 400*goal_radial_velocity_scaled*goal_los_y+1000*goal_distance_scaled*goal_los_rate_y_scaled
gvz = 400*goal_radial_velocity_scaled*goal_los_z+1000*goal_distance_scaled*goal_los_rate_z_scaled
k = 0.2*(1.5-0.2*(1-exp(-1.5/0.2)))
pdy = 0.5*pay*1.5**2+(cur0-pay)*k
pdz = 0.5*paz*1.5**2+(cur1-paz)*k
rdy = 0.5*ray*1.5**2+(cur0-ray)*k
rdz = 0.5*raz*1.5**2+(cur1-raz)*k
pdx = pdy*b0x+pdz*b1x
pdyw = pdy*b0y+pdz*b1y
pdzw = pdy*b0z-0.5*9.81*1.5**2
rdx = rdy*b0x+rdz*b1x
rdyw = rdy*b0y+rdz*b1y
rdzw = rdy*b0z-0.5*9.81*1.5**2
pg = hypot(hypot(grx+gvx*1.5-pdx,gry+gvy*1.5-pdyw),grz+gvz*1.5-pdzw)/10000
rg = hypot(hypot(grx+gvx*1.5-rdx,gry+gvy*1.5-rdyw),grz+gvz*1.5-rdzw)/10000
adv = pg-rg
return adv
```

### `time_energy_threat_margin`

```python
gt = goal_distance_scaled/maximum(-goal_radial_velocity_scaled,0.001)
p1t = p1_distance_scaled/maximum(-p1_radial_velocity_scaled,0.001)
p2t = p2_distance_scaled/maximum(-p2_radial_velocity_scaled,0.001)
fastt = minimum(p1t,p2t)
time_pressure = (gt-fastt)/maximum(gt,0.05)
p1_pressure = maximum(-p1_radial_velocity_scaled,0)/(maximum(p1t,0.25)*maximum(p1_accel_scaled,0.1))
p2_pressure = maximum(-p2_radial_velocity_scaled,0)/(maximum(p2t,0.25)*maximum(p2_accel_scaled,0.1))
threat_pressure = maximum(p1_pressure,p2_pressure)
av0 = maximum(available_accel0_scaled,0.05)
av1 = maximum(available_accel1_scaled,0.05)
pure_load = hypot(pure_u0/av0,pure_u1/av1)
res_load = hypot(pn_residual_u0/av0,pn_residual_u1/av1)
reserve_gap = pure_load-res_load
low_speed = maximum(0.84-speed_scaled,0)
low_alt = maximum(-altitude_error_scaled,0)
margin = time_pressure+0.2*threat_pressure+0.25*reserve_gap+3*low_speed+3*low_alt
return margin
```

## Sources

- [Exact individual JSON](../../rules/M5_gpt_5_6__aero.json)
- [Original frozen file](../../frozen/M5_gpt_5_6/frozen.json)
- [Input schema and numeric behavior](../input_schema.md)
- [Python reference runtime](../../runtime/rule_runtime.py)
