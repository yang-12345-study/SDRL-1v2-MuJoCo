# GPT-6: 3d frozen rule

Rule ID: `M5_gpt_6__3d`

Selected candidate: `3d_r1_k10`

Current paper SDRL-Rule: **false**

Policy SHA-256: `1d07e833a428400bbae59b98ca663633344b2a350fcd60e0d279e5d848c9bea1`

Original frozen-file SHA-256: `94645e55363e1bbc8601f76202cf204372f1eb97df1ca384e38351929587eb17`

## Decision structure

Action 0 selects Pure; action 1 selects Residual. The snippets below transcribe the frozen conditions without changing thresholds. Feature names refer to the formula programs below or the base input schema.

Conditions are checked in the listed order. The first matching row wins; otherwise the default action is used.

```python
if (goal_distance_scaled >= 0.6) and (goal_distance_scaled <= 0.75) and (max_pursuer_closing > 0.65) and (min_pursuer_distance < 0.12):
    return 0  # Pure (0)
elif (physics_margin_exact <= -0.001):
    return 0  # Pure (0)
else:
    return 1  # Residual (1)
```

## Structure counts

```json
{
  "kind": "table",
  "rules": 2,
  "conditions": 5,
  "decision_features": 4
}
```

`decision_features` counts distinct features used in split/row conditions. It does not count all temporary variables, all defined programs, or raw-input dependencies.

## Complete custom feature definitions

Programs execute assignments in order and return the last assignment. A formula string returns its expression value. Definitions are preserved even if a frozen policy does not reference all of them. The runtime, rather than Python built-in eval, defines numeric behavior.

### `physics_margin_exact`

```python
th = theta_over_pi*pi
ps = psi_over_pi*pi
a0x = 100*pure_u0*(-sin(th)*cos(ps)) + 100*pure_u1*sin(ps)
a0y = 100*pure_u0*cos(th)
a0z = 100*pure_u0*sin(th)*sin(ps) + 100*pure_u1*cos(ps)
a1x = 100*pn_residual_u0*(-sin(th)*cos(ps)) + 100*pn_residual_u1*sin(ps)
a1y = 100*pn_residual_u0*cos(th)
a1z = 100*pn_residual_u0*sin(th)*sin(ps) + 100*pn_residual_u1*cos(ps)
r1x = 10000*p1_distance_scaled*p1_los_x
r1y = 10000*p1_distance_scaled*p1_los_y
r1z = 10000*p1_distance_scaled*p1_los_z
v1x = 400*p1_radial_velocity_scaled*p1_los_x + 1000*p1_distance_scaled*p1_los_rate_x_scaled
v1y = 400*p1_radial_velocity_scaled*p1_los_y + 1000*p1_distance_scaled*p1_los_rate_y_scaled
v1z = 400*p1_radial_velocity_scaled*p1_los_z + 1000*p1_distance_scaled*p1_los_rate_z_scaled
t1 = maximum(0,-(r1x*v1x+r1y*v1y+r1z*v1z)/(v1x*v1x+v1y*v1y+v1z*v1z+0.000001))
k1 = where(t1<=0.25,0.5*t1*t1,0.25*t1-0.03125)
m1x = r1x+v1x*t1
m1y = r1y+v1y*t1
m1z = r1z+v1z*t1
q10 = sqrt((m1x-a0x*k1)**2+(m1y-a0y*k1)**2+(m1z-a0z*k1)**2)/10000
q11 = sqrt((m1x-a1x*k1)**2+(m1y-a1y*k1)**2+(m1z-a1z*k1)**2)/10000
r2x = 10000*p2_distance_scaled*p2_los_x
r2y = 10000*p2_distance_scaled*p2_los_y
r2z = 10000*p2_distance_scaled*p2_los_z
v2x = 400*p2_radial_velocity_scaled*p2_los_x + 1000*p2_distance_scaled*p2_los_rate_x_scaled
v2y = 400*p2_radial_velocity_scaled*p2_los_y + 1000*p2_distance_scaled*p2_los_rate_y_scaled
v2z = 400*p2_radial_velocity_scaled*p2_los_z + 1000*p2_distance_scaled*p2_los_rate_z_scaled
t2 = maximum(0,-(r2x*v2x+r2y*v2y+r2z*v2z)/(v2x*v2x+v2y*v2y+v2z*v2z+0.000001))
k2 = where(t2<=0.25,0.5*t2*t2,0.25*t2-0.03125)
m2x = r2x+v2x*t2
m2y = r2y+v2y*t2
m2z = r2z+v2z*t2
q20 = sqrt((m2x-a0x*k2)**2+(m2y-a0y*k2)**2+(m2z-a0z*k2)**2)/10000
q21 = sqrt((m2x-a1x*k2)**2+(m2y-a1y*k2)**2+(m2z-a1z*k2)**2)/10000
adv = minimum(q11,q21)-minimum(q10,q20)
return adv
```

## Sources

- [Exact individual JSON](../../rules/M5_gpt_6__3d.json)
- [Original frozen file](../../frozen/M5_gpt_6/frozen.json)
- [Input schema and numeric behavior](../input_schema.md)
- [Python reference runtime](../../runtime/rule_runtime.py)
