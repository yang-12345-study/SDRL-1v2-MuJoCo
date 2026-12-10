# DeepSeek-v4.1-flash: aero frozen rule

Rule ID: `M5_deepseek__aero`

Selected candidate: `aero_r2_k1`

Current paper SDRL-Rule: **false**

Policy SHA-256: `0cafa52ced1983190b074e6ee72a67ea29b12c2aa89a993ebd0980750138b233`

Original frozen-file SHA-256: `c0ac7f359c5e9d677869b2147969d9ddc15b4c1781bd91081cbcbbd77e1ae0be`

## Decision structure

Action 0 selects Pure; action 1 selects Residual. The snippets below transcribe the frozen conditions without changing thresholds. Feature names refer to the formula programs below or the base input schema.

Conditions are checked in the listed order. The first matching row wins; otherwise the default action is used.

```python
if (delta_norm <= 0.6) and (goal_distance_scaled > 0.4429) and (p1_time_to_go <= 0.38):
    return 1  # Residual (1)
elif (delta_norm <= 0.8076) and (goal_distance_scaled > 0.4429):
    return 0  # Pure (0)
elif (delta_norm <= 0.8076) and (p1_time_to_go <= 226):
    return 0  # Pure (0)
elif (pursuer_threat_tgo <= 1.0) and (pure_u0 > 0.2):
    return 0  # Pure (0)
elif (miss_delta <= -40):
    return 0  # Pure (0)
else:
    return 1  # Residual (1)
```

## Structure counts

```json
{
  "kind": "table",
  "rules": 5,
  "conditions": 10,
  "decision_features": 6
}
```

`decision_features` counts distinct features used in split/row conditions. It does not count all temporary variables, all defined programs, or raw-input dependencies.

## Complete custom feature definitions

Programs execute assignments in order and return the last assignment. A formula string returns its expression value. Definitions are preserved even if a frozen policy does not reference all of them. The runtime, rather than Python built-in eval, defines numeric behavior.

### `miss_delta`

```python
th = theta_over_pi*pi
ps = psi_over_pi*pi
phx = -sin(th)*cos(ps)
phy = -sin(th)*sin(ps)
phz = cos(th)
lhx = sin(ps)
lhy = -cos(ps)
A0 = 100*available_accel0_scaled
A1 = 100*available_accel1_scaled
p0u0 = clip(100*pure_u0,-A0,A0)
p0u1 = clip(100*pure_u1,-A1,A1)
a0x = p0u0*phx+p0u1*lhx
a0y = p0u0*phy+p0u1*lhy
a0z = p0u0*phz
p1u0 = clip(100*pn_residual_u0,-A0,A0)
p1u1 = clip(100*pn_residual_u1,-A1,A1)
a1x = p1u0*phx+p1u1*lhx
a1y = p1u0*phy+p1u1*lhy
a1z = p1u0*phz
q1x = 10000*p1_distance_scaled*p1_los_x
q1y = 10000*p1_distance_scaled*p1_los_y
q1z = 10000*p1_distance_scaled*p1_los_z
w1x = 400*p1_radial_velocity_scaled*p1_los_x+1000*p1_distance_scaled*p1_los_rate_x_scaled
w1y = 400*p1_radial_velocity_scaled*p1_los_y+1000*p1_distance_scaled*p1_los_rate_y_scaled
w1z = 400*p1_radial_velocity_scaled*p1_los_z+1000*p1_distance_scaled*p1_los_rate_z_scaled
ta = clip(-(q1x*w1x+q1y*w1y+q1z*w1z)/maximum(w1x*w1x+w1y*w1y+w1z*w1z,1),0.3,4)
tb = 0.6*ta
tc = 0.3*ta
m00 = minimum(minimum(sqrt((q1x+w1x*ta-0.5*a0x*ta*ta)**2+(q1y+w1y*ta-0.5*a0y*ta*ta)**2+(q1z+w1z*ta-0.5*a0z*ta*ta)**2),sqrt((q1x+w1x*tb-0.5*a0x*tb*tb)**2+(q1y+w1y*tb-0.5*a0y*tb*tb)**2+(q1z+w1z*tb-0.5*a0z*tb*tb)**2)),sqrt((q1x+w1x*tc-0.5*a0x*tc*tc)**2+(q1y+w1y*tc-0.5*a0y*tc*tc)**2+(q1z+w1z*tc-0.5*a0z*tc*tc)**2))
m10 = minimum(minimum(sqrt((q1x+w1x*ta-0.5*a1x*ta*ta)**2+(q1y+w1y*ta-0.5*a1y*ta*ta)**2+(q1z+w1z*ta-0.5*a1z*ta*ta)**2),sqrt((q1x+w1x*tb-0.5*a1x*tb*tb)**2+(q1y+w1y*tb-0.5*a1y*tb*tb)**2+(q1z+w1z*tb-0.5*a1z*tb*tb)**2)),sqrt((q1x+w1x*tc-0.5*a1x*tc*tc)**2+(q1y+w1y*tc-0.5*a1y*tc*tc)**2+(q1z+w1z*tc-0.5*a1z*tc*tc)**2))
q2x = 10000*p2_distance_scaled*p2_los_x
q2y = 10000*p2_distance_scaled*p2_los_y
q2z = 10000*p2_distance_scaled*p2_los_z
w2x = 400*p2_radial_velocity_scaled*p2_los_x+1000*p2_distance_scaled*p2_los_rate_x_scaled
w2y = 400*p2_radial_velocity_scaled*p2_los_y+1000*p2_distance_scaled*p2_los_rate_y_scaled
w2z = 400*p2_radial_velocity_scaled*p2_los_z+1000*p2_distance_scaled*p2_los_rate_z_scaled
ua = clip(-(q2x*w2x+q2y*w2y+q2z*w2z)/maximum(w2x*w2x+w2y*w2y+w2z*w2z,1),0.3,4)
ub = 0.6*ua
uc = 0.3*ua
m02 = minimum(minimum(sqrt((q2x+w2x*ua-0.5*a0x*ua*ua)**2+(q2y+w2y*ua-0.5*a0y*ua*ua)**2+(q2z+w2z*ua-0.5*a0z*ua*ua)**2),sqrt((q2x+w2x*ub-0.5*a0x*ub*ub)**2+(q2y+w2y*ub-0.5*a0y*ub*ub)**2+(q2z+w2z*ub-0.5*a0z*ub*ub)**2)),sqrt((q2x+w2x*uc-0.5*a0x*uc*uc)**2+(q2y+w2y*uc-0.5*a0y*uc*uc)**2+(q2z+w2z*uc-0.5*a0z*uc*uc)**2))
m12 = minimum(minimum(sqrt((q2x+w2x*ua-0.5*a1x*ua*ua)**2+(q2y+w2y*ua-0.5*a1y*ua*ua)**2+(q2z+w2z*ua-0.5*a1z*ua*ua)**2),sqrt((q2x+w2x*ub-0.5*a1x*ub*ub)**2+(q2y+w2y*ub-0.5*a1y*ub*ub)**2+(q2z+w2z*ub-0.5*a1z*ub*ub)**2)),sqrt((q2x+w2x*uc-0.5*a1x*uc*uc)**2+(q2y+w2y*uc-0.5*a1y*uc*uc)**2+(q2z+w2z*uc-0.5*a1z*uc*uc)**2))
m0 = minimum(m00,m02)
m1 = minimum(m10,m12)
out = m1-m0
return out
```

### `pursuer_threat_tgo`

```python
t1 = p1_distance_scaled / maximum(-p1_radial_velocity_scaled, 1e-3)
t2 = p2_distance_scaled / maximum(-p2_radial_velocity_scaled, 1e-3)
out = minimum(t1, t2)
return out
```

## Sources

- [Exact individual JSON](../../rules/M5_deepseek__aero.json)
- [Original frozen file](../../frozen/M5_deepseek/frozen.json)
- [Input schema and numeric behavior](../input_schema.md)
- [Python reference runtime](../../runtime/rule_runtime.py)
