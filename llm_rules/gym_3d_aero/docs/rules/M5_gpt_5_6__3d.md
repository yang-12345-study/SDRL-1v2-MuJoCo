# GPT-5.6: 3d frozen rule

Rule ID: `M5_gpt_5_6__3d`

Selected candidate: `3d_r3_k8`

Current paper SDRL-Rule: **false**

Policy SHA-256: `dc6a2041b400fa4ac93fa1bc188fcb64ac8079fc25bde4ecff4e250e1e74a323`

Original frozen-file SHA-256: `2924a3897ec269550d27bbc47e2582e90a0a1e1df0f8969b4ef205d39e7c5c1f`

## Decision structure

Action 0 selects Pure; action 1 selects Residual. The snippets below transcribe the frozen conditions without changing thresholds. Feature names refer to the formula programs below or the base input schema.

Conditions are checked in the listed order. The first matching row wins; otherwise the default action is used.

```python
if (pulse_cpa_goal_score > -7) and (expert_acceleration_slew_ratio <= 0.45) and (nearest_closing_time_s <= 8):
    return 1  # Residual (1)
elif (pulse_cpa_goal_score <= -7):
    return 0  # Pure (0)
elif (expert_acceleration_slew_ratio <= 0.45):
    return 0  # Pure (0)
else:
    return 1  # Residual (1)
```

## Structure counts

```json
{
  "kind": "table",
  "rules": 3,
  "conditions": 5,
  "decision_features": 3
}
```

`decision_features` counts distinct features used in split/row conditions. It does not count all temporary variables, all defined programs, or raw-input dependencies.

## Complete custom feature definitions

Programs execute assignments in order and return the last assignment. A formula string returns its expression value. Definitions are preserved even if a frozen policy does not reference all of them. The runtime, rather than Python built-in eval, defines numeric behavior.

### `expert_acceleration_slew_ratio`

```python
pure_slew = 100*hypot(pure_u0-accel_channel0_scaled,pure_u1-accel_channel1_scaled)
pn_slew = 100*hypot(pn_residual_u0-accel_channel0_scaled,pn_residual_u1-accel_channel1_scaled)
ratio = pure_slew/(pn_slew+10)
return ratio
```

### `nearest_closing_time_s`

```python
return minimum(p1_time_to_go,p2_time_to_go)*25
```

### `pulse_cpa_goal_score`

```python
th = theta_over_pi*pi
ps = psi_over_pi*pi
e0x = -sin(th)*cos(ps)
e0y = cos(th)
e0z = sin(th)*sin(ps)
e1x = sin(ps)
e1z = cos(ps)
d1 = 10000*p1_distance_scaled
d2 = 10000*p2_distance_scaled
vr1 = 400*p1_radial_velocity_scaled
vr2 = 400*p2_radial_velocity_scaled
vv1 = vr1**2+(0.1*p1_los_rate_norm*d1)**2
vv2 = vr2**2+(0.1*p2_los_rate_norm*d2)**2
t1 = clip(-d1*vr1/maximum(vv1,1),0,8)
t2 = clip(-d2*vr2/maximum(vv2,1),0,8)
m1sq = maximum(d1*d1+2*d1*vr1*t1+vv1*t1*t1,0)
m2sq = maximum(d2*d2+2*d2*vr2*t2+vv2*t2*t2,0)
b1y = (d1+vr1*t1)*(p1_los_x*e0x+p1_los_y*e0y+p1_los_z*e0z)+0.1*d1*t1*(p1_los_rate_x_scaled*e0x+p1_los_rate_y_scaled*e0y+p1_los_rate_z_scaled*e0z)
b1z = (d1+vr1*t1)*(p1_los_x*e1x+p1_los_z*e1z)+0.1*d1*t1*(p1_los_rate_x_scaled*e1x+p1_los_rate_z_scaled*e1z)
b2y = (d2+vr2*t2)*(p2_los_x*e0x+p2_los_y*e0y+p2_los_z*e0z)+0.1*d2*t2*(p2_los_rate_x_scaled*e0x+p2_los_rate_y_scaled*e0y+p2_los_rate_z_scaled*e0z)
b2z = (d2+vr2*t2)*(p2_los_x*e1x+p2_los_z*e1z)+0.1*d2*t2*(p2_los_rate_x_scaled*e1x+p2_los_rate_z_scaled*e1z)
s1 = maximum(t1-0.25,0)
s2 = maximum(t2-0.25,0)
kc1 = 0.5*t1*t1-0.2*t1+0.04*(1-exp(-t1/0.2))-(0.5*s1*s1-0.2*s1+0.04*(1-exp(-s1/0.2)))
kc2 = 0.5*t2*t2-0.2*t2+0.04*(1-exp(-t2/0.2))-(0.5*s2*s2-0.2*s2+0.04*(1-exp(-s2/0.2)))
ka1 = 0.2*t1-0.04*(1-exp(-t1/0.2))
ka2 = 0.2*t2-0.04*(1-exp(-t2/0.2))
p1y = 100*(kc1*pure_u0+ka1*accel_channel0_scaled)
p1z = 100*(kc1*pure_u1+ka1*accel_channel1_scaled)
p2y = 100*(kc2*pure_u0+ka2*accel_channel0_scaled)
p2z = 100*(kc2*pure_u1+ka2*accel_channel1_scaled)
n1y = 100*(kc1*pn_residual_u0+ka1*accel_channel0_scaled)
n1z = 100*(kc1*pn_residual_u1+ka1*accel_channel1_scaled)
n2y = 100*(kc2*pn_residual_u0+ka2*accel_channel0_scaled)
n2z = 100*(kc2*pn_residual_u1+ka2*accel_channel1_scaled)
mp1 = sqrt(maximum(m1sq-2*(b1y*p1y+b1z*p1z)+p1y*p1y+p1z*p1z,0))
mp2 = sqrt(maximum(m2sq-2*(b2y*p2y+b2z*p2z)+p2y*p2y+p2z*p2z,0))
mn1 = sqrt(maximum(m1sq-2*(b1y*n1y+b1z*n1z)+n1y*n1y+n1z*n1z,0))
mn2 = sqrt(maximum(m2sq-2*(b2y*n2y+b2z*n2z)+n2y*n2y+n2z*n2z,0))
mp = minimum(mp1,mp2)
mn = minimum(mn1,mn2)
h = 0.25
lag = 0.2*(1-exp(-h/0.2))
vx = 200*cos(th)*cos(ps)
vy = 200*sin(th)
vz = -200*cos(th)*sin(ps)
pi0 = 100*((h-lag)*pure_u0+lag*accel_channel0_scaled)
pi1 = 100*((h-lag)*pure_u1+lag*accel_channel1_scaled)
ni0 = 100*((h-lag)*pn_residual_u0+lag*accel_channel0_scaled)
ni1 = 100*((h-lag)*pn_residual_u1+lag*accel_channel1_scaled)
pvx0 = vx+pi0*e0x+pi1*e1x
pvy0 = vy+pi0*e0y
pvz0 = vz+pi0*e0z+pi1*e1z
pnorm = sqrt(pvx0*pvx0+pvy0*pvy0+pvz0*pvz0)
nvx0 = vx+ni0*e0x+ni1*e1x
nvy0 = vy+ni0*e0y
nvz0 = vz+ni0*e0z+ni1*e1z
nnorm = sqrt(nvx0*nvx0+nvy0*nvy0+nvz0*nvz0)
goaladv = 1.75*200*((nvx0/maximum(nnorm,1e-6)-pvx0/maximum(pnorm,1e-6))*goal_los_x+(nvy0/maximum(nnorm,1e-6)-pvy0/maximum(pnorm,1e-6))*goal_los_y+(nvz0/maximum(nnorm,1e-6)-pvz0/maximum(pnorm,1e-6))*goal_los_z)
urgent = clip((500-minimum(mp,mn))/420,0,1)
score = urgent*(mn-mp)+(1-0.75*urgent)*goaladv
return score
```

## Sources

- [Exact individual JSON](../../rules/M5_gpt_5_6__3d.json)
- [Original frozen file](../../frozen/M5_gpt_5_6/frozen.json)
- [Input schema and numeric behavior](../input_schema.md)
- [Python reference runtime](../../runtime/rule_runtime.py)
