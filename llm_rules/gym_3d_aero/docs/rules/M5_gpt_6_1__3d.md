# GPT-6.1: 3d frozen rule

Rule ID: `M5_gpt_6_1__3d`

Selected candidate: `3d_r2_k7`

Current paper SDRL-Rule: **false**

Policy SHA-256: `28daff95566994691af3a68e8b1901133cc25511c756bdf201572080ee14a846`

Original frozen-file SHA-256: `7cd4bca4d2728206862849421379ace91621432e57f37b20c93838b2a00c60cb`

## Decision structure

Action 0 selects Pure; action 1 selects Residual. The snippets below transcribe the frozen conditions without changing thresholds. Feature names refer to the formula programs below or the base input schema.

```mermaid
flowchart TD
    n0{"reachable_interception_pressure &gt; 0.06"}
    n1{"threat_radial_escape_advantage &lt;= 0"}
    n2["Pure (0)"]
    n3["Residual (1)"]
    n1 -->|True| n2
    n1 -->|False| n3
    n4{"pn_residual_norm &lt;= 0.2"}
    n5["Residual (1)"]
    n6{"lag_efficiency_balance &gt; 0"}
    n7["Residual (1)"]
    n8["Pure (0)"]
    n6 -->|True| n7
    n6 -->|False| n8
    n4 -->|True| n5
    n4 -->|False| n6
    n0 -->|True| n1
    n0 -->|False| n4
```

```python
if reachable_interception_pressure > 0.06:
    if threat_radial_escape_advantage <= 0:
        return 0  # Pure (0)
    else:
        return 1  # Residual (1)
else:
    if pn_residual_norm <= 0.2:
        return 1  # Residual (1)
    else:
        if lag_efficiency_balance > 0:
            return 1  # Residual (1)
        else:
            return 0  # Pure (0)
```

## Structure counts

```json
{
  "kind": "tree",
  "splits": 4,
  "leaves": 5,
  "depth": 3,
  "decision_features": 4
}
```

`decision_features` counts distinct features used in split/row conditions. It does not count all temporary variables, all defined programs, or raw-input dependencies.

## Complete custom feature definitions

Programs execute assignments in order and return the last assignment. A formula string returns its expression value. Definitions are preserved even if a frozen policy does not reference all of them. The runtime, rather than Python built-in eval, defines numeric behavior.

### `lag_efficiency_balance`

```python
lag_weight = 0.2/0.25*(1-exp(-0.25/0.2))
pure0 = lag_weight*accel_channel0_scaled+(1-lag_weight)*pure_u0
pure1 = lag_weight*accel_channel1_scaled+(1-lag_weight)*pure_u1
pn0 = lag_weight*accel_channel0_scaled+(1-lag_weight)*pn_residual_u0
pn1 = lag_weight*accel_channel1_scaled+(1-lag_weight)*pn_residual_u1
th = pi*theta_over_pi
ps = pi*psi_over_pi
hx = cos(th)*cos(ps)
hy = sin(th)
hz = -cos(th)*sin(ps)
cos1 = p1_los_x*hx+p1_los_y*hy+p1_los_z*hz
cos2 = p2_los_x*hx+p2_los_y*hy+p2_los_z*hz
urg1 = maximum(-400*p1_radial_velocity_scaled,0)/maximum(10000*p1_distance_scaled,80)
urg2 = maximum(-400*p2_radial_velocity_scaled,0)/maximum(10000*p2_distance_scaled,80)
crossing = maximum(urg1*sqrt(maximum(0,1-cos1*cos1)),urg2*sqrt(maximum(0,1-cos2*cos2)))
pressure = clip(crossing/0.1,0,2)
score = (hypot(pure0,pure1)-hypot(pn0,pn1))/(1-lag_weight)-0.6*pn_residual_norm-0.3*pressure
return score
```

### `reachable_interception_pressure`

```python
th = pi*theta_over_pi
ps = pi*psi_over_pi
hx = cos(th)*cos(ps)
hy = sin(th)
hz = -cos(th)*sin(ps)
d1 = 10000*p1_distance_scaled
d2 = 10000*p2_distance_scaled
c1 = maximum(-400*p1_radial_velocity_scaled,0)
c2 = maximum(-400*p2_radial_velocity_scaled,0)
vt1 = 0.1*d1*p1_los_rate_norm
vt2 = 0.1*d2*p2_los_rate_norm
v21 = maximum(c1*c1+vt1*vt1,1)
v22 = maximum(c2*c2+vt2*vt2,1)
t1 = maximum(d1*c1/v21,0.25)
t2 = maximum(d2*c2/v22,0.25)
m1 = d1*vt1/sqrt(v21)
m2 = d2*vt2/sqrt(v22)
r1 = clip(1-m1/(80+40*t1*t1),0,1)
r2 = clip(1-m2/(80+40*t2*t2),0,1)
f1 = maximum(hx*p1_los_x+hy*p1_los_y+hz*p1_los_z,0)
f2 = maximum(hx*p2_los_x+hy*p2_los_y+hz*p2_los_z,0)
p1 = where(p1_radial_velocity_scaled<0,r1*f1/t1*80/(80+0.3*c1*p1_los_rate_norm),0)
p2 = where(p2_radial_velocity_scaled<0,r2*f2/t2*80/(80+0.3*c2*p2_los_rate_norm),0)
score = maximum(p1,p2)
return score
```

### `threat_radial_escape_advantage`

```python
th = pi*theta_over_pi
ps = pi*psi_over_pi
b0x = -sin(th)*cos(ps)
b0y = cos(th)
b0z = sin(th)*sin(ps)
b1x = sin(ps)
b1z = cos(ps)
ax = 100*(delta_u0*b0x+delta_u1*b1x)
ay = 100*delta_u0*b0y
az = 100*(delta_u0*b0z+delta_u1*b1z)
u1 = maximum(-400*p1_radial_velocity_scaled,0)/maximum(10000*p1_distance_scaled-80,80)
u2 = maximum(-400*p2_radial_velocity_scaled,0)/maximum(10000*p2_distance_scaled-80,80)
w1 = u1*u1
w2 = u2*u2
adv = -(w1*(ax*p1_los_x+ay*p1_los_y+az*p1_los_z)+w2*(ax*p2_los_x+ay*p2_los_y+az*p2_los_z))/maximum(w1+w2,1e-9)
return adv
```

## Sources

- [Exact individual JSON](../../rules/M5_gpt_6_1__3d.json)
- [Original frozen file](../../frozen/M5_gpt_6_1/frozen.json)
- [Input schema and numeric behavior](../input_schema.md)
- [Python reference runtime](../../runtime/rule_runtime.py)
