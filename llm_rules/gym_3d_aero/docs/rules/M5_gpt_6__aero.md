# GPT-6: aero frozen rule

Rule ID: `M5_gpt_6__aero`

Selected candidate: `aero_r2_k0`

Current paper SDRL-Rule: **false**

Policy SHA-256: `17d07ac036365581edf0ce9b0e0a374267c2aec942cb67f720b025a9d69fa255`

Original frozen-file SHA-256: `94645e55363e1bbc8601f76202cf204372f1eb97df1ca384e38351929587eb17`

## Decision structure

Action 0 selects Pure; action 1 selects Residual. The snippets below transcribe the frozen conditions without changing thresholds. Feature names refer to the formula programs below or the base input schema.

```mermaid
flowchart TD
    n0{"goal_distance_scaled &gt; 0.5"}
    n1{"closest_intercept_seconds &lt; 5"}
    n2{"pure_u0 &lt; -0.4"}
    n3{"p2_los_z &gt; -0.55"}
    n4{"aero_dual_expert_miss_goal &lt; -0.2"}
    n5["Pure (0)"]
    n6["Residual (1)"]
    n4 -->|True| n5
    n4 -->|False| n6
    n7["Residual (1)"]
    n3 -->|True| n4
    n3 -->|False| n7
    n8{"pure_u0 &gt; 0.48"}
    n9["Pure (0)"]
    n10{"aero_dual_expert_miss_goal &lt; -0.1"}
    n11["Residual (1)"]
    n12{"delta_u0 &gt; 0.13"}
    n13["Residual (1)"]
    n14["Pure (0)"]
    n12 -->|True| n13
    n12 -->|False| n14
    n10 -->|True| n11
    n10 -->|False| n12
    n8 -->|True| n9
    n8 -->|False| n10
    n2 -->|True| n3
    n2 -->|False| n8
    n15{"delta_u0 &gt; 0.5"}
    n16["Residual (1)"]
    n17{"pure_norm &gt; 0.8"}
    n18{"goal_turn_adv &lt; -0.07"}
    n19["Residual (1)"]
    n20["Pure (0)"]
    n18 -->|True| n19
    n18 -->|False| n20
    n21["Pure (0)"]
    n17 -->|True| n18
    n17 -->|False| n21
    n15 -->|True| n16
    n15 -->|False| n17
    n1 -->|True| n2
    n1 -->|False| n15
    n22{"goal_distance_scaled &lt; 0.28"}
    n23{"goal_intercept_adv &gt; 0.08"}
    n24["Residual (1)"]
    n25["Pure (0)"]
    n23 -->|True| n24
    n23 -->|False| n25
    n26{"delta_u0 &gt; 0.5"}
    n27{"aero_dual_expert_miss_goal &lt; 0.12"}
    n28["Residual (1)"]
    n29["Pure (0)"]
    n27 -->|True| n28
    n27 -->|False| n29
    n30{"pure_norm &gt; 0.78"}
    n31{"goal_turn_adv &lt; -0.07"}
    n32["Residual (1)"]
    n33["Pure (0)"]
    n31 -->|True| n32
    n31 -->|False| n33
    n34["Pure (0)"]
    n30 -->|True| n31
    n30 -->|False| n34
    n26 -->|True| n27
    n26 -->|False| n30
    n22 -->|True| n23
    n22 -->|False| n26
    n0 -->|True| n1
    n0 -->|False| n22
```

```python
if goal_distance_scaled > 0.5:
    if closest_intercept_seconds < 5:
        if pure_u0 < -0.4:
            if p2_los_z > -0.55:
                if aero_dual_expert_miss_goal < -0.2:
                    return 0  # Pure (0)
                else:
                    return 1  # Residual (1)
            else:
                return 1  # Residual (1)
        else:
            if pure_u0 > 0.48:
                return 0  # Pure (0)
            else:
                if aero_dual_expert_miss_goal < -0.1:
                    return 1  # Residual (1)
                else:
                    if delta_u0 > 0.13:
                        return 1  # Residual (1)
                    else:
                        return 0  # Pure (0)
    else:
        if delta_u0 > 0.5:
            return 1  # Residual (1)
        else:
            if pure_norm > 0.8:
                if goal_turn_adv < -0.07:
                    return 1  # Residual (1)
                else:
                    return 0  # Pure (0)
            else:
                return 0  # Pure (0)
else:
    if goal_distance_scaled < 0.28:
        if goal_intercept_adv > 0.08:
            return 1  # Residual (1)
        else:
            return 0  # Pure (0)
    else:
        if delta_u0 > 0.5:
            if aero_dual_expert_miss_goal < 0.12:
                return 1  # Residual (1)
            else:
                return 0  # Pure (0)
        else:
            if pure_norm > 0.78:
                if goal_turn_adv < -0.07:
                    return 1  # Residual (1)
                else:
                    return 0  # Pure (0)
            else:
                return 0  # Pure (0)
```

## Structure counts

```json
{
  "kind": "tree",
  "splits": 17,
  "leaves": 18,
  "depth": 6,
  "decision_features": 9
}
```

`decision_features` counts distinct features used in split/row conditions. It does not count all temporary variables, all defined programs, or raw-input dependencies.

## Complete custom feature definitions

Programs execute assignments in order and return the last assignment. A formula string returns its expression value. Definitions are preserved even if a frozen policy does not reference all of them. The runtime, rather than Python built-in eval, defines numeric behavior.

### `aero_dual_expert_miss_goal`

```python
th = pi*theta_over_pi
ps = pi*psi_over_pi
cp = cos(ps)
sp = sin(ps)
ct = cos(th)
st = sin(th)
ap = clip(pure_u0,-available_accel0_scaled,available_accel0_scaled)
al = clip(pure_u1,-available_accel1_scaled,available_accel1_scaled)
bp = clip(pn_residual_u0,-available_accel0_scaled,available_accel0_scaled)
bl = clip(pn_residual_u1,-available_accel1_scaled,available_accel1_scaled)
d1 = 10000*p1_distance_scaled
d2 = 10000*p2_distance_scaled
v1 = 400*p1_radial_velocity_scaled
v2 = 400*p2_radial_velocity_scaled
w1 = 0.1*p1_los_rate_norm
w2 = 0.1*p2_los_rate_norm
tg = clip(10000*goal_distance_scaled/maximum(-400*goal_radial_velocity_scaled,20),0.25,4)
t1 = clip(-d1*v1/(v1**2+(d1*w1)**2+1),0,tg)
t2 = clip(-d2*v2/(v2**2+(d2*w2)**2+1),0,tg)
n1 = minimum(3*maximum(-v1,0),80*p1_accel_scaled/maximum(w1,0.0001))
n2 = minimum(3*maximum(-v2,0),80*p2_accel_scaled/maximum(w2,0.0001))
r1x = (d1+t1*v1)*p1_los_x+(0.1*d1*t1-0.05*n1*t1**2)*p1_los_rate_x_scaled
r1y = (d1+t1*v1)*p1_los_y+(0.1*d1*t1-0.05*n1*t1**2)*p1_los_rate_y_scaled
r1z = (d1+t1*v1)*p1_los_z+(0.1*d1*t1-0.05*n1*t1**2)*p1_los_rate_z_scaled+4.905*t1**2
r2x = (d2+t2*v2)*p2_los_x+(0.1*d2*t2-0.05*n2*t2**2)*p2_los_rate_x_scaled
r2y = (d2+t2*v2)*p2_los_y+(0.1*d2*t2-0.05*n2*t2**2)*p2_los_rate_y_scaled
r2z = (d2+t2*v2)*p2_los_z+(0.1*d2*t2-0.05*n2*t2**2)*p2_los_rate_z_scaled+4.905*t2**2
q1 = -st*(cp*r1x+sp*r1y)+ct*r1z
l1 = sp*r1x-cp*r1y
q2 = -st*(cp*r2x+sp*r2y)+ct*r2z
l2 = sp*r2x-cp*r2y
c1 = r1x**2+r1y**2+r1z**2
c2 = r2x**2+r2y**2+r2z**2
k1 = 100*(0.5*t1**2-0.2*t1+0.04*(1-exp(-t1/0.2)))
k2 = 100*(0.5*t2**2-0.2*t2+0.04*(1-exp(-t2/0.2)))
j1 = 100*(0.2*t1-0.04*(1-exp(-t1/0.2)))
j2 = 100*(0.2*t2-0.04*(1-exp(-t2/0.2)))
pa1 = ap*k1+accel_channel0_scaled*j1
pb1 = al*k1+accel_channel1_scaled*j1
na1 = bp*k1+accel_channel0_scaled*j1
nb1 = bl*k1+accel_channel1_scaled*j1
pa2 = ap*k2+accel_channel0_scaled*j2
pb2 = al*k2+accel_channel1_scaled*j2
na2 = bp*k2+accel_channel0_scaled*j2
nb2 = bl*k2+accel_channel1_scaled*j2
mp1 = sqrt(maximum(c1-2*(pa1*q1+pb1*l1)+pa1**2+pb1**2,0))
mn1 = sqrt(maximum(c1-2*(na1*q1+nb1*l1)+na1**2+nb1**2,0))
mp2 = sqrt(maximum(c2-2*(pa2*q2+pb2*l2)+pa2**2+pb2**2,0))
mn2 = sqrt(maximum(c2-2*(na2*q2+nb2*l2)+na2**2+nb2**2,0))
sp1 = clip((mp1-80)/400,0,1)
sp2 = clip((mp2-80)/400,0,1)
sn1 = clip((mn1-80)/400,0,1)
sn2 = clip((mn2-80)/400,0,1)
gd = 10000*goal_distance_scaled
gv = 400*goal_radial_velocity_scaled
gx = (gd+3*gv)*goal_los_x+0.3*gd*goal_los_rate_x_scaled
gy = (gd+3*gv)*goal_los_y+0.3*gd*goal_los_rate_y_scaled
gz = (gd+3*gv)*goal_los_z+0.3*gd*goal_los_rate_z_scaled+44.145
gq = -st*(cp*gx+sp*gy)+ct*gz
gl = sp*gx-cp*gy
gc = gx**2+gy**2+gz**2
kp = 394*ap+56*accel_channel0_scaled
kl = 394*al+56*accel_channel1_scaled
kn = 394*bp+56*accel_channel0_scaled
km = 394*bl+56*accel_channel1_scaled
gp = sqrt(maximum(gc-2*(kp*gq+kl*gl)+kp**2+kl**2,0))
gn = sqrt(maximum(gc-2*(kn*gq+km*gl)+kn**2+km**2,0))
score = 2*(minimum(sn1,sn2)-minimum(sp1,sp2))+(gp-gn)/600+0.10*(ap**2+al**2-bp**2-bl**2)
return score
```

### `closest_intercept_seconds`

```python
d1 = 10000*p1_distance_scaled
d2 = 10000*p2_distance_scaled
v1 = 400*p1_radial_velocity_scaled
v2 = 400*p2_radial_velocity_scaled
t1 = where(v1<0,clip(-d1*v1/(v1**2+0.01*d1**2*p1_los_rate_norm**2+1),0,60),60)
t2 = where(v2<0,clip(-d2*v2/(v2**2+0.01*d2**2*p2_los_rate_norm**2+1),0,60),60)
t = minimum(t1,t2)
return t
```

### `goal_intercept_adv`

```python
th = pi*theta_over_pi
ps = pi*psi_over_pi
t = clip(10000*goal_distance_scaled/maximum(-400*goal_radial_velocity_scaled,20),0.5,6)
ex = 10000*goal_distance_scaled*goal_los_x+t*(400*goal_radial_velocity_scaled*goal_los_x+1000*goal_distance_scaled*goal_los_rate_x_scaled)
ey = 10000*goal_distance_scaled*goal_los_y+t*(400*goal_radial_velocity_scaled*goal_los_y+1000*goal_distance_scaled*goal_los_rate_y_scaled)
ez = 10000*goal_distance_scaled*goal_los_z+t*(400*goal_radial_velocity_scaled*goal_los_z+1000*goal_distance_scaled*goal_los_rate_z_scaled)+4.905*t*t
ep = -sin(th)*cos(ps)*ex-sin(th)*sin(ps)*ey+cos(th)*ez
el = sin(ps)*ex-cos(ps)*ey
q = 50*maximum(t-0.2,0)**2
ap = clip(pure_u0,-available_accel0_scaled,available_accel0_scaled)
al = clip(pure_u1,-available_accel1_scaled,available_accel1_scaled)
bp = clip(pn_residual_u0,-available_accel0_scaled,available_accel0_scaled)
bl = clip(pn_residual_u1,-available_accel1_scaled,available_accel1_scaled)
adv = ((ep-q*ap)**2+(el-q*al)**2-(ep-q*bp)**2-(el-q*bl)**2)/maximum(10000*goal_distance_scaled,300)**2
return adv
```

### `goal_turn_adv`

```python
th = pi*theta_over_pi
ps = pi*psi_over_pi
goal_pitch = -sin(th)*cos(ps)*goal_los_x-sin(th)*sin(ps)*goal_los_y+cos(th)*goal_los_z
goal_yaw = sin(ps)*goal_los_x-cos(ps)*goal_los_y
adv = delta_u0*goal_pitch+delta_u1*goal_yaw
return adv
```

## Sources

- [Exact individual JSON](../../rules/M5_gpt_6__aero.json)
- [Original frozen file](../../frozen/M5_gpt_6/frozen.json)
- [Input schema and numeric behavior](../input_schema.md)
- [Python reference runtime](../../runtime/rule_runtime.py)
