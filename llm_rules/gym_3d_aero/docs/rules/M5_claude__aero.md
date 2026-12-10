# Claude Opus 5.5: aero frozen rule

Rule ID: `M5_claude__aero`

Selected candidate: `aero_r1_k1`

Current paper SDRL-Rule: **true**

Policy SHA-256: `eb36cd3806adaee84e67d5e836baae5de25695b39483c9b5eb2e7e3637b461ba`

Original frozen-file SHA-256: `064165f67922f5ebaf5106a714ef651373db8f2d4ab3443cc8fcfd67d2c8ea54`

## Decision structure

Action 0 selects Pure; action 1 selects Residual. The snippets below transcribe the frozen conditions without changing thresholds. Feature names refer to the formula programs below or the base input schema.

```mermaid
flowchart TD
    n0{"alt_pred_pure &lt;= 800"}
    n1["Residual (1)"]
    n2{"threat_tgo &lt;= 10"}
    n3{"escape_score_res &lt;= -100"}
    n4["Pure (0)"]
    n5{"lateral_position_scaled &lt;= -0.02"}
    n6{"goal_heading_err &gt; -0.2"}
    n7["Pure (0)"]
    n8["Residual (1)"]
    n6 -->|True| n7
    n6 -->|False| n8
    n9["Residual (1)"]
    n5 -->|True| n6
    n5 -->|False| n9
    n3 -->|True| n4
    n3 -->|False| n5
    n10{"pure_u0 &lt;= -0.5"}
    n11["Residual (1)"]
    n12{"goal_distance_scaled &lt;= 0.35"}
    n13["Residual (1)"]
    n14["Pure (0)"]
    n12 -->|True| n13
    n12 -->|False| n14
    n10 -->|True| n11
    n10 -->|False| n12
    n2 -->|True| n3
    n2 -->|False| n10
    n0 -->|True| n1
    n0 -->|False| n2
```

```python
if alt_pred_pure <= 800:
    return 1  # Residual (1)
else:
    if threat_tgo <= 10:
        if escape_score_res <= -100:
            return 0  # Pure (0)
        else:
            if lateral_position_scaled <= -0.02:
                if goal_heading_err > -0.2:
                    return 0  # Pure (0)
                else:
                    return 1  # Residual (1)
            else:
                return 1  # Residual (1)
    else:
        if pure_u0 <= -0.5:
            return 1  # Residual (1)
        else:
            if goal_distance_scaled <= 0.35:
                return 1  # Residual (1)
            else:
                return 0  # Pure (0)
```

## Structure counts

```json
{
  "kind": "tree",
  "splits": 7,
  "leaves": 8,
  "depth": 5,
  "decision_features": 7
}
```

`decision_features` counts distinct features used in split/row conditions. It does not count all temporary variables, all defined programs, or raw-input dependencies.

## Complete custom feature definitions

Programs execute assignments in order and return the last assignment. A formula string returns its expression value. Definitions are preserved even if a frozen policy does not reference all of them. The runtime, rather than Python built-in eval, defines numeric behavior.

### `alt_pred_pure`

```python
th = theta_over_pi*pi
A0 = 100*available_accel0_scaled
ayP = clip(100*pure_u0,-A0,A0)
V = 200*speed_scaled
z0 = 2500+10000*altitude_error_scaled
z = z0+V*sin(th)*3+0.5*(ayP*cos(th))*2.8**2-0.5*9.81*9
return z
```

### `escape_score_res`

```python
th = theta_over_pi*pi
ps = psi_over_pi*pi
A0 = 100*available_accel0_scaled
A1 = 100*available_accel1_scaled
ayP = clip(100*pure_u0,-A0,A0)
azP = clip(100*pure_u1,-A1,A1)
ayR = clip(100*pn_residual_u0,-A0,A0)
azR = clip(100*pn_residual_u1,-A1,A1)
eyx = -sin(th)*cos(ps)
eyy = -sin(th)*sin(ps)
eyz = cos(th)
ezx = sin(ps)
ezy = -cos(ps)
aPx = ayP*eyx+azP*ezx
aPy = ayP*eyy+azP*ezy
aPz = ayP*eyz
aRx = ayR*eyx+azR*ezx
aRy = ayR*eyy+azR*ezy
aRz = ayR*eyz
d1 = p1_distance_scaled*10000
r1x = d1*p1_los_x
r1y = d1*p1_los_y
r1z = d1*p1_los_z
v1x = 400*p1_radial_velocity_scaled*p1_los_x+0.1*p1_los_rate_x_scaled*d1
v1y = 400*p1_radial_velocity_scaled*p1_los_y+0.1*p1_los_rate_y_scaled*d1
v1z = 400*p1_radial_velocity_scaled*p1_los_z+0.1*p1_los_rate_z_scaled*d1
d2 = p2_distance_scaled*10000
r2x = d2*p2_los_x
r2y = d2*p2_los_y
r2z = d2*p2_los_z
v2x = 400*p2_radial_velocity_scaled*p2_los_x+0.1*p2_los_rate_x_scaled*d2
v2y = 400*p2_radial_velocity_scaled*p2_los_y+0.1*p2_los_rate_y_scaled*d2
v2z = 400*p2_radial_velocity_scaled*p2_los_z+0.1*p2_los_rate_z_scaled*d2
p1a = sqrt((r1x+v1x*1-0.32*aPx)**2+(r1y+v1y*1-0.32*aPy)**2+(r1z+v1z*1-0.32*aPz)**2)
p1b = sqrt((r1x+v1x*2-1.62*aPx)**2+(r1y+v1y*2-1.62*aPy)**2+(r1z+v1z*2-1.62*aPz)**2)
p1c = sqrt((r1x+v1x*3-3.92*aPx)**2+(r1y+v1y*3-3.92*aPy)**2+(r1z+v1z*3-3.92*aPz)**2)
p1d = sqrt((r1x+v1x*4-7.22*aPx)**2+(r1y+v1y*4-7.22*aPy)**2+(r1z+v1z*4-7.22*aPz)**2)
p2a = sqrt((r2x+v2x*1-0.32*aPx)**2+(r2y+v2y*1-0.32*aPy)**2+(r2z+v2z*1-0.32*aPz)**2)
p2b = sqrt((r2x+v2x*2-1.62*aPx)**2+(r2y+v2y*2-1.62*aPy)**2+(r2z+v2z*2-1.62*aPz)**2)
p2c = sqrt((r2x+v2x*3-3.92*aPx)**2+(r2y+v2y*3-3.92*aPy)**2+(r2z+v2z*3-3.92*aPz)**2)
p2d = sqrt((r2x+v2x*4-7.22*aPx)**2+(r2y+v2y*4-7.22*aPy)**2+(r2z+v2z*4-7.22*aPz)**2)
q1a = sqrt((r1x+v1x*1-0.32*aRx)**2+(r1y+v1y*1-0.32*aRy)**2+(r1z+v1z*1-0.32*aRz)**2)
q1b = sqrt((r1x+v1x*2-1.62*aRx)**2+(r1y+v1y*2-1.62*aRy)**2+(r1z+v1z*2-1.62*aRz)**2)
q1c = sqrt((r1x+v1x*3-3.92*aRx)**2+(r1y+v1y*3-3.92*aRy)**2+(r1z+v1z*3-3.92*aRz)**2)
q1d = sqrt((r1x+v1x*4-7.22*aRx)**2+(r1y+v1y*4-7.22*aRy)**2+(r1z+v1z*4-7.22*aRz)**2)
q2a = sqrt((r2x+v2x*1-0.32*aRx)**2+(r2y+v2y*1-0.32*aRy)**2+(r2z+v2z*1-0.32*aRz)**2)
q2b = sqrt((r2x+v2x*2-1.62*aRx)**2+(r2y+v2y*2-1.62*aRy)**2+(r2z+v2z*2-1.62*aRz)**2)
q2c = sqrt((r2x+v2x*3-3.92*aRx)**2+(r2y+v2y*3-3.92*aRy)**2+(r2z+v2z*3-3.92*aRz)**2)
q2d = sqrt((r2x+v2x*4-7.22*aRx)**2+(r2y+v2y*4-7.22*aRy)**2+(r2z+v2z*4-7.22*aRz)**2)
mP = minimum(minimum(minimum(p1a,p1b),minimum(p1c,p1d)),minimum(minimum(p2a,p2b),minimum(p2c,p2d)))
mR = minimum(minimum(minimum(q1a,q1b),minimum(q1c,q1d)),minimum(minimum(q2a,q2b),minimum(q2c,q2d)))
alt = (ayR-ayP)*cos(th)*0.5*2.8**2
s = alt + 0.5*(mR-mP)
return s
```

### `goal_heading_err`

```python
az = arctan2(goal_los_y, goal_los_x)
e = psi_over_pi*pi - az
r = arctan2(sin(e), cos(e))
return r
```

### `threat_tgo`

```python
d1 = 10000*p1_distance_scaled
vc1 = -400*p1_radial_velocity_scaled
t1 = where(vc1>1, d1/maximum(vc1,1), 999)
d2 = 10000*p2_distance_scaled
vc2 = -400*p2_radial_velocity_scaled
t2 = where(vc2>1, d2/maximum(vc2,1), 999)
tmin = minimum(t1,t2)
return tmin
```

## Sources

- [Exact individual JSON](../../rules/M5_claude__aero.json)
- [Original frozen file](../../frozen/M5_claude/frozen.json)
- [Input schema and numeric behavior](../input_schema.md)
- [Python reference runtime](../../runtime/rule_runtime.py)
