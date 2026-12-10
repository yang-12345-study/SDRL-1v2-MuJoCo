# Claude Opus 5.5: 3d frozen rule

Rule ID: `M5_claude__3d`

Selected candidate: `3d_r3_k0`

Current paper SDRL-Rule: **true**

Policy SHA-256: `8221398b366b5783a29d86820ffa940b5bcfdb6db6674feb5abe50a504c98801`

Original frozen-file SHA-256: `064165f67922f5ebaf5106a714ef651373db8f2d4ab3443cc8fcfd67d2c8ea54`

## Decision structure

Action 0 selects Pure; action 1 selects Residual. The snippets below transcribe the frozen conditions without changing thresholds. Feature names refer to the formula programs below or the base input schema.

```mermaid
flowchart TD
    n0{"tgo_min &gt; 0"}
    n1{"tgo_min &lt;= 9"}
    n2{"dmiss_lag_sat &lt;= -200"}
    n3["Pure (0)"]
    n4{"arb_score &gt; 20"}
    n5["Residual (1)"]
    n6["Pure (0)"]
    n4 -->|True| n5
    n4 -->|False| n6
    n2 -->|True| n3
    n2 -->|False| n4
    n7["Residual (1)"]
    n1 -->|True| n2
    n1 -->|False| n7
    n8["Residual (1)"]
    n0 -->|True| n1
    n0 -->|False| n8
```

```python
if tgo_min > 0:
    if tgo_min <= 9:
        if dmiss_lag_sat <= -200:
            return 0  # Pure (0)
        else:
            if arb_score > 20:
                return 1  # Residual (1)
            else:
                return 0  # Pure (0)
    else:
        return 1  # Residual (1)
else:
    return 1  # Residual (1)
```

## Structure counts

```json
{
  "kind": "tree",
  "splits": 4,
  "leaves": 5,
  "depth": 4,
  "decision_features": 3
}
```

`decision_features` counts distinct features used in split/row conditions. It does not count all temporary variables, all defined programs, or raw-input dependencies.

## Complete custom feature definitions

Programs execute assignments in order and return the last assignment. A formula string returns its expression value. Definitions are preserved even if a frozen policy does not reference all of them. The runtime, rather than Python built-in eval, defines numeric behavior.

### `arb_score`

```python
th = theta_over_pi*pi
ps = psi_over_pi*pi
epx = -sin(th)*cos(ps)
epy = cos(th)
epz = sin(th)*sin(ps)
elx = sin(ps)
elz = cos(ps)
dx = 100*((pn_residual_u0-pure_u0)*epx + (pn_residual_u1-pure_u1)*elx)
dy = 100*(pn_residual_u0-pure_u0)*epy
dz = 100*((pn_residual_u0-pure_u0)*epz + (pn_residual_u1-pure_u1)*elz)
g = dx*goal_los_x + dy*goal_los_y + dz*goal_los_z
d1 = p1_distance_scaled*10000
rx1 = d1*p1_los_x
ry1 = d1*p1_los_y
rz1 = d1*p1_los_z
vx1 = 400*p1_radial_velocity_scaled*p1_los_x + 0.1*p1_los_rate_x_scaled*d1
vy1 = 400*p1_radial_velocity_scaled*p1_los_y + 0.1*p1_los_rate_y_scaled*d1
vz1 = 400*p1_radial_velocity_scaled*p1_los_z + 0.1*p1_los_rate_z_scaled*d1
t1 = clip(-(rx1*vx1+ry1*vy1+rz1*vz1)/(vx1**2+vy1**2+vz1**2+1e-6), 0, 4)
mx1 = rx1+vx1*t1
my1 = ry1+vy1*t1
mz1 = rz1+vz1*t1
m1 = sqrt(mx1**2+my1**2+mz1**2)+1e-6
d2 = p2_distance_scaled*10000
rx2 = d2*p2_los_x
ry2 = d2*p2_los_y
rz2 = d2*p2_los_z
vx2 = 400*p2_radial_velocity_scaled*p2_los_x + 0.1*p2_los_rate_x_scaled*d2
vy2 = 400*p2_radial_velocity_scaled*p2_los_y + 0.1*p2_los_rate_y_scaled*d2
vz2 = 400*p2_radial_velocity_scaled*p2_los_z + 0.1*p2_los_rate_z_scaled*d2
t2 = clip(-(rx2*vx2+ry2*vy2+rz2*vz2)/(vx2**2+vy2**2+vz2**2+1e-6), 0, 4)
mx2 = rx2+vx2*t2
my2 = ry2+vy2*t2
mz2 = rz2+vz2*t2
m2 = sqrt(mx2**2+my2**2+mz2**2)+1e-6
e1 = -(dx*mx1+dy*my1+dz*mz1)/m1
e2 = -(dx*mx2+dy*my2+dz*mz2)/m2
out = where(m1 < m2, e1, e2) - 2*g
return out
```

### `dmiss_lag_sat`

```python
th = theta_over_pi*pi
ps = psi_over_pi*pi
epx = -sin(th)*cos(ps)
epy = cos(th)
epz = sin(th)*sin(ps)
elx = sin(ps)
elz = cos(ps)
bx = 100*(accel_channel0_scaled*epx + accel_channel1_scaled*elx)
by = 100*accel_channel0_scaled*epy
bz = 100*(accel_channel0_scaled*epz + accel_channel1_scaled*elz)
ax0 = 100*(pure_u0*epx + pure_u1*elx)
ay0 = 100*pure_u0*epy
az0 = 100*(pure_u0*epz + pure_u1*elz)
ax1 = 100*(pn_residual_u0*epx + pn_residual_u1*elx)
ay1 = 100*pn_residual_u0*epy
az1 = 100*(pn_residual_u0*epz + pn_residual_u1*elz)
d1 = p1_distance_scaled*10000
rx1 = d1*p1_los_x
ry1 = d1*p1_los_y
rz1 = d1*p1_los_z
vx1 = 400*p1_radial_velocity_scaled*p1_los_x + 0.1*p1_los_rate_x_scaled*d1
vy1 = 400*p1_radial_velocity_scaled*p1_los_y + 0.1*p1_los_rate_y_scaled*d1
vz1 = 400*p1_radial_velocity_scaled*p1_los_z + 0.1*p1_los_rate_z_scaled*d1
ta = clip(-(rx1*vx1+ry1*vy1+rz1*vz1)/(vx1**2+vy1**2+vz1**2+1e-6), 0, 4)
d2 = p2_distance_scaled*10000
rx2 = d2*p2_los_x
ry2 = d2*p2_los_y
rz2 = d2*p2_los_z
vx2 = 400*p2_radial_velocity_scaled*p2_los_x + 0.1*p2_los_rate_x_scaled*d2
vy2 = 400*p2_radial_velocity_scaled*p2_los_y + 0.1*p2_los_rate_y_scaled*d2
vz2 = 400*p2_radial_velocity_scaled*p2_los_z + 0.1*p2_los_rate_z_scaled*d2
tb = clip(-(rx2*vx2+ry2*vy2+rz2*vz2)/(vx2**2+vy2**2+vz2**2+1e-6), 0, 4)
ha = 0.5*ta**2
ka = 0.2*(ta - 0.2*(1-exp(-ta/0.2)))
hb = 0.5*tb**2
kb = 0.2*(tb - 0.2*(1-exp(-tb/0.2)))
m10 = sqrt((rx1+vx1*ta-ha*ax0-ka*(bx-ax0))**2 + (ry1+vy1*ta-ha*ay0-ka*(by-ay0))**2 + (rz1+vz1*ta-ha*az0-ka*(bz-az0))**2)
m20 = sqrt((rx2+vx2*tb-hb*ax0-kb*(bx-ax0))**2 + (ry2+vy2*tb-hb*ay0-kb*(by-ay0))**2 + (rz2+vz2*tb-hb*az0-kb*(bz-az0))**2)
m11 = sqrt((rx1+vx1*ta-ha*ax1-ka*(bx-ax1))**2 + (ry1+vy1*ta-ha*ay1-ka*(by-ay1))**2 + (rz1+vz1*ta-ha*az1-ka*(bz-az1))**2)
m21 = sqrt((rx2+vx2*tb-hb*ax1-kb*(bx-ax1))**2 + (ry2+vy2*tb-hb*ay1-kb*(by-ay1))**2 + (rz2+vz2*tb-hb*az1-kb*(bz-az1))**2)
out = minimum(minimum(m11, m21),500) - minimum(minimum(m10, m20),500)
return out
```

### `tgo_min`

```python
d1 = p1_distance_scaled*10000
rx1 = d1*p1_los_x
ry1 = d1*p1_los_y
rz1 = d1*p1_los_z
vx1 = 400*p1_radial_velocity_scaled*p1_los_x + 0.1*p1_los_rate_x_scaled*d1
vy1 = 400*p1_radial_velocity_scaled*p1_los_y + 0.1*p1_los_rate_y_scaled*d1
vz1 = 400*p1_radial_velocity_scaled*p1_los_z + 0.1*p1_los_rate_z_scaled*d1
t1 = -(rx1*vx1+ry1*vy1+rz1*vz1)/(vx1**2+vy1**2+vz1**2+1e-6)
d2 = p2_distance_scaled*10000
rx2 = d2*p2_los_x
ry2 = d2*p2_los_y
rz2 = d2*p2_los_z
vx2 = 400*p2_radial_velocity_scaled*p2_los_x + 0.1*p2_los_rate_x_scaled*d2
vy2 = 400*p2_radial_velocity_scaled*p2_los_y + 0.1*p2_los_rate_y_scaled*d2
vz2 = 400*p2_radial_velocity_scaled*p2_los_z + 0.1*p2_los_rate_z_scaled*d2
t2 = -(rx2*vx2+ry2*vy2+rz2*vz2)/(vx2**2+vy2**2+vz2**2+1e-6)
tc1 = clip(t1, 0, 4)
tc2 = clip(t2, 0, 4)
m1 = sqrt((rx1+vx1*tc1)**2 + (ry1+vy1*tc1)**2 + (rz1+vz1*tc1)**2)
m2 = sqrt((rx2+vx2*tc2)**2 + (ry2+vy2*tc2)**2 + (rz2+vz2*tc2)**2)
out = where(m1 < m2, t1, t2)
return out
```

## Sources

- [Exact individual JSON](../../rules/M5_claude__3d.json)
- [Original frozen file](../../frozen/M5_claude/frozen.json)
- [Input schema and numeric behavior](../input_schema.md)
- [Python reference runtime](../../runtime/rule_runtime.py)
