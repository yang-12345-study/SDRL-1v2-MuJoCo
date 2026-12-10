# Claude Fable 5: 3d frozen rule

Rule ID: `M5_fable_5__3d`

Selected candidate: `3d_r2_k1`

Current paper SDRL-Rule: **false**

Policy SHA-256: `f91ce275e7c5632eb16b758cc0cf949cc10702916ff60ad4c21bb722bb326117`

Original frozen-file SHA-256: `4166bcf94a243080c8a2d5c64f85a11613d4c6360f6f6622bef889f9fcc9b6d0`

## Decision structure

Action 0 selects Pure; action 1 selects Residual. The snippets below transcribe the frozen conditions without changing thresholds. Feature names refer to the formula programs below or the base input schema.

```mermaid
flowchart TD
    n0{"mm_coast &lt;= 700"}
    n1{"surv4 &gt;= 0.45"}
    n2["Residual (1)"]
    n3["Pure (0)"]
    n1 -->|True| n2
    n1 -->|False| n3
    n4{"surv4 &gt;= -0.3"}
    n5["Residual (1)"]
    n6["Pure (0)"]
    n4 -->|True| n5
    n4 -->|False| n6
    n0 -->|True| n1
    n0 -->|False| n4
```

```python
if mm_coast <= 700:
    if surv4 >= 0.45:
        return 1  # Residual (1)
    else:
        return 0  # Pure (0)
else:
    if surv4 >= -0.3:
        return 1  # Residual (1)
    else:
        return 0  # Pure (0)
```

## Structure counts

```json
{
  "kind": "tree",
  "splits": 3,
  "leaves": 4,
  "depth": 2,
  "decision_features": 2
}
```

`decision_features` counts distinct features used in split/row conditions. It does not count all temporary variables, all defined programs, or raw-input dependencies.

## Complete custom feature definitions

Programs execute assignments in order and return the last assignment. A formula string returns its expression value. Definitions are preserved even if a frozen policy does not reference all of them. The runtime, rather than Python built-in eval, defines numeric behavior.

### `mm_coast`

```python
r1x = 10000*p1_distance_scaled*p1_los_x
r1y = 10000*p1_distance_scaled*p1_los_y
r1z = 10000*p1_distance_scaled*p1_los_z
v1x = 400*p1_radial_velocity_scaled*p1_los_x + 1000*p1_distance_scaled*p1_los_rate_x_scaled
v1y = 400*p1_radial_velocity_scaled*p1_los_y + 1000*p1_distance_scaled*p1_los_rate_y_scaled
v1z = 400*p1_radial_velocity_scaled*p1_los_z + 1000*p1_distance_scaled*p1_los_rate_z_scaled
vv1 = v1x*v1x+v1y*v1y+v1z*v1z
t1 = clip(-(r1x*v1x+r1y*v1y+r1z*v1z)/maximum(vv1,1e-6),0,8)
m1 = sqrt((r1x+v1x*t1)**2 + (r1y+v1y*t1)**2 + (r1z+v1z*t1)**2)
r2x = 10000*p2_distance_scaled*p2_los_x
r2y = 10000*p2_distance_scaled*p2_los_y
r2z = 10000*p2_distance_scaled*p2_los_z
v2x = 400*p2_radial_velocity_scaled*p2_los_x + 1000*p2_distance_scaled*p2_los_rate_x_scaled
v2y = 400*p2_radial_velocity_scaled*p2_los_y + 1000*p2_distance_scaled*p2_los_rate_y_scaled
v2z = 400*p2_radial_velocity_scaled*p2_los_z + 1000*p2_distance_scaled*p2_los_rate_z_scaled
vv2 = v2x*v2x+v2y*v2y+v2z*v2z
t2 = clip(-(r2x*v2x+r2y*v2y+r2z*v2z)/maximum(vv2,1e-6),0,8)
m2 = sqrt((r2x+v2x*t2)**2 + (r2y+v2y*t2)**2 + (r2z+v2z*t2)**2)
mm = minimum(m1,m2)
return mm
```

### `surv4`

```python
th = theta_over_pi*pi
ps = psi_over_pi*pi
st = sin(th)
ct = cos(th)
sp = sin(ps)
cp = cos(ps)
apx = 100*(pure_u0*(-st*cp) + pure_u1*sp)
apy = 100*(pure_u0*ct)
apz = 100*(pure_u0*st*sp + pure_u1*cp)
arx = 100*(pn_residual_u0*(-st*cp) + pn_residual_u1*sp)
ary = 100*(pn_residual_u0*ct)
arz = 100*(pn_residual_u0*st*sp + pn_residual_u1*cp)
r1x = 10000*p1_distance_scaled*p1_los_x
r1y = 10000*p1_distance_scaled*p1_los_y
r1z = 10000*p1_distance_scaled*p1_los_z
v1x = 400*p1_radial_velocity_scaled*p1_los_x + 1000*p1_distance_scaled*p1_los_rate_x_scaled
v1y = 400*p1_radial_velocity_scaled*p1_los_y + 1000*p1_distance_scaled*p1_los_rate_y_scaled
v1z = 400*p1_radial_velocity_scaled*p1_los_z + 1000*p1_distance_scaled*p1_los_rate_z_scaled
vv1 = v1x*v1x+v1y*v1y+v1z*v1z
t1 = clip(-(r1x*v1x+r1y*v1y+r1z*v1z)/maximum(vv1,1e-6),0,8)
ta1 = 0.5*t1
tb1 = 0.75*t1
tc1 = t1
td1 = 1.25*t1
m1pa = sqrt((r1x+v1x*ta1-0.5*apx*ta1*ta1)**2 + (r1y+v1y*ta1-0.5*apy*ta1*ta1)**2 + (r1z+v1z*ta1-0.5*apz*ta1*ta1)**2)
m1pb = sqrt((r1x+v1x*tb1-0.5*apx*tb1*tb1)**2 + (r1y+v1y*tb1-0.5*apy*tb1*tb1)**2 + (r1z+v1z*tb1-0.5*apz*tb1*tb1)**2)
m1pc = sqrt((r1x+v1x*tc1-0.5*apx*tc1*tc1)**2 + (r1y+v1y*tc1-0.5*apy*tc1*tc1)**2 + (r1z+v1z*tc1-0.5*apz*tc1*tc1)**2)
m1pd = sqrt((r1x+v1x*td1-0.5*apx*td1*td1)**2 + (r1y+v1y*td1-0.5*apy*td1*td1)**2 + (r1z+v1z*td1-0.5*apz*td1*td1)**2)
m1p = minimum(minimum(m1pa,m1pb),minimum(m1pc,m1pd))
m1ra = sqrt((r1x+v1x*ta1-0.5*arx*ta1*ta1)**2 + (r1y+v1y*ta1-0.5*ary*ta1*ta1)**2 + (r1z+v1z*ta1-0.5*arz*ta1*ta1)**2)
m1rb = sqrt((r1x+v1x*tb1-0.5*arx*tb1*tb1)**2 + (r1y+v1y*tb1-0.5*ary*tb1*tb1)**2 + (r1z+v1z*tb1-0.5*arz*tb1*tb1)**2)
m1rc = sqrt((r1x+v1x*tc1-0.5*arx*tc1*tc1)**2 + (r1y+v1y*tc1-0.5*ary*tc1*tc1)**2 + (r1z+v1z*tc1-0.5*arz*tc1*tc1)**2)
m1rd = sqrt((r1x+v1x*td1-0.5*arx*td1*td1)**2 + (r1y+v1y*td1-0.5*ary*td1*td1)**2 + (r1z+v1z*td1-0.5*arz*td1*td1)**2)
m1r = minimum(minimum(m1ra,m1rb),minimum(m1rc,m1rd))
r2x = 10000*p2_distance_scaled*p2_los_x
r2y = 10000*p2_distance_scaled*p2_los_y
r2z = 10000*p2_distance_scaled*p2_los_z
v2x = 400*p2_radial_velocity_scaled*p2_los_x + 1000*p2_distance_scaled*p2_los_rate_x_scaled
v2y = 400*p2_radial_velocity_scaled*p2_los_y + 1000*p2_distance_scaled*p2_los_rate_y_scaled
v2z = 400*p2_radial_velocity_scaled*p2_los_z + 1000*p2_distance_scaled*p2_los_rate_z_scaled
vv2 = v2x*v2x+v2y*v2y+v2z*v2z
t2 = clip(-(r2x*v2x+r2y*v2y+r2z*v2z)/maximum(vv2,1e-6),0,8)
ta2 = 0.5*t2
tb2 = 0.75*t2
tc2 = t2
td2 = 1.25*t2
m2pa = sqrt((r2x+v2x*ta2-0.5*apx*ta2*ta2)**2 + (r2y+v2y*ta2-0.5*apy*ta2*ta2)**2 + (r2z+v2z*ta2-0.5*apz*ta2*ta2)**2)
m2pb = sqrt((r2x+v2x*tb2-0.5*apx*tb2*tb2)**2 + (r2y+v2y*tb2-0.5*apy*tb2*tb2)**2 + (r2z+v2z*tb2-0.5*apz*tb2*tb2)**2)
m2pc = sqrt((r2x+v2x*tc2-0.5*apx*tc2*tc2)**2 + (r2y+v2y*tc2-0.5*apy*tc2*tc2)**2 + (r2z+v2z*tc2-0.5*apz*tc2*tc2)**2)
m2pd = sqrt((r2x+v2x*td2-0.5*apx*td2*td2)**2 + (r2y+v2y*td2-0.5*apy*td2*td2)**2 + (r2z+v2z*td2-0.5*apz*td2*td2)**2)
m2p = minimum(minimum(m2pa,m2pb),minimum(m2pc,m2pd))
m2ra = sqrt((r2x+v2x*ta2-0.5*arx*ta2*ta2)**2 + (r2y+v2y*ta2-0.5*ary*ta2*ta2)**2 + (r2z+v2z*ta2-0.5*arz*ta2*ta2)**2)
m2rb = sqrt((r2x+v2x*tb2-0.5*arx*tb2*tb2)**2 + (r2y+v2y*tb2-0.5*ary*tb2*tb2)**2 + (r2z+v2z*tb2-0.5*arz*tb2*tb2)**2)
m2rc = sqrt((r2x+v2x*tc2-0.5*arx*tc2*tc2)**2 + (r2y+v2y*tc2-0.5*ary*tc2*tc2)**2 + (r2z+v2z*tc2-0.5*arz*tc2*tc2)**2)
m2rd = sqrt((r2x+v2x*td2-0.5*arx*td2*td2)**2 + (r2y+v2y*td2-0.5*ary*td2*td2)**2 + (r2z+v2z*td2-0.5*arz*td2*td2)**2)
m2r = minimum(minimum(m2ra,m2rb),minimum(m2rc,m2rd))
mmp = minimum(m1p,m2p)
mmr = minimum(m1r,m2r)
madv = clip(mmr,0,400) - clip(mmp,0,400)
gadv = (arx-apx)*goal_los_x + (ary-apy)*goal_los_y + (arz-apz)*goal_los_z
na = hypot(pure_u0,pure_u1) - hypot(pn_residual_u0,pn_residual_u1)
s = na - gadv/25 + madv/100
return s
```

## Sources

- [Exact individual JSON](../../rules/M5_fable_5__3d.json)
- [Original frozen file](../../frozen/M5_fable_5/frozen.json)
- [Input schema and numeric behavior](../input_schema.md)
- [Python reference runtime](../../runtime/rule_runtime.py)
